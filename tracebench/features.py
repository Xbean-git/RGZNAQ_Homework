"""多尺度局部统计 + 双类后处理增强的轻量防御，CPU/离线可运行。

训练只接收 images 和 labels，单图预测只接收图像。增强对两类使用相同分布，
不把“被压缩/被模糊”直接当作伪造证据，不读取 sample_id 或任何测试数据。
权重以纯数值 NPZ 保存，推理无需反序列化 Python 对象。
"""

from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.optimize import least_squares
from scipy.special import expit

DEFAULT_AUGMENTATIONS = 19
_RESAMPLE = getattr(Image, "Resampling", Image)


def validate_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
        raise ValueError("image 必须为宽高至少 8 像素的 H×W×3 RGB 图像")
    if image.dtype != np.uint8:
        raise TypeError("image 的 dtype 必须为 uint8")
    return image


def _grid_stats(values: np.ndarray, grid: int = 4) -> np.ndarray:
    """均匀网格，不使用合成器的椭圆位置、标签或生成参数。"""
    ys = np.linspace(0, values.shape[0], grid + 1, dtype=int)
    xs = np.linspace(0, values.shape[1], grid + 1, dtype=int)
    stats = []
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            patch = values[y0:y1, x0:x1]
            stats.append([np.mean(np.abs(patch)), np.std(patch)])
    return np.asarray(stats, dtype=np.float64)


def extract_robust_features(image: np.ndarray) -> np.ndarray:
    """局部残差相对分布、平滑梯度、低频空间/色差与频带形状。

    使用相对统计降低整体压缩强度和亮度变化的影响。低频网格保留区域色差，
    多个平滑尺度保留中频边界信息，所有位置都是通用的均匀网格。
    """
    image = validate_rgb(image)
    if image.shape[:2] != (128, 128):
        image = np.asarray(Image.fromarray(image).resize((128, 128), _RESAMPLE.BILINEAR))
    rgb = image.astype(np.float32) / 255.0
    gray = rgb.mean(axis=2)
    features = []

    def add_texture(values):
        stats = _grid_stats(values)
        # 绝对强度与相对分布同时保留，避免全局平滑掩盖局部异常。
        features.extend(np.log1p(stats * 255.0).ravel())
        features.extend(np.log((stats + 1e-5) / (stats.mean(axis=0) + 1e-5)).ravel())

    for sigma in (0.6, 1.5, 3.0):
        smooth = gaussian_filter(gray, sigma=sigma, mode="reflect")
        add_texture(gray - smooth)
        gy, gx = np.gradient(smooth)
        add_texture(np.hypot(gx, gy))

    # 灰度及两个色差通道，去除常量/线性照明趋势，避免依赖全图肤色。
    yy, xx = np.mgrid[-1:1:8j, -1:1:8j]
    design = np.stack([np.ones(64), yy.ravel(), xx.ravel()], axis=1)
    for channel in (gray, rgb[..., 0] - rgb[..., 1], rgb[..., 2] - rgb[..., 1]):
        smooth = gaussian_filter(channel, sigma=2.0, mode="reflect")
        small = smooth.reshape(8, 16, 8, 16).mean(axis=(1, 3)).ravel()
        detrended = small - design @ np.linalg.lstsq(design, small, rcond=None)[0]
        scale = max(float(np.std(channel)), 0.02)
        features.extend(detrended / scale)
        features.extend([float(channel.std()), float(np.mean(np.abs(detrended)))])
        gy, gx = np.gradient(smooth)
        add_texture(np.hypot(gx, gy))

    # 相对径向频带能量，避免仅把高频能量下降当作真实。
    window = np.outer(np.hanning(128), np.hanning(128))
    power = np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * window))) ** 2
    yy, xx = np.mgrid[-64:64, -64:64]
    radius = np.hypot(yy, xx) / 64.0
    edges = (0.03, 0.08, 0.16, 0.28, 0.45, 0.7, 1.42)
    bands = np.array(
        [power[(radius >= lo) & (radius < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    )
    features.extend(np.log((bands + 1e-6) / (bands.mean() + 1e-6)))
    return np.asarray(features, dtype=np.float64)


def _jpeg(image, rng):
    with io.BytesIO() as buffer:
        Image.fromarray(image).save(
            buffer,
            format="JPEG",
            quality=int(rng.choice([55, 65, 75, 85, 92])),
            subsampling=int(rng.choice([0, 2])),
        )
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.array(decoded.convert("RGB"), dtype=np.uint8)


def _resize(image, rng):
    h, w = image.shape[:2]
    scale = rng.uniform(0.7, 0.94)
    mode = [_RESAMPLE.BILINEAR, _RESAMPLE.BICUBIC, _RESAMPLE.LANCZOS][rng.randint(3)]
    pil = Image.fromarray(image).resize((max(8, round(w * scale)), max(8, round(h * scale))), mode)
    return np.array(pil.resize((w, h), mode), dtype=np.uint8)


def _blur(image, rng):
    radius = float(rng.uniform(0.4, 1.6))
    pil = Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius))
    pil = pil.filter(
        ImageFilter.UnsharpMask(radius=1, percent=int(rng.uniform(0, 170)), threshold=0)
    )
    return np.array(pil, dtype=np.uint8)


def _color(image, rng):
    rgb = (image.astype(np.float32) / 255.0) ** float(rng.uniform(0.85, 1.18))
    gray = rgb.mean(axis=2, keepdims=True)
    rgb = gray + float(rng.uniform(0.85, 1.25)) * (rgb - gray)
    temperature = float(rng.uniform(-0.035, 0.035))
    rgb += np.array([temperature, 0.0, -temperature], dtype=np.float32)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def _frequency(image, rng):
    rgb = image.astype(np.float32)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot((yy - h // 2) / max(h // 2, 1), (xx - w // 2) / max(w // 2, 1))
    mask = expit((float(rng.uniform(0.25, 0.5)) - r) * 12.0)
    spectrum = np.fft.fftshift(np.fft.fft2(rgb, axes=(0, 1)), axes=(0, 1))
    low = np.fft.ifft2(np.fft.ifftshift(spectrum * mask[..., None], axes=(0, 1)), axes=(0, 1)).real
    amount = float(rng.uniform(0.3, 0.85))
    return np.clip(np.rint(rgb + amount * (low - rgb)), 0, 255).astype(np.uint8)


def _edge_preserving(image, rng, *, fixed_v4=False, detail_weight=None):
    """局部线性边缘保持 + 细纹理恢复，覆盖 V3 一类的多尺度后处理。

    参数在训练时随机采样，对真假两类完全相同。不导入攻击模块，
    不依赖数据生成器的伪造掩膜，不在检测推理时执行此增强。
    """
    rgb = image.astype(np.float32)
    radius = max(
        1,
        round(min(image.shape[:2]) * (1 / 32 if fixed_v4 else float(rng.uniform(1 / 64, 1 / 20)))),
    )
    pre_sigma = 0.8 if fixed_v4 else float(rng.uniform(0.6, 1.0))
    epsilon = 64.0 if fixed_v4 else float(rng.uniform(24.0, 128.0))
    guidance = gaussian_filter(rgb.mean(axis=2), sigma=pre_sigma, mode="reflect")
    target = gaussian_filter(rgb, sigma=(pre_sigma, pre_sigma, 0), mode="reflect")
    size = 2 * radius + 1
    mean_g = uniform_filter(guidance, size=size, mode="reflect")
    mean_p = uniform_filter(target, size=(size, size, 1), mode="reflect")
    variance = uniform_filter(guidance**2, size=size, mode="reflect") - mean_g**2
    covariance = (
        uniform_filter(guidance[..., None] * target, size=(size, size, 1), mode="reflect")
        - mean_g[..., None] * mean_p
    )
    slope = covariance / (np.maximum(variance, 0)[..., None] + epsilon)
    intercept = mean_p - slope * mean_g[..., None]
    base = uniform_filter(slope, size=(size, size, 1), mode="reflect") * guidance[
        ..., None
    ] + uniform_filter(intercept, size=(size, size, 1), mode="reflect")
    fine_sigma = 1.0 if fixed_v4 else float(rng.uniform(0.75, 1.35))
    fine = rgb - gaussian_filter(rgb, sigma=(fine_sigma, fine_sigma, 0), mode="reflect")
    weight = (
        (0.5 if fixed_v4 else float(rng.uniform(0.35, 0.9)))
        if detail_weight is None
        else detail_weight
    )
    candidate = base + weight * fine
    if fixed_v4:
        # 与已知处理链一样，在背景拟合完成后才量化，避免引入额外舍入。
        return candidate
    return np.clip(np.rint(candidate), 0, 255).astype(np.uint8)


@lru_cache(maxsize=12)
def _surface_basis(height, width, degree):
    """只缓存通用坐标基函数，不缓存图像、标签或训练特征。"""
    yy, xx = np.mgrid[-1 : 1 : complex(height), -1 : 1 : complex(width)]
    vx = np.polynomial.legendre.legvander(xx.ravel(), degree)
    vy = np.polynomial.legendre.legvander(yy.ravel(), degree)
    basis = np.stack(
        [vx[:, i] * vy[:, j] for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1
    )
    basis.setflags(write=False)
    return basis


def _surface_suppress(image, rng, *, fixed_v4=False):
    """随机稳健背景拟合及弱偏差收缩，覆盖 V4 一类空间颜色/亮度校正。

    只在训练增强中运行，两类采用相同参数分布，不读取伪造区域或攻击代码。
    """
    rgb = image.astype(np.float32)
    height, width = image.shape[:2]
    degree = 4 if fixed_v4 else int(rng.choice([2, 4, 6]))
    basis = _surface_basis(height, width, degree)
    stride = max(1, round(min(height, width) / 64))
    sampled = basis.reshape(height, width, -1)[::stride, ::stride].reshape(-1, basis.shape[1])
    sigma = 1.0 if fixed_v4 else float(rng.uniform(0.8, 1.2))
    coarse = gaussian_filter(rgb, sigma=(sigma, sigma, 0), mode="reflect")
    target = coarse[::stride, ::stride].reshape(-1, 3).astype(np.float64)
    coefficients = np.linalg.lstsq(sampled, target, rcond=None)[0]
    robust_scale = 3.0 if fixed_v4 else float(rng.uniform(2.0, 4.0))
    for _ in range(8):
        residual = np.sqrt(np.mean((target - sampled @ coefficients) ** 2, axis=1))
        root_weight = np.sqrt(1.0 / np.maximum(1.0, residual / robust_scale))
        coefficients = np.linalg.lstsq(
            sampled * root_weight[:, None], target * root_weight[:, None], rcond=None
        )[0]
    surface = (basis @ coefficients).reshape(height, width, 3)
    delta = coarse - surface
    magnitude = np.sqrt(np.mean(delta**2, axis=2))
    threshold = 6.0 if fixed_v4 else float(rng.uniform(3.0, 10.0))
    mask = np.exp(-(np.minimum(magnitude / threshold, 10.0) ** 4))
    amount = 1.0 if fixed_v4 else float(rng.uniform(0.65, 1.0))
    return np.clip(np.rint(rgb - amount * mask[..., None] * delta), 0, 255).astype(np.uint8)


def _radial_background(image, fit_scale=1.5, shared_color=True):
    """由当前 RGB 像素估计低维径向照明，仅供训练增强使用。

    中心、截断半径、颜色和照明斜率全部拟合，不使用生成器参数或位置掩膜。
    不缓存图像，不导入攻击模块。共享和独立 RGB 斜率都可用于随机增强。
    """
    rgb = image.astype(np.float32)
    height, width = rgb.shape[:2]
    yy, xx = np.mgrid[-1 : 1 : complex(height), -1 : 1 : complex(width)]
    stride = max(1, round(min(height, width) / 64))
    x, y = xx[::stride, ::stride].ravel(), yy[::stride, ::stride].ravel()
    target = gaussian_filter(rgb, (1, 1, 0), mode="reflect")[::stride, ::stride].reshape(-1, 3)
    radius = np.hypot(x, y)
    cap = np.quantile(radius, 0.95)
    design = np.stack([np.ones_like(radius), np.minimum(radius, cap)], axis=1)
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    if shared_color:
        slope = np.dot(coefficients[0], coefficients[1]) / max(
            np.dot(coefficients[0], coefficients[0]), 1
        )
        initial = np.r_[0.0, 0.0, cap, coefficients[0], slope]
    else:
        initial = np.r_[0.0, 0.0, cap, coefficients[0], coefficients[1]]

    def residual(parameters):
        distance = np.minimum(np.hypot(x - parameters[0], y - parameters[1]), parameters[2])
        estimate = (
            parameters[3:6] * (1 + distance[:, None] * parameters[6])
            if shared_color
            else parameters[3:6] + distance[:, None] * parameters[6:9]
        )
        return (estimate - target).ravel()

    lower = np.r_[-0.5, -0.5, 0.7, [-500.0] * (len(initial) - 3)]
    upper = np.r_[0.5, 0.5, 2.0, [500.0] * (len(initial) - 3)]
    initial = np.clip(initial, lower + 1e-6, upper - 1e-6)
    parameters = least_squares(
        residual, initial, loss="soft_l1", f_scale=fit_scale, bounds=(lower, upper), max_nfev=100
    ).x
    distance = np.minimum(np.hypot(xx - parameters[0], yy - parameters[1]), parameters[2])
    return (
        parameters[3:6] * (1 + distance[..., None] * parameters[6])
        if shared_color
        else parameters[3:6] + distance[..., None] * parameters[6:9]
    )


def _radial_suppress(image, rng, *, fixed_v5=False):
    """边缘保持后收缩相对径向照明的弱偏差，真假两类使用相同分布。"""
    detail = 0.6 if fixed_v5 else float(rng.uniform(0.4, 0.85))
    candidate = _edge_preserving(image, rng, fixed_v4=True, detail_weight=detail)
    fit_scale = 1.5 if fixed_v5 else float(rng.uniform(0.5, 3.0))
    shared = True if fixed_v5 else bool(rng.rand() < 0.8)
    surface = _radial_background(image, fit_scale=fit_scale, shared_color=shared)
    delta = gaussian_filter(candidate, (1, 1, 0), mode="reflect") - surface
    magnitude = np.sqrt(np.mean(delta**2, axis=2))
    threshold = 10.0 if fixed_v5 else float(rng.uniform(6.0, 16.0))
    mask = np.exp(-(np.minimum(magnitude / threshold, 10.0) ** 4))
    return np.clip(np.rint(candidate - mask[..., None] * delta), 0, 255).astype(np.uint8)


def training_views(image: np.ndarray, seed: int, count: int = DEFAULT_AUGMENTATIONS):
    """原图 + 五类随机后处理 + 随机组合/部分混合，不使用固定隐藏攻击种子。

    每张原图使用相同的预设种子，增强参数的采样不读取类别或样本 ID。
    保留前 15 个旧增强，新增随机径向照明校正、混合、JPEG 和已知 V5 视图。
    """
    yield image
    transforms = (_jpeg, _resize, _blur, _color, _frequency)
    rng = np.random.RandomState(seed)
    for i in range(count):
        if i < len(transforms):
            yield transforms[i](image, rng)
        elif i < 7:
            out = image
            for step in rng.choice(len(transforms), size=rng.randint(2, 5), replace=False):
                out = transforms[step](out, rng)
            if i % 2 == 0:
                amount = float(rng.uniform(0.25, 0.8))
                out = np.clip(
                    np.rint(image.astype(np.float32) * (1 - amount) + out * amount), 0, 255
                ).astype(np.uint8)
            yield out
        elif i < 10:
            out = _edge_preserving(image, rng)
            if i % 3 == 2:
                amount = float(rng.uniform(0.5, 1.0))
                out = np.clip(
                    np.rint(image.astype(np.float32) * (1 - amount) + out * amount), 0, 255
                ).astype(np.uint8)
            elif i % 3 == 0:
                out = _jpeg(out, rng)
            yield out
        elif i < 14:
            out = image if i == 10 else _edge_preserving(image, rng)
            out = _surface_suppress(out, rng)
            if i % 4 == 0:
                amount = float(rng.uniform(0.5, 1.0))
                out = np.clip(
                    np.rint(image.astype(np.float32) * (1 - amount) + out * amount), 0, 255
                ).astype(np.uint8)
            elif i % 4 == 1:
                out = _jpeg(out, rng)
            yield out
        elif i == 14:
            candidate = _edge_preserving(image, rng, fixed_v4=True)
            yield _surface_suppress(candidate, rng, fixed_v4=True)
        elif i < 18:
            out = _radial_suppress(image, rng)
            if i == 16:
                amount = float(rng.uniform(0.5, 1.0))
                out = np.clip(
                    np.rint(image.astype(np.float32) * (1 - amount) + out * amount), 0, 255
                ).astype(np.uint8)
            elif i == 17:
                out = _jpeg(out, rng)
            yield out
        else:
            yield _radial_suppress(image, rng, fixed_v5=True)
