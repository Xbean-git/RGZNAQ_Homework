"""V2：保留细节的多尺度整形与弱空间色彩扰动，运行时不读取检测器。"""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

from .adaptive_attack import AdaptiveLaunderingAttack, _flat_region_ratio


def _guided_base(rgb: np.ndarray, radius: int) -> np.ndarray:
    """用灰度引导的局部线性滤波保留强边缘，抑制低对比度波纹。"""
    guidance = gaussian_filter(rgb.mean(axis=2), sigma=0.8, mode="reflect")
    target = gaussian_filter(rgb, sigma=(0.8, 0.8, 0), mode="reflect")
    size = 2 * radius + 1
    mean_g = uniform_filter(guidance, size=size, mode="reflect")
    mean_p = uniform_filter(target, size=(size, size, 1), mode="reflect")
    variance = uniform_filter(guidance**2, size=size, mode="reflect") - mean_g**2
    covariance = (
        uniform_filter(guidance[..., None] * target, size=(size, size, 1), mode="reflect")
        - mean_g[..., None] * mean_p
    )
    slope = covariance / (np.maximum(variance, 0)[..., None] + 64.0)
    intercept = mean_p - slope * mean_g[..., None]
    return uniform_filter(slope, size=(size, size, 1), mode="reflect") * guidance[
        ..., None
    ] + uniform_filter(intercept, size=(size, size, 1), mode="reflect")


def _smooth_field(rng: np.random.Generator, h: int, w: int, grid: int, channels: int) -> np.ndarray:
    """从低分辨率随机场生成平滑扰动，去除均值和线性照明趋势。"""
    resampling = getattr(Image, "Resampling", Image)
    yy, xx = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    design = np.stack([np.ones(h * w), yy.ravel(), xx.ravel()], axis=1)
    field = np.empty((h, w, channels), dtype=np.float32)
    for c in range(channels):
        coarse = rng.normal(size=(grid, grid)).astype(np.float32)
        resized = np.asarray(Image.fromarray(coarse).resize((w, h), resampling.BICUBIC))
        flat = resized.astype(np.float64).ravel()
        flat -= design @ np.linalg.lstsq(design, flat, rcond=None)[0]
        field[..., c] = (flat / max(float(flat.std()), 1e-6)).reshape(h, w)
    return np.clip(field, -2.5, 2.5)


class MultiScaleLaunderingAttack(AdaptiveLaunderingAttack):
    """纯图像后处理，继承 V1 的 uint8 保真回退与纯色检查。

    细纹理残差与中频波纹分开处理，避免为保留噪声而把整个波纹混回去。
    颜色扰动的参数固定，随机种子来自当前图像像素与显式 seed，不使用 ID、
    标签、测试集统计、模型权重或检测分数。只能据实评测其跨模型效果。
    """

    name = "multiscale_laundering"

    def _transform(self, image: np.ndarray) -> np.ndarray:
        if _flat_region_ratio(image) > 0.5:
            return image.copy()
        rgb = image.astype(np.float32)
        h, w = image.shape[:2]
        radius = max(1, round(min(h, w) / 32))
        base = _guided_base(rgb, radius)
        fine = rgb - gaussian_filter(rgb, sigma=(1.0, 1.0, 0), mode="reflect")
        candidate = base + 0.8 * fine

        # 图像内容决定局部随机场，重复调用相同像素得到相同结果。
        digest = hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=8).digest()
        local_seed = int.from_bytes(digest, "little") ^ (self.seed & ((1 << 64) - 1))
        rng = np.random.default_rng(local_seed)
        color = _smooth_field(rng, h, w, grid=5, channels=3)
        luminance = _smooth_field(rng, h, w, grid=9, channels=1)
        candidate += 4.0 * color + 1.5 * luminance
        return np.clip(np.rint(candidate), 0, 255).astype(np.uint8)


def attack(sample: dict, quality: int = 85, seed: int = 42) -> dict:
    """与课程一致的单图提交接口，quality 为兼容 V1 保留，V2 不做 JPEG。"""
    return {"image": MultiScaleLaunderingAttack(quality=quality, seed=seed).apply(sample["image"])}
