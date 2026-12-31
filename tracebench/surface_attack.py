"""V4：稳健平滑背景拟合与低幅异常收缩，不使用人脸掩膜或检测器。

仅处理当前图像，不读取 ID、标签、数据集、权重或检测分数。
默认参数由独立合成验证集选择。
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from .adaptive_attack import AdaptiveLaunderingAttack, _flat_region_ratio
from .multiscale_attack import _guided_base


@lru_cache(maxsize=8)
def _surface_design(h, w, degree):
    yy, xx = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    # 总次数受限的二维 Legendre 多项式，只依赖图像尺寸。
    vx = np.polynomial.legendre.legvander(xx.ravel(), degree)
    vy = np.polynomial.legendre.legvander(yy.ravel(), degree)
    design = np.stack(
        [vx[:, i] * vy[:, j] for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1
    )
    design.setflags(write=False)
    return design


def _flatten_weak_surface(rgb, degree, threshold):
    h, w = rgb.shape[:2]
    design = _surface_design(h, w, degree)
    coarse = gaussian_filter(rgb, sigma=(1.0, 1.0, 0), mode="reflect")
    stride = max(1, round(min(h, w) / 64))
    sampled = design.reshape(h, w, -1)[::stride, ::stride].reshape(-1, design.shape[1])
    target = coarse[::stride, ::stride].reshape(-1, 3).astype(np.float64)
    coef = np.linalg.lstsq(sampled, target, rcond=None)[0]
    for _ in range(8):
        residual = np.sqrt(np.mean((target - sampled @ coef) ** 2, axis=1))
        weight = np.sqrt(1.0 / np.maximum(1.0, residual / 3.0))
        coef = np.linalg.lstsq(sampled * weight[:, None], target * weight[:, None], rcond=None)[0]
    surface = (design @ coef).reshape(h, w, 3)
    delta = coarse - surface
    magnitude = np.sqrt(np.mean(delta * delta, axis=2))
    mask = np.exp(-(np.minimum(magnitude / threshold, 10.0) ** 4))
    return rgb - mask[..., None] * delta


def _balance_fine_noise(rgb, fine):
    limit = max(float(np.percentile(np.abs(fine), 75)) * 2, 1e-3)
    power = np.mean(np.minimum(fine * fine, limit * limit), axis=2)
    power = gaussian_filter(power, sigma=8.0, mode="reflect")
    target = max(float(np.percentile(power, 25)), 1e-6)
    scale = np.clip(np.sqrt(target / np.maximum(power, 1e-6)), 0.6, 1.0)
    return rgb + 0.6 * (scale[..., None] - 1.0) * fine


class SurfaceLaunderingAttack(AdaptiveLaunderingAttack):
    """多尺度基底 + 稳健背景校正 + 最终 uint8 保真回退。

    degree=4 为二维多项式总次数，threshold=6 控制校正范围。
    强偏离区域的校正权重指数衰减，以限制强边缘和明显颜色的改动。
    quality/seed 仅为兼容接口保留，默认没有 JPEG 或随机步骤。
    """

    name = "surface_laundering"

    def __init__(
        self,
        quality=85,
        seed=42,
        min_ssim=0.93,
        min_psnr=30.0,
        search_steps=8,
        degree=4,
        threshold=6.0,
        balance_noise=False,
        detail_weight=0.5,
    ):
        super().__init__(quality, seed, min_ssim, min_psnr, search_steps)
        if degree not in (2, 4, 6):
            raise ValueError("degree 必须为 2、4 或 6")
        if not np.isfinite(threshold) or not 1 <= threshold <= 32:
            raise ValueError("threshold 必须在 [1,32] 内")
        if not np.isfinite(detail_weight) or not 0 <= detail_weight <= 1:
            raise ValueError("detail_weight 必须在 [0,1] 内")
        self.degree, self.threshold, self.balance_noise = (
            degree,
            float(threshold),
            bool(balance_noise),
        )
        self.detail_weight = float(detail_weight)

    def _transform(self, image):
        if _flat_region_ratio(image) > 0.5:
            return image.copy()
        rgb = image.astype(np.float32)
        fine = rgb - gaussian_filter(rgb, (1.0, 1.0, 0), mode="reflect")
        candidate = (
            _guided_base(rgb, max(1, round(min(image.shape[:2]) / 32))) + self.detail_weight * fine
        )
        candidate = _flatten_weak_surface(candidate, self.degree, self.threshold)
        if self.balance_noise:
            candidate = _balance_fine_noise(candidate, fine)
        return np.clip(np.rint(candidate), 0, 255).astype(np.uint8)


def attack(sample, quality=85, seed=42):
    return {"image": SurfaceLaunderingAttack(quality=quality, seed=seed).apply(sample["image"])}
