"""V5：共享色度的稳健径向照明拟合，结合边缘保持与保真回退。

只读取当前 RGB 图像，拟合中心、照明斜率、截断半径和颜色全部由像素估计。
不读取生成器、样本 ID、标签、数据集或检测器，也不使用椭圆/人脸掩膜。
该低维照明假设针对本课程的合成图，不代表真实照片上的通用效果。
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from .adaptive_attack import AdaptiveLaunderingAttack, _flat_region_ratio
from .multiscale_attack import _guided_base


def _radial_surface(rgb, fit_scale=1.5, shared_color=False):
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)]
    stride = max(1, round(min(h, w) / 64))
    x, y = xx[::stride, ::stride].ravel(), yy[::stride, ::stride].ravel()
    target = gaussian_filter(rgb, (1, 1, 0), mode="reflect")[::stride, ::stride].reshape(-1, 3)
    radius = np.hypot(x, y)
    cap = np.quantile(radius, 0.95)
    design = np.stack([np.ones_like(radius), np.minimum(radius, cap)], axis=1)
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    initial = np.r_[0.0, 0.0, cap, coef[0], coef[1]]
    if shared_color:
        slope = np.dot(coef[0], coef[1]) / max(np.dot(coef[0], coef[0]), 1)
        initial = np.r_[0.0, 0.0, cap, coef[0], slope]

    def residual(p):
        r = np.minimum(np.hypot(x - p[0], y - p[1]), p[2])
        estimate = (
            p[3:6] * (1 + r[:, None] * p[6]) if shared_color else p[3:6] + r[:, None] * p[6:9]
        )
        return (estimate - target).ravel()

    lower = np.r_[-0.5, -0.5, 0.7, [-500.0] * (len(initial) - 3)]
    upper = np.r_[0.5, 0.5, 2.0, [500.0] * (len(initial) - 3)]
    initial = np.clip(initial, lower + 1e-6, upper - 1e-6)
    fit = least_squares(
        residual, initial, loss="soft_l1", f_scale=fit_scale, bounds=(lower, upper), max_nfev=100
    )
    p = fit.x
    radius = np.minimum(np.hypot(xx - p[0], yy - p[1]), p[2])
    return (
        p[3:6] * (1 + radius[..., None] * p[6])
        if shared_color
        else p[3:6] + radius[..., None] * p[6:9]
    )


class RadialLaunderingAttack(AdaptiveLaunderingAttack):
    name = "radial_laundering"

    def __init__(
        self,
        quality=85,
        seed=42,
        min_ssim=0.93,
        min_psnr=30.0,
        search_steps=8,
        threshold=10.0,
        detail_weight=0.6,
        fit_scale=1.5,
        shared_color=True,
    ):
        super().__init__(quality, seed, min_ssim, min_psnr, search_steps)
        for name, value, low, high in (
            ("threshold", threshold, 1, 32),
            ("detail_weight", detail_weight, 0, 1),
            ("fit_scale", fit_scale, 0.1, 8),
        ):
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} 必须在 [{low},{high}] 内")
        if not isinstance(shared_color, (bool, np.bool_)):
            raise ValueError("shared_color 必须为 bool")
        self.threshold, self.detail_weight, self.fit_scale = (
            float(threshold),
            float(detail_weight),
            float(fit_scale),
        )
        self.shared_color = bool(shared_color)

    def _transform(self, image):
        if _flat_region_ratio(image) > 0.5:
            return image.copy()
        rgb = image.astype(np.float32)
        fine = rgb - gaussian_filter(rgb, (1, 1, 0), mode="reflect")
        candidate = (
            _guided_base(rgb, max(1, round(min(image.shape[:2]) / 32))) + self.detail_weight * fine
        )
        surface = _radial_surface(rgb, self.fit_scale, self.shared_color)
        delta = gaussian_filter(candidate, (1, 1, 0), mode="reflect") - surface
        magnitude = np.sqrt(np.mean(delta**2, axis=2))
        mask = np.exp(-(np.minimum(magnitude / self.threshold, 10) ** 4))
        return np.clip(np.rint(candidate - mask[..., None] * delta), 0, 255).astype(np.uint8)


def attack(sample, quality=85, seed=42):
    return {"image": RadialLaunderingAttack(quality=quality, seed=seed).apply(sample["image"])}
