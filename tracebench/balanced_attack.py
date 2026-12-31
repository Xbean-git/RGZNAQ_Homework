"""V3：边缘保持基底与受控细纹理恢复，没有随机空间扰动。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .adaptive_attack import AdaptiveLaunderingAttack, _flat_region_ratio
from .multiscale_attack import _guided_base


class BalancedLaunderingAttack(AdaptiveLaunderingAttack):
    """单图、确定性的固定后处理，继承最终 uint8 上的保真回退。

    detail_weight 只控制原图的细纹理恢复量，不在推理中搜索检测分数。
    本模块不读取数据集、标签、图像 ID、权重或检测器。
    quality/seed 保留提交接口兼容性，本版本无 JPEG 和随机步骤。
    """

    name = "balanced_laundering"

    def __init__(
        self,
        quality: int = 85,
        seed: int = 42,
        min_ssim: float = 0.93,
        min_psnr: float = 30.0,
        search_steps: int = 8,
        detail_weight: float = 0.6,
    ):
        super().__init__(quality, seed, min_ssim, min_psnr, search_steps)
        if not np.isfinite(detail_weight) or not 0 <= detail_weight <= 1:
            raise ValueError("detail_weight 必须是 [0, 1] 内的有限数")
        self.detail_weight = float(detail_weight)

    def _transform(self, image: np.ndarray) -> np.ndarray:
        if _flat_region_ratio(image) > 0.5:
            return image.copy()
        rgb = image.astype(np.float32)
        radius = max(1, round(min(image.shape[:2]) / 32))
        base = _guided_base(rgb, radius)
        fine = rgb - gaussian_filter(rgb, sigma=(1.0, 1.0, 0), mode="reflect")
        candidate = base + self.detail_weight * fine
        return np.clip(np.rint(candidate), 0, 255).astype(np.uint8)


def attack(sample: dict, quality: int = 85, seed: int = 42) -> dict:
    return {"image": BalancedLaunderingAttack(quality=quality, seed=seed).apply(sample["image"])}
