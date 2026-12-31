"""参赛攻击：轻度平滑、重采样、JPEG 重编码，并逐图控制失真。

本模块只依赖 numpy、Pillow、scipy，不读取数据集、标签、sample_id，
也不导入或调用任何检测器。attack(sample) 可直接作为提交接口。
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _validate_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("image 必须是非空 H×W×3 RGB 图像")
    if image.dtype != np.uint8:
        raise TypeError("image 的 dtype 必须为 uint8，像素范围为 0~255")
    return image


def _window_mean(x: np.ndarray) -> np.ndarray:
    # 11×11、sigma=1.5 高斯 SSIM 窗口，不混合通道。
    # 可分离卷积减少计算量，float64 避免方差相减的精度损失。
    return gaussian_filter(x, sigma=(1.5, 1.5, 0), radius=(5, 5, 0), mode="reflect")


class _FidelityReference:
    """缓存原图局部统计，供同一张图的多次保真检查复用。"""

    def __init__(self, image: np.ndarray) -> None:
        self.image = image.astype(np.float64)
        self.mean = _window_mean(self.image)
        self.variance = _window_mean(self.image**2) - self.mean**2

    def measure(self, candidate: np.ndarray) -> tuple[float, float]:
        other = candidate.astype(np.float64)
        other_mean = _window_mean(other)
        other_var = _window_mean(other**2) - other_mean**2
        covariance = _window_mean(self.image * other) - self.mean * other_mean
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        numerator = (2 * self.mean * other_mean + c1) * (2 * covariance + c2)
        denominator = (self.mean**2 + other_mean**2 + c1) * (self.variance + other_var + c2)
        similarity = float(np.mean(numerator / np.maximum(denominator, 1e-12)))
        mse = float(np.mean((self.image - other) ** 2))
        psnr = 99.0 if mse <= 1e-12 else float(10 * np.log10(255**2 / mse))
        return similarity, psnr


def _flat_region_ratio(image: np.ndarray) -> float:
    """使用原评测器的 8×8 网格与颜色量化规则，防止新增大面积纯色。"""
    h, w, _ = image.shape
    q = (image.astype(np.int16) >> 4).astype(np.int16)
    codes = q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2]
    ys = np.linspace(0, h, 9).astype(int)
    xs = np.linspace(0, w, 9).astype(int)
    flat, total = 0, 0
    for top, bottom in zip(ys[:-1], ys[1:]):
        for left, right in zip(xs[:-1], xs[1:]):
            block = codes[top:bottom, left:right]
            if block.size:
                total += 1
                flat += int(block.std() < 1.0)
    return flat / max(total, 1)


class AdaptiveLaunderingAttack:
    """固定后处理链 + 仅依据图像保真度的强度回退。

    1. sigma=0.6 的轻度高斯平滑，衰减局部高频噪声。
    2. 双三次插值缩至原宽高的 7/8，再恢复，扰动重采样痕迹。
    3. JPEG quality=85，4:4:4 色度采样，减少额外的色度失真。
    4. 输出 round(I + alpha * (T(I)-I))，二分回退 alpha，保存已实测
       满足 SSIM/PSNR 的版本。所有检查都在最终 uint8 图上进行。

    不以检测器分数搜索参数，同一图像的结果不受调用顺序或 ID 影响。
    默认保真下限比题目留出余量：SSIM≥0.93，PSNR≥30dB。
    seed 为兼容接口保留，当前算法没有随机步骤。
    """

    name = "adaptive_laundering"

    def __init__(
        self,
        quality: int = 85,
        seed: int = 42,
        min_ssim: float = 0.93,
        min_psnr: float = 30.0,
        search_steps: int = 8,
    ) -> None:
        if quality not in (55, 65, 75, 85):
            raise ValueError("quality 必须取自题目质量池 {55, 65, 75, 85}")
        if not np.isfinite(min_ssim) or not 0.92 <= min_ssim <= 1:
            raise ValueError("min_ssim 必须在 [0.92, 1] 内")
        if not np.isfinite(min_psnr) or not 28 <= min_psnr <= 99:
            raise ValueError("min_psnr 必须在 [28, 99] 内")
        if not isinstance(search_steps, int) or not 1 <= search_steps <= 16:
            raise ValueError("search_steps 必须是 1~16 的整数")
        self.quality = int(quality)
        self.seed = int(seed)
        self.min_ssim = float(min_ssim)
        self.min_psnr = float(min_psnr)
        self.search_steps = search_steps

    def _transform(self, image: np.ndarray) -> np.ndarray:
        blurred = gaussian_filter(image.astype(np.float32), sigma=(0.6, 0.6, 0), mode="reflect")
        pil = Image.fromarray(np.clip(np.rint(blurred), 0, 255).astype(np.uint8))
        h, w = image.shape[:2]
        smaller = (max(1, round(w * 0.875)), max(1, round(h * 0.875)))
        resampling = getattr(Image, "Resampling", Image)
        pil = pil.resize(smaller, resampling.BICUBIC)
        pil = pil.resize((w, h), resampling.BICUBIC)
        with io.BytesIO() as buf:
            pil.save(buf, format="JPEG", quality=self.quality, subsampling=0)
            buf.seek(0)
            with Image.open(buf) as decoded:
                return np.array(decoded.convert("RGB"), dtype=np.uint8)

    def apply_with_info(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        """返回攻击图与保真诊断，赛题接口只返回图像，不传出诊断字段。"""
        original = _validate_rgb(image)
        candidate = self._transform(original)
        reference = _FidelityReference(original)
        similarity, psnr = reference.measure(candidate)
        alpha, checks = 1.0, 1
        if similarity < self.min_ssim or psnr < self.min_psnr:
            source = original.astype(np.float64)
            delta = candidate.astype(np.float64) - source
            # 原图是已知的可行回退点，不假定 uint8 舍入后的 SSIM 严格单调。
            best, alpha, similarity, psnr = original.copy(), 0.0, 1.0, 99.0
            lo, hi = 0.0, 1.0
            for _ in range(self.search_steps):
                mid = (lo + hi) / 2
                blended = np.clip(np.rint(source + mid * delta), 0, 255).astype(np.uint8)
                trial_ssim, trial_psnr = reference.measure(blended)
                checks += 1
                if trial_ssim >= self.min_ssim and trial_psnr >= self.min_psnr:
                    lo = mid
                    best, alpha = blended, mid
                    similarity, psnr = trial_ssim, trial_psnr
                else:
                    hi = mid
            candidate = best

        flat_fallback = _flat_region_ratio(candidate) > 0.5
        if flat_fallback:
            # 如果输入本身已有大面积纯色，此回退不能让非法输入取得资格。
            candidate, alpha, similarity, psnr = original.copy(), 0.0, 1.0, 99.0
        return np.ascontiguousarray(candidate), {
            "alpha": alpha,
            "ssim": similarity,
            "psnr": psnr,
            "fidelity_checks": checks,
            "flat_region_fallback": flat_fallback,
        }

    def apply(self, image: np.ndarray) -> np.ndarray:
        return self.apply_with_info(image)[0]


def attack(sample: dict, quality: int = 85, seed: int = 42) -> dict:
    """题目提交接口：只接收单张图像，输出同尺寸 RGB uint8 图像。"""
    return {"image": AdaptiveLaunderingAttack(quality=quality, seed=seed).apply(sample["image"])}
