"""径向校正→随机场的受控实验，不改变 V6 提交或读取检测器。

rho 是独立/共享场的名义方差混合参数，有限网格的实际 RGB 相关性另测。
各组每通道场 RMS 匹配同一图像/种子的冻结 V6 网格5场，避免能量混淆。
"""

import hashlib
import math
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from .adaptive_attack import (
    AdaptiveLaunderingAttack,
    _FidelityReference,
    _flat_region_ratio,
    _validate_rgb,
)
from .multiscale_attack import _guided_base, _smooth_field
from .radial_attack import _radial_surface


@lru_cache(maxsize=2)
def _components(shape, pixels):
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(shape).astype(np.float32)
    base = _guided_base(rgb, max(1, round(min(shape[:2]) / 32)))
    fine = rgb - gaussian_filter(rgb, (1, 1, 0), mode="reflect")
    surface = _radial_surface(rgb, fit_scale=1.5, shared_color=True)
    return base, fine, surface


@lru_cache(maxsize=4)
def _radial(shape, pixels, detail):
    base, fine, surface = _components(shape, pixels)
    candidate = base + detail * fine
    delta = gaussian_filter(candidate, (1, 1, 0), mode="reflect") - surface
    magnitude = np.sqrt(np.mean(delta**2, axis=2))
    mask = np.exp(-(np.minimum(magnitude / 10.0, 10) ** 4))
    result = np.clip(np.rint(candidate - mask[..., None] * delta), 0, 255).astype(np.uint8)
    result.flags.writeable = False
    return result


@lru_cache(maxsize=12)
def _raw_fields(height, width, digest, seed, grid):
    rng = np.random.default_rng(int.from_bytes(digest, "little") ^ (seed & ((1 << 64) - 1)))
    independent = _smooth_field(rng, height, width, grid=grid, channels=3)
    shared = _smooth_field(rng, height, width, grid=grid, channels=1)
    return independent, shared


@lru_cache(maxsize=12)
def _mixed_field(height, width, digest, seed, grid, rho):
    independent, shared = _raw_fields(height, width, digest, seed, grid)
    reference = _raw_fields(height, width, digest, seed, 5)[0]
    if grid == 5 and rho == 0:
        result = independent.copy()  # 逐像素兼容冻结 V6，包括原有裁剪/舍入。
    else:
        mixed = math.sqrt(1 - rho) * independent.astype(np.float64) + math.sqrt(rho) * shared
        mixed -= mixed.mean(axis=(0, 1), keepdims=True)
        reference_rms = np.sqrt(np.mean(reference.astype(np.float64) ** 2, axis=(0, 1)))
        mixed_rms = np.sqrt(np.mean(mixed**2, axis=(0, 1)))
        result = (mixed * (reference_rms / np.maximum(mixed_rms, 1e-8))).astype(np.float32)
    result.flags.writeable = False
    return result


def clear_caches():
    for function in (_components, _radial, _raw_fields, _mixed_field):
        function.cache_clear()


def case_name(grid, rho, detail):
    return f"RF_g{grid}_c{rho:g}_d{detail:g}"


def cases():
    result = {}
    for grid in (3, 5, 9):
        for rho in (0.0, 0.5, 1.0):
            for detail in (0.4, 0.6, 0.8):
                result[case_name(grid, rho, detail)] = dict(
                    grid=grid, rho=rho, detail=detail, amplitude=4.0, mode="RF"
                )
    result["identity"] = dict(mode="I")
    result["R_only"] = dict(mode="R", detail=0.6)
    result["F_only"] = dict(mode="F", grid=5, rho=0.0, amplitude=4.0)
    result["RF_amplitude6"] = dict(mode="RF", grid=5, rho=0.0, detail=0.6, amplitude=6.0)
    return result


BASELINE = case_name(5, 0, 0.6)


class RadialFieldAblation(AdaptiveLaunderingAttack):
    name = "radial_field_ablation"

    def __init__(self, grid=5, rho=0.0, detail=0.6, amplitude=4.0, mode="RF", seed=42):
        super().__init__(seed=seed)
        if mode not in ("I", "R", "F", "RF") or not isinstance(grid, int) or not 2 <= grid <= 16:
            raise ValueError("无效模式或网格尺寸")
        for value, low, high in ((rho, 0, 1), (detail, 0, 1), (amplitude, 0, 6)):
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError("相关性、细节或幅度无效")
        self.grid, self.rho, self.detail = grid, float(rho), float(detail)
        self.amplitude, self.mode = float(amplitude), mode

    def field(self, image):
        digest = hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=8).digest()
        return _mixed_field(*image.shape[:2], digest, self.seed, self.grid, self.rho)

    def _transform(self, image):
        if self.mode == "I" or _flat_region_ratio(image) > 0.5:
            return image.copy()
        pixels = np.ascontiguousarray(image).tobytes()
        base = _radial(image.shape, pixels, self.detail) if self.mode in ("R", "RF") else image
        if self.mode == "R":
            return base.copy()
        result = base.astype(np.float32) + self.amplitude * self.field(image)
        return np.clip(np.rint(result), 0, 255).astype(np.uint8)

    def apply_with_reference(self, image, reference):
        """评测内部复用同一原图的保真参考，回退逐行对应冻结 V1。"""
        original = _validate_rgb(image)
        candidate = self._transform(original)
        similarity, psnr = reference.measure(candidate)
        alpha, checks = 1.0, 1
        if similarity < self.min_ssim or psnr < self.min_psnr:
            source = original.astype(np.float64)
            delta = candidate.astype(np.float64) - source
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
        flat = _flat_region_ratio(candidate) > 0.5
        if flat:
            candidate, alpha, similarity, psnr = original.copy(), 0.0, 1.0, 99.0
        return np.ascontiguousarray(candidate), dict(
            alpha=alpha,
            ssim=similarity,
            psnr=psnr,
            fidelity_checks=checks,
            flat_region_fallback=flat,
        )

    def apply_with_info(self, image):
        with threadpool_limits(limits=1):
            image = _validate_rgb(image)
            return self.apply_with_reference(image, _FidelityReference(image))
