"""复现课程 A0 对照组与训练时使用的 11 个固定条件。"""

import io

import numpy as np
from PIL import Image, ImageFilter

from .adaptive_attack import AdaptiveLaunderingAttack
from .balanced_attack import BalancedLaunderingAttack
from .multiscale_attack import MultiScaleLaunderingAttack
from .radial_attack import RadialLaunderingAttack
from .surface_attack import SurfaceLaunderingAttack

JPEG_QUALITIES = (55, 65, 75, 85)
# 缩放-恢复的中间尺寸（赛题 A0-2：192/224）
DOWNSIZE_POOL = (192, 224)
# 插值方式池
INTERP_POOL = ("bilinear", "bicubic", "area", "lanczos")

# 图像工具


def to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(image, dtype=np.uint8))


def from_pil(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _pil_interp(name: str):
    return {
        "bilinear": Image.BILINEAR,
        "bicubic": Image.BICUBIC,
        "area": Image.BILINEAR,  # PIL 无 area，用 bilinear 近似
        "lanczos": Image.LANCZOS,
        "nearest": Image.NEAREST,
    }.get(name, Image.BILINEAR)


def resize_pair(image: np.ndarray, size: int, interp: str = "bilinear") -> np.ndarray:
    """等比缩放到 (size, size)（RGB uint8 -> RGB uint8）。"""
    return from_pil(to_pil(image).resize((size, size), _pil_interp(interp)))


# 固定攻击池 A0


class IdentityAttack:
    """无操作攻击：输出 = 输入（清洁评测基线，不属于真实隐匿手段）。"""

    name = "identity"

    def apply(self, image: np.ndarray) -> np.ndarray:
        return np.asarray(image, dtype=np.uint8).copy()


class JPEGReencodeAttack:
    """使用 Pillow 默认色度采样，保留原实验 JPEG 基线。"""

    name = "jpeg"

    def __init__(self, quality: int = 85, seed: int = 42) -> None:
        if quality not in JPEG_QUALITIES:
            # 就近收敛到允许的质量池（与后端行为一致）
            quality = int(min(JPEG_QUALITIES, key=lambda q: abs(q - quality)))
        self.quality = quality
        self.seed = seed

    def apply(self, image: np.ndarray) -> np.ndarray:
        img = to_pil(image)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        return from_pil(Image.open(buf))


class ResizeRecoverAttack:
    """缩放-恢复攻击（A0-2）：256 → 192/224 → 256，随机插值。"""

    name = "resize_recover"

    def __init__(
        self, down_size: int = 192, interp: str = "bilinear", randomize: bool = True, seed: int = 0
    ) -> None:
        self.down_size = down_size
        self.interp = interp
        self.randomize = randomize
        self._rng = np.random.RandomState(seed)

    def apply(self, image: np.ndarray) -> np.ndarray:
        ds, interp = self.down_size, self.interp
        if self.randomize:
            ds = int(self._rng.choice(DOWNSIZE_POOL))
            interp = str(self._rng.choice(INTERP_POOL))
        small = resize_pair(image, ds, interp)
        recover = interp if not self.randomize else str(self._rng.choice(INTERP_POOL))
        return resize_pair(small, image.shape[1], recover)


class BlurSharpenAttack:
    """模糊-锐化攻击（A0-3）：轻度高斯模糊后重新锐化。"""

    name = "blur_sharpen"

    def __init__(
        self, blur_radius: float = 1.2, sharpen_factor: float = 1.5, seed: int = 0
    ) -> None:
        self.blur_radius = float(blur_radius)
        self.sharpen_factor = float(sharpen_factor)
        self._rng = np.random.RandomState(seed)

    def apply(self, image: np.ndarray) -> np.ndarray:
        r = self.blur_radius * (0.8 + 0.4 * float(self._rng.rand()))
        blurred = to_pil(image).filter(ImageFilter.GaussianBlur(radius=float(r)))
        radius_i = max(1, int(round(r)))
        amount = max(0.0, self.sharpen_factor * 100.0)
        sharpened = blurred.filter(
            ImageFilter.UnsharpMask(radius=radius_i, percent=int(round(amount)), threshold=0)
        )
        return from_pil(sharpened)


class ColorLaunderingAttack:
    """颜色洗白攻击（A0-4）：轻微 Gamma + 饱和度 + 色温组合。"""

    name = "color_laundering"

    def __init__(
        self, gamma: float = 0.9, saturation: float = 1.1, temperature: float = 0.0, seed: int = 0
    ) -> None:
        self.gamma = float(gamma)
        self.saturation = float(saturation)
        self.temperature = float(temperature)
        self._rng = np.random.RandomState(seed)

    def apply(self, image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, dtype=np.float32) / 255.0
        g = self.gamma * (0.95 + 0.1 * float(self._rng.rand()))
        sat = self.saturation * (0.9 + 0.2 * float(self._rng.rand()))
        temp = self.temperature + float(self._rng.uniform(-0.03, 0.03))
        img = np.clip(img, 0.0, 1.0) ** (1.0 / g)  # gamma
        gray = np.mean(img, axis=2, keepdims=True)
        img = gray + (img - gray) * sat  # 饱和度
        img[..., 0] = np.clip(img[..., 0] + temp, 0.0, 1.0)  # 色温（暖 +R -B）
        img[..., 2] = np.clip(img[..., 2] - temp, 0.0, 1.0)
        return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


class FrequencyLaunderingAttack:
    """频域洗白攻击（A0-5）：FFT 低通/陷波滤波，抑制高频取证痕迹。"""

    name = "frequency_laundering"

    def __init__(
        self, cutoff: float = 0.35, strength: float = 0.6, mode: str = "lowpass", seed: int = 0
    ) -> None:
        self.cutoff = float(cutoff)
        self.strength = float(strength)
        self.mode = mode
        self._rng = np.random.RandomState(seed)

    def _build_mask(self, h: int, w: int) -> np.ndarray:
        cy, cx = h // 2, w // 2
        y = np.arange(h) - cy
        x = np.arange(w) - cx
        yy, xx = np.meshgrid(y, x, indexing="ij")
        r = np.sqrt((yy / cy) ** 2 + (xx / cx) ** 2)  # 归一化半径
        if self.mode == "lowpass":
            mask = 1.0 / (1.0 + np.exp((r - self.cutoff) * 12.0))  # 平滑低通
        elif self.mode == "notch":
            mask = np.ones_like(r)
            band = (r > self.cutoff) & (r < self.cutoff + 0.2)
            mask[band] = 1.0 - self.strength
        else:
            mask = np.ones_like(r)
        return mask

    def apply(self, image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, dtype=np.float32)
        h, w, c = img.shape
        mask = self._build_mask(h, w)
        out = np.empty_like(img)
        for ch in range(c):
            f = np.fft.fftshift(np.fft.fft2(img[..., ch]))
            f = f * mask
            low = np.real(np.fft.ifft2(np.fft.ifftshift(f)))
            out[..., ch] = img[..., ch] * (1.0 - self.strength) + low * self.strength
        return np.clip(out, 0, 255).astype(np.uint8)


class CompositeHiddenAttack:
    """课程合成基准的随机组合对照组。"""

    name = "composite_hidden"

    def __init__(self, steps: int = 3, seed: int = 7, quality: int = 75) -> None:
        self.steps = int(steps)
        self.quality = quality
        self._rng = np.random.RandomState(seed)
        self._pool = [
            (
                "jpeg",
                lambda s: JPEGReencodeAttack(
                    quality=int(s.choice(list(JPEG_QUALITIES))), seed=int(s.randint(10**6))
                ),
            ),
            (
                "resize_recover",
                lambda s: ResizeRecoverAttack(randomize=True, seed=int(s.randint(10**6))),
            ),
            ("blur_sharpen", lambda s: BlurSharpenAttack(seed=int(s.randint(10**6)))),
            ("color_laundering", lambda s: ColorLaunderingAttack(seed=int(s.randint(10**6)))),
            (
                "frequency_laundering",
                lambda s: FrequencyLaunderingAttack(seed=int(s.randint(10**6))),
            ),
        ]

    def apply(self, image: np.ndarray) -> np.ndarray:
        n = max(2, min(4, self.steps))
        idxs = list(range(len(self._pool)))
        self._rng.shuffle(idxs)
        chosen = [self._pool[i] for i in idxs[:n]]
        out = np.asarray(image, dtype=np.uint8)
        for _name, factory in chosen:
            out = factory(self._rng).apply(out)
        return out


def historical_conditions():
    """训练时每张图重建一次，对照实验中按条件维持随机数状态。"""
    quality = int(np.random.RandomState(0).choice(JPEG_QUALITIES))
    return {
        "V1": AdaptiveLaunderingAttack(),
        "V2": MultiScaleLaunderingAttack(),
        "V3": BalancedLaunderingAttack(),
        "V4": SurfaceLaunderingAttack(),
        "V5": RadialLaunderingAttack(),
        "A0_identity": IdentityAttack(),
        "A0_jpeg": JPEGReencodeAttack(quality=quality, seed=0),
        "A0_resize_recover": ResizeRecoverAttack(seed=1),
        "A0_blur_sharpen": BlurSharpenAttack(seed=2),
        "A0_color_laundering": ColorLaunderingAttack(seed=3),
        "A0_frequency_laundering": FrequencyLaunderingAttack(seed=4),
        "A0_composite_hidden": CompositeHiddenAttack(seed=7),
        "JPEG85": JPEGReencodeAttack(quality=85),
    }
