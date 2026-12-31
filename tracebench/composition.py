"""防御开发用组合视图，所有规则只读当前图像，同样作用于真假两类。

R=冻结 V5 的径向校正，F=当前像素决定的平滑场，J=JPEG85/4:4:4。
最终 uint8 输出统一接受冻结 V1 的逐图保真回退。这里不更新攻击提交。
"""

import hashlib
import io
from functools import lru_cache

import numpy as np
from PIL import Image

from .adaptive_attack import AdaptiveLaunderingAttack, _flat_region_ratio
from .multiscale_attack import _smooth_field
from .radial_attack import RadialLaunderingAttack


@lru_cache(maxsize=4)
def _radial(shape, pixels):
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    output = RadialLaunderingAttack()._transform(image)
    output.flags.writeable = False
    return output


@lru_cache(maxsize=8)
def _field(height, width, digest, seed):
    rng = np.random.default_rng(int.from_bytes(digest, "little") ^ (seed & ((1 << 64) - 1)))
    output = _smooth_field(rng, height, width, grid=5, channels=3)
    output.flags.writeable = False
    return output


def _rgb(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _jpeg(image):
    with io.BytesIO() as buffer:
        Image.fromarray(image).save(buffer, format="JPEG", quality=85, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as source:
            return np.array(source.convert("RGB"), dtype=np.uint8)


class CompositionView(AdaptiveLaunderingAttack):
    name = "defense_composition_view"

    def __init__(self, order="RF", amplitude=4.0, seed=901):
        super().__init__(seed=seed)
        if order not in ("RF", "FR", "F", "RFJ", "JRF"):
            raise ValueError("无效处理次序")
        if not np.isfinite(amplitude) or not 0 <= amplitude <= 6:
            raise ValueError("场幅度必须在 [0,6] 内")
        self.order, self.amplitude = order, float(amplitude)

    def _transform(self, image):
        if _flat_region_ratio(image) > 0.5:
            return image.copy()
        digest = hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=8).digest()
        field = _field(*image.shape[:2], digest, self.seed) * self.amplitude
        if self.order == "F":
            return _rgb(image.astype(np.float32) + field)
        if self.order == "FR":
            perturbed = _rgb(image.astype(np.float32) + field)
            return _radial(perturbed.shape, perturbed.tobytes()).copy()
        source = _jpeg(image) if self.order == "JRF" else image
        corrected = _radial(source.shape, source.tobytes())
        output = _rgb(corrected.astype(np.float32) + field)
        return _jpeg(output) if self.order == "RFJ" else output


def training_specs():
    # 幅度、次序在第一次开发评测前固定，精确 V6 由冻结提交实现生成。
    result = [{"order": "exact_V6", "amplitude": 4.0, "seed": 42}]
    for order in ("RF", "FR"):
        result += [{"order": order, "amplitude": float(s), "seed": 43} for s in (1, 2, 3, 4, 5, 6)]
    result += [{"order": "F", "amplitude": float(s), "seed": 47} for s in (2, 4, 6)]
    result += [{"order": order, "amplitude": 4.0, "seed": 53} for order in ("RFJ", "JRF")]
    return result


def evaluation_specs(audit=False):
    levels = (1.5, 2.5, 4.5, 5.5) if audit else (1.0, 2.0, 4.0, 6.0)
    seed = 1901 if audit else 901
    result = {}
    for order in ("RF", "FR"):
        for amplitude in levels:
            result[f"{order}_s{amplitude:g}"] = {
                "order": order,
                "amplitude": amplitude,
                "seed": seed,
            }
    for amplitude in (2.0, 4.0, 6.0):
        result[f"F_s{amplitude:g}"] = {"order": "F", "amplitude": amplitude, "seed": seed}
    for order in ("RFJ", "JRF"):
        result[f"{order}_s4"] = {"order": order, "amplitude": 4.0, "seed": seed}
    return result
