"""论文表 II–IV 的固定划分和比较。开发集选定的参数在留出集上保持不变。"""

from dataclasses import dataclass

from .radial_field_ablation import BASELINE, case_name, cases


@dataclass(frozen=True)
class Split:
    real: int
    fake: int
    seed: int
    fields: tuple[int, ...] = (42,)


SPLITS = {
    "confirmation": Split(1024, 128, 26101301),
    "audit": Split(128, 128, 26101213),
    "factorial": Split(128, 128, 26101312, (42, 3042, 4042)),
    "field": Split(384, 384, 26101322, (42, 9042, 10042, 11042, 12042)),
    "detail": Split(512, 1024, 26101332, (42, 17042, 18042, 19042, 20042)),
}

SHARED = case_name(5, 1, 0.60)
CONTRASTS = {
    "field": (BASELINE, SHARED),
    "factorial": (BASELINE, case_name(5, 1, 0.40)),
    "detail": (SHARED, case_name(5, 1, 0.59)),
}
# 原始配对重采样协议，依次为次数、种子和主比较的多重校正因子。
BOOTSTRAP = {
    "field": (6000, 26101325, 2),
    "factorial": (4000, 26101315, 1),
    "detail": (10000, 26101335, 1),
}


def field_cases(study, full=False):
    if study == "factorial":
        specs = cases()
    else:
        pairs = (
            [(rho, d) for rho in (0.7, 0.85, 1.0) for d in (0.5, 0.6)]
            + [(0.0, 0.6), (0.0, 0.5), (1.0, 0.4)]
            if study == "field"
            else [(1.0, 0.58), (1.0, 0.59), (1.0, 0.60), (0.0, 0.60)]
        )
        specs = {
            case_name(5, rho, d): dict(grid=5, rho=rho, detail=d, amplitude=4.0, mode="RF")
            for rho, d in pairs
        }
    if full:
        return specs
    return {key: specs[key] for key in CONTRASTS[study]}
