"""真假两类经过相同处理。所有指标均以比例表示。"""

import numpy as np
from sklearn.metrics import roc_auc_score

from .protocol import BOOTSTRAP


def wilson_upper(hits, total):
    z = 1.959963984540054
    p = hits / total
    return float(
        (p + z**2 / (2 * total) + z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)))
        / (1 + z**2 / total)
    )


def summarize(labels, probability, legal, ssim, psnr, defense=False):
    """数组按 [场种子, 原图] 排列。无效或失真的输出仍占据 ASR 分母。"""
    real, fake = labels == 0, labels == 1
    if not real.any() or not fake.any() or not (real | fake).all():
        raise ValueError("需要真实和伪造两类标签")
    if (
        probability.ndim != 2
        or probability.shape[1] != len(labels)
        or any(x.shape != probability.shape for x in (legal, ssim, psnr))
    ):
        raise ValueError("输入必须为对齐的种子 × 原图矩阵")
    if not np.all((probability >= 0) & (probability <= 1)):
        raise ValueError("无效的检测分数")
    min_ssim, min_psnr = (0.92, 28.0) if defense else (0.93, 30.0)
    valid = legal & (ssim >= min_ssim) & (psnr >= min_psnr)
    detected = probability >= 0.5
    success = (~detected & valid)[:, fake]
    fp = detected[:, real].sum(axis=1)
    fpr = fp / real.sum()
    return {
        "asr": float(success.mean()),
        "fpr": float(fpr.mean()),
        "worst_fpr": float(fpr.max()),
        "asr_by_seed": success.mean(axis=1).tolist(),
        "fpr_by_seed": fpr.tolist(),
        "wilson_upper_by_seed": [wilson_upper(int(n), int(real.sum())) for n in fp],
        "tpr": float(detected[:, fake].mean()),
        "auc": float(np.mean([roc_auc_score(labels, p) for p in probability])),
        "mean_ssim": float(ssim.mean()),
        "fake_ssim": float(ssim[:, fake].mean()),
        "mean_psnr": float(psnr.mean()),
        "min_ssim": float(ssim.min()),
        "min_psnr": float(psnr.min()),
        "qualified_fraction": float(valid.mean()),
    }, success.sum(axis=0)


def paired_interval(study, reference_hits, candidate_hits, seed_count):
    """按原图配对。先在预设的场种子上取平均，再对原图做百分位 bootstrap。"""
    repeats, seed, family = BOOTSTRAP[study]
    reference, candidate = np.asarray(reference_hits, float), np.asarray(candidate_hits, float)
    if reference.shape != candidate.shape or reference.ndim != 1 or reference.size == 0:
        raise ValueError("两组成功次数须按原图一一配对")
    if seed_count < 1 or any(
        not np.all((x >= 0) & (x <= seed_count)) for x in (reference, candidate)
    ):
        raise ValueError("每张原图的成功次数应在 0 和种子数之间")
    gains = (candidate - reference) / seed_count
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats)
    for start in range(0, repeats, 500):
        batch = draws[start : start + 500]
        indices = rng.integers(0, len(gains), size=(len(batch), len(gains)))
        batch[:] = gains[indices].mean(axis=1)
    tail = 0.025 / family
    return {
        "gain": float(gains.mean()),
        "interval": np.quantile(draws, [tail, 1 - tail]).tolist(),
        "repeats": repeats,
        "family_size": family,
    }
