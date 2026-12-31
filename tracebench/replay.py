"""直接从论文实验记录核对表 II–IV，并从每张原图的配对计数重算区间。"""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .metrics import paired_interval
from .protocol import CONTRASTS, SPLITS

REFERENCE = Path(__file__).resolve().parent.parent / "reference"


def rows(name):
    with (REFERENCE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def replay():
    results = {}
    recorded = {(row["study"], row["condition"]): row for row in rows("holdout.csv")}
    hits = rows("paired.csv")
    for study, pair in CONTRASTS.items():
        counts = np.array(
            [
                [int(r["reference_hits"]), int(r["candidate_hits"])]
                for r in hits
                if r["study"] == study
            ]
        )
        split = SPLITS[study]
        if counts.shape != (split.fake, 2):
            raise ValueError(f"{study} 的配对记录数与留出集不符")
        n = len(split.fields)
        for key, col in zip(pair, counts.T):
            row = recorded[study, key]
            if not np.isclose(col.mean() / n, float(row["asr"]), atol=1e-12, rtol=0):
                raise ValueError(f"{key} 的配对计数与汇总不一致")
        results[study] = paired_interval(study, *counts.T, n)
    return results


def compare(path):
    """检查实际重跑的数值。截断样本或缺少主条件时拒绝给出通过结论。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    study = data["study"]
    split = SPLITS[study]
    protocol = {**asdict(split), "fields": list(split.fields)}
    if (
        data["limit_per_class"] is not None
        or data["evaluated"] != {"real": split.real, "fake": split.fake}
        or data["protocol"] != protocol
    ):
        raise ValueError(f"{path} 不是完整的论文划分")
    defense = study not in CONTRASTS
    source = "defense.csv" if defense else "holdout.csv"
    expected = {
        (r["condition"], r.get("model", "D6")): r for r in rows(source) if r["study"] == study
    }
    actual = {
        (case, model): results
        for case, models in data["conditions"].items()
        for model, results in models.items()
    }
    main_cases = (
        {("V6", "D5"), ("V6", "D6")} if defense else {(case, "D6") for case in CONTRASTS[study]}
    )
    if set(actual) != main_cases and set(actual) != set(expected):
        raise ValueError(f"{path} 的条件或模型不完整")
    metrics = (
        ("asr", "fpr", "auc", "tpr")
        if defense
        else (
            "asr",
            "fpr",
            "worst_fpr",
            "mean_ssim",
            "mean_psnr",
            "min_ssim",
            "min_psnr",
            "fake_ssim",
        )
    )
    for key, record in actual.items():
        for metric in metrics:
            np.testing.assert_allclose(
                record[metric],
                float(expected[key][metric]),
                rtol=0,
                atol=1e-8,
                err_msg=f"{study} {key} {metric}",
            )
    if not defense:
        paired = replay()[study]
        for key in ("gain", "interval"):
            np.testing.assert_allclose(data["comparison"][key], paired[key], rtol=0, atol=1e-8)
    print(f"PASS {path} ({len(actual)} condition/model pairs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs="+", type=Path, help="逐个核对重跑生成的 JSON 结果")
    args = parser.parse_args()
    if args.check:
        for path in args.check:
            compare(path)
        return
    print("Recorded results | Table II, V6")
    for r in rows("defense.csv"):
        if r["condition"] == "V6":
            print(
                f"{r['study']:13} {r['model']}   ASR {float(r['asr']):7.2%}   "
                f"FPR {float(r['fpr']):6.2%}   AUC {float(r['auc']):.5f}"
            )
    print("\nRecorded results | Tables III and IV, D6")
    for study, result in replay().items():
        for condition in CONTRASTS[study]:
            row = next(
                r
                for r in rows("holdout.csv")
                if r["study"] == study and r["condition"] == condition
            )
            print(
                f"{study:10} {condition:17} ASR {float(row['asr']):7.3%}   "
                f"FPR {float(row['fpr']):6.3%}   SSIM {float(row['mean_ssim']):.6f}"
            )
        lo, hi = result["interval"]
        print(
            f"  Paired gain {result['gain'] * 100:+.3f} pp   "
            f"interval [{100 * lo:.3f}, {100 * hi:.3f}] pp   family={result['family_size']}"
        )


if __name__ == "__main__":
    main()
