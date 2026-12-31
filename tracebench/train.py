"""从原始合成图像重建两套冻结训练配方，按原图并行，按原顺序汇总。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .composition import CompositionView, training_specs
from .controls import historical_conditions
from .detector import Detector
from .features import extract_robust_features, training_views
from .multiscale_attack import MultiScaleLaunderingAttack
from .radial_field_ablation import RadialFieldAblation
from .synthetic import make_split


def historical_views():
    return {k: v for k, v in historical_conditions().items() if k not in ("V2", "A0_identity")}


def view_weights():
    """每张原图贡献的权重和等于视图数，两类使用完全相同的权重。"""
    other_names = ["legacy"] * 19 + list(historical_views())
    history = [
        0.35 if name in ("V4", "V5") else 0.30 / (len(other_names) - 2) for name in other_names
    ]
    d5 = np.array([0.25 * 37] + [0.5 * 37 / 6] * 6 + [0.25 * 37 * w for w in history])
    composition = np.array([0.25] + [0.25 / 6] * 12 + [0.125 / 3] * 3 + [0.125 / 2] * 2)
    d6 = np.r_[0.15, np.full(6, 0.15 / 6), d5[7:] / d5[7:].sum() * 0.20, composition * 0.50] * 55
    return {"D5": d5, "D6": d6}


def views(image):
    yield image
    for seed in range(42, 48):
        yield MultiScaleLaunderingAttack(seed=seed).apply(image)
    legacy = training_views(image, seed=7001, count=19)
    next(legacy)  # 原图已排在第一位
    yield from legacy
    for transform in historical_views().values():
        yield transform.apply(image)
    for spec in training_specs():
        transform = (
            RadialFieldAblation() if spec["order"] == "exact_V6" else CompositionView(**spec)
        )
        yield transform.apply(image)


def training_features(image):
    with threadpool_limits(limits=1):
        return np.stack([extract_robust_features(view) for view in views(image)])


def train(images, labels, jobs=1):
    if jobs < 1 or len(images) != len(labels):
        raise ValueError("并行数需为正，图像与标签应一一对应")
    features = np.empty((len(labels), 55, 780))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, row in enumerate(pool.map(training_features, images), 1):
            features[i - 1] = row
            if i % 8 == 0 or i == len(labels):
                print(f"training views: {i}/{len(labels)}", flush=True)
    models = {}
    with threadpool_limits(limits=1):
        for name, weights in view_weights().items():
            n = len(weights)
            x = features[:, :n].reshape(-1, 780)
            print(f"fitting {name}: {len(x)} views", flush=True)
            models[name] = Detector(name).fit(
                x, np.repeat(labels, n), np.tile(weights, len(labels))
            )
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="特征提取并行进程数")
    parser.add_argument("--output", type=Path, default=Path("outputs/models"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs 至少为 1")
    models = train(*make_split(96, 96, seed=42), jobs=args.jobs)
    for model in models.values():
        model.save(args.output)
        print(f"{model.name}: {len(model.support_vectors)} support vectors, saved to {args.output}")


if __name__ == "__main__":
    main()
