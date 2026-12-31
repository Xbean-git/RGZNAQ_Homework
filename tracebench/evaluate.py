"""从合成像素开始，按固定参数复现论文中的防御对比与配对留出实验。"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .adaptive_attack import _FidelityReference, _flat_region_ratio
from .composition import CompositionView, evaluation_specs
from .controls import historical_conditions
from .detector import Detector
from .features import extract_robust_features
from .metrics import paired_interval, summarize
from .protocol import CONTRASTS, SPLITS, field_cases
from .radial_field_ablation import RadialFieldAblation
from .synthetic import make_split


def conditions(study, full, seed):
    if study in CONTRASTS:
        return {
            name: RadialFieldAblation(**spec, seed=seed)
            for name, spec in field_cases(study, full).items()
        }
    views = historical_conditions() if full else {}
    views["V6"] = RadialFieldAblation(seed=seed)
    if full:
        views.update(
            {k: CompositionView(**v) for k, v in evaluation_specs(audit=study == "audit").items()}
        )
    return views


def advance(views, offset):
    # A0 随机变换的抽样次数仅取决于配置。小图预调用可保留先假后真的全局次序。
    dummy = np.full((8, 8, 3), 127, dtype=np.uint8)
    active = [v for k, v in views.items() if k.startswith("A0_")]
    for _ in range(offset):
        for view in active:
            view.apply(dummy)


def transform(view, image, reference):
    if isinstance(view, RadialFieldAblation):
        output, info = view.apply_with_reference(image, reference)
        quality = (info["ssim"], info["psnr"])
    elif hasattr(view, "apply_with_info"):
        output, info = view.apply_with_info(image)
        quality = (info["ssim"], info["psnr"])
    else:
        output = view.apply(image)
        quality = reference.measure(output)
    legal = (
        output.shape == image.shape
        and output.dtype == np.uint8
        and _flat_region_ratio(output) <= 0.5
    )
    return extract_robust_features(output), (*quality, legal)


def process_chunk(study, full, images, offset, folder):
    split = SPLITS[study]
    defense = study not in CONTRASTS
    models = [Detector.load(folder, name) for name in (("D5", "D6") if defense else ("D6",))]
    variants = [conditions(study, full, seed) for seed in split.fields]
    size = (len(variants), len(variants[0]))
    observed = np.empty((*size, len(images), 3 + len(models)))
    with threadpool_limits(limits=1):
        if full and defense:
            advance(variants[0], offset)
        for i, image in enumerate(images):
            reference = _FidelityReference(image)
            features = []
            for s, views in enumerate(variants):
                for c, view in enumerate(views.values()):
                    row, observed[s, c, i, :3] = transform(view, image, reference)
                    features.append(row)
            x = np.stack(features)
            for j, model in enumerate(models):
                observed[:, :, i, 3 + j] = model.predict_features(x).reshape(size)
    return observed


def evaluate(study, folder, jobs=1, full=False, limit=None):
    split = SPLITS[study]
    defense = study not in CONTRASTS
    images, labels = make_split(split.real, split.fake, split.seed)
    if jobs < 1 or (limit is not None and limit < 1):
        raise ValueError("并行数与每类样本上限须为正")
    names = list(conditions(study, full, split.fields[0]))
    result = {"study": study, "protocol": asdict(split), "limit_per_class": limit, "conditions": {}}
    # 先生成完整划分，再取每类开头的样本，避免改变假类图像的随机序列。
    blocks = []
    offset = 0
    for label in (1, 0):
        indices = np.flatnonzero(labels == label)
        selected = indices[:limit]
        for chunk in np.array_split(selected, min(jobs, len(selected))):
            blocks.append((chunk, offset + int(chunk[0] - indices[0])))
        offset += len(indices)
    used = labels[np.concatenate([indices for indices, _ in blocks])]
    result["evaluated"] = {"real": int((used == 0).sum()), "fake": int((used == 1).sum())}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = [
            pool.submit(process_chunk, study, full, images[indices], start, folder)
            for indices, start in blocks
        ]
        chunks = []
        for i, future in enumerate(work, 1):
            chunks.append(future.result())
            print(f"{study}: {i}/{len(work)} blocks", flush=True)
    observed = np.concatenate(chunks, axis=2)
    counts = {}
    for c, condition in enumerate(names):
        group = result["conditions"][condition] = {}
        data = observed[:, c]
        for j, model in enumerate(("D5", "D6") if defense else ("D6",)):
            summary, hits = summarize(
                used,
                data[..., 3 + j],
                data[..., 2].astype(bool),
                data[..., 0],
                data[..., 1],
                defense,
            )
            group[model] = summary
            if model == "D6":
                counts[condition] = hits
            print(
                f"{condition:20} {model}  ASR {summary['asr']:7.3%}  "
                f"FPR {summary['fpr']:7.3%}  AUC {summary['auc']:.5f}"
            )
    if not defense:
        baseline, chosen = CONTRASTS[study]
        result["comparison"] = {
            "reference": baseline,
            "candidate": chosen,
            **paired_interval(study, counts[baseline], counts[chosen], len(split.fields)),
        }
        print(result["comparison"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=SPLITS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--models", type=Path, default=Path("outputs/models"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--full", action="store_true", help="评估该划分的全部对照条件")
    parser.add_argument("--limit", type=int, help="仅用于调试，每类最多评估指定数量的原图")
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--jobs 与 --limit 至少为 1")
    for model in ("D6",) if args.study in CONTRASTS else ("D5", "D6"):
        if not (args.models / f"{model}.npz").is_file():
            parser.error(
                f"找不到 {model} 权重，请先运行 python -m tracebench.train 或指定 --models"
            )
    result = evaluate(args.study, args.models, args.jobs, args.full, args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "_full" if args.full else ""
    if args.limit is not None:
        suffix += f"_limit{args.limit}"
    path = args.output / f"{args.study}{suffix}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
