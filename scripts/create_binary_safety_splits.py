from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
LABEL_CONFIG = {
    "safe": {"safety_label": "SAFE", "risk_score": 0.9},
    "medium": {"safety_label": "MEDIUM", "risk_score": 0.5},
    "high": {"safety_label": "HIGH", "risk_score": 0.25},
    "critical": {"safety_label": "CRITICAL", "risk_score": 0.05},
}


def binary_label(safety_label: str) -> str:
    if safety_label in {"HIGH", "CRITICAL"}:
        return "RISKY"
    if safety_label in {"SAFE", "MEDIUM"}:
        return "SAFE"
    raise ValueError(f"Unknown safety label: {safety_label}")


def load_dataset_records(dataset_dir: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Safety dataset directory does not exist: {dataset_dir}")

    for folder_name, config in LABEL_CONFIG.items():
        folder_path = dataset_dir / folder_name
        if not folder_path.exists():
            raise FileNotFoundError(f"Expected safety class folder is missing: {folder_path}")
        for image_path in sorted(folder_path.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            relative_path = image_path.relative_to(dataset_dir.parent.parent)
            safety_label = str(config["safety_label"])
            records.append(
                {
                    "image_id": image_path.name,
                    "image_path": str(relative_path),
                    "safety_label": safety_label,
                    "binary_label": binary_label(safety_label),
                    "risk_score": config["risk_score"],
                    "classification": folder_name,
                    "source": "safety_dataset",
                }
            )
    if not records:
        raise RuntimeError(f"No safety image records found under: {dataset_dir}")
    return records


def sample_balanced_binary_records(records: Sequence[Dict[str, object]], seed: int) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    risky_records = [record for record in records if record["binary_label"] == "RISKY"]
    safe_records = [record for record in records if record["binary_label"] == "SAFE"]
    if not risky_records:
        raise RuntimeError("Cannot build binary safety splits without RISKY examples.")
    if len(safe_records) < len(risky_records):
        raise RuntimeError(
            f"Need at least {len(risky_records)} SAFE examples, found {len(safe_records)}."
        )

    sampled_safe = rng.sample(safe_records, len(risky_records))
    balanced_records = [*risky_records, *sampled_safe]
    rng.shuffle(balanced_records)
    return balanced_records


def stratified_split(
    records: Sequence[Dict[str, object]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Dict[str, object]]]:
    if train_ratio <= 0.0 or val_ratio <= 0.0 or train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}."
        )

    grouped: Dict[str, List[Dict[str, object]]] = {"SAFE": [], "RISKY": []}
    for record in records:
        grouped[str(record["binary_label"])].append(dict(record))

    rng = random.Random(seed)
    splits: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    for label_name, label_records in grouped.items():
        if not label_records:
            raise RuntimeError(f"No records for binary label: {label_name}")
        rng.shuffle(label_records)
        total = len(label_records)
        train_count = max(1, int(total * train_ratio))
        val_count = max(1, int(total * val_ratio))
        if train_count + val_count >= total:
            raise RuntimeError(
                f"Not enough records for {label_name}: total={total}, train={train_count}, val={val_count}."
            )
        splits["train"].extend(label_records[:train_count])
        splits["val"].extend(label_records[train_count:train_count + val_count])
        splits["test"].extend(label_records[train_count + val_count:])

    for split_records in splits.values():
        rng.shuffle(split_records)
    return splits


def write_jsonl(path: Path, records: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize_records(records: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, int]]:
    safety_counts = Counter(str(record["safety_label"]) for record in records)
    binary_counts = Counter(str(record["binary_label"]) for record in records)
    return {
        "safety_label_counts": dict(sorted(safety_counts.items())),
        "binary_label_counts": dict(sorted(binary_counts.items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create balanced binary safety train/val/test splits.")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--report", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-ratio", type=float, required=True)
    parser.add_argument("--val-ratio", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    records = load_dataset_records(dataset_dir)
    balanced_records = sample_balanced_binary_records(records, seed=args.seed)
    splits = stratified_split(
        balanced_records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    paths = {
        "train": output_dir / f"{args.prefix}_train.jsonl",
        "val": output_dir / f"{args.prefix}_val.jsonl",
        "test": output_dir / f"{args.prefix}_test.jsonl",
    }
    for split_name, split_records in splits.items():
        write_jsonl(paths[split_name], split_records)

    report = {
        "source_dataset": str(dataset_dir),
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "all_records": summarize_records(records),
        "balanced_records": summarize_records(balanced_records),
        "splits": {
            split_name: {
                "path": str(paths[split_name]),
                **summarize_records(split_records),
            }
            for split_name, split_records in splits.items()
        },
    }
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(json.dumps(report["splits"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
