import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path
from statistics import mean
import sys

import psutil
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minivision_core.api import analyze_emotion, caption, load_minivision

DEFAULT_MODELS = [
    "facebook/deit-tiny-patch16-224",
    "facebook/deit-small-patch16-224",
    "google/vit-base-patch16-224",
]


def _collect_images(image_dir: Path, max_images: int) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = [p for p in sorted(image_dir.glob("*")) if p.suffix.lower() in exts]
    return paths[:max_images]


def _make_temp_config(model_name: str, device: str) -> str:
    data = {
        "vision_model_name": model_name,
        "device": device,
        "freeze_backbones": True,
        "fusion_hidden_dim": 256,
        "max_text_len": 32,
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f)
        return f.name


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = int((len(values_sorted) - 1) * pct)
    return values_sorted[idx]


def benchmark_model(model_name: str, image_paths: list[Path], repeats: int, warmup: int, device: str) -> dict:
    process = psutil.Process()
    mem_before_load_mb = process.memory_info().rss / (1024 * 1024)

    cfg_path = _make_temp_config(model_name, device)
    try:
        load_start = time.perf_counter()
        model = load_minivision(cfg_path)
        model_load_ms = (time.perf_counter() - load_start) * 1000
    finally:
        os.unlink(cfg_path)

    mem_after_load_mb = process.memory_info().rss / (1024 * 1024)

    latencies_ms = []
    failed = 0
    for img_path in image_paths:
        image = Image.open(img_path).convert("RGB")

        for _ in range(warmup):
            _ = caption(model, image)
            _ = analyze_emotion(model, image)

        for _ in range(repeats):
            start = time.perf_counter()
            try:
                cap = caption(model, image)
                emo = analyze_emotion(model, image)
                _ = bool(cap) and isinstance(emo, dict)
            except Exception:
                failed += 1
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)

    return {
        "model_name": model_name,
        "images_used": len(image_paths),
        "repeats": repeats,
        "warmup": warmup,
        "model_load_ms": round(model_load_ms, 2),
        "latency_mean_ms": round(mean(latencies_ms), 2) if latencies_ms else 0.0,
        "latency_p50_ms": round(_percentile(latencies_ms, 0.50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 0.95), 2),
        "memory_after_load_mb": round(mem_after_load_mb, 2),
        "memory_delta_load_mb": round(mem_after_load_mb - mem_before_load_mb, 2),
        "failed_runs": failed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ViT backbones for MiniVision edge use.")
    parser.add_argument("--image-dir", type=str, default="data/uae_images", help="Directory with test images.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Backbone model names.")
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-json", type=str, default="evaluation/backbone_metrics.json")
    parser.add_argument("--out-csv", type=str, default="evaluation/backbone_metrics.csv")
    args = parser.parse_args()

    image_paths = _collect_images(Path(args.image_dir), args.max_images)
    if not image_paths:
        raise SystemExit(f"No images found in {args.image_dir}")

    rows = []
    for model_name in args.models:
        print(f"Benchmarking: {model_name}")
        rows.append(benchmark_model(model_name, image_paths, args.repeats, args.warmup, args.device))

    rows = sorted(rows, key=lambda r: (r["latency_mean_ms"], r["memory_delta_load_mb"], r["failed_runs"]))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"results": rows}, f, indent=2)

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nTop model by current ranking:")
    print(f"1) {rows[0]['model_name']} | mean={rows[0]['latency_mean_ms']} ms | mem_delta={rows[0]['memory_delta_load_mb']} MB")
    print(f"Saved: {args.out_json} and {args.out_csv}")


if __name__ == "__main__":
    main()


