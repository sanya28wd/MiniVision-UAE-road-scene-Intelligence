from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED = {
    "captions.jsonl": {"image_id", "caption"},
    "vqa.jsonl": {"image_id", "question", "answer"},
    "explanations.jsonl": {"image_id", "question", "answer", "rationale"},
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{i}: {exc}") from exc
    return rows


def validate_file(path: Path, required_keys: set[str], images_dir: Path) -> tuple[int, int]:
    rows = read_jsonl(path)
    missing_key_rows = 0
    missing_image_rows = 0

    for idx, row in enumerate(rows, start=1):
        missing = required_keys - row.keys()
        if missing:
            missing_key_rows += 1
            print(f"[ERROR] {path.name}:{idx} missing keys {sorted(missing)}")
            continue

        image_path = images_dir / row["image_id"]
        if not image_path.exists():
            missing_image_rows += 1
            print(f"[ERROR] {path.name}:{idx} missing image {image_path}")

    print(f"[OK] {path.name}: {len(rows)} rows checked")
    return missing_key_rows, missing_image_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Week 5 JSONL annotation files.")
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root containing data/annotations and data/uae_images",
    )
    args = parser.parse_args()

    root = Path(args.project_root)
    annotations_dir = root / "data" / "annotations"
    images_dir = root / "data" / "uae_images"

    total_missing_keys = 0
    total_missing_images = 0

    for file_name, required_keys in REQUIRED.items():
        path = annotations_dir / file_name
        if not path.exists():
            print(f"[ERROR] Missing file: {path}")
            total_missing_keys += 1
            continue
        missing_keys, missing_images = validate_file(path, required_keys, images_dir)
        total_missing_keys += missing_keys
        total_missing_images += missing_images

    print("\nSummary")
    print(f"- Missing key rows: {total_missing_keys}")
    print(f"- Missing image rows: {total_missing_images}")

    if total_missing_keys or total_missing_images:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

