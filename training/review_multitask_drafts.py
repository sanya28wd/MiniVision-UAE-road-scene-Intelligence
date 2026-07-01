from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


WEAK_ANSWER_MARKERS = {
    "unknown",
    "not readable",
    "none detected",
    "no clear city/place indicator",
    "uae_unknown",
}


@dataclass
class ImageReview:
    image_id: str
    severity_score: int = 0
    issue_count: int = 0
    issues: list[str] = field(default_factory=list)

    def add_issue(self, message: str, weight: int = 1) -> None:
        self.issues.append(message)
        self.issue_count += 1
        self.severity_score += weight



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
                raise ValueError(f"Invalid JSON in {path}:{i}: {exc}") from exc
    return rows


def _get_bucket(bucket: dict[str, ImageReview], image_id: str) -> ImageReview:
    if image_id not in bucket:
        bucket[image_id] = ImageReview(image_id=image_id)
    return bucket[image_id]


def review_captions(rows: list[dict[str, Any]], bucket: dict[str, ImageReview]) -> None:
    for row in rows:
        image_id = str(row.get("image_id", "unknown_image"))
        review = _get_bucket(bucket, image_id)

        caption = str(row.get("caption", "")).lower()
        location_tag = str(row.get("location_tag", "")).lower()
        car_make = str(row.get("car_make", "")).lower()
        plate = str(row.get("plate_candidate", "")).lower()

        if not caption or len(caption.strip()) < 8:
            review.add_issue("caption_too_short_or_empty", weight=2)

        if location_tag in WEAK_ANSWER_MARKERS:
            review.add_issue("location_tag_unknown", weight=2)

        if car_make in WEAK_ANSWER_MARKERS:
            review.add_issue("car_make_unknown", weight=1)

        if plate in WEAK_ANSWER_MARKERS:
            review.add_issue("plate_candidate_unknown", weight=1)

        if "cars are parked" in caption:
            review.add_issue("generic_caption_phrase", weight=1)


def review_vqa(rows: list[dict[str, Any]], bucket: dict[str, ImageReview]) -> None:
    per_image_unknowns: dict[str, int] = defaultdict(int)

    for row in rows:
        image_id = str(row.get("image_id", "unknown_image"))
        review = _get_bucket(bucket, image_id)

        answer = str(row.get("answer", "")).lower().strip()
        question = str(row.get("question", "")).lower().strip()

        if any(marker in answer for marker in WEAK_ANSWER_MARKERS):
            per_image_unknowns[image_id] += 1

        if "number plate" in question and answer in WEAK_ANSWER_MARKERS:
            review.add_issue("vqa_plate_unreadable", weight=2)

        if "city" in question and answer in WEAK_ANSWER_MARKERS:
            review.add_issue("vqa_city_unknown", weight=2)

    for image_id, count in per_image_unknowns.items():
        if count >= 2:
            _get_bucket(bucket, image_id).add_issue("multiple_weak_vqa_answers", weight=2)


def review_explanations(rows: list[dict[str, Any]], bucket: dict[str, ImageReview]) -> None:
    for row in rows:
        image_id = str(row.get("image_id", "unknown_image"))
        review = _get_bucket(bucket, image_id)

        answer = str(row.get("answer", "")).lower()
        rationale = str(row.get("rationale", "")).lower()

        if "no clear city/place indicator" in answer:
            review.add_issue("explanation_location_uncertain", weight=2)

        if "no ocr text detected" in rationale:
            review.add_issue("explanation_no_ocr_evidence", weight=1)


def classify_priority(score: int) -> str:
    if score >= 8:
        return "high"
    if score >= 4:
        return "medium"
    return "low"


def dedupe_issues(issues: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for issue in issues:
        if issue not in seen:
            out.append(issue)
            seen.add(issue)
    return out


def build_review(
    captions_path: Path,
    vqa_path: Path,
    explanations_path: Path,
) -> list[dict[str, Any]]:
    captions = read_jsonl(captions_path)
    vqa = read_jsonl(vqa_path)
    explanations = read_jsonl(explanations_path)

    bucket: dict[str, ImageReview] = {}
    review_captions(captions, bucket)
    review_vqa(vqa, bucket)
    review_explanations(explanations, bucket)

    rows: list[dict[str, Any]] = []
    for image_id, review in bucket.items():
        review.issues = dedupe_issues(review.issues)
        review.issue_count = len(review.issues)
        row = asdict(review)
        row["priority"] = classify_priority(review.severity_score)
        rows.append(row)

    rows.sort(key=lambda r: (-r["severity_score"], -r["issue_count"], r["image_id"]))
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review auto-generated Week 5 draft annotations and flag weak rows.")
    parser.add_argument("--captions", type=str, default="data/annotations/captions_multitask_draft.jsonl")
    parser.add_argument("--vqa", type=str, default="data/annotations/vqa_multitask_draft.jsonl")
    parser.add_argument("--explanations", type=str, default="data/annotations/explanations_multitask_draft.jsonl")
    parser.add_argument("--out-json", type=str, default="evaluation/week5_review_flags.json")
    parser.add_argument("--out-jsonl", type=str, default="evaluation/week5_review_priority.jsonl")
    parser.add_argument("--allow-missing", action="store_true", help="If set, exit cleanly when input draft files are missing.")
    args = parser.parse_args()

    captions_path = Path(args.captions)
    vqa_path = Path(args.vqa)
    explanations_path = Path(args.explanations)

    missing = [str(p) for p in [captions_path, vqa_path, explanations_path] if not p.exists()]
    if missing:
        message = f"Missing draft files: {missing}"
        if args.allow_missing:
            print(f"[INFO] {message}")
            print("[INFO] Run training/generate_week5_annotations.py first.")
            return
        raise SystemExit(message)

    rows = build_review(captions_path, vqa_path, explanations_path)

    write_json(Path(args.out_json), {"rows": rows})
    write_jsonl(Path(args.out_jsonl), rows)

    high = [r for r in rows if r["priority"] == "high"]
    med = [r for r in rows if r["priority"] == "medium"]
    low = [r for r in rows if r["priority"] == "low"]

    print(f"Reviewed images: {len(rows)}")
    print(f"Priority counts -> high: {len(high)}, medium: {len(med)}, low: {len(low)}")
    if rows:
        print(f"Top review target: {rows[0]['image_id']} (score={rows[0]['severity_score']}, issues={rows[0]['issues']})")
    print(f"Saved: {args.out_json}")
    print(f"Saved: {args.out_jsonl}")


if __name__ == "__main__":
    main()

