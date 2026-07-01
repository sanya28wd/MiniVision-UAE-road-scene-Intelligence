from __future__ import annotations

import json
import tempfile
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.review_multitask_drafts import build_review, write_jsonl


def _write_rows(path: Path, rows: list[dict]) -> None:
    write_jsonl(path, rows)


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        captions = root / "captions.jsonl"
        vqa = root / "vqa.jsonl"
        explanations = root / "explanations.jsonl"

        _write_rows(
            captions,
            [
                {
                    "image_id": "img1.jpg",
                    "caption": "cars are parked",
                    "location_tag": "uae_unknown",
                    "car_make": "unknown",
                    "plate_candidate": "unknown",
                },
                {
                    "image_id": "img2.jpg",
                    "caption": "A clear city road with signs.",
                    "location_tag": "Dubai",
                    "car_make": "Toyota",
                    "plate_candidate": "A12345",
                },
            ],
        )

        _write_rows(
            vqa,
            [
                {"image_id": "img1.jpg", "question": "What city or Dubai place is suggested by the scene?", "answer": "unknown"},
                {"image_id": "img1.jpg", "question": "What is the visible number plate candidate?", "answer": "not readable"},
                {"image_id": "img2.jpg", "question": "Is there a vehicle in the image?", "answer": "yes"},
            ],
        )

        _write_rows(
            explanations,
            [
                {
                    "image_id": "img1.jpg",
                    "question": "How was the location context inferred?",
                    "answer": "no clear city/place indicator",
                    "rationale": "Caption and OCR cues were combined. OCR evidence: no OCR text detected.",
                },
                {
                    "image_id": "img2.jpg",
                    "question": "How was the location context inferred?",
                    "answer": "Dubai",
                    "rationale": "Signboard text mentions Dubai.",
                },
            ],
        )

        rows = build_review(captions, vqa, explanations)
        assert len(rows) == 2

        top = rows[0]
        assert top["image_id"] == "img1.jpg"
        assert top["priority"] in {"high", "medium"}
        assert top["severity_score"] >= 6
        assert "location_tag_unknown" in top["issues"]

        second = rows[1]
        assert second["image_id"] == "img2.jpg"
        assert second["severity_score"] <= top["severity_score"]

        print("review_multitask_drafts test passed")
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

