from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.generate_week5_annotations import Week5AnnotationGenerator


def main() -> None:
    image_path = PROJECT_ROOT / "data" / "uae_images" / "carimage.jpg"
    if not image_path.exists():
        raise SystemExit(f"Missing test image: {image_path}")

    generator = Week5AnnotationGenerator(
        model_name="Salesforce/blip-image-captioning-base",
        device="cpu",
        use_ocr_gpu=False,
    )

    signals = generator.extract_signals(image_path)
    caption_row = generator.build_caption_row(signals)
    vqa_rows = generator.build_vqa_rows(signals)
    explanation_rows = generator.build_explanation_rows(signals)

    assert caption_row["image_id"] == "carimage.jpg"
    assert isinstance(caption_row["caption"], str) and len(caption_row["caption"]) > 0
    assert len(vqa_rows) >= 5
    assert len(explanation_rows) >= 2
    assert all("question" in row and "answer" in row for row in vqa_rows)
    assert all("rationale" in row for row in explanation_rows)

    print("week5 multitask generator test passed")
    print(caption_row)
    print(vqa_rows[0])
    print(explanation_rows[0])


if __name__ == "__main__":
    main()

