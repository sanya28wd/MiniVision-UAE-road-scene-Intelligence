from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.analyze_signboards import analyze_signboards


def main() -> None:
    image_path = Path("data/uae_images/carimage.jpg")
    result = analyze_signboards(image_path)

    assert result.image_id == image_path.name
    assert isinstance(result.ocr_text, list)
    assert isinstance(result.sign_type, str)
    assert isinstance(result.detected_cities, list)
    assert isinstance(result.detected_routes, list)
    assert isinstance(result.speed_limits, list)
    assert isinstance(result.signboard_score, int)
    assert isinstance(result.likely_signboard, bool)
    assert isinstance(result.score_reasons, list)

    print("signboard analysis test passed")
    print(result)


if __name__ == "__main__":
    main()



