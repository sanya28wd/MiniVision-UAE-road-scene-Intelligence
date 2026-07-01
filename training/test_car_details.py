from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.blip_car_details import analyze_car_image


def main() -> None:
    image_path = Path("data/uae_images/carimage.jpg")
    result = analyze_car_image(image_path=image_path, device="cpu")

    assert result.image_id == image_path.name
    assert isinstance(result.caption, str) and len(result.caption) > 0
    assert isinstance(result.car_name, str)
    assert isinstance(result.plate_number, str)
    assert isinstance(result.city, str)
    assert isinstance(result.ocr_text, list)

    print("car details test passed")
    print(result)


if __name__ == "__main__":
    main()


