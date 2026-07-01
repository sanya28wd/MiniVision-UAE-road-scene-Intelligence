from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

CITY_MAP = {
    "dubai": "Dubai",
    "abu dhabi": "Abu Dhabi",
    "sharjah": "Sharjah",
    "ajman": "Ajman",
    "umm al quwain": "Umm Al Quwain",
    "ras al khaimah": "Ras Al Khaimah",
    "fujairah": "Fujairah",
    "دبي": "Dubai",
    "ابوظبي": "Abu Dhabi",
    "أبوظبي": "Abu Dhabi",
    "الشارقة": "Sharjah",
    "عجمان": "Ajman",
    "أم القيوين": "Umm Al Quwain",
    "رأس الخيمة": "Ras Al Khaimah",
    "الفجيرة": "Fujairah",
}

SIGN_KEYWORDS = {
    "speed_limit": ["speed", "km/h", "max", "limit", "حد", "سرعة"],
    "directional": ["exit", "towards", "to", "north", "south", "east", "west", "مخرج", "إلى"],
    "warning": ["warning", "caution", "danger", "construction", "slow", "تحذير", "انتباه"],
    "regulatory": ["no", "stop", "yield", "parking", "entry", "ممنوع", "قف"],
}


@dataclass
class SignboardResult:
    image_id: str
    ocr_text: list[str]
    sign_type: str
    detected_cities: list[str]
    detected_routes: list[str]
    speed_limits: list[str]
    direction_hints: list[str]
    signboard_score: int
    likely_signboard: bool
    score_reasons: list[str]


def _get_reader(use_gpu: bool) -> Any:
    if easyocr is None:
        return None
    reader_cls = getattr(easyocr, "Reader", None)
    if reader_cls is None:
        return None
    return reader_cls(["en", "ar"], gpu=use_gpu)


def run_easyocr(image: Image.Image, use_gpu: bool = False) -> list[str]:
    reader = _get_reader(use_gpu=use_gpu)
    if reader is None:
        return []

    arr = np.array(image.convert("RGB"))
    raw = reader.readtext(arr, detail=0)
    return [str(x).strip() for x in raw if str(x).strip()]


def find_cities(tokens: list[str]) -> list[str]:
    joined = " ".join(tokens).lower()
    seen: set[str] = set()
    for key, city in CITY_MAP.items():
        if key.lower() in joined:
            seen.add(city)
    return sorted(seen)


def find_routes(tokens: list[str]) -> list[str]:
    joined = " ".join(tokens)
    patterns = [
        r"\bE\d{1,3}\b",
        r"\bD\d{1,3}\b",
        r"\bM\d{1,3}\b",
        r"\bExit\s*\d{1,3}\b",
        r"\bمخرج\s*\d{1,3}\b",
    ]
    matches: set[str] = set()
    for pat in patterns:
        for m in re.findall(pat, joined, flags=re.IGNORECASE):
            matches.add(str(m))
    return sorted(matches)


def find_speed_limits(tokens: list[str]) -> list[str]:
    joined = " ".join(tokens)
    values = re.findall(r"\b(\d{2,3})\s*(?:km/h|kph)?\b", joined, flags=re.IGNORECASE)
    # Keep plausible road speed limits only.
    return sorted({v for v in values if 20 <= int(v) <= 160})


def find_direction_hints(tokens: list[str]) -> list[str]:
    hints: list[str] = []
    for token in tokens:
        low = token.lower()
        if any(k in low for k in ["left", "right", "north", "south", "east", "west", "exit", "مخرج", "يمين", "يسار"]):
            hints.append(token)
    return hints


def classify_sign_type(tokens: list[str]) -> str:
    joined = " ".join(tokens).lower()
    best_type = "informational"
    best_score = 0
    for sign_type, words in SIGN_KEYWORDS.items():
        score = sum(1 for w in words if w in joined)
        if score > best_score:
            best_score = score
            best_type = sign_type
    if best_score == 0 and not tokens:
        return "unknown"
    return best_type


def score_signboard_likelihood(tokens: list[str], cities: list[str], routes: list[str], speed_limits: list[str], direction_hints: list[str]) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []

    if tokens:
        score += 1
        reasons.append("ocr_text_found")

    if cities:
        score += 3
        reasons.append("uae_city_detected")

    if routes:
        score += 3
        reasons.append("route_code_detected")

    if speed_limits:
        score += 3
        reasons.append("speed_limit_detected")

    if direction_hints:
        score += 2
        reasons.append("direction_hint_detected")

    joined = " ".join(tokens).lower()
    for keyword in ["exit", "speed", "km/h", "route", "maktoum", "sheikh", "مخرج", "سرعة"]:
        if keyword in joined:
            score += 1
            reasons.append(f"keyword:{keyword}")
            break

    return score, reasons


def analyze_signboards(image_path: Path, use_ocr_gpu: bool = False) -> SignboardResult:
    image = Image.open(image_path).convert("RGB")
    tokens = run_easyocr(image, use_gpu=use_ocr_gpu)
    cities = find_cities(tokens)
    routes = find_routes(tokens)
    speeds = find_speed_limits(tokens)
    direction_hints = find_direction_hints(tokens)
    score, reasons = score_signboard_likelihood(tokens, cities, routes, speeds, direction_hints)

    result = SignboardResult(
        image_id=image_path.name,
        ocr_text=tokens,
        sign_type=classify_sign_type(tokens),
        detected_cities=cities,
        detected_routes=routes,
        speed_limits=speeds,
        direction_hints=direction_hints,
        signboard_score=score,
        likely_signboard=score >= 3,
        score_reasons=reasons,
    )
    return result


def collect_images(images_dir: Path, max_images: int | None) -> list[Path]:
    paths = [p for p in sorted(images_dir.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze road signboards from images using OCR.")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--images-dir", type=str, default="")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--only-likely", action="store_true", help="For batch mode, keep only likely signboard rows")
    parser.add_argument("--min-score", type=int, default=3, help="Minimum score to treat an image as likely signboard")
    parser.add_argument("--ocr-gpu", action="store_true")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    if not args.image and not args.images_dir:
        raise SystemExit("Provide either --image or --images-dir")

    max_images = None if args.max_images <= 0 else args.max_images

    image_paths: list[Path] = []
    if args.image:
        image_paths = [Path(args.image)]
    else:
        image_paths = collect_images(Path(args.images_dir), max_images=max_images)

    missing = [str(p) for p in image_paths if not p.exists()]
    if missing:
        raise SystemExit(f"Missing images: {missing}")

    rows = [asdict(analyze_signboards(p, use_ocr_gpu=args.ocr_gpu)) for p in image_paths]

    for row in rows:
        row["likely_signboard"] = bool(row["signboard_score"] >= args.min_score)

    if args.only_likely:
        rows = [r for r in rows if r["likely_signboard"]]

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".jsonl":
            with out.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            with out.open("w", encoding="utf-8") as f:
                json.dump(rows if len(rows) > 1 else rows[0], f, indent=2, ensure_ascii=False)
        print(f"Saved: {out}")

    if not rows:
        print("[]")
        return

    print(json.dumps(rows if len(rows) > 1 else rows[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()



