"""OCR extraction and normalization helpers for caption grounding."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

try:
    import easyocr

    HAS_EASYOCR = True
except ImportError:
    easyocr = None
    HAS_EASYOCR = False


class OCRInjector:
    """Utility class for extracting and cleaning OCR text from road images."""

    def __init__(self, use_gpu: bool) -> None:
        self.use_gpu = use_gpu
        self.reader = None
        if HAS_EASYOCR:
            try:
                self.reader = easyocr.Reader(["en", "ar"], gpu=use_gpu, verbose=False)
            except Exception as error:
                print(f"[Warning] EasyOCR init failed: {error}")

    @staticmethod
    def _prepare_ocr_views(image: Image.Image) -> list[np.ndarray]:
        """Build multiple image views to improve OCR on distant signboards."""
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        views: list[np.ndarray] = [np.array(rgb_image)]

        upsampled = rgb_image.resize((width * 2, height * 2), Image.Resampling.BICUBIC)
        views.append(np.array(upsampled))

        top_half = rgb_image.crop((0, 0, width, max(1, height // 2)))
        top_half_up = top_half.resize((width * 2, max(2, (height // 2) * 2)), Image.Resampling.BICUBIC)
        views.append(np.array(top_half_up))

        return views

    @staticmethod
    def _is_ocr_garbage(text: str) -> bool:
        normalized = text.strip()
        if not normalized:
            return True

        if re.fullmatch(r"[!@#$%^&*()_+=\[\]{};:',.<>?/\\|`~]+", normalized):
            return True

        symbol_count = sum(1 for char in normalized if char in "!@#$%^&*()_+=[]{}';:,.<>?/\\|`~")
        alnum_count = sum(1 for char in normalized if char.isalnum())
        if alnum_count > 0 and symbol_count / len(normalized) > 0.45:
            return True

        digit_count = sum(1 for char in normalized if char.isdigit())
        letter_count = sum(1 for char in normalized if char.isalpha())
        if len(normalized) >= 5 and digit_count / len(normalized) > 0.7 and letter_count < 2:
            return True

        return False

    def extract_ocr(self, image: Image.Image, max_results: int = 12) -> str:
        """Extract OCR text from an image using EasyOCR when available."""
        if self.reader is None:
            return ""

        candidates: list[tuple[str, float, int]] = []

        for view in self._prepare_ocr_views(image):
            try:
                results = self.reader.readtext(view, detail=1, paragraph=False)
            except Exception:
                continue

            for row in results:
                if not isinstance(row, (list, tuple)) or len(row) < 3:
                    continue

                raw_text = str(row[1]).strip()
                if not raw_text:
                    continue

                try:
                    confidence = float(row[2])
                except Exception:
                    confidence = 0.0

                if confidence < 0.2:
                    continue

                if self._is_ocr_garbage(raw_text):
                    continue

                if re.fullmatch(r"[\d\-:\/\s]{5,24}", raw_text):
                    continue

                compact = re.sub(r"\s+", " ", raw_text).strip()
                if not any(char.isalnum() for char in compact):
                    continue

                key = re.sub(r"[^a-z0-9\u0600-\u06FF]+", "", compact.lower())
                if not key:
                    continue

                word_count = len(compact.split())
                candidates.append((compact, confidence, word_count))

        deduped: list[tuple[str, float, int]] = []
        seen: set[str] = set()
        for text, confidence, word_count in sorted(candidates, key=lambda item: (item[2], item[1], len(item[0])), reverse=True):
            key = re.sub(r"[^a-z0-9\u0600-\u06FF]+", "", text.lower())
            if key in seen:
                continue
            seen.add(key)
            deduped.append((text, confidence, word_count))
            if len(deduped) >= max_results:
                break

        return " ".join(text for text, _confidence, _count in deduped)

    @staticmethod
    def filter_uae_place_tokens(text: str, max_tokens: int = 8) -> list[str]:
        """Keep likely UAE location and route tokens from OCR text."""
        if not text:
            return []

        whitelist = {
            "dubai",
            "abu",
            "dhabi",
            "sharjah",
            "ajman",
            "ras",
            "khor",
            "deira",
            "mirdif",
            "nahda",
            "nadd",
            "hessa",
            "khan",
            "jebel",
            "ali",
            "ain",
            "airport",
            "street",
            "road",
            "exit",
            "south",
            "north",
            "east",
            "west",
            "city",
            "center",
            "centre",
            "port",
            "mall",
            "silicon",
            "oasis",
        }

        kept: list[str] = []
        seen: set[str] = set()

        for token in text.split():
            cleaned = token.strip(".,;:!?()[]{}<>|/\\\"'`~")
            if len(cleaned) < 2:
                continue

            normalized = re.sub(r"[^a-z0-9]", "", cleaned.lower())
            if not normalized:
                continue

            is_road_code = bool(re.fullmatch(r"[ed]\d{2,3}", normalized))
            is_number = bool(re.fullmatch(r"\d{1,2}", normalized))
            is_place = normalized in whitelist
            if not (is_road_code or is_number or is_place):
                continue

            if normalized in seen:
                continue
            seen.add(normalized)
            kept.append(cleaned)

            if len(kept) >= max_tokens:
                break

        return kept

    @staticmethod
    def clean_ocr_text(ocr_text: str, max_tokens: int = 16, mode: str = "concise") -> str:
        """Normalize OCR text.

        concise: strict filtering for stable route/location tokens.
        exact: preserve more readable words for grounded caption traces.
        """
        if not ocr_text:
            return ""

        arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        translations = {
            "أبوظبي": "Abu Dhabi",
            "ابوظبي": "Abu Dhabi",
            "دبي": "Dubai",
            "الشارقة": "Sharjah",
            "مخرج": "Exit",
            "شارع": "Street",
            "جنوب": "South",
            "شمال": "North",
            "شرق": "East",
            "غرب": "West",
            "سيتي": "City",
            "سنتر": "Center",
            "الخور": "Al Khor",
            "راس": "Ras",
            "مردف": "Mirdif",
        }

        text = ocr_text.translate(arabic_digits)
        for source, target in translations.items():
            text = text.replace(source, target)
        typo_map = {
            r"\bAI\b": "Al",
            r"\bDubal\b": "Dubai",
            r"\bshlkh\b": "Sheikh",
            r"\bshela\b": "Sheikh",
            r"\bshelkhi\b": "Sheikh",
            r"\bdnabi\b": "Dhabi",
            r"\bkhallfa\b": "Khalifa",
            r"\bmohamaed\b": "Mohammed",
            r"\bhohummied\b": "Mohammed",
            r"\binternafional\b": "International",
            r"\bintenatlonal\b": "International",
            r"\bintsrational\b": "International",
            r"\bclty\b": "City",
            r"\bemitates\b": "Emirates",
            r"\bousais\b": "Qusais",
            r"\bqusai5\b": "Qusais",
            r"\bceneter\b": "Center",
            r"\bcemeter\b": "Cemetery",
        }
        for pattern, replacement in typo_map.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""

        raw_tokens = re.split(r"\s+", text)
        kept: list[str] = []
        seen: set[str] = set()

        strict_tokens = {
            "dubai",
            "abu",
            "dhabi",
            "nadd",
            "hessa",
            "mohammed",
            "mohamaed",
            "bin",
            "zayed",
            "warsan",
            "international",
            "qusais",
            "mamzar",
            "khan",
            "khail",
            "ain",
            "sharjah",
            "deira",
            "mirdif",
            "nahda",
            "khan",
            "jebel",
            "ali",
            "airport",
            "street",
            "road",
            "exit",
            "south",
            "north",
            "east",
            "west",
            "city",
            "center",
            "centre",
            "ras",
            "khor",
            "silicon",
            "oasis",
            "nad",
            "shiba",
            "port",
            "mall",
        }

        for token in raw_tokens:
            token = token.strip(".,;:!?()[]{}<>|/\\\"'`~")
            if len(token) < 2 and not (mode == "exact" and token.isdigit()):
                continue
            if re.search(r"[\u0600-\u06FF]", token):
                continue
            if not any(char.isalnum() for char in token):
                continue
            if re.fullmatch(r"\d{2}[:\-]\d{2}([:\-]\d{2})?", token):
                continue
            if re.fullmatch(r"\d{4}[-/]\d{2}[-/]\d{2}", token):
                continue

            normalized = re.sub(r"[^a-z0-9]", "", token.lower())
            if not normalized:
                continue

            if mode != "exact":
                is_road_code = bool(re.fullmatch(r"[ed]\d{2,3}", normalized))
                if not (is_road_code or normalized in strict_tokens):
                    continue

            if normalized in seen:
                continue
            seen.add(normalized)
            kept.append(token)

            if len(kept) >= max_tokens:
                break

        return " ".join(kept)

    @classmethod
    def extract_keywords(cls, ocr_text: str, max_tokens: int = 8) -> list[str]:
        cleaned = cls.clean_ocr_text(ocr_text, max_tokens=max_tokens * 2, mode="concise")
        if cleaned:
            place_tokens = cls.filter_uae_place_tokens(cleaned, max_tokens=max_tokens)
            if place_tokens:
                return place_tokens

        fallback_source = cleaned or cls.clean_ocr_text(ocr_text, max_tokens=max_tokens * 3, mode="exact")
        if not fallback_source:
            return []

        fallback: list[str] = []
        seen: set[str] = set()
        for token in fallback_source.split():
            lower = token.lower()
            if len(lower) < 3:
                continue
            if lower in {"road", "street", "the", "and", "exit", "km", "kmh", "kifh", "am", "pm"}:
                continue
            if any(char.isdigit() for char in lower):
                continue
            if lower in seen:
                continue
            seen.add(lower)
            fallback.append(token)
            if len(fallback) >= max_tokens:
                break
        return fallback

    @classmethod
    def extract_location_entities(cls, ocr_text: str) -> Dict[str, Any]:
        cleaned = cls.clean_ocr_text(ocr_text, max_tokens=24, mode="exact")
        if not cleaned:
            return {
                "city": "",
                "route_code": "",
                "exit_no": "",
                "destinations": [],
                "directions": [],
                "ocr_cleaned": "",
            }

        lowered = cleaned.lower()
        route_match = re.search(r"\b([EDed]\d{2,3})\b", cleaned)
        exit_match = re.search(r"\bexit\s*([0-9]{1,3}[A-Za-z]?)\b", cleaned, flags=re.IGNORECASE)

        city = ""
        city_patterns = [
            ("abu dhabi", "Abu Dhabi"),
            ("dubai", "Dubai"),
            ("sharjah", "Sharjah"),
            ("ajman", "Ajman"),
            ("ras al khor", "Ras Al Khor"),
            ("al khor", "Al Khor"),
        ]
        for pattern, value in city_patterns:
            if pattern in lowered:
                city = value
                break

        destination_patterns = [
            ("abu dhabi", "Abu Dhabi"),
            ("dubai", "Dubai"),
            ("sharjah", "Sharjah"),
            ("ajman", "Ajman"),
            ("international city", "International City"),
            ("sheikh zayed rd", "Sheikh Zayed Road"),
            ("sheikh zayed road", "Sheikh Zayed Road"),
            ("bin zayed rd", "Bin Zayed Road"),
            ("bin zayed road", "Bin Zayed Road"),
            ("ras al khor", "Ras Al Khor"),
            ("sheikh mohammed bin zayed", "Sheikh Mohammed Bin Zayed Road"),
            ("mohammed bin zayed", "Sheikh Mohammed Bin Zayed Road"),
            ("nadd hessa", "Nadd Hessa"),
            ("al ain", "Al Ain"),
            ("silicon oasis", "Silicon Oasis"),
            ("nad al shiba", "Nad Al Shiba"),
            ("al qusais", "Al Qusais"),
            ("qusais", "Al Qusais"),
            ("al mamzar", "Al Mamzar"),
            ("mamzar", "Al Mamzar"),
            ("al khan", "Al Khan"),
            ("al khail", "Al Khail"),
            ("warsan", "Warsan"),
            ("manama", "Manama"),
            ("mirdif", "Mirdif"),
            ("deira", "Deira"),
            ("jebel ali", "Jebel Ali"),
            ("airport", "Airport"),
        ]
        destinations: list[str] = []
        for pattern, value in destination_patterns:
            if pattern in lowered and value not in destinations:
                destinations.append(value)

        token_set = set(re.findall(r"[a-z0-9]+", lowered))
        has_road_marker = bool(token_set.intersection({"rd", "road", "st", "street"}))
        has_mohammed = any(token.startswith("moham") for token in token_set)
        has_khor_variant = any(token.startswith(("khor", "khur", "kiur")) for token in token_set)

        if "nadd" in token_set and "hessa" in token_set and "Nadd Hessa" not in destinations:
            destinations.append("Nadd Hessa")
        if "al" in token_set and "ain" in token_set and "Al Ain" not in destinations:
            destinations.append("Al Ain")
        if "ras" in token_set and ("khor" in token_set or has_khor_variant) and "Ras Al Khor" not in destinations:
            destinations.append("Ras Al Khor")
        if "al" in token_set and ("khor" in token_set or has_khor_variant) and "Al Khor" not in destinations:
            destinations.append("Al Khor")
        if "international" in token_set and "city" in token_set and "International City" not in destinations:
            destinations.append("International City")
        if "nahda" in token_set and "Al Nahda" not in destinations:
            destinations.append("Al Nahda")
        if "qusais" in token_set and "Al Qusais" not in destinations:
            destinations.append("Al Qusais")
        if "mamzar" in token_set and "Al Mamzar" not in destinations:
            destinations.append("Al Mamzar")
        if "khan" in token_set and "Al Khan" not in destinations:
            destinations.append("Al Khan")
        if "khail" in token_set and "Al Khail" not in destinations:
            destinations.append("Al Khail")
        if has_mohammed and "bin" in token_set and "zayed" in token_set:
            if "Sheikh Mohammed Bin Zayed Road" not in destinations:
                destinations.append("Sheikh Mohammed Bin Zayed Road")
        if "sheikh" in token_set and "zayed" in token_set and has_road_marker:
            if "Sheikh Zayed Road" not in destinations:
                destinations.append("Sheikh Zayed Road")
        if "bin" in token_set and "zayed" in token_set and has_road_marker:
            if "Bin Zayed Road" not in destinations:
                destinations.append("Bin Zayed Road")
        if any(token.startswith("warsan") for token in token_set):
            if "Warsan" not in destinations:
                destinations.append("Warsan")

        token_list = [token.lower() for token in re.findall(r"[A-Za-z0-9]+", cleaned)]
        directions = [value.title() for value in ["north", "south", "east", "west"] if value in token_list]

        return {
            "city": city,
            "route_code": route_match.group(1).upper() if route_match else "",
            "exit_no": exit_match.group(1).upper() if exit_match else "",
            "destinations": destinations,
            "directions": directions,
            "ocr_cleaned": cleaned,
        }

    @classmethod
    def format_ocr_prompt(cls, ocr_text: str, image_path: Optional[Path] = None, mode: str = "concise") -> str:
        _ = image_path
        cleaned = cls.clean_ocr_text(ocr_text, max_tokens=16, mode=mode)
        if not cleaned:
            return ""

        keywords = cls.filter_uae_place_tokens(cleaned, max_tokens=8)
        if not keywords:
            keywords = cls.extract_keywords(cleaned, max_tokens=8)
        if not keywords:
            return ""

        keyword_text = ", ".join(keywords)
        return (
            "OCR evidence (use exact tokens only): "
            f"{keyword_text}. Mention road/place text only if it appears in this list. "
            "Do not add new location names or road numbers."
        )

    @staticmethod
    def compute_ocr_mention_rate(caption: str, ocr_text: str) -> float:
        if not caption or not ocr_text:
            return 0.0

        caption_tokens = set(OCRInjector.clean_ocr_text(caption, max_tokens=64, mode="exact").lower().split())
        ocr_tokens = [token.lower() for token in OCRInjector.extract_keywords(ocr_text, max_tokens=16)]

        if not ocr_tokens:
            return 0.0

        mentions = sum(1 for token in ocr_tokens if token in caption_tokens)
        return mentions / len(ocr_tokens)


def load_ocr_results(ocr_jsonl_path: Path) -> Dict[str, str]:
    """Load OCR map from JSONL into {image_id: text}."""
    ocr_map: Dict[str, str] = {}
    if not ocr_jsonl_path.exists():
        return ocr_map

    with ocr_jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            image_id = str(row.get("image_id", "")).strip()
            if not image_id:
                continue

            value = row.get("ocr_text", "")
            if isinstance(value, list):
                joined = " ".join(str(token) for token in value if str(token).strip())
                if joined:
                    ocr_map[image_id] = joined
            elif isinstance(value, str) and value.strip():
                ocr_map[image_id] = value.strip()

    return ocr_map


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Test OCR extraction for a single image.")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--use-gpu", action="store_true", help="Enable GPU for OCR")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return

    image = Image.open(image_path).convert("RGB")
    injector = OCRInjector(use_gpu=args.use_gpu)
    ocr_text = injector.extract_ocr(image, max_results=12)
    prompt = OCRInjector.format_ocr_prompt(ocr_text=ocr_text, image_path=image_path, mode="concise")

    print(f"OCR Text: {ocr_text}")
    print(f"OCR Prompt: {prompt}")


if __name__ == "__main__":
    main()
