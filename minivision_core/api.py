from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, ImageFilter, ImageStat
import torch

from .config import MiniVisionConfig, load_config
from .fusion import SimpleFusion
from .heads import CaptionHead, EmotionHead, logits_to_emotion_probs
from .safety_predictor import AccidentPredictor, SafetyHead
from .text_backbone import TextBackbone
from .vision_backbone import VisionBackbone


class MiniVisionHandle:
    """Lightweight handle for the MiniVision core pipeline."""

    def __init__(
        self,
        config: MiniVisionConfig,
        vision: VisionBackbone,
        text: TextBackbone,
        fusion: SimpleFusion,
        caption_head: CaptionHead,
        emotion_head: EmotionHead,
        safety_head: Optional[SafetyHead] = None,
        safety_decision_threshold: Optional[float] = None,
        caption_checkpoint_loaded: bool = False,
        caption_checkpoint_path: Optional[str] = None,
        caption_checkpoint_mode: str = "none",
    ):
        self.config = config
        self.vision = vision
        self.text = text
        self.fusion = fusion
        self.caption_head = caption_head
        self.emotion_head = emotion_head
        self.safety_head = safety_head
        self.safety_decision_threshold = safety_decision_threshold
        self.caption_checkpoint_loaded = caption_checkpoint_loaded
        self.caption_checkpoint_path = caption_checkpoint_path
        self.caption_checkpoint_mode = caption_checkpoint_mode


def load_minivision(
    config_path: Optional[str] = None,
    device: Optional[str] = None,
    vision_model_name: Optional[str] = None,
    text_model_name: Optional[str] = None,
    caption_checkpoint: Optional[str] = "models/checkpoints/minivision_caption_deit_decoder_ocr_filtered.pt",
    safety_checkpoint: Optional[str] = "models/checkpoints/minivision_safety.pt",
    config: Optional[MiniVisionConfig] = None,
    **config_overrides: Any,
) -> MiniVisionHandle:
    """Load MiniVision components and return a stable app-facing handle."""
    cfg = config if config is not None else load_config(config_path)

    if device is not None:
        cfg.device = device
    if vision_model_name is not None:
        cfg.vision_model_name = vision_model_name
    if text_model_name is not None:
        cfg.text_model_name = text_model_name

    valid_keys = set(cfg.__dataclass_fields__.keys())
    for key, value in config_overrides.items():
        if key in valid_keys:
            setattr(cfg, key, value)

    vision = VisionBackbone(
        model_name=cfg.vision_model_name,
        device=cfg.device,
        freeze=cfg.freeze_backbones,
    )
    text = TextBackbone(model_name=cfg.text_model_name, device=cfg.device)
    fusion = SimpleFusion(
        dim_visual=vision.hidden_size,
        dim_text=text.hidden_size,
        dim_hidden=cfg.fusion_hidden_dim,
    ).to(cfg.device)
    caption_head = CaptionHead(
        hidden_dim=cfg.fusion_hidden_dim,
        vocab_size=len(cfg.caption_vocab),
    ).to(cfg.device)
    emotion_head = EmotionHead(hidden_dim=cfg.fusion_hidden_dim, num_classes=4).to(cfg.device)
    fusion, caption_head, caption_loaded, caption_path, caption_mode = _load_caption_modules(
        cfg=cfg,
        fusion=fusion,
        caption_head=caption_head,
        checkpoint_path=caption_checkpoint,
    )
    safety_head, safety_decision_threshold = _load_safety_head(cfg, safety_checkpoint)

    for module in [vision, text, fusion, caption_head, emotion_head, safety_head]:
        if module is not None:
            module.eval()

    return MiniVisionHandle(
        config=cfg,
        vision=vision,
        text=text,
        fusion=fusion,
        caption_head=caption_head,
        emotion_head=emotion_head,
        safety_head=safety_head,
        safety_decision_threshold=safety_decision_threshold,
        caption_checkpoint_loaded=caption_loaded,
        caption_checkpoint_path=caption_path,
        caption_checkpoint_mode=caption_mode,
    )


def _load_caption_modules(
    cfg: MiniVisionConfig,
    fusion: SimpleFusion,
    caption_head: CaptionHead,
    checkpoint_path: Optional[str],
) -> tuple[SimpleFusion, CaptionHead, bool, Optional[str], str]:
    """Load trained fusion+caption head checkpoint when available."""
    if not checkpoint_path:
        return fusion, caption_head, False, None, "none"

    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.exists():
        return fusion, caption_head, False, None, "missing"

    try:
        checkpoint = torch.load(path, map_location="cpu")
        fusion_state = checkpoint.get("fusion_state_dict")
        caption_state = checkpoint.get("caption_head_state_dict")
        if not isinstance(fusion_state, dict) or not isinstance(caption_state, dict):
            return fusion, caption_head, False, str(path), "invalid"

        classifier_weight = caption_state.get("classifier.weight")
        target_vocab_size = None
        if classifier_weight is not None and hasattr(classifier_weight, "shape"):
            target_vocab_size = int(classifier_weight.shape[0])

        ckpt_config = checkpoint.get("config", {})
        ckpt_vocab = ckpt_config.get("caption_vocab") if isinstance(ckpt_config, dict) else None
        if isinstance(ckpt_vocab, list) and ckpt_vocab and target_vocab_size == len(ckpt_vocab):
            cfg.caption_vocab = [str(item) for item in ckpt_vocab]

        current_vocab_size = int(caption_head.classifier.out_features)
        if target_vocab_size is not None and target_vocab_size != current_vocab_size:
            caption_head = CaptionHead(
                hidden_dim=cfg.fusion_hidden_dim,
                vocab_size=target_vocab_size,
            ).to(cfg.device)
        model_fusion_state = fusion.state_dict()
        filtered_fusion_state = {
            k: v for k, v in fusion_state.items()
            if k in model_fusion_state and hasattr(v, "shape") and v.shape == model_fusion_state[k].shape
        }
        fusion_mode = "none"
        if filtered_fusion_state:
            fusion.load_state_dict(filtered_fusion_state, strict=False)
            fusion_mode = "full" if len(filtered_fusion_state) == len(model_fusion_state) else "partial"

        model_caption_state = caption_head.state_dict()
        filtered_caption_state = {
            k: v for k, v in caption_state.items()
            if k in model_caption_state and hasattr(v, "shape") and v.shape == model_caption_state[k].shape
        }
        caption_mode = "none"
        if filtered_caption_state:
            caption_head.load_state_dict(filtered_caption_state, strict=False)
            caption_mode = "full" if len(filtered_caption_state) == len(model_caption_state) else "partial"
    except Exception:
        return fusion, caption_head, False, str(path), "error"

    loaded = fusion_mode != "none" or caption_mode != "none"
    if fusion_mode == "full" and caption_mode == "full":
        mode = "full"
    elif loaded:
        mode = "partial"
    else:
        mode = "none"
    return fusion, caption_head, loaded, str(path), mode


def _load_safety_head(
    cfg: MiniVisionConfig,
    checkpoint_path: Optional[str],
) -> tuple[Optional[SafetyHead], Optional[float]]:
    """Load a trained SafetyHead when available.

    Returning None is intentional: an untrained randomly initialized head is worse
    than no neural signal because it can override the rule/OCR scores.
    """
    if not checkpoint_path:
        return None, None

    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.exists():
        return None, None

    try:
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        decision_threshold = None
        if isinstance(checkpoint, dict) and checkpoint.get("decision_threshold") is not None:
            decision_threshold = float(checkpoint["decision_threshold"])
        num_risk_classes = 4
        classifier_weight = state_dict.get("risk_classifier.weight")
        if classifier_weight is not None and hasattr(classifier_weight, "shape") and len(classifier_weight.shape) >= 1:
            num_risk_classes = int(classifier_weight.shape[0])
        safety_head = SafetyHead(
            hidden_dim=cfg.fusion_hidden_dim,
            num_risk_classes=num_risk_classes,
        ).to(cfg.device)
        safety_head.load_state_dict(state_dict, strict=True)
        if decision_threshold is not None:
            setattr(safety_head, "decision_threshold", decision_threshold)
    except Exception:
        return None, None

    safety_head.eval()
    return safety_head, decision_threshold


def _compute_fused(model: MiniVisionHandle, image: Image.Image, text_prompt: str) -> torch.Tensor:
    with torch.no_grad():
        visual_tokens, _ = model.vision.encode_image(image.convert("RGB"))
        text_tokens, _ = model.text.encode_text_tokens(
            text_prompt,
            max_length=model.config.max_text_len,
        )
        return model.fusion(visual_tokens, text_tokens)


def _clean_ocr_text(ocr_text: Optional[str], max_tokens: int = 14) -> str:
    if not ocr_text:
        return ""

    arabic_digit_map = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    text = ocr_text.translate(arabic_digit_map)
    replacements = {
        "أبوظبي": "Abu Dhabi",
        "ابوظبي": "Abu Dhabi",
        "دبي": "Dubai",
        "الشارقة": "Sharjah",
        "مخرج": "Exit",
        "شارع": "Street",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    kept: list[str] = []
    seen: set[str] = set()
    for raw_token in text.split():
        token = raw_token.strip(".,;:!?()[]{}<>|/\\\"'`~")
        if re.search(r"[\u0600-\u06FF]", token):
            continue
        if len(token) < 2 or not any(ch.isalnum() for ch in token):
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(token)
        if len(kept) >= max_tokens:
            break
    return " ".join(kept)


def _inject_ocr(phrase: str, ocr_text: Optional[str]) -> str:
    cleaned = _clean_ocr_text(ocr_text)
    if not cleaned:
        return phrase
    return f"{phrase} | visible text: {cleaned}"


def _normalize_ocr_to_english(ocr_text: Optional[str], max_tokens: int = 16) -> str:
    """Convert OCR output to an English-only, demo-friendly token string."""
    if not ocr_text:
        return ""

    text = ocr_text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    phrase_map = {
        "أبوظبي": "Abu Dhabi",
        "ابوظبي": "Abu Dhabi",
        "دبي": "Dubai",
        "الشارقة": "Sharjah",
        "النهدة": "Al Nahda",
        "جبل علي": "Jebel Ali",
        "الخان": "Al Khan",
        "رأس الخور": "Ras Al Khor",
        "مخرج": "Exit",
        "جنوب": "South",
        "شمال": "North",
        "شرق": "East",
        "غرب": "West",
        "شارع": "Street",
        "طريق": "Road",
    }
    for src, dst in phrase_map.items():
        text = text.replace(src, dst)
    text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", " ", text)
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

    tokens: list[str] = []
    seen: set[str] = set()
    for raw in text.split():
        token = raw.strip(".,;:!?()[]{}<>|/\\\"'`~")
        if not token:
            continue
        if re.search(r"[\u0600-\u06FF]", token):
            continue
        if not any(ch.isalnum() for ch in token):
            continue
        token = re.sub(r"[^A-Za-z0-9]+", "", token)
        if len(token) < 2:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        tokens.append(token)
        if len(tokens) >= max_tokens:
            break
    return " ".join(tokens)


def _to_concise_ocr(ocr_text: Optional[str], max_tokens: int = 10) -> str:
    """Keep OCR terms that are useful for UAE traffic caption grounding."""
    cleaned = _normalize_ocr_to_english(ocr_text, max_tokens=24)
    if not cleaned:
        return ""

    entities = _extract_location_entities(cleaned)
    prioritized: list[str] = []
    seen_prioritized: set[str] = set()
    for route in entities["routes"]:
        key = route.lower()
        if key not in seen_prioritized:
            seen_prioritized.add(key)
            prioritized.append(route.upper())
    for place in entities["destinations"]:
        for part in place.split():
            key = part.lower()
            if key not in seen_prioritized:
                seen_prioritized.add(key)
                prioritized.append(part.title())
    if entities["directions"]:
        direction = entities["directions"][0]
        key = direction.lower()
        if key not in seen_prioritized:
            seen_prioritized.add(key)
            prioritized.append(direction.title())
    if entities["exit_no"]:
        exit_token = f"Exit {entities['exit_no']}"
        key = exit_token.lower()
        if key not in seen_prioritized:
            seen_prioritized.add(key)
            prioritized.append(exit_token)

    whitelist = {
        "dubai", "sharjah", "ajman", "jebel", "ali", "ras", "khor",
        "e11", "e311", "e44", "e66", "d54", "d75", "exit", "north", "south", "east", "west",
        "road", "airport", "mall", "city", "center", "centre", "mirdif", "zayed",
        "hatta", "zaabeel", "nahda", "khan", "deira", "rashidiya", "qusais", "awir",
        "industrial", "areas", "port",
    }
    has_core_entities = bool(entities["routes"] or entities["destinations"])
    generic_noise = {"road", "north", "south", "east", "west", "exit"}
    kept: list[str] = prioritized[:]
    seen: set[str] = set()
    for token in kept:
        seen.add(re.sub(r"[^a-z0-9]", "", token.lower()))
    for token in cleaned.split():
        normalized = re.sub(r"[^a-z0-9]", "", token.lower())
        if not normalized:
            continue
        is_route_code = bool(re.fullmatch(r"[ed]\d{2,3}", normalized))
        if not (normalized in whitelist or is_route_code):
            continue
        if has_core_entities and normalized in generic_noise:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        kept.append(token)
        if len(kept) >= max_tokens:
            break
    return " ".join(kept)


def _extract_location_entities(ocr_text: Optional[str]) -> Dict[str, Any]:
    """Extract route and destination entities from OCR text."""
    cleaned = _normalize_ocr_to_english(ocr_text, max_tokens=36)
    if not cleaned:
        return {
            "cleaned": "",
            "routes": [],
            "destinations": [],
            "directions": [],
            "exit_no": "",
        }

    lowered = cleaned.lower()
    route_matches = re.findall(r"\b([EDM]\d{2,3})\b", cleaned, flags=re.IGNORECASE)
    routes: list[str] = []
    for route in route_matches:
        route_upper = route.upper()
        if route_upper not in routes:
            routes.append(route_upper)

    destination_patterns = [
        ("ras al khor", "Ras Al Khor"),
        ("abu dhabi", "Abu Dhabi"),
        ("sharjah", "Sharjah"),
        ("dubai", "Dubai"),
        ("international city", "International City"),
        ("sheikh zayed rd", "Sheikh Zayed Road"),
        ("sheikh zayed road", "Sheikh Zayed Road"),
        ("bin zayed rd", "Bin Zayed Road"),
        ("bin zayed road", "Bin Zayed Road"),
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
        ("al nahda", "Al Nahda"),
        ("zaabeel", "Zaabeel"),
        ("hatta", "Hatta"),
        ("airport", "Airport"),
    ]
    destinations: list[str] = []
    for pattern, canonical in destination_patterns:
        if pattern in lowered and canonical not in destinations:
            destinations.append(canonical)
    token_set = set(re.findall(r"[a-z0-9]+", lowered))
    has_road_marker = bool(token_set.intersection({"rd", "road", "st", "street"}))
    has_mohammed = any(token.startswith("moham") for token in token_set)
    has_khor_variant = any(token.startswith(("khor", "khur", "kiur")) for token in token_set)

    if "abu" in token_set and "dhabi" in token_set and "Abu Dhabi" not in destinations:
        destinations.append("Abu Dhabi")
    if "ras" in token_set and ("khor" in token_set or has_khor_variant) and "Ras Al Khor" not in destinations:
        destinations.append("Ras Al Khor")
    if "al" in token_set and ("khor" in token_set or has_khor_variant) and "Al Khor" not in destinations:
        destinations.append("Al Khor")
    if "nadd" in token_set and "hessa" in token_set and "Nadd Hessa" not in destinations:
        destinations.append("Nadd Hessa")
    if "al" in token_set and "ain" in token_set and "Al Ain" not in destinations:
        destinations.append("Al Ain")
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
    if "311" in token_set and "E311" not in routes and (destinations or has_road_marker):
        routes.append("E311")

    directions: list[str] = []
    for direction in ("north", "south", "east", "west"):
        if re.search(rf"\b{direction}\b", lowered):
            directions.append(direction.title())

    exit_match = re.search(r"\bexit\s*([0-9]{1,3}[a-z]?)\b", lowered, flags=re.IGNORECASE)
    exit_no = exit_match.group(1).upper() if exit_match else ""

    return {
        "cleaned": cleaned,
        "routes": routes,
        "destinations": destinations,
        "directions": directions,
        "exit_no": exit_no,
    }


def _extract_lane_instruction(cleaned_ocr_text: str) -> str:
    lowered = cleaned_ocr_text.lower()
    instruction_patterns = [
        (r"\bkeep\s+right\b", "Keep right"),
        (r"\bkeep\s+left\b", "Keep left"),
        (r"\bright\s+lane\b", "Use the right lane"),
        (r"\bleft\s+lane\b", "Use the left lane"),
        (r"\bexit\s+[0-9]{1,3}[a-z]?\b", "Prepare for the marked exit"),
        (r"\bexit\b", "Prepare for the exit direction"),
        (r"\bramp\b", "Prepare for ramp access"),
        (r"\bmerge\b", "Prepare to merge"),
        (r"\bahead\b", "Continue ahead"),
    ]
    for pattern, label in instruction_patterns:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            return label
    return ""


def _build_route_context(
    route: str,
    destinations: list[str],
    direction: str,
    exit_no: str,
    lane_instruction: str,
) -> str:
    route_part = f" on {route}" if route else ""
    destination_part = f" toward {', '.join(destinations[:2])}" if destinations else ""
    direction_part = f" heading {direction}" if direction else ""
    exit_part = f" near Exit {exit_no}" if exit_no else ""
    instruction_part = f" {lane_instruction.lower()}." if lane_instruction else "."
    if route_part or destination_part or direction_part or exit_part:
        return f"Vehicle is approaching signage{route_part}{destination_part}{direction_part}{exit_part}.{instruction_part}".replace("..", ".")
    return "No reliable route-sign context could be extracted from the OCR text."


def understand_route_sign(ocr_text: Optional[str]) -> Dict[str, Any]:
    """Convert road-sign OCR into structured, explainable navigation context."""
    entities = _extract_location_entities(ocr_text)
    cleaned = str(entities["cleaned"])
    route = str(entities["routes"][0]) if entities["routes"] else ""
    destinations = [str(destination) for destination in entities["destinations"]]
    direction = str(entities["directions"][0]) if entities["directions"] else ""
    exit_no = str(entities["exit_no"])
    lane_instruction = _extract_lane_instruction(cleaned)
    context = _build_route_context(
        route=route,
        destinations=destinations,
        direction=direction,
        exit_no=exit_no,
        lane_instruction=lane_instruction,
    )
    evidence_count = sum(
        [
            bool(route),
            bool(destinations),
            bool(direction),
            bool(exit_no),
            bool(lane_instruction),
        ]
    )
    confidence = min(0.95, 0.2 + (0.16 * evidence_count)) if cleaned else 0.0
    return {
        "detected_route": route,
        "destinations": destinations,
        "direction": direction,
        "exit_or_lane_instruction": lane_instruction or (f"Exit {exit_no}" if exit_no else ""),
        "exit": exit_no,
        "concise_driving_context": context,
        "confidence": confidence,
        "normalized_ocr": cleaned,
        "evidence": {
            "routes": entities["routes"],
            "destinations": destinations,
            "directions": entities["directions"],
            "exit_no": exit_no,
            "lane_instruction": lane_instruction,
        },
    }


def _summarize_ocr_for_safety(ocr_text: Optional[str], max_tokens: int = 16) -> str:
    """Return a concise OCR summary for safety scoring/reporting."""
    entities = _extract_location_entities(ocr_text)
    concise = _to_concise_ocr(ocr_text, max_tokens=max_tokens)
    if concise and (entities["routes"] or entities["destinations"] or len(concise.split()) >= 3):
        return concise
    parts: list[str] = []
    parts.extend(entities["routes"])
    parts.extend(entities["destinations"][:2])
    if parts:
        parts.extend(entities["directions"][:1])
        if entities["exit_no"]:
            parts.append(f"Exit {entities['exit_no']}")
    return " ".join(parts[:max_tokens]).strip()


def _sanitize_caption_output(text: str) -> str:
    cleaned = re.sub(r"[\u0600-\u06FF]+", " ", text or "")
    cleaned = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", " ", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9.,:;!?'\"()| -]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "Traffic scene."
    if not cleaned.endswith("."):
        cleaned += "."
    return cleaned


def _is_generic_caption(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    generic_prefixes = (
        "scene with",
        "a scene",
        "traffic scene",
        "road scene",
    )
    return low.startswith(generic_prefixes)


def _extract_sign_tokens(ocr_text: Optional[str], max_tokens: int = 2) -> list[str]:
    entities = _extract_location_entities(ocr_text)
    out: list[str] = []
    for route in entities["routes"]:
        out.append(route.upper())
        if len(out) >= max_tokens:
            return out
    for destination in entities["destinations"]:
        out.append(destination)
        if len(out) >= max_tokens:
            return out
    concise = _to_concise_ocr(ocr_text, max_tokens=12)
    fallback_text = concise or _normalize_ocr_to_english(ocr_text, max_tokens=20)
    if not fallback_text:
        return out
    stop = {"street", "road", "north", "south", "east", "west", "exit"}
    seen: set[str] = {item.lower() for item in out}
    for token in fallback_text.split():
        normalized = re.sub(r"[^A-Za-z0-9]", "", token)
        if len(normalized) < 3:
            continue
        low = normalized.lower()
        if any(ch.isdigit() for ch in low):
            continue
        if low in {"km", "kmh", "kifh", "am", "pm"}:
            continue
        if low in stop or low in seen:
            continue
        seen.add(low)
        out.append(normalized.title())
        if len(out) >= max_tokens:
            break
    return out


def _rewrite_caption_rule(base_caption: str, ocr_text: Optional[str]) -> str:
    base = _strip_generic_caption_noise(base_caption)
    base_out = _sanitize_caption_output(base if base else "a road scene").rstrip(".")
    entities = _extract_location_entities(ocr_text)
    route = entities["routes"][0] if entities["routes"] else ""
    destinations = entities["destinations"][:2]

    base_low = base_out.lower()
    if "near signs for" in base_low or "towards " in base_low:
        subject = "A car"
    elif any(word in base_low for word in ("car", "vehicle", "truck", "bus", "van")):
        subject = base_out
    elif "traffic" in base_low:
        subject = "A car in traffic"
    else:
        subject = "A car"

    route_phrase = ""
    if route and destinations:
        route_phrase = f"on {route} towards {', '.join(destinations)}"
    elif route:
        route_phrase = f"on {route}"
    elif destinations:
        route_phrase = f"towards {', '.join(destinations)}"

    if route_phrase:
        return _sanitize_caption_output(f"{subject} {route_phrase}")

    sign_tokens = _extract_sign_tokens(ocr_text, max_tokens=2)
    if sign_tokens:
        return _sanitize_caption_output(f"{subject} near signs for {', '.join(sign_tokens)}")

    return _sanitize_caption_output(f"{base_out}.")


def _rewrite_caption_ollama(base_caption: str, ocr_text: Optional[str], model_name: Optional[str]) -> str:
    if not shutil.which("ollama"):
        raise RuntimeError("ollama executable not found")
    concise = _to_concise_ocr(ocr_text, max_tokens=8)
    model = (model_name or "llama3.2:3b").strip()
    if model.lower() == "llama3.2:b":
        model = "llama3.2:3b"
    prompt = (
        "Rewrite this caption in one short English sentence for a UAE traffic scene. "
        "Only use OCR tokens that are provided. Do not invent locations.\n"
        f"Base caption: {base_caption}\n"
        f"OCR tokens: {concise if concise else 'none'}\n"
        "Output only the rewritten caption."
    )
    result = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
        timeout=12,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ollama run failed")
    return _sanitize_caption_output(result.stdout)


def _enforce_ocr_grounding(text: str, ocr_text: Optional[str]) -> str:
    concise = _to_concise_ocr(ocr_text, max_tokens=8)
    if not concise:
        return _sanitize_caption_output(text)
    lower_text = text.lower()
    present = any(tok.lower() in lower_text for tok in concise.split())
    if present:
        return _sanitize_caption_output(text)
    return _sanitize_caption_output(f"{text.rstrip('.')} Visible sign text: {concise}")


def _rewrite_caption(
    base_caption: str,
    ocr_text: Optional[str],
    provider: str = "none",
    model_name: Optional[str] = None,
    strict_grounding: bool = True,
) -> str:
    rewritten, _ = _rewrite_caption_with_debug(
        base_caption=base_caption,
        ocr_text=ocr_text,
        provider=provider,
        model_name=model_name,
        strict_grounding=strict_grounding,
    )
    return rewritten


def _rewrite_caption_with_debug(
    base_caption: str,
    ocr_text: Optional[str],
    provider: str = "none",
    model_name: Optional[str] = None,
    strict_grounding: bool = True,
) -> tuple[str, Dict[str, Any]]:
    provider_key = (provider or "none").strip().lower()
    debug: Dict[str, Any] = {
        "requested_provider": provider_key,
        "rewriter_used": provider_key,
        "fallback_used": False,
        "fallback_reason": "",
        "strict_grounding": bool(strict_grounding),
    }
    if provider_key == "none":
        return _sanitize_caption_output(base_caption), debug
    if provider_key == "rule":
        return _rewrite_caption_rule(base_caption, ocr_text), debug
    if provider_key == "ollama":
        # Without grounded OCR tokens, avoid free-form rewrites that can invent
        # hazards such as "traffic congestion" from a normal road frame.
        entities = _extract_location_entities(ocr_text)
        if not entities["routes"] and not entities["destinations"]:
            debug["rewriter_used"] = "rule"
            debug["fallback_used"] = True
            debug["fallback_reason"] = "no_structured_grounding"
            return _rewrite_caption_rule(base_caption, ocr_text), debug
        try:
            rewritten = _rewrite_caption_ollama(base_caption, ocr_text, model_name)
        except Exception:
            rewritten = _rewrite_caption_rule(base_caption, ocr_text)
            debug["rewriter_used"] = "rule"
            debug["fallback_used"] = True
            debug["fallback_reason"] = "ollama_error_or_unavailable"
        if strict_grounding:
            return _enforce_ocr_grounding(rewritten, ocr_text), debug
        return _sanitize_caption_output(rewritten), debug

    debug["rewriter_used"] = "none"
    debug["fallback_used"] = True
    debug["fallback_reason"] = "unknown_provider"
    return _sanitize_caption_output(base_caption), debug


def _apply_caption_guard(
    base_caption: str,
    rewritten_caption: str,
    visual_context: Dict[str, Any],
) -> tuple[str, Optional[str]]:
    """Block obvious rewrite hallucinations that are unsupported by vision cues."""
    base_lower = (base_caption or "").lower()
    out_lower = (rewritten_caption or "").lower()
    risk_terms = [
        "traffic congestion",
        "congestion",
        "traffic jam",
        "crash",
        "collision",
        "accident",
        "blocked",
        "obstruction",
    ]
    vehicle_count = int(visual_context.get("vehicle_count", 1) or 1)

    for term in risk_terms:
        introduced = term in out_lower and term not in base_lower
        # Allow congestion claims only when traffic estimate is very high.
        if term in {"traffic congestion", "congestion", "traffic jam"}:
            if introduced and vehicle_count < 6:
                return _sanitize_caption_output(base_caption), "hallucinated_congestion"
        elif introduced:
            return _sanitize_caption_output(base_caption), "hallucinated_risk_term"

    return _sanitize_caption_output(rewritten_caption), None


def _caption_with_debug(
    model: MiniVisionHandle,
    image: Image.Image,
    ocr_text: Optional[str] = None,
    auto_extract_ocr: bool = False,
    ocr_caption_style: str = "concise",
    rewriter_provider: str = "none",
    rewriter_model: Optional[str] = None,
    strict_grounding: bool = True,
) -> Dict[str, Any]:
    effective_ocr = ocr_text
    if auto_extract_ocr and not _clean_ocr_text(effective_ocr):
        extracted = _extract_ocr_text(image)
        effective_ocr = extracted or effective_ocr
    if ocr_caption_style == "concise":
        effective_ocr = _to_concise_ocr(effective_ocr)
    else:
        effective_ocr = _clean_ocr_text(effective_ocr, max_tokens=20)

    fused = _compute_fused(model, image, text_prompt="describe this image")
    visual_context = _infer_visual_safety_context(image)
    base_caption: Optional[str] = None

    # Use text generation only when a real text model is loaded; when it's in
    # fallback mode, phrase-head captions are usually better.
    if hasattr(model.text, "generate_caption") and not bool(getattr(model.text, "is_fallback", False)):
        generated = model.text.generate_caption(
            visual_features=fused,
            ocr_text=effective_ocr,
            vocab=model.config.caption_vocab,
        )
        if generated and not _is_generic_caption(generated):
            base_caption = _sanitize_caption_output(generated)

    if base_caption is None:
        with torch.no_grad():
            logits = model.caption_head(fused)
        idx = int(torch.argmax(logits, dim=-1).item()) % len(model.config.caption_vocab)
        phrase = model.config.caption_vocab[idx]
        base_caption = _sanitize_caption_output(phrase)

    if _is_generic_caption(base_caption):
        composed = _compose_grounded_caption(
            base_caption,
            visual_context["caption_hints"],
            effective_ocr,
        )
    else:
        composed = _sanitize_caption_output(base_caption)

    rewritten, rewrite_debug = _rewrite_caption_with_debug(
        composed,
        effective_ocr,
        provider=rewriter_provider,
        model_name=rewriter_model,
        strict_grounding=strict_grounding,
    )
    guarded, guard_reason = _apply_caption_guard(composed, rewritten, visual_context)
    if guard_reason:
        rewrite_debug["rewriter_used"] = "rule"
        rewrite_debug["fallback_used"] = True
        rewrite_debug["fallback_reason"] = guard_reason
    return {
        "caption": guarded,
        "ocr_text_used": effective_ocr or "",
        "rewrite_debug": rewrite_debug,
    }


def _extract_ocr_text(image: Image.Image) -> str:
    """Best-effort OCR extraction for demo grounding.

    This stays optional and dependency-tolerant:
    - tries EasyOCR first
    - then pytesseract if available
    - otherwise returns an empty string
    """
    rgb = image.convert("RGB")
    ocr_budget_seconds = float(os.getenv("MINIVISION_OCR_BUDGET_SECONDS", "20"))
    per_call_timeout_seconds = float(os.getenv("MINIVISION_OCR_CALL_TIMEOUT_SECONDS", "1.2"))
    deadline = time.monotonic() + max(1.0, ocr_budget_seconds)

    def build_ocr_views(source: Image.Image) -> list[Image.Image]:
        base_w, base_h = source.size
        views: list[Image.Image] = [
            source,
            source.resize((max(2, base_w * 2), max(2, base_h * 2)), Image.Resampling.BICUBIC),
        ]
        top_half = source.crop((0, 0, base_w, max(1, base_h // 2)))
        views.append(top_half.resize((max(2, base_w * 2), max(2, base_h)), Image.Resampling.BICUBIC))
        sign_crop = source.crop((int(base_w * 0.18), 0, base_w, max(1, int(base_h * 0.55))))
        views.append(
            sign_crop.resize(
                (max(2, int(sign_crop.size[0] * 2)), max(2, int(sign_crop.size[1] * 2))),
                Image.Resampling.BICUBIC,
            )
        )
        right_sign_crop = source.crop((int(base_w * 0.55), int(base_h * 0.12), base_w, int(base_h * 0.7)))
        views.append(
            right_sign_crop.resize(
                (max(2, int(right_sign_crop.size[0] * 3)), max(2, int(right_sign_crop.size[1] * 3))),
                Image.Resampling.BICUBIC,
            )
        )
        center_crop = source.crop((int(base_w * 0.15), int(base_h * 0.25), int(base_w * 0.85), int(base_h * 0.82)))
        views.append(
            center_crop.resize(
                (max(2, int(center_crop.size[0] * 2)), max(2, int(center_crop.size[1] * 2))),
                Image.Resampling.BICUBIC,
            )
        )

        # Keep OCR fast in interactive demo mode: one light enhancement per view.
        processed: list[Image.Image] = []
        for view in views:
            processed.append(view)
            processed.append(view.convert("L").filter(ImageFilter.SHARPEN))
        return processed[:6]

    # Multi-view OCR improves distant signboard readability in dashcam images.
    views = build_ocr_views(rgb)

    def has_time_left() -> bool:
        return time.monotonic() < deadline

    def call_timeout() -> float:
        remaining = deadline - time.monotonic()
        return max(0.1, min(per_call_timeout_seconds, remaining))

    def score_candidate(raw_text: str) -> tuple[int, int, int]:
        entities = _extract_location_entities(raw_text)
        entity_hits = len(entities["routes"]) + len(entities["destinations"]) + len(entities["directions"])
        if entities["exit_no"]:
            entity_hits += 1
        concise = _to_concise_ocr(raw_text, max_tokens=10)
        concise_hits = len(concise.split()) if concise else 0
        cleaned = _normalize_ocr_to_english(raw_text, max_tokens=20)
        cleaned_tokens = cleaned.split()
        alpha_tokens = sum(1 for tok in cleaned_tokens if re.search(r"[A-Za-z]", tok))
        numeric_tokens = sum(1 for tok in cleaned_tokens if tok.isdigit())
        quality = alpha_tokens - numeric_tokens
        return entity_hits, concise_hits, quality

    # Prefer Tesseract first because EasyOCR can fail on pyenv builds missing _lzma.
    try:
        import pytesseract

        best = ""
        best_score = (-1, -1, -999)
        languages = ["eng", "eng+ara"]
        configs = ["--oem 3 --psm 6", "--oem 3 --psm 11"]
        for view in views:
            if not has_time_left():
                break
            for lang in languages:
                if not has_time_left():
                    break
                for cfg in configs:
                    if not has_time_left():
                        break
                    raw_text = pytesseract.image_to_string(
                        view,
                        lang=lang,
                        config=cfg,
                        timeout=call_timeout(),
                    )
                    score = score_candidate(raw_text)
                    cleaned = _to_concise_ocr(raw_text, max_tokens=16) or _normalize_ocr_to_english(raw_text, max_tokens=20)
                    if score > best_score:
                        best_score = score
                        best = cleaned
                    if best and best_score[0] >= 2 and best_score[1] >= 2:
                        return best
        if best and (best_score[0] > 0 or best_score[1] >= 2):
            return best
    except Exception:
        pass

    if shutil.which("tesseract"):
        best = ""
        best_score = (-1, -1, -999)
        languages = ["eng", "eng+ara"]
        configs = ["--oem 3 --psm 6", "--oem 3 --psm 11"]
        try:
            with tempfile.TemporaryDirectory(prefix="minivision-ocr-") as temp_dir:
                temp_path = Path(temp_dir)
                for index, view in enumerate(views):
                    if not has_time_left():
                        break
                    image_path = temp_path / f"view_{index}.png"
                    output_base = temp_path / f"out_{index}"
                    view.save(image_path)
                    for lang in languages:
                        if not has_time_left():
                            break
                        for cfg in configs:
                            if not has_time_left():
                                break
                            command = [
                                "tesseract",
                                str(image_path),
                                str(output_base),
                                "-l",
                                lang,
                                *cfg.split(),
                            ]
                            result = subprocess.run(
                                command,
                                capture_output=True,
                                text=True,
                                timeout=call_timeout(),
                            )
                            if result.returncode != 0:
                                continue
                            txt_path = output_base.with_suffix(".txt")
                            if not txt_path.exists():
                                continue
                            raw_text = txt_path.read_text(encoding="utf-8", errors="ignore")
                            score = score_candidate(raw_text)
                            cleaned = _to_concise_ocr(raw_text, max_tokens=16) or _normalize_ocr_to_english(raw_text, max_tokens=20)
                            if score > best_score:
                                best_score = score
                                best = cleaned
                            if best and best_score[0] >= 2 and best_score[1] >= 2:
                                return best
            if best and (best_score[0] > 0 or best_score[1] >= 2):
                return best
        except Exception:
            pass

    try:
        import numpy as np
        import easyocr

        if not has_time_left():
            return ""
        reader = easyocr.Reader(["en", "ar"], gpu=False, verbose=False)
        best = ""
        best_score = (-1, -1, -999)
        for view in views:
            if not has_time_left():
                break
            results = reader.readtext(np.array(view), detail=0, paragraph=False)
            raw_text = " ".join(str(item).strip() for item in results if str(item).strip())
            score = score_candidate(raw_text)
            cleaned = _to_concise_ocr(raw_text, max_tokens=16) or _normalize_ocr_to_english(raw_text, max_tokens=20)
            if score > best_score:
                best_score = score
                best = cleaned
        if best and (best_score[0] > 0 or best_score[1] >= 2):
            return best
    except Exception:
        pass

    return ""


def _strip_generic_caption_noise(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    cleaned = re.sub(r"(?i)\b(minivision sees|scene with:|a scene with visual content)\b[: ]*", "", cleaned).strip()
    cleaned = cleaned.strip(" .")
    return cleaned


def _compose_grounded_caption(
    base_caption: str,
    visual_hints: str,
    ocr_text: Optional[str],
) -> str:
    """Turn a weak base caption into something more demo-credible."""
    base = _strip_generic_caption_noise(base_caption)
    parts: list[str] = []

    if base:
        parts.append(base[0].upper() + base[1:] if len(base) > 1 else base.upper())

    if visual_hints:
        hint_phrase = visual_hints.replace(", ", ", ")
        if not parts or hint_phrase.lower() not in parts[0].lower():
            parts.append(f"Visible safety cues include {hint_phrase}")

    cleaned_ocr = _clean_ocr_text(ocr_text, max_tokens=12)
    if cleaned_ocr:
        parts.append(f"Visible text: {cleaned_ocr}")

    if not parts:
        return "Traffic scene."

    sentence = ". ".join(part.rstrip(".") for part in parts if part).strip()
    if not sentence.endswith("."):
        sentence += "."
    return sentence


def caption(
    model: MiniVisionHandle,
    image: Image.Image,
    ocr_text: Optional[str] = None,
    auto_extract_ocr: bool = False,
    ocr_caption_style: str = "concise",
    rewriter_provider: str = "none",
    rewriter_model: Optional[str] = None,
    strict_grounding: bool = True,
) -> str:
    """Generate a short image caption, using OCR text when available."""
    return _caption_with_debug(
        model=model,
        image=image,
        ocr_text=ocr_text,
        auto_extract_ocr=auto_extract_ocr,
        ocr_caption_style=ocr_caption_style,
        rewriter_provider=rewriter_provider,
        rewriter_model=rewriter_model,
        strict_grounding=strict_grounding,
    )["caption"]


def caption_with_debug(
    model: MiniVisionHandle,
    image: Image.Image,
    ocr_text: Optional[str] = None,
    auto_extract_ocr: bool = False,
    ocr_caption_style: str = "concise",
    rewriter_provider: str = "none",
    rewriter_model: Optional[str] = None,
    strict_grounding: bool = True,
) -> Dict[str, Any]:
    """Generate caption and expose rewrite/ocr debug metadata for the UI."""
    return _caption_with_debug(
        model=model,
        image=image,
        ocr_text=ocr_text,
        auto_extract_ocr=auto_extract_ocr,
        ocr_caption_style=ocr_caption_style,
        rewriter_provider=rewriter_provider,
        rewriter_model=rewriter_model,
        strict_grounding=strict_grounding,
    )


def vqa(model: MiniVisionHandle, image: Image.Image, question: str) -> str:
    """Answer a simple visual question using the lightweight caption head."""
    prompt = question.strip() or "what is in this image"
    fused = _compute_fused(model, image, text_prompt=prompt)
    with torch.no_grad():
        logits = model.caption_head(fused)
    idx = int(torch.argmax(logits, dim=-1).item())
    label = model.config.vqa_labels[idx % len(model.config.vqa_labels)]
    return f"Q: {prompt} -> A: {label}."


def explain(
    model: MiniVisionHandle,
    image: Image.Image,
    question: str,
    ocr_text: Optional[str] = None,
    ocr_caption_style: str = "concise",
    rewriter_provider: str = "none",
    rewriter_model: Optional[str] = None,
    strict_grounding: bool = True,
) -> str:
    """Generate a compact explanation from the caption and VQA outputs."""
    question = question.strip() or "what is happening"
    cap = caption(
        model,
        image,
        ocr_text=ocr_text,
        auto_extract_ocr=not bool(_clean_ocr_text(ocr_text)),
        ocr_caption_style=ocr_caption_style,
        rewriter_provider=rewriter_provider,
        rewriter_model=rewriter_model,
        strict_grounding=strict_grounding,
    )
    ans = vqa(model, image, question)
    explanation = f"{cap} {ans}"
    if ocr_text and ocr_text.strip():
        explanation += f" Visible text in the scene: {_clean_ocr_text(ocr_text)}."
    return explanation


def analyze_emotion(model: MiniVisionHandle, image: Image.Image) -> Dict[str, float]:
    """Analyze emotion in an image or scene."""
    fused = _compute_fused(model, image, text_prompt="infer emotion")
    with torch.no_grad():
        logits = model.emotion_head(fused)
    return logits_to_emotion_probs(logits)


def predict_accident_risk(
    model: MiniVisionHandle,
    image: Image.Image,
    caption_text: Optional[str] = None,
    ocr_text: Optional[str] = None,
    location_context: Optional[str] = None,
    vehicle_count: int = 1,
    use_neural: bool = True,
) -> Dict[str, Any]:
    """Predict accident risk and safety level for a traffic scene."""
    visual_context = _infer_visual_safety_context(image)
    effective_ocr = ocr_text
    if not _clean_ocr_text(effective_ocr):
        extracted = _extract_ocr_text(image)
        effective_ocr = extracted or effective_ocr
    effective_ocr = _summarize_ocr_for_safety(effective_ocr, max_tokens=16)

    if caption_text is None:
        cap_result = _caption_with_debug(
            model=model,
            image=image,
            ocr_text=effective_ocr,
            auto_extract_ocr=False,
            ocr_caption_style="concise",
            rewriter_provider="rule",
            strict_grounding=True,
        )
        caption_text = cap_result.get("caption", "Traffic scene.")
    else:
        caption_text = _compose_grounded_caption(caption_text, visual_context["caption_hints"], effective_ocr)

    # Feed only high-risk visual cues into safety scoring. This keeps crash-like
    # evidence (collision/damage/obstruction) while avoiding noise from generic
    # traffic-flow hints.
    raw_hints = [h.strip() for h in (visual_context.get("caption_hints") or "").split(",") if h.strip()]
    critical_hint_terms = ("collision", "damage", "debris", "obstruction", "blocked", "hazard", "stopped")
    safety_hints = [h for h in raw_hints if any(term in h.lower() for term in critical_hint_terms)]
    if safety_hints:
        caption_text = f"{caption_text}. Visual safety cues: {', '.join(safety_hints)}."
    if location_context is None:
        location_context = visual_context["location_context"]
    if vehicle_count <= 1 and visual_context["vehicle_count"] > 1:
        vehicle_count = visual_context["vehicle_count"]

    safety_head = model.safety_head if use_neural else None
    fused = None
    if safety_head is not None:
        fused = _compute_fused(model, image, text_prompt="assess traffic safety")

    predictor = AccidentPredictor(use_neural=safety_head is not None, safety_head=safety_head)
    prediction = predictor.predict(
        caption=caption_text,
        ocr_text=effective_ocr,
        fused_representation=fused,
        location_context=location_context,
        vehicle_count=vehicle_count,
    )
    prediction["caption_used"] = caption_text
    prediction["ocr_text_used"] = effective_ocr or ""
    prediction["visual_context"] = visual_context
    prediction["location_context_used"] = location_context
    prediction["vehicle_count_used"] = vehicle_count
    prediction["safety_decision_threshold"] = model.safety_decision_threshold
    return prediction


def _infer_visual_safety_context(image: Image.Image) -> Dict[str, Any]:
    """Infer lightweight safety cues directly from the image.

    This is deliberately simple and dependency-free. It gives the rule scorer
    obvious visual evidence when the captioning model misses a crash scene.
    """
    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    gray = rgb.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)

    road_crop = gray.crop((34, 78, 190, 206))
    road_edges = edges.crop((34, 78, 190, 206))
    center_crop = gray.crop((56, 94, 168, 198))
    center_edges = edges.crop((56, 94, 168, 198))
    horizon_crop = gray.crop((0, 70, 224, 145))

    road_dark = _dark_ratio(road_crop, threshold=65)
    center_dark = _dark_ratio(center_crop, threshold=70)
    center_edge = _mean_brightness(center_edges) / 255.0
    road_edge = _mean_brightness(road_edges) / 255.0
    road_contrast = ImageStat.Stat(road_crop).stddev[0] / 255.0
    horizon_edge = _mean_brightness(edges.crop((0, 58, 224, 142))) / 255.0

    hints: list[str] = []

    # Crumpled vehicle fronts, scattered debris, and stopped vehicles usually
    # produce a dark, high-contrast, high-edge cluster in the lower center.
    damage_detected = False
    if center_dark > 0.18 and center_edge > 0.085 and road_contrast > 0.22:
        hints.append("visible collision damage")
        hints.append("debris")
        hints.append("stopped vehicles")
        damage_detected = True
    elif center_dark > 0.12 and center_edge > 0.11 and road_edge > 0.07:
        hints.append("possible vehicle damage")
        hints.append("road obstruction")
        damage_detected = True

    # Some high-risk highway frames present as bright/glare-heavy scenes where
    # collision detail is not dark but edge density is still very high.
    # This cue is intentionally narrow to avoid flagging ordinary signboard shots.
    if (
        not damage_detected
        and road_dark < 0.06
        and center_edge > 0.085
        and horizon_edge > 0.10
        and road_edge > 0.09
    ):
        hints.append("collision warning")
        hints.append("road hazard")
        damage_detected = True

    # Multiple separated vertical/boxy edge groups near the horizon are a rough
    # traffic-density cue. It only increases the vehicle count when there is
    # damage/obstruction evidence; ordinary multi-car roads should not become
    # risky just because traffic is visible.
    vehicle_count = 1
    if damage_detected and horizon_edge > 0.075:
        vehicle_count = 6
    elif horizon_edge > 0.045:
        vehicle_count = 3

    # Add traffic-flow cues only when no crash-like evidence is present.
    if not damage_detected:
        if horizon_edge > 0.09 and center_dark > 0.18:
            hints.append("heavy traffic")
            vehicle_count = max(vehicle_count, 6)
        elif horizon_edge > 0.05 and center_dark > 0.12:
            hints.append("moderate traffic")
            vehicle_count = max(vehicle_count, 4)

    location_context = "highway" if road_edge > 0.035 else None

    return {
        "caption_hints": ", ".join(dict.fromkeys(hints)),
        "location_context": location_context,
        "vehicle_count": vehicle_count,
        "debug": {
            "road_dark": road_dark,
            "center_dark": center_dark,
            "center_edge": center_edge,
            "road_edge": road_edge,
            "road_contrast": road_contrast,
            "horizon_edge": horizon_edge,
        },
    }


def _dark_ratio(image: Image.Image, threshold: int) -> float:
    pixels = list(image.getdata())
    if not pixels:
        return 0.0
    return sum(1 for value in pixels if value < threshold) / len(pixels)


def _mean_brightness(image: Image.Image) -> float:
    return float(ImageStat.Stat(image).mean[0])
