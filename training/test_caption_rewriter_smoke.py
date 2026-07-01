from __future__ import annotations

import re



def main() -> None:
    base = "a car | signboard_exact: Centre Mirdif Exit 4"
    ocr = "Centre Mirdif Exit 4 City"

    rule = rewrite_caption(base_caption=base, ocr_text=ocr, provider="rule")
    assert "Visible sign text" in rule.text

    assert not re.search(r"[\u0600-\u06FF]", rule.text)
    fallback = rewrite_caption(base_caption=base, ocr_text=ocr, provider="ollama", model_name="non-existent")
    assert fallback.text
    assert fallback.used_fallback is True

    assert "manama" not in fallback.text.lower()
    none_mode = rewrite_caption(base_caption=base, ocr_text=ocr, provider="none")
    assert none_mode.text == base

    normalized = normalize_ocr_to_english("أبوظبي مخرج ٤ دبي")
    assert "Abu Dhabi" in normalized
    assert "Exit" in normalized
    assert "4" in normalized

    print("caption_rewriter smoke test passed")


if __name__ == "__main__":
    main()


