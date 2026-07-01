#!/usr/bin/env python3
"""
End-to-end test: Load model + test caption generation with OCR
"""
import sys
import os
from pathlib import Path
from PIL import Image
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from minivision_core.api import load_minivision, caption
from training.ocr_injection import OCRInjector

print("\n" + "=" * 80)
print("END-TO-END TEST: Model + OCR Caption Generation")
print("=" * 80)

# Load model
print("\n📦 Loading MiniVision model...")
try:
    model = load_minivision()
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

# Create a test image (gray square)
print("\n🖼️  Creating test image...")
test_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
print("✅ Test image created")

# Test caption WITHOUT OCR
print("\n📝 Test 1: Caption WITHOUT OCR")
try:
    result = caption(model, test_img, ocr_text=None)
    print(f"  Result: {result}")
    print("  ✅ Success")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test caption WITH good OCR
print("\n📝 Test 2: Caption WITH good OCR")
good_ocr = "E311 Highway Abu Dhabi Sheikh Zayed Road"
try:
    result = caption(model, test_img, ocr_text=good_ocr, ocr_caption_style="concise")
    print(f"  Input OCR: {good_ocr}")
    print(f"  Result: {result}")
    if "Abu" in result or "E311" in result or "Sheikh" in result:
        print("  ✅ Good! OCR text was incorporated")
    else:
        print("  ⚠️  OCR not in caption (might be filtered as not meaningful for gray image)")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Test caption WITH garbage OCR
print("\n📝 Test 3: Caption WITH garbage OCR (should NOT show random numbers)")
garbage_ocr = "87045 3350 574 517"
try:
    result = caption(model, test_img, ocr_text=garbage_ocr, ocr_caption_style="concise")
    print(f"  Input OCR: {garbage_ocr}")
    print(f"  Result: {result}")
    if "87045" not in result and "3350" not in result and "574" not in result:
        print("  ✅ Perfect! Garbage numbers FILTERED OUT")
    else:
        print("  ❌ Problem: Garbage numbers still in caption!")
except Exception as e:
    print(f"  ❌ Error: {e}")

print("\n" + "=" * 80)
print("✨ End-to-end test complete!")
print("=" * 80 + "\n")

