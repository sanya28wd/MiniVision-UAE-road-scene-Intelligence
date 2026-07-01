#!/usr/bin/env python3
"""
Quick test: Load model and generate captions to verify the full pipeline works
"""
import sys
import os
from pathlib import Path
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from minivision_core.api import load_minivision, caption
from training.ocr_injection import OCRInjector

print("\n" + "=" * 80)
print("FULL PIPELINE TEST: Model + OCR Extraction + Caption Generation")
print("=" * 80)

# Load model
print("\n📦 Loading model...")
model = load_minivision()
ocr_injector = OCRInjector(use_gpu=False)
print("✅ Model loaded")

# Test image
img_path = Path(PROJECT_ROOT) / "data" / "uae_images" / "2024_02_23_232303_00-MP4_000032-941.jpg"
print(f"\n📸 Loading test image: {img_path.name}")
image = Image.open(img_path).convert("RGB")

# Extract OCR
print("\n🔤 Extracting OCR...")
ocr_text = ocr_injector.extract_ocr(image)
print(f"Raw OCR (first 100 chars): {ocr_text[:100]}")

# Generate caption WITHOUT OCR
print("\n📝 Caption WITHOUT OCR (use_ocr=False):")
caption_no_ocr = caption(model, image, ocr_text=None)
print(f"  {caption_no_ocr}")

# Generate caption WITH OCR
print("\n📝 Caption WITH OCR (use_ocr=True, ocr_caption_style='concise'):")
caption_with_ocr = caption(model, image, ocr_text=ocr_text, ocr_caption_style="concise")
print(f"  {caption_with_ocr}")

# Check if OCR was actually injected
print("\n✅ VERIFICATION:")
if " | " in caption_with_ocr and " | " not in caption_no_ocr:
    print("   ✅ OCR WAS INJECTED - Different captions!")
    print(f"   Without OCR: {caption_no_ocr}")
    print(f"   With OCR:    {caption_with_ocr}")
elif " | sign:" in caption_with_ocr or " | visible" in caption_with_ocr:
    print("   ✅ OCR INJECTION FOUND in caption")
else:
    print("   ❌ PROBLEM: OCR NOT INJECTED")
    print(f"   Captions are identical or OCR wasn't used")

print("\n" + "=" * 80 + "\n")

