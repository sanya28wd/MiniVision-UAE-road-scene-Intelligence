#!/usr/bin/env python3
"""
Quick test to verify OCR cleaning filters out garbage numbers.
"""
import sys
import os
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.ocr_injection import OCRInjector
from minivision_core.api import _clean_ocr_text

# Simulated garbage OCR from dashcam (like we saw in the report)
BAD_OCR_EXAMPLES = [
    "٥9 (٤٥٤0 عرب ][ ( طرابلس ضارع الرباط Ras.AL Khor اجنوب راس الخور الورقاع ٧٢٦٦ ٧٨٧ بر Abu Dhabi ٥#C (South)",
    "الممزر الحبة Al Maiz٥r Al Haniya Port 3/903 ١٧٥ 1 ٥٥ ٤ x 0 1 آ 2024 - 0 2 - 2 5 ٥ 2 : 4 4 : 1 2 PM N2 5 2 6 8 7 5 3 ٤ 5 5 3 7 8 5 4 8 0 km / h",
    "87045 3350 574 517",  # Just random numbers
]

GOOD_OCR_EXAMPLES = [
    "Ras Al Khor Abu Dhabi South",
    "E311 Highway Sheikh Zayed Road",
    "Al Nahda Silicon Oasis Dubai",
]

print("=" * 80)
print("TESTING OCR CLEANUP FILTERS")
print("=" * 80)

print("\n🔴 Testing BAD OCR (should filter to almost nothing):")
for ocr_text in BAD_OCR_EXAMPLES:
    print(f"\n  Raw: {ocr_text[:60]}...")
    cleaned = _clean_ocr_text(ocr_text)
    print(f"  Cleaned: '{cleaned}'")
    if not cleaned or len(cleaned.split()) <= 2:
        print("  ✅ Good! Filtered out garbage")
    else:
        print("  ⚠️  Warning: Still has content")

print("\n" + "=" * 80)
print("\n🟢 Testing GOOD OCR (should preserve useful keywords):")
for ocr_text in GOOD_OCR_EXAMPLES:
    print(f"\n  Raw: {ocr_text}")
    cleaned = _clean_ocr_text(ocr_text)
    print(f"  Cleaned: '{cleaned}'")
    if cleaned and len(cleaned.split()) > 0:
        print("  ✅ Good! Preserved meaningful text")
    else:
        print("  ❌ Problem: Filtered out good content!")

print("\n" + "=" * 80)
print("\n📍 Testing STRUCTURED LOCATION extraction:")
location_sample = "E311 Abu Dhabi Exit 4 Ras Al Khor South"
entities = OCRInjector.extract_location_entities(location_sample)
print(f"  OCR: {location_sample}")
print(f"  Entities: {entities}")
if entities.get("route_code") == "E311" and entities.get("city") in {"Abu Dhabi", "Ras Al Khor", "Al Khor"}:
    print("  ✅ Structured location extraction looks correct")
else:
    print("  ⚠️  Structured extraction may need tuning for this sample")

print("\n" + "=" * 80)
print("✨ Fix verification complete!")

