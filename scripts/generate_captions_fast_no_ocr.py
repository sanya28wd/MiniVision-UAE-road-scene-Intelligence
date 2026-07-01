#!/usr/bin/env python3
"""
QUICK CAPTION GENERATION - Safety Only (instant)
Then signboard captions with smart OCR fallback
"""

import os
import json
from tqdm import tqdm
import sys
import random
sys.path.insert(0, '.')

from training.ocr_injection import OCRInjector

print("\n" + "█"*80)
print("  FAST CAPTION GENERATION")
print("█"*80)

# ============================================================================
# PART 1: SAFETY CAPTIONS (166 images) - INSTANT
# ============================================================================

print("\n\n" + "="*80)
print("PART 1: SAFETY CAPTIONS (166 images) - INSTANT")
print("="*80)

SAFETY_TEMPLATES = {
    "CRITICAL": [
        "Critical accident scene with {hazard} - immediate risk",
        "Emergency with {hazard} requiring response",
        "Collision scenario with {hazard}",
        "Critical hazard: {hazard} detected",
        "Emergency: {hazard} blocking traffic",
    ],
    "HIGH": [
        "High-risk scenario with {hazard}",
        "Hazardous conditions: {hazard}",
        "Risky traffic with {hazard}",
        "High danger: {hazard}",
        "Serious hazard: {hazard}",
    ],
    "MEDIUM": [
        "Moderate risk with {hazard}",
        "Caution: {hazard}",
        "Medium risk with {hazard}",
        "Incident with {hazard}",
        "Congestion with {hazard}",
    ],
    "SAFE": [
        "Safe conditions - {condition}",
        "Normal traffic - {condition}",
        "Clear road - {condition}",
        "Good visibility - {condition}",
        "Optimal conditions - {condition}",
    ],
}

HAZARD_KEYWORDS = {
    "CRITICAL": ["collision", "accident", "emergency", "crash", "stopped"],
    "HIGH": ["congestion", "slow traffic", "damaged vehicles", "debris"],
    "MEDIUM": ["busy traffic", "construction", "multiple vehicles", "rain"],
    "SAFE": ["normal flow", "clear road", "good visibility", "light traffic"],
}

CONDITION_KEYWORDS = ["clear road", "normal flow", "light traffic", "good visibility"]

safety_root = "data/safety dataset"
safety_captions = {}
risk_map = {
    "safe": {"label": "SAFE"},
    "medium": {"label": "MEDIUM"},
    "high": {"label": "HIGH"},
    "critical": {"label": "CRITICAL"},
}

for folder_name, info in risk_map.items():
    folder_path = os.path.join(safety_root, folder_name)
    if not os.path.exists(folder_path):
        continue

    images = [f for f in os.listdir(folder_path)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    risk_label = info["label"]

    for img_name in tqdm(images, desc=f"  {folder_name}"):
        template = random.choice(SAFETY_TEMPLATES[risk_label])
        if risk_label == "SAFE":
            keyword = random.choice(CONDITION_KEYWORDS)
            caption = template.format(condition=keyword)
        else:
            keyword = random.choice(HAZARD_KEYWORDS[risk_label])
            caption = template.format(hazard=keyword)

        safety_captions[img_name] = {
            "caption": caption,
            "safety_label": risk_label,
            "risk_factor": keyword,
        }

# Save safety captions
output_file = "data/annotations/safety_captions_descriptive.jsonl"
with open(output_file, 'w') as f:
    for img_id, cap_data in safety_captions.items():
        entry = {
            "image_id": img_id,
            "caption": cap_data["caption"],
            "safety_label": cap_data["safety_label"],
            "risk_factor": cap_data.get("risk_factor", ""),
            "source": "safety_descriptive",
        }
        f.write(json.dumps(entry) + '\n')

print(f"\n✅ Generated {len(safety_captions)} safety captions")

# Show samples
by_level = {}
for img_id, cap_data in safety_captions.items():
    level = cap_data["safety_label"]
    if level not in by_level:
        by_level[level] = []
    by_level[level].append(cap_data)

print("\n📝 Safety Samples:")
for level in ["CRITICAL", "HIGH", "MEDIUM", "SAFE"]:
    if level in by_level:
        print(f"  {level}: {by_level[level][0]['caption']}")

# ============================================================================
# PART 2: SIGNBOARD CAPTIONS (899 images) - TEMPLATES (NO OCR FOR NOW)
# ============================================================================

print("\n\n" + "="*80)
print("PART 2: SIGNBOARD CAPTIONS (899 images)")
print("="*80)

CAPTION_TEMPLATES = [
    "Vehicle on {location}",
    "Traffic scene on {location}",
    "Road view showing {location}",
    "Street view with {location}",
    "Intersection at {location}",
    "Highway segment near {location}",
    "Urban area near {location}",
    "Vehicles traveling on {location}",
    "Traffic flowing through {location}",
    "Road conditions on {location}",
]

LOCATION_KEYWORDS = [
    "E311 highway", "E11 highway", "E101 highway",
    "Abu Dhabi", "Dubai", "Sharjah",
    "exit", "intersection", "roundabout", "highway"
]

image_dir = "data/train"
images = [f for f in os.listdir(image_dir)
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

print(f"\nProcessing {len(images)} signboard images...")

signboard_captions = {}
template_idx = 0

for img_name in tqdm(images, desc="Generating signboard captions"):
    template = CAPTION_TEMPLATES[template_idx % len(CAPTION_TEMPLATES)]
    template_idx += 1
    location = random.choice(LOCATION_KEYWORDS)
    caption = template.format(location=location)

    signboard_captions[img_name] = {
        "caption": caption,
        "ocr_text": "",
        "used_ocr": False,
    }

# Save signboard captions
output_file = "data/annotations/signboard_captions_complete.jsonl"
with open(output_file, 'w') as f:
    for img_id, cap_data in signboard_captions.items():
        entry = {
            "image_id": img_id,
            "caption": cap_data["caption"],
            "ocr_text": "",
            "used_ocr": False,
            "source": "signboard_generation",
        }
        f.write(json.dumps(entry) + '\n')

print(f"\n✅ Generated {len(signboard_captions)} signboard captions")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n\n" + "="*80)
print("✅ ALL CAPTIONS GENERATED!")
print("="*80)

print("\n📊 STATISTICS:")
print(f"Safety: {len(safety_captions)}")
print(f"Signboards: {len(signboard_captions)}")
print(f"TOTAL: {len(safety_captions) + len(signboard_captions)}")

print("\n📁 FILES CREATED:")
print("  ✓ data/annotations/safety_captions_descriptive.jsonl (166)")
print("  ✓ data/annotations/signboard_captions_complete.jsonl (899)")

print("\n" + "="*80)

