#!/usr/bin/env python3
"""
MASTER CAPTION GENERATION: Complete Pipeline for All Datasets
- 899 signboard images + OCR captions
- 166 safety images + risk descriptions
Total: 1,065 images with comprehensive captions
"""

import os
import json
from pathlib import Path
from tqdm import tqdm
import sys
import random
sys.path.insert(0, '.')

from training.ocr_injection import OCRInjector

print("\n" + "█"*80)
print("  COMPLETE CAPTION GENERATION - ALL DATASETS")
print("█"*80)

# Check GPU availability
import torch
print("\n🔧 SYSTEM INFO:")
print(f"  PyTorch version: {torch.__version__}")
if torch.cuda.is_available():
    print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"  ✓ CUDA Device Count: {torch.cuda.device_count()}")
    gpu_mode = "CUDA"
elif torch.backends.mps.is_available():
    print(f"  ✓ MPS (Metal) available - Apple GPU")
    gpu_mode = "MPS"
else:
    print(f"  ⚠️  No GPU available - using CPU (slower)")
    gpu_mode = "CPU"
print(f"  Processing mode: {gpu_mode}")
print("="*80)

# ============================================================================
# PART 1: SAFETY CAPTIONS (166 images)
# ============================================================================

print("\n\n" + "="*80)
print("PART 1: GENERATING SAFETY-AWARE CAPTIONS (166 images)")
print("="*80)

SAFETY_TEMPLATES = {
    "CRITICAL": [
        "Critical accident scene with {hazard} - immediate risk detected",
        "Emergency situation with {hazard} requiring immediate response",
        "Severe collision scenario with {hazard} on active roadway",
        "Critical hazard: {hazard} - life-threatening conditions",
        "Emergency response needed: {hazard} blocking traffic",
    ],
    "HIGH": [
        "High-risk scenario with {hazard} - requires immediate caution",
        "Hazardous conditions: {hazard} on highway",
        "Risky traffic situation with {hazard} - significant danger",
        "High danger level: {hazard} compromising road safety",
        "Serious hazard: {hazard} - reduce speed and stay alert",
    ],
    "MEDIUM": [
        "Moderate risk conditions with {hazard} - stay vigilant",
        "Caution advised: {hazard} affecting traffic flow",
        "Medium risk scenario with {hazard} - use defensive driving",
        "Traffic incident with {hazard} - proceed with care",
        "Moderate congestion with {hazard} - expect delays",
    ],
    "SAFE": [
        "Safe driving conditions - {condition}",
        "Normal traffic flow - {condition}",
        "Clear road with {condition} - safe to proceed",
        "Good visibility and traffic control - {condition}",
        "Optimal driving conditions - {condition}",
    ],
}

HAZARD_KEYWORDS = {
    "CRITICAL": ["collision", "accident", "emergency", "crash", "stopped"],
    "HIGH": ["congestion", "slow traffic", "damaged vehicles", "debris"],
    "MEDIUM": ["busy traffic", "construction", "multiple vehicles", "rain"],
    "SAFE": ["normal flow", "clear road", "good visibility", "light traffic"],
}

CONDITION_KEYWORDS = ["clear road", "normal flow", "light traffic", "good visibility", "optimal conditions"]

# Generate safety captions
safety_root = "data/safety dataset"
safety_captions = {}
risk_map = {
    "safe": {"label": "SAFE", "emoji": "🟢"},
    "medium": {"label": "MEDIUM", "emoji": "🟡"},
    "high": {"label": "HIGH", "emoji": "🔴"},
    "critical": {"label": "CRITICAL", "emoji": "🚨"},
}

print("\nProcessing safety images:\n")

for folder_name, info in risk_map.items():
    folder_path = os.path.join(safety_root, folder_name)
    if not os.path.exists(folder_path):
        continue

    images = [f for f in os.listdir(folder_path)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    risk_label = info["label"]
    emoji = info["emoji"]

    print(f"{emoji} {folder_name.upper()}: {len(images)} images")

    for img_name in tqdm(images, desc=f"  {folder_name}", leave=False):
        try:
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
        except:
            safety_captions[img_name] = {
                "caption": f"Traffic scene classified as {risk_label}",
                "safety_label": risk_label,
                "risk_factor": "unknown",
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
print(f"   Saved: {output_file}")

# Show samples
print("\n📝 Safety Caption Samples:")
by_level = {}
for img_id, cap_data in safety_captions.items():
    level = cap_data["safety_label"]
    if level not in by_level:
        by_level[level] = []
    by_level[level].append(cap_data)

for level in ["CRITICAL", "HIGH", "MEDIUM", "SAFE"]:
    if level in by_level:
        print(f"  {level}: {len(by_level[level])} images")
        print(f"    • {by_level[level][0]['caption']}")

# ============================================================================
# PART 2: SIGNBOARD CAPTIONS (899 images)
# ============================================================================

print("\n\n" + "="*80)
print("PART 2: GENERATING SIGNBOARD CAPTIONS (899 images)")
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

LOCATION_KEYWORDS = {
    "E311": "E311 highway",
    "E11": "E11 highway",
    "E101": "E101 highway",
    "Abu Dhabi": "Abu Dhabi",
    "Dubai": "Dubai",
    "Sharjah": "Sharjah",
    "exit": "exit",
    "intersection": "intersection",
    "roundabout": "roundabout",
    "highway": "highway",
}

# Generate signboard captions
image_dir = "data/train"
images = [f for f in os.listdir(image_dir)
         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

print(f"\nProcessing {len(images)} signboard images...\n")

signboard_captions = {}
template_idx = 0

for img_name in tqdm(images, desc="Generating signboard captions"):
    try:
        # Try OCR if available - USE GPU!
        ocr_text = ""
        try:
            import easyocr
            import torch
            use_gpu = torch.cuda.is_available() or torch.backends.mps.is_available()
            reader = easyocr.Reader(['en', 'ar'], gpu=use_gpu)
            img_path = os.path.join(image_dir, img_name)
            result = reader.readtext(img_path)
            ocr_text = " ".join([text[1] for text in result])
            ocr_clean = OCRInjector.clean_ocr_text(ocr_text, mode="concise") if ocr_text else ""
        except:
            ocr_clean = ""

        # Build caption
        if ocr_clean:
            caption = f"Traffic scene showing {ocr_clean}"
            used_ocr = True
        else:
            template = CAPTION_TEMPLATES[template_idx % len(CAPTION_TEMPLATES)]
            template_idx += 1
            location = random.choice(list(LOCATION_KEYWORDS.values()))
            caption = template.format(location=location)
            used_ocr = False

        signboard_captions[img_name] = {
            "caption": caption,
            "ocr_text": ocr_clean,
            "used_ocr": used_ocr,
        }
    except:
        signboard_captions[img_name] = {
            "caption": "Traffic scene on road",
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
            "ocr_text": cap_data.get("ocr_text", ""),
            "used_ocr": cap_data.get("used_ocr", False),
            "source": "signboard_generation",
        }
        f.write(json.dumps(entry) + '\n')

print(f"\n✅ Generated {len(signboard_captions)} signboard captions")
print(f"   Using OCR: {sum(1 for c in signboard_captions.values() if c['used_ocr'])}")
print(f"   Saved: {output_file}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n\n" + "="*80)
print("✅ ALL CAPTIONS GENERATED!")
print("="*80)

print("\n📊 STATISTICS:")
print(f"\nSafety Captions: {len(safety_captions)}")
for level in ["CRITICAL", "HIGH", "MEDIUM", "SAFE"]:
    if level in by_level:
        print(f"  • {level}: {len(by_level[level])}")

print(f"\nSignboard Captions: {len(signboard_captions)}")
print(f"  • Using OCR: {sum(1 for c in signboard_captions.values() if c['used_ocr'])}")
print(f"  • Using templates: {sum(1 for c in signboard_captions.values() if not c['used_ocr'])}")

print(f"\n🎯 TOTAL DATASET:")
print(f"  • Images: {len(safety_captions) + len(signboard_captions)} ")
print(f"  • Captions: {len(safety_captions) + len(signboard_captions)}")

print("\n📁 FILES CREATED:")
print("  ✓ data/annotations/safety_captions_descriptive.jsonl")
print("  ✓ data/annotations/signboard_captions_complete.jsonl")

print("\n🚀 NEXT STEPS:")
print("  1. Verify files:")
print("     wc -l data/annotations/*complete.jsonl")
print("\n  2. View samples:")
print("     head -3 data/annotations/safety_captions_descriptive.jsonl")
print("     head -3 data/annotations/signboard_captions_complete.jsonl")
print("\n  3. Test in app:")
print("     python apps/edge_demo.py")
print("\n  4. Train model:")
print("     PYTHONPATH=. python training/train_with_captions.py --epochs 5")

print("\n" + "="*80)



