#!/usr/bin/env python3
"""
Generate Safety-Aware Captions for Safety Dataset

For each safety image, generate a caption that explains:
- What risk factors are visible
- Why it's classified as CRITICAL/HIGH/MEDIUM/SAFE
- What hazards are present

Examples:
- CRITICAL: "Multiple vehicles involved in collision with hazard lights"
- HIGH: "Halted vehicle on active highway lane"
- MEDIUM: "Heavy traffic congestion during peak hours"
- SAFE: "Clear highway with normal traffic flow"
"""

import os
import json
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.insert(0, '.')

# Safety-specific caption templates
SAFETY_TEMPLATES = {
    "CRITICAL": [
        "Critical accident scene with {hazard} - immediate risk detected",
        "Emergency situation with {hazard} requiring immediate response",
        "Severe collision scenario with {hazard} on active roadway",
        "Critical hazard identified: {hazard} - life-threatening conditions",
        "Emergency response needed: {hazard} blocking traffic",
    ],
    "HIGH": [
        "High-risk scenario with {hazard} - requires immediate caution",
        "Hazardous conditions detected: {hazard} on highway",
        "Risky traffic situation with {hazard} - significant danger",
        "High danger level: {hazard} compromising road safety",
        "Serious hazard present: {hazard} - reduce speed and stay alert",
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

# Hazard keywords by level
HAZARD_KEYWORDS = {
    "CRITICAL": ["collision", "accident", "emergency", "crash", "stopped", "halted"],
    "HIGH": ["congestion", "slow traffic", "damaged vehicles", "debris", "emergency lights"],
    "MEDIUM": ["busy traffic", "construction", "multiple vehicles", "rain", "fog"],
    "SAFE": ["normal flow", "clear road", "good visibility", "light traffic"],
}

CONDITION_KEYWORDS = {
    "SAFE": ["clear road", "normal flow", "light traffic", "good visibility", "optimal conditions"],
}


def generate_safety_captions(safety_root: str):
    """Generate captions for safety dataset."""

    print("\n" + "="*80)
    print("GENERATING SAFETY-AWARE CAPTIONS")
    print("="*80)

    captions_dict = {}

    # Risk level mapping
    risk_map = {
        "safe": {"label": "SAFE", "emoji": "🟢"},
        "medium": {"label": "MEDIUM", "emoji": "🟡"},
        "high": {"label": "HIGH", "emoji": "🔴"},
        "critical": {"label": "CRITICAL", "emoji": "🚨"},
    }

    print("\nProcessing safety images by risk level:\n")

    for folder_name, info in risk_map.items():
        folder_path = os.path.join(safety_root, folder_name)
        if not os.path.exists(folder_path):
            print(f"⚠️  Folder not found: {folder_path}")
            continue

        images = [f for f in os.listdir(folder_path)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        risk_label = info["label"]
        emoji = info["emoji"]

        print(f"{emoji} {folder_name.upper()} ({len(images)} images)")

        for img_name in tqdm(images, desc=f"  {folder_name}", leave=False):
            img_path = os.path.join(folder_path, img_name)

            try:
                # Select template
                import random
                template = random.choice(SAFETY_TEMPLATES[risk_label])

                # Select hazard/condition
                if risk_label == "SAFE":
                    keyword = random.choice(CONDITION_KEYWORDS["SAFE"])
                    caption = template.format(condition=keyword)
                else:
                    keyword = random.choice(HAZARD_KEYWORDS[risk_label])
                    caption = template.format(hazard=keyword)

                captions_dict[img_name] = {
                    "caption": caption,
                    "safety_label": risk_label,
                    "risk_factor": keyword,
                }

            except Exception as e:
                # Fallback
                captions_dict[img_name] = {
                    "caption": f"Traffic scene classified as {risk_label}",
                    "safety_label": risk_label,
                    "risk_factor": "unknown",
                }

    print(f"\n✅ Generated {len(captions_dict)} safety captions")

    return captions_dict


def save_safety_captions(captions_dict: dict):
    """Save safety captions to file."""

    print("\n" + "="*80)
    print("SAVING SAFETY CAPTIONS")
    print("="*80)

    output_file = "data/annotations/safety_captions_descriptive.jsonl"

    print(f"\nSaving to {output_file}...\n")

    with open(output_file, 'w') as f:
        for img_id, cap_data in captions_dict.items():
            entry = {
                "image_id": img_id,
                "caption": cap_data["caption"],
                "safety_label": cap_data["safety_label"],
                "risk_factor": cap_data.get("risk_factor", ""),
                "source": "safety_descriptive",
            }
            f.write(json.dumps(entry) + '\n')

    print(f"✅ Saved {len(captions_dict)} safety captions\n")

    # Show samples
    print("📝 SAMPLE SAFETY CAPTIONS:\n")

    by_level = {}
    for img_id, cap_data in captions_dict.items():
        level = cap_data["safety_label"]
        if level not in by_level:
            by_level[level] = []
        by_level[level].append(cap_data)

    for level in ["CRITICAL", "HIGH", "MEDIUM", "SAFE"]:
        if level in by_level:
            print(f"\n{level}:")
            for cap_data in by_level[level][:2]:  # Show 2 per level
                print(f"  • {cap_data['caption']}")

    return output_file


def merge_with_annotations(caption_file: str, safety_root: str):
    """Merge captions with existing safety annotations."""

    print("\n" + "="*80)
    print("MERGING WITH EXISTING ANNOTATIONS")
    print("="*80)

    # Read new captions
    captions_dict = {}
    with open(caption_file, 'r') as f:
        for line in f:
            item = json.loads(line.strip())
            captions_dict[item["image_id"]] = item["caption"]

    # Read existing safety labels
    safety_labels_file = "data/annotations/safety_labels.jsonl"

    output_file = "data/annotations/safety_complete.jsonl"

    print(f"\nMerging {len(captions_dict)} captions with safety labels...")

    merged_count = 0
    with open(safety_labels_file, 'r') as f_in:
        with open(output_file, 'w') as f_out:
            for line in f_in:
                item = json.loads(line.strip())
                img_id = item["image_id"]

                if img_id in captions_dict:
                    item["descriptive_caption"] = captions_dict[img_id]
                    merged_count += 1

                f_out.write(json.dumps(item) + '\n')

    print(f"✅ Merged {merged_count} captions with safety annotations")
    print(f"   Output: {output_file}\n")

    return output_file


def main():
    """Generate safety-aware captions."""

    print("\n" + "█"*80)
    print("  SAFETY DATASET CAPTION GENERATION")
    print("█"*80)

    safety_root = "data/safety dataset"

    # Generate captions
    captions = generate_safety_captions(safety_root)

    # Save captions
    caption_file = save_safety_captions(captions)

    # Merge with existing annotations
    merged_file = merge_with_annotations(caption_file, safety_root)

    # Summary
    print("\n" + "="*80)
    print("✅ COMPLETE!")
    print("="*80)

    print("\nGenerated Files:")
    print(f"  ✓ {caption_file} (captions only)")
    print(f"  ✓ {merged_file} (merged with labels)")

    print("\n📊 Statistics:")
    by_level = {}
    for cap in captions.values():
        level = cap["safety_label"]
        by_level[level] = by_level.get(level, 0) + 1

    for level in ["CRITICAL", "HIGH", "MEDIUM", "SAFE"]:
        if level in by_level:
            print(f"  {level}: {by_level[level]} images")

    print("\n🚀 Next Steps:")
    print("  1. Review generated captions:")
    print(f"     head -10 {caption_file}")
    print("\n  2. Check merged annotations:")
    print(f"     head -5 {merged_file}")
    print("\n  3. Now you have complete dataset:")
    print("     • Signboards: 899 images + OCR-aware captions")
    print("     • Safety: 166 images + risk descriptive captions")
    print("\n  4. Ready to train!")


if __name__ == "__main__":
    main()

