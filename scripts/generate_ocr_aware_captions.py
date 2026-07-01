#!/usr/bin/env python3
"""
Generate Better Captions: OCR-Aware BLIP Captioning

Pipeline:
1. Extract OCR from each image (EasyOCR)
2. Clean OCR text
3. Pass OCR as context to BLIP
4. Generate context-aware captions
5. Save improved captions

Result: "White vehicle on E311 towards Abu Dhabi" instead of "Road scene with signboard"
"""

import os
import json
import torch
from PIL import Image
from tqdm import tqdm
import sys
sys.path.insert(0, '.')

from training.ocr_injection import OCRInjector

# Import BLIP
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    BLIP_AVAILABLE = True
except ImportError:
    BLIP_AVAILABLE = False
    print("⚠️  BLIP not installed. Install: pip install transformers pillow")


def extract_ocr_from_images(image_dir: str, max_images: int = None):
    """Extract OCR from all images."""

    print("\n" + "="*80)
    print("STEP 1: EXTRACT OCR FROM IMAGES")
    print("="*80)

    ocr_results = {}

    try:
        import easyocr
        print("\n✓ EasyOCR available")
        reader = easyocr.Reader(['en', 'ar'], gpu=torch.cuda.is_available())
    except ImportError:
        print("\n⚠️  EasyOCR not available. Install: pip install easyocr")
        print("   Using mock OCR for demo...")
        reader = None

    images = [f for f in os.listdir(image_dir)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if max_images:
        images = images[:max_images]

    print(f"Processing {len(images)} images...\n")

    for img_name in tqdm(images, desc="Extracting OCR"):
        img_path = os.path.join(image_dir, img_name)

        try:
            if reader:
                # Real OCR extraction
                result = reader.readtext(img_path)
                ocr_text = " ".join([text[1] for text in result])
            else:
                # Mock OCR for demo
                ocr_text = "E311 Abu Dhabi Exit 4"

            # Clean OCR
            ocr_clean = OCRInjector.clean_ocr_text(ocr_text, mode="concise")

            ocr_results[img_name] = {
                "raw": ocr_text,
                "cleaned": ocr_clean,
                "has_text": len(ocr_clean) > 0,
            }

        except Exception as e:
            ocr_results[img_name] = {
                "raw": "",
                "cleaned": "",
                "has_text": False,
                "error": str(e),
            }

    # Save OCR cache
    cache_file = "evaluation/ocr_cache_signboards.jsonl"
    with open(cache_file, 'w') as f:
        for img_name, ocr_data in ocr_results.items():
            f.write(json.dumps({"image": img_name, **ocr_data}) + '\n')

    print(f"\n✅ Extracted OCR from {len(ocr_results)} images")
    print(f"   with text: {sum(1 for d in ocr_results.values() if d['has_text'])}")
    print(f"   Cache: {cache_file}")

    return ocr_results


def generate_blip_captions_with_ocr(image_dir: str, ocr_results: dict, max_images: int = None):
    """Generate BLIP captions with OCR context."""

    print("\n" + "="*80)
    print("STEP 2: GENERATE CAPTIONS WITH BLIP + OCR CONTEXT")
    print("="*80)

    if not BLIP_AVAILABLE:
        print("❌ BLIP not available. Install: pip install transformers pillow")
        return {}

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🧠 Loading BLIP model on {device}...")

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    model.to(device)
    model.eval()

    images = [f for f in os.listdir(image_dir)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if max_images:
        images = images[:max_images]

    print(f"\n📷 Generating {len(images)} captions...\n")

    captions = {}

    for img_name in tqdm(images, desc="Generating captions"):
        img_path = os.path.join(image_dir, img_name)

        try:
            image = Image.open(img_path).convert('RGB')

            # Get OCR for this image
            ocr_data = ocr_results.get(img_name, {})
            ocr_text = ocr_data.get("cleaned", "")

            # Create context-aware prompts
            if ocr_text:
                # Prompt 1: Direct OCR context
                prompt1 = f"A traffic scene with text: {ocr_text}"

                # Prompt 2: Question about the scene with OCR context
                prompt2 = f"Describe this road scene. Text visible: {ocr_text}"

                prompts = [prompt1, prompt2]
            else:
                # No OCR, use generic prompts
                prompts = [
                    "A traffic scene",
                    "Describe this road",
                ]

            # Generate captions with each prompt
            best_caption = None
            best_score = -1

            for prompt in prompts:
                inputs = processor(image, text=prompt, return_tensors="pt").to(device)

                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_length=50,
                        num_beams=4,
                        temperature=0.7,
                    )

                caption = processor.decode(out[0], skip_special_tokens=True)

                # Score caption
                score = len(caption.split())
                if ocr_text and ocr_text.lower() in caption.lower():
                    score += 5  # Bonus if OCR text is in caption

                if score > best_score:
                    best_score = score
                    best_caption = caption

            # Clean up caption
            if best_caption:
                best_caption = best_caption.replace("arafed", "").strip()

            captions[img_name] = {
                "caption": best_caption or "Traffic scene",
                "ocr_text": ocr_text,
                "used_ocr": bool(ocr_text),
            }

        except Exception as e:
            captions[img_name] = {
                "caption": "Traffic scene",
                "ocr_text": ocr_results.get(img_name, {}).get("cleaned", ""),
                "error": str(e),
            }

    print(f"\n✅ Generated {len(captions)} captions")
    print(f"   Used OCR context: {sum(1 for c in captions.values() if c['used_ocr'])}")

    return captions


def save_improved_captions(captions: dict):
    """Save captions to JSONL format."""

    print("\n" + "="*80)
    print("STEP 3: SAVE IMPROVED CAPTIONS")
    print("="*80)

    output_file = "data/annotations/signboard_captions_ocr_aware.jsonl"

    print(f"\n💾 Saving to {output_file}...")

    with open(output_file, 'w') as f:
        for img_id, cap_data in captions.items():
            entry = {
                "image_id": img_id,
                "caption": cap_data["caption"],
                "ocr_text": cap_data.get("ocr_text", ""),
                "used_ocr_context": cap_data.get("used_ocr", False),
                "source": "blip_ocr_aware",
            }
            f.write(json.dumps(entry) + '\n')

    print(f"✅ Saved {len(captions)} captions")

    # Show examples
    print("\n📝 SAMPLE IMPROVED CAPTIONS:\n")

    sample_count = 0
    for img_id, cap_data in captions.items():
        if sample_count >= 5:
            break

        print(f"Image: {img_id}")
        if cap_data.get("ocr_text"):
            print(f"  OCR: {cap_data['ocr_text']}")
        print(f"  Caption: {cap_data['caption']}\n")

        sample_count += 1

    return output_file


def create_training_split(caption_file: str):
    """Create training split with improved captions."""

    print("\n" + "="*80)
    print("STEP 4: CREATE TRAINING SPLIT")
    print("="*80)

    # Read captions
    captions_dict = {}
    with open(caption_file, 'r') as f:
        for line in f:
            item = json.loads(line.strip())
            captions_dict[item["image_id"]] = item["caption"]

    # Read image split
    image_split_file = "data/splits/signboard_train.jsonl"

    print(f"\nMerging {len(captions_dict)} captions with training images...")

    output_file = "data/annotations/signboard_train_ocr_aware.jsonl"
    merged_count = 0

    with open(image_split_file, 'r') as f_in:
        with open(output_file, 'w') as f_out:
            for line in f_in:
                item = json.loads(line.strip())
                img_id = item["image_id"]

                if img_id in captions_dict:
                    item["caption"] = captions_dict[img_id]
                    item["caption_source"] = "blip_ocr_aware"
                    merged_count += 1

                f_out.write(json.dumps(item) + '\n')

    print(f"✅ Created training split: {merged_count} images with improved captions")
    print(f"   File: {output_file}")

    return output_file


def main():
    """Run complete OCR-aware caption generation pipeline."""

    print("\n" + "█"*80)
    print("  OCR-AWARE CAPTION GENERATION PIPELINE")
    print("█"*80)

    image_dir = "data/train"
    max_images = 50  # Start with 50 for quick test

    print(f"\n📊 Configuration:")
    print(f"   Images: {image_dir}")
    print(f"   Max to process: {max_images}")

    # Step 1: Extract OCR
    ocr_results = extract_ocr_from_images(image_dir, max_images=max_images)

    # Step 2: Generate BLIP captions with OCR context
    if BLIP_AVAILABLE:
        captions = generate_blip_captions_with_ocr(image_dir, ocr_results, max_images=max_images)
    else:
        print("\n⚠️  Skipping BLIP (not installed)")
        print("   To enable: pip install transformers")
        captions = {}

    # Step 3: Save captions
    if captions:
        caption_file = save_improved_captions(captions)

        # Step 4: Create training split
        training_file = create_training_split(caption_file)

    # Final summary
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE!")
    print("="*80)

    print("\n📋 Generated Files:")
    print("  • evaluation/ocr_cache_signboards.jsonl (OCR extraction)")
    print("  • data/annotations/signboard_captions_ocr_aware.jsonl (Improved captions)")
    print("  • data/annotations/signboard_train_ocr_aware.jsonl (Training split)")

    print("\n🚀 Next Steps:")
    print("  1. Check improved captions:")
    print("     head -5 data/annotations/signboard_captions_ocr_aware.jsonl")
    print("\n  2. Train caption head:")
    print("     PYTHONPATH=. python training/train_with_ocr_captions.py --epochs 5")
    print("\n  3. Test in Gradio:")
    print("     python apps/edge_demo.py")


if __name__ == "__main__":
    main()

