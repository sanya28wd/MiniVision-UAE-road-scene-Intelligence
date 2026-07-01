# Week 5 Starter (UAE Data Setup)

This folder includes starter tooling for Week 5:

- `training/datasets.py`: PyTorch dataset classes for captions, VQA, explanations.
- `training/validate_annotations.py`: JSONL schema + image-reference validator.
- `training/autocaption_blip.py`: BLIP draft captions for custom images.
- `training/blip_car_details.py`: BLIP + OCR for car caption, car make guess, plate, city.
- `training/analyze_signboards.py`: OCR-based road signboard analysis.
- `training/generate_week5_annotations.py`: batch generation of captions + VQA + explanations.
- `training/review_multitask_drafts.py`: score and flag weak auto-generated rows for manual review.

## Expected files

- `data/annotations/captions.jsonl`
- `data/annotations/vqa.jsonl`
- `data/annotations/explanations.jsonl`
- `data/uae_images/*.jpg|png|jpeg|webp`

## Validate annotations

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/validate_annotations.py
```

## Smoke test datasets

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/datasets.py
```

## Auto-generate draft captions with BLIP

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/autocaption_blip.py --dry-run --max-images 3
python training/autocaption_blip.py --resume
```

Default output file:

- `data/annotations/captions_blip_draft.jsonl`

Manifest-aware signboard pass with OCR cues:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/autocaption_blip.py \
  --manifest data/merged_signboards/manifest.jsonl \
  --output data/annotations/signboard_captions_blip.jsonl \
  --ocr --require-ocr --prompt-mode direction --resume
```

Notes:
- `--ocr` appends EasyOCR snippets (if the package is installed) and flips `contains_text` automatically.
- Add `--require-ocr` to drop crops where no text is read.
- `--prompt-mode plates|direction` injects a canned prompt per focus area (omit or use `auto` for the default BLIP behavior, or pass `--prompt` for custom text).
- `--ocr` appends EasyOCR snippets (if the package is installed) and flips `contains_text` to `true` automatically.
- Use `--prompt` if you want to experiment with custom BLIP prompts; leave it blank for default behavior.

## Car details on a single image

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/blip_car_details.py --image data/uae_images/carimage.jpg
```

Optional save:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/blip_car_details.py --image data/uae_images/carimage.jpg --output evaluation/carimage_details.json
```

## Analyze road signboards

Single image:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/analyze_signboards.py --image data/uae_images/carimage.jpg
```

Batch folder output:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/analyze_signboards.py --images-dir data/uae_images --max-images 20 --output evaluation/signboards_batch.jsonl
```

Batch mode with likely-signboard filtering:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/analyze_signboards.py --images-dir data/uae_images --max-images 100 --min-score 3 --only-likely --output evaluation/signboards_likely.jsonl
```

Notes:
- City, route, and sign type detection are heuristic and should be manually reviewed.
- OCR quality depends on sign visibility, angle, and resolution.

## Preview DoTaS COCO signboard dataset

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/datasets.py
```

The script now prints a `dotas_signboards` summary when `data/DoTaS.coco/train/_annotations.coco.json` is present. Programmatically, use `training.datasets.build_dotas_signboard_dataset(Path('.'))` to feed the UAE sign detections into your training loops (each item returns the PIL image, `boxes`, `labels`, and raw annotation metadata).

## Merge DoTaS + UAE images and export signboard crops

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/prepare_signboard_crops.py --max-dotas 50 --max-uae 0 --overlays
```

Outputs under `data/merged_signboards/`:
- `crops/dotas/*.jpg`: per-sign cropped regions ready for BLIP/analysis.
- `overlays/dotas/*.jpg`: optional visualization with bounding boxes.
- `manifest.jsonl`: merged metadata (DoTaS crops + duplicated `data/uae_images` entries) so downstream generators can iterate all samples in one pass.

## Generate captions + VQA + explanations for all images

Dry run preview:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/generate_week5_annotations.py --manifest data/merged_signboards/manifest.jsonl --max-images 3 --dry-run
```

Generate full draft files (manifest-aware):

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/generate_week5_annotations.py --manifest data/merged_signboards/manifest.jsonl
```

Default draft outputs:

- `data/annotations/captions_multitask_draft.jsonl`
- `data/annotations/vqa_multitask_draft.jsonl`
- `data/annotations/explanations_multitask_draft.jsonl`

These outputs include heuristics for:
- number plate candidate extraction
- road sign text cues (English/Arabic OCR)
- Dubai/UAE place and city hints

Please review and edit before using them as final ground truth.

## Prioritize cleanup of weak auto-generated rows

Run review (after generating draft files):

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/review_multitask_drafts.py
```

If draft files are not generated yet:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python training/review_multitask_drafts.py --allow-missing
```

Outputs:

- `evaluation/week5_review_flags.json`
- `evaluation/week5_review_priority.jsonl`

Suggested workflow:
1. Review `high` priority images first.
2. Fix city/place, plate, and signboard Q/A for those rows.
3. Re-run this script and repeat until high-priority count is low.

