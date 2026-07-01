# Signboard Caption Generation (Safety + Train datasets)

Use this to auto-generate JSONL captions for training from:
- `data/safety dataset/` (class folders like `safe`, `medium`, `high`, `critical`)
- `data/train/` (flat signboard image set)

## Output schema

Rows are written as JSONL with keys compatible with your caption loaders:
- `image_id` (relative path, usually under `data/`)
- `caption`
- `language`
- `scene_type`
- `location_tag`
- `contains_text`
- `split`, `dataset`, `source`, `image_name`

## Quick smoke test (fast, no model download)

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
"./.venv/bin/python" training/generate_signboard_captions.py \
  --generator template \
  --max-images-per-dataset 3 \
  --dry-run
```

## Full BLIP generation for both datasets

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
"./.venv/bin/python" training/generate_signboard_captions.py \
  --generator blip \
  --dataset-dirs "data/safety dataset" "data/train" \
  --images-base data \
  --output data/annotations/signboard_captions_train.jsonl \
  --ocr \
  --resume
```

## Train captioning with this file

Use `data` as images root, because `image_id` includes dataset subfolders:

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
"./.venv/bin/python" training/train_captioning.py \
  --project-root . \
  --annotations data/annotations/signboard_captions_train.jsonl \
  --images-dir data \
  --checkpoint models/checkpoints/minivision_caption_signboards.pt \
  --report evaluation/signboard_captioning_report.json
```
