# Week 6 - Captioning Training Loop (Prototype)

This week trains the MiniVision caption head on UAE image-caption pairs and compares runs.

## Run training (DeiT-tiny baseline)

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
PYTHONPATH=. python training/train_captioning.py \
  --project-root . \
  --annotations data/annotations/captions_blip_draft.jsonl \
  --images-dir data/uae_images \
  --epochs 2 \
  --checkpoint models/checkpoints/minivision_caption.pt \
  --report evaluation/week6_captioning_report.json
```

## Run CLIP comparison experiments (same fixed subset)

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
PYTHONPATH=. python training/train_captioning.py \
  --project-root . \
  --annotations data/annotations/captions_blip_draft.jsonl \
  --images-dir data/uae_images \
  --vision-model openai/clip-vit-base-patch32 \
  --epochs 8 \
  --subset-size 48 \
  --subset-seed 123 \
  --subset-file evaluation/week6_subset_indices.json \
  --checkpoint models/checkpoints/minivision_caption_clip_8ep_frozen.pt \
  --report evaluation/week6_captioning_report_clip_8ep_frozen.json

PYTHONPATH=. python training/train_captioning.py \
  --project-root . \
  --annotations data/annotations/captions_blip_draft.jsonl \
  --images-dir data/uae_images \
  --vision-model openai/clip-vit-base-patch32 \
  --epochs 8 \
  --subset-size 48 \
  --subset-seed 123 \
  --subset-file evaluation/week6_subset_indices.json \
  --unfreeze-backbones \
  --checkpoint models/checkpoints/minivision_caption_clip_8ep_unfrozen.pt \
  --report evaluation/week6_captioning_report_clip_8ep_unfrozen.json
```

## Regenerate the Week 6 comparison table

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python evaluation/compare_week6_reports.py \
  --project-root . \
  --reports \
  evaluation/week6_captioning_report.json \
  evaluation/week6_captioning_report_clip_8ep_frozen.json \
  evaluation/week6_captioning_report_clip_8ep_unfrozen.json \
  --output-json evaluation/week6_clip_comparison.json \
  --output-md evaluation/week6_clip_comparison.md
```
