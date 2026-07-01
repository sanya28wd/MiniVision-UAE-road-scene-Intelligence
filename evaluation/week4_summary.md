# Week 4 Backbone and Architecture Summary

## Backbone Decision

- Selected default: `facebook/deit-tiny-patch16-224` in `minivision_core/vision_backbone.py`.
- Why: lower compute and memory footprint than larger ViT variants, with a clean transformer token interface (`last_hidden_state`) for fusion.

## Edge-Oriented Architecture Updates

- Added `minivision_core/config.py` with centralized model names, device, fusion hidden size, and generation labels.
- Updated API wiring in `minivision_core/api.py` so `caption`, `vqa`, `explain`, and `analyze_emotion` all use:
  `encode_image -> encode_text_tokens -> fusion -> task heads`.
- Updated `apps/edge_demo.py` to include emotion analysis output.

## Reliability Notes

- Vision and text backbones include offline-safe fallbacks so the demo still runs if pretrained weights are unavailable.
- This keeps experimentation unblocked after interpreter/environment changes.

## Next Validation Checklist

1. Run the Gradio demo and confirm caption + VQA + emotion outputs.
2. Run `notebooks/week4_backbone_experiments.ipynb` and log latency/memory for 3-5 UAE images.
3. Add one markdown note in the notebook: "Why DeiT-tiny for edge".

