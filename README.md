# MiniVision Road Safety

MiniVision is a traffic-scene understanding project for image captioning, route-sign/OCR grounding, and accident-risk prediction. The core package exposes a lightweight Python API and a Gradio demo for trying safety prediction on road-scene images.

## Repository Layout

- `minivision_core/` - model wrappers, fusion modules, captioning helpers, and safety prediction logic.
- `apps/edge_demo.py` - local Gradio demo for captioning, VQA, OCR grounding, and safety assessment.
- `training/` - dataset preparation and training scripts used during experiments.
- `scripts/` - evaluation, caption-generation, and reporting utilities.
- `evaluation/` - lightweight evaluation code and summaries. Generated JSON/CSV caches are ignored.
- `notebooks/` - exploratory notebooks from the project timeline.

Large datasets, trained checkpoints, local virtual environments, generated assets, and caches are intentionally excluded from git. Keep those files locally or publish them separately through a release, cloud storage, or a dataset/model registry.

## Setup

Use a project-local virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Run The Demo

```bash
python apps/edge_demo.py
```

By default the code looks for optional checkpoints under `models/checkpoints/`. If those files are absent, the API still loads the baseline components and reports checkpoint status in the demo.

## GitHub Publishing Notes

This folder was prepared so the repository can track source code and small documentation while ignoring bulky or generated files. Before the first commit, check the exact files that would be included:

```bash
git status --short
git status --short --ignored
```
