# MiniVision UAE Road Scene Intelligence

Edge-efficient OCR-grounded vision-language intelligence for UAE road scene understanding and safety risk assessment.

MiniVision is a lightweight traffic-scene understanding project that combines image captioning, route-sign/OCR grounding, visual question answering, and accident-risk prediction. It is designed around road-scene images where sign text, location context, visible hazards, and traffic conditions all matter for producing useful safety-aware outputs.

## Motivation

Road-scene understanding in the UAE requires more than generic image captioning. Route signs, bilingual text, destination names, highway codes, exits, road context, and visible hazards all affect how a driving scene should be interpreted. MiniVision explores a lightweight OCR-grounded vision-language pipeline for making road-scene descriptions more context-aware and safety-focused.

## What This Project Does

- Generates compact captions for road-scene images.
- Uses OCR text to ground captions in visible route signs, destinations, exits, and warning text.
- Estimates accident and safety risk from visual context, OCR context, and rule-based hazard cues.
- Provides a local Gradio demo for image upload, captioning, VQA, OCR grounding, and safety assessment.
- Includes training, evaluation, and dataset-preparation scripts used during the project experiments.

## Core Ideas

Road-scene understanding is not only a visual task. In UAE traffic scenes, signs, route numbers, place names, exits, road layouts, congestion, stopped vehicles, pedestrians, and weather conditions can all affect interpretation and safety. MiniVision keeps the system practical by using lightweight model components and explicit OCR-aware logic instead of relying only on a large end-to-end model.

## System Pipeline

```text
Road-scene image
  -> vision backbone
  -> OCR extraction and route-sign cleanup
  -> text and visual fusion
  -> captioning, VQA, and safety-risk assessment
```

## Repository Layout

```text
minivision_core/   Core Python package: model wrappers, fusion, captioning, OCR helpers, and safety prediction.
apps/              Local demo applications.
training/          Dataset preparation and training scripts.
scripts/           Caption generation, evaluation, reporting, and utility scripts.
evaluation/        Evaluation code and lightweight markdown summaries.
notebooks/         Exploratory notebooks from the project timeline.
planner/           Early planning notes and dependency list.
```

Large datasets, trained checkpoints, local virtual environments, generated report assets, and evaluation caches are intentionally excluded from Git. Keep those files locally, or publish them separately through a GitHub release, cloud storage, Hugging Face, Kaggle, or another dataset/model registry.

## Setup

Create a project-local virtual environment and install the package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

If your machine uses a specific Python command, replace `python` with that interpreter, for example `python3.11`.

## Run The Demo

```bash
python apps/edge_demo.py
```

The demo opens a local Gradio interface for:

- safety-risk prediction
- OCR-grounded captioning
- VQA over uploaded road-scene images
- model/checkpoint status inspection

## Checkpoints And Data

The code looks for optional trained checkpoints under:

```text
models/checkpoints/
```

Those files are not included in this repository because model checkpoints and datasets can become large quickly. If checkpoints are missing, the API still loads the baseline components and reports checkpoint status in the demo.

Expected local-only paths include:

```text
data/
models/
report_assets/
.venv/
evaluation/*.json
evaluation/*.jsonl
evaluation/*.csv
```

## Useful Commands

Check which files are tracked or ignored:

```bash
git status --short
git status --short --ignored
```

Run a quick syntax check:

```bash
python -m compileall -q minivision_core apps/edge_demo.py
```

## Project Status

This repository contains the source code and lightweight documentation for the MiniVision UAE road-scene intelligence project. The training data, generated reports, and trained model artifacts are kept outside Git so the repository stays small and reproducible.

## Current Limitations

- This project is a research prototype, not a production driving-safety system.
- Safety predictions are decision-support outputs and should not be used for real-time autonomous driving.
- Model quality depends on trained checkpoints, dataset quality, OCR quality, and road-scene image conditions.
- Large datasets, generated reports, and trained checkpoints are not included in this repository.

## Suggested Citation

```text
MiniVision UAE Road Scene Intelligence: Edge-Efficient OCR-Grounded Vision-Language Intelligence for UAE Road Scene Understanding and Safety Risk Assessment.
```
