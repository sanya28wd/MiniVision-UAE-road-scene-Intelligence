# ViT Backbone Comparison (Week 4)

Use this benchmark to compare candidate vision backbones for edge deployment.

## What it measures

- `model_load_ms`: time to create MiniVision with a given backbone.
- `latency_mean_ms`, `latency_p50_ms`, `latency_p95_ms`: end-to-end API latency (`caption` + `analyze_emotion`).
- `memory_delta_load_mb`: RSS memory increase after model load.
- `failed_runs`: count of errors during inference loops.

## Default candidates

- `facebook/deit-tiny-patch16-224`
- `facebook/deit-small-patch16-224`
- `google/vit-base-patch16-224`

## Run

```zsh
cd "/Users/sanyawadhawan/Desktop/projects/design proj"
python evaluation/backbone_benchmark.py --max-images 5 --repeats 3 --warmup 1
```

## Outputs

- `evaluation/backbone_metrics.json`
- `evaluation/backbone_metrics.csv`

The script sorts results by lower mean latency, then lower memory delta, then fewer failures.

