from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_week6_captioning_smoke() -> None:
    root = Path(__file__).resolve().parents[1]
    ckpt = root / "models" / "checkpoints" / "minivision_caption_smoke.pt"
    report = root / "evaluation" / "week6_captioning_report_smoke.json"

    if ckpt.exists():
        ckpt.unlink()
    if report.exists():
        report.unlink()

    cmd = [
        sys.executable,
        "training/train_captioning.py",
        "--project-root",
        str(root),
        "--annotations",
        "data/annotations/captions_blip_draft.jsonl",
        "--images-dir",
        "data/uae_images",
        "--checkpoint",
        "models/checkpoints/minivision_caption_smoke.pt",
        "--report",
        "evaluation/week6_captioning_report_smoke.json",
        "--epochs",
        "1",
        "--max-samples",
        "8",
    ]
    completed = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True)

    assert ckpt.exists(), f"Checkpoint not created. stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    assert report.exists(), f"Report not created. stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"

    data = json.loads(report.read_text(encoding="utf-8"))
    assert "history" in data and len(data["history"]) == 1
    assert data["samples_used"] > 0
