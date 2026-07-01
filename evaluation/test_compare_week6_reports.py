from __future__ import annotations

import json
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.compare_week6_reports import build_comparison


def _write_report(path: Path, history: list[dict[str, float]], samples: int, subset_file: str | None = None) -> None:
    payload = {
        "history": history,
        "samples_used": samples,
        "subset_file": subset_file,
        "subset_source": "loaded:test_subset.json" if subset_file else None,
        "checkpoint": "models/checkpoints/test.pt",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_comparison_smoke() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        eval_dir = root / "evaluation"
        eval_dir.mkdir(parents=True, exist_ok=True)

        report_a = eval_dir / "week6_captioning_report_deit.json"
        report_b = eval_dir / "week6_captioning_report_clip.json"

        _write_report(
            report_a,
            history=[
                {"epoch": 1, "loss": 1.2, "acc": 0.50},
                {"epoch": 2, "loss": 0.8, "acc": 0.75},
            ],
            samples=20,
            subset_file="evaluation/subset.json",
        )
        _write_report(
            report_b,
            history=[
                {"epoch": 1, "loss": 1.5, "acc": 0.40},
                {"epoch": 2, "loss": 1.0, "acc": 0.60},
            ],
            samples=20,
            subset_file="evaluation/subset.json",
        )

        json_path, md_path, rows = build_comparison(
            project_root=root,
            reports=[],
            report_glob="evaluation/week6_captioning_report*.json",
            output_json="evaluation/out.json",
            output_md="evaluation/out.md",
            title="Test Table",
        )

        assert len(rows) == 2
        assert rows[0]["run"] == "deit"
        assert rows[0]["best_acc"] == 0.75
        assert json_path.exists()
        assert md_path.exists()


def main() -> None:
    test_build_comparison_smoke()
    print("test_compare_week6_reports.py: OK")


if __name__ == "__main__":
    main()


