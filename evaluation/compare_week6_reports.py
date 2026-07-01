from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any


def _resolve_report_paths(project_root: Path, reports: list[str], report_glob: str) -> list[Path]:
    if reports:
        paths = [(project_root / p).resolve() for p in reports]
    else:
        pattern = str((project_root / report_glob).resolve())
        paths = [Path(p).resolve() for p in glob.glob(pattern)]

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _validate_report(data: dict[str, Any], path: Path) -> None:
    history = data.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"Report has empty or missing history: {path}")

    for idx, row in enumerate(history, start=1):
        loss = row.get("loss")
        acc = row.get("acc")
        if not isinstance(loss, (int, float)):
            raise ValueError(f"Invalid loss in {path} epoch {idx}: {loss}")
        if not isinstance(acc, (int, float)):
            raise ValueError(f"Invalid acc in {path} epoch {idx}: {acc}")


def _derive_run_name(path: Path) -> str:
    name = path.stem
    for prefix in ("week6_captioning_report_", "week6_captioning_report"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    name = name.strip("_")
    return name or path.stem


def _extract_row(path: Path, data: dict[str, Any], run_name: str) -> dict[str, Any]:
    history = data["history"]
    final = history[-1]
    best_acc = max(float(r["acc"]) for r in history)

    return {
        "run": run_name,
        "report": str(path),
        "epochs": len(history),
        "final_loss": round(float(final["loss"]), 4),
        "final_acc": round(float(final["acc"]), 4),
        "best_acc": round(best_acc, 4),
        "samples_used": int(data.get("samples_used", 0)),
        "subset_file": data.get("subset_file"),
        "subset_source": data.get("subset_source"),
        "checkpoint": data.get("checkpoint"),
    }


def _render_markdown(rows: list[dict[str, Any]], title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "| Run | Epochs | Final Loss | Final Acc | Best Acc | Samples | Subset |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        subset = row["subset_file"] or "-"
        lines.append(
            "| {run} | {epochs} | {loss:.4f} | {acc:.4f} | {best:.4f} | {samples} | {subset} |".format(
                run=row["run"],
                epochs=row["epochs"],
                loss=row["final_loss"],
                acc=row["final_acc"],
                best=row["best_acc"],
                samples=row["samples_used"],
                subset=subset,
            )
        )

    lines += [
        "",
        "Notes:",
        "- Rows are sorted by `best_acc` descending, then `final_loss` ascending.",
        "- For fair model comparisons, keep `subset_file` the same across runs.",
    ]
    return "\n".join(lines) + "\n"


def build_comparison(
    project_root: Path,
    reports: list[str],
    report_glob: str,
    output_json: str,
    output_md: str,
    title: str,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    report_paths = _resolve_report_paths(project_root, reports, report_glob)
    if not report_paths:
        raise FileNotFoundError("No report files found. Pass --reports or adjust --report-glob.")

    rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for path in report_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing report file: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        _validate_report(data, path)
        run_name = _derive_run_name(path)
        if run_name in seen_names:
            run_name = f"{run_name}_{len(rows) + 1}"
        seen_names.add(run_name)
        rows.append(_extract_row(path, data, run_name))

    rows.sort(key=lambda r: (-r["best_acc"], r["final_loss"], r["run"]))

    payload = {
        "notes": "Week 6 captioning comparison summary generated from report JSON files.",
        "rows": rows,
    }

    json_path = (project_root / output_json).resolve()
    md_path = (project_root / output_md).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(rows, title=title), encoding="utf-8")
    return json_path, md_path, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Week 6 run comparison tables.")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument(
        "--reports",
        nargs="*",
        default=[],
        help="Optional explicit report paths relative to project root.",
    )
    parser.add_argument(
        "--report-glob",
        type=str,
        default="evaluation/week6_captioning_report*.json",
        help="Used when --reports is not provided.",
    )
    parser.add_argument("--output-json", type=str, default="evaluation/week6_clip_comparison.json")
    parser.add_argument("--output-md", type=str, default="evaluation/week6_clip_comparison.md")
    parser.add_argument("--title", type=str, default="Week 6 CLIP Comparison")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    json_path, md_path, rows = build_comparison(
        project_root=project_root,
        reports=args.reports,
        report_glob=args.report_glob,
        output_json=args.output_json,
        output_md=args.output_md,
        title=args.title,
    )
    print(f"Generated {len(rows)} rows")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()

