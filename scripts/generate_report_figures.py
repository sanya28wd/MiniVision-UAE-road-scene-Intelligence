#!/usr/bin/env python3
from pathlib import Path
from typing import Sequence


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
OUTPUT_DIR: Path = PROJECT_ROOT / "report_assets"


class BarItem:
    def __init__(self, label: str, value: float, color: str) -> None:
        self.label: str = label
        self.value: float = value
        self.color: str = color


def escape_svg(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def make_bar_chart(
    title: str,
    subtitle: str,
    items: Sequence[BarItem],
    max_value: float,
    output_path: Path,
    value_suffix: str,
) -> None:
    width: int = 1100
    height: int = 620
    left: int = 290
    right: int = 70
    top: int = 120
    bar_height: int = 44
    gap: int = 28
    chart_width: int = width - left - right

    rows: list[str] = []
    for index, item in enumerate(items):
        y: int = top + index * (bar_height + gap)
        bar_width: int = int((item.value / max_value) * chart_width)
        rows.append(
            f'<text x="{left - 18}" y="{y + 29}" text-anchor="end" class="label">{escape_svg(item.label)}</text>'
        )
        rows.append(
            f'<rect x="{left}" y="{y}" width="{bar_width}" height="{bar_height}" rx="6" fill="{item.color}"/>'
        )
        rows.append(
            f'<text x="{left + bar_width + 14}" y="{y + 29}" class="value">{item.value:.4g}{escape_svg(value_suffix)}</text>'
        )

    content: str = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 34px Arial, sans-serif; fill: #1d2433; }}
    .subtitle {{ font: 400 18px Arial, sans-serif; fill: #596275; }}
    .label {{ font: 600 18px Arial, sans-serif; fill: #263241; }}
    .value {{ font: 700 18px Arial, sans-serif; fill: #263241; }}
    .axis {{ stroke: #ccd3dd; stroke-width: 2; }}
    .grid {{ stroke: #eef1f5; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="48" y="54" class="title">{escape_svg(title)}</text>
  <text x="48" y="86" class="subtitle">{escape_svg(subtitle)}</text>
  <line x1="{left}" y1="{top - 12}" x2="{left}" y2="{height - 68}" class="axis"/>
  <line x1="{left}" y1="{height - 68}" x2="{width - right}" y2="{height - 68}" class="axis"/>
  <line x1="{left + chart_width // 2}" y1="{top - 12}" x2="{left + chart_width // 2}" y2="{height - 68}" class="grid"/>
  <line x1="{width - right}" y1="{top - 12}" x2="{width - right}" y2="{height - 68}" class="grid"/>
  {''.join(rows)}
</svg>
"""
    write_text(output_path, content)


def make_grouped_bar_chart(
    title: str,
    subtitle: str,
    labels: Sequence[str],
    first_values: Sequence[float],
    second_values: Sequence[float],
    first_name: str,
    second_name: str,
    output_path: Path,
) -> None:
    width: int = 1100
    height: int = 620
    left: int = 260
    right: int = 70
    top: int = 130
    group_gap: int = 42
    bar_height: int = 28
    chart_width: int = width - left - right

    rows: list[str] = []
    for index, label in enumerate(labels):
        base_y: int = top + index * (bar_height * 2 + group_gap)
        first_width: int = int(first_values[index] * chart_width)
        second_width: int = int(second_values[index] * chart_width)
        rows.append(
            f'<text x="{left - 18}" y="{base_y + 39}" text-anchor="end" class="label">{escape_svg(label)}</text>'
        )
        rows.append(
            f'<rect x="{left}" y="{base_y}" width="{first_width}" height="{bar_height}" rx="5" fill="#2563eb"/>'
        )
        rows.append(
            f'<text x="{left + first_width + 12}" y="{base_y + 20}" class="value">{first_values[index]:.4f}</text>'
        )
        rows.append(
            f'<rect x="{left}" y="{base_y + bar_height + 8}" width="{second_width}" height="{bar_height}" rx="5" fill="#059669"/>'
        )
        rows.append(
            f'<text x="{left + second_width + 12}" y="{base_y + bar_height + 28}" class="value">{second_values[index]:.4f}</text>'
        )

    content: str = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 34px Arial, sans-serif; fill: #1d2433; }}
    .subtitle {{ font: 400 18px Arial, sans-serif; fill: #596275; }}
    .label {{ font: 600 18px Arial, sans-serif; fill: #263241; }}
    .value {{ font: 700 16px Arial, sans-serif; fill: #263241; }}
    .legend {{ font: 600 17px Arial, sans-serif; fill: #263241; }}
    .axis {{ stroke: #ccd3dd; stroke-width: 2; }}
    .grid {{ stroke: #eef1f5; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="48" y="54" class="title">{escape_svg(title)}</text>
  <text x="48" y="86" class="subtitle">{escape_svg(subtitle)}</text>
  <rect x="760" y="44" width="18" height="18" rx="3" fill="#2563eb"/>
  <text x="788" y="59" class="legend">{escape_svg(first_name)}</text>
  <rect x="760" y="72" width="18" height="18" rx="3" fill="#059669"/>
  <text x="788" y="87" class="legend">{escape_svg(second_name)}</text>
  <line x1="{left}" y1="{top - 14}" x2="{left}" y2="{height - 72}" class="axis"/>
  <line x1="{left}" y1="{height - 72}" x2="{width - right}" y2="{height - 72}" class="axis"/>
  <line x1="{left + chart_width // 2}" y1="{top - 14}" x2="{left + chart_width // 2}" y2="{height - 72}" class="grid"/>
  <line x1="{width - right}" y1="{top - 14}" x2="{width - right}" y2="{height - 72}" class="grid"/>
  {''.join(rows)}
</svg>
"""
    write_text(output_path, content)


def make_confusion_matrix(output_path: Path) -> None:
    width: int = 920
    height: int = 650
    cell: int = 150
    start_x: int = 330
    start_y: int = 210
    values: list[list[int]] = [[0, 8], [0, 8]]
    labels: list[str] = ["SAFE", "RISKY"]
    colors: list[list[str]] = [["#e8f1ff", "#f97316"], ["#e8f1ff", "#dc2626"]]

    cells: list[str] = []
    for row in range(2):
        for col in range(2):
            x: int = start_x + col * cell
            y: int = start_y + row * cell
            cells.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{colors[row][col]}" stroke="#ffffff" stroke-width="5"/>')
            cells.append(f'<text x="{x + cell // 2}" y="{y + 84}" text-anchor="middle" class="number">{values[row][col]}</text>')

    content: str = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 34px Arial, sans-serif; fill: #1d2433; }}
    .subtitle {{ font: 400 18px Arial, sans-serif; fill: #596275; }}
    .axis {{ font: 700 20px Arial, sans-serif; fill: #263241; }}
    .number {{ font: 800 48px Arial, sans-serif; fill: #111827; }}
    .note {{ font: 400 17px Arial, sans-serif; fill: #596275; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="48" y="58" class="title">Safety Confusion Matrix</text>
  <text x="48" y="90" class="subtitle">Recall-focused SAFE vs RISKY checkpoint on balanced test split</text>
  <text x="{start_x + cell}" y="160" text-anchor="middle" class="axis">Predicted label</text>
  <text x="{start_x + cell // 2}" y="{start_y - 24}" text-anchor="middle" class="axis">{labels[0]}</text>
  <text x="{start_x + cell + cell // 2}" y="{start_y - 24}" text-anchor="middle" class="axis">{labels[1]}</text>
  <text x="120" y="{start_y + cell}" text-anchor="middle" transform="rotate(-90 120 {start_y + cell})" class="axis">Actual label</text>
  <text x="{start_x - 40}" y="{start_y + 84}" text-anchor="end" class="axis">{labels[0]}</text>
  <text x="{start_x - 40}" y="{start_y + cell + 84}" text-anchor="end" class="axis">{labels[1]}</text>
  {''.join(cells)}
  <text x="48" y="590" class="note">Interpretation: the current safety model catches all RISKY examples but over-flags SAFE examples.</text>
</svg>
"""
    write_text(output_path, content)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_grouped_bar_chart(
        "Caption Quality Metrics",
        "Full caption set compared with top-50 presentation subset",
        ["BLEU-1", "BLEU-2", "ROUGE-L F1"],
        [0.0919, 0.0456, 0.1535],
        [0.1951, 0.1158, 0.2227],
        "Full 898 captions",
        "Best 50 captions",
        OUTPUT_DIR / "caption_metrics_chart.svg",
    )
    make_bar_chart(
        "Route-Sign Understanding Metrics",
        "Deterministic OCR-to-semantics parser evaluated on 898 records",
        [
            BarItem("Destination detected", 34.52, "#2563eb"),
            BarItem("Direction detected", 16.59, "#0891b2"),
            BarItem("Route detected", 1.67, "#7c3aed"),
            BarItem("Instruction detected", 8.35, "#f97316"),
            BarItem("Context generated", 39.42, "#059669"),
        ],
        45.0,
        OUTPUT_DIR / "route_sign_metrics_chart.svg",
        "%",
    )
    make_bar_chart(
        "Edge-Oriented Runtime Summary",
        "Current demo component timings and checkpoint sizes",
        [
            BarItem("Safety latency, CPU", 60.6, "#2563eb"),
            BarItem("Strong-caption lookup", 0.001, "#059669"),
            BarItem("Caption checkpoint size", 0.53, "#7c3aed"),
            BarItem("Safety checkpoint size", 0.01, "#f97316"),
            BarItem("Combined checkpoint size", 0.54, "#0891b2"),
        ],
        65.0,
        OUTPUT_DIR / "runtime_size_summary_chart.svg",
        "",
    )
    make_confusion_matrix(OUTPUT_DIR / "safety_confusion_matrix.svg")


if __name__ == "__main__":
    main()
