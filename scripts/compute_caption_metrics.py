#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute caption metrics (BLEU-1/2, ROUGE-L).")
    parser.add_argument(
        "--predictions",
        type=str,
        default="data/annotations/signboard_captions_inference_strong.jsonl",
        help="JSONL with predicted captions.",
    )
    parser.add_argument(
        "--references",
        type=str,
        default="data/annotations/signboard_captions_train_final.jsonl",
        help="JSONL with reference captions.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="evaluation/caption_metrics_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--output-samples",
        type=str,
        default="evaluation/caption_metrics_samples.jsonl",
        help="Output per-sample metrics JSONL path.",
    )
    parser.add_argument(
        "--match-mode",
        type=str,
        default="basename",
        choices=["exact", "basename"],
        help="How to match image ids between files.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def normalize_id(image_id: str, mode: str) -> str:
    value = str(image_id).strip()
    if mode == "basename":
        return Path(value).name
    return value


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def ngrams(seq: list[str], n: int) -> list[tuple[str, ...]]:
    if len(seq) < n:
        return []
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def clipped_precision(candidate: list[str], reference: list[str], n: int) -> tuple[int, int]:
    cand_ngrams = Counter(ngrams(candidate, n))
    ref_ngrams = Counter(ngrams(reference, n))
    if not cand_ngrams:
        return 0, 0

    clipped = 0
    total = 0
    for gram, count in cand_ngrams.items():
        clipped += min(count, ref_ngrams.get(gram, 0))
        total += count
    return clipped, total


def brevity_penalty(cand_len: int, ref_len: int) -> float:
    if cand_len == 0:
        return 0.0
    if cand_len > ref_len:
        return 1.0
    return math.exp(1.0 - (ref_len / cand_len))


def corpus_bleu(
    pairs: list[tuple[list[str], list[str]]],
    max_n: int,
) -> float:
    if not pairs:
        return 0.0

    cand_total_len = sum(len(cand) for cand, _ in pairs)
    ref_total_len = sum(len(ref) for _, ref in pairs)
    bp = brevity_penalty(cand_total_len, ref_total_len)

    precisions: list[float] = []
    for n in range(1, max_n + 1):
        clipped = 0
        total = 0
        for cand, ref in pairs:
            c, t = clipped_precision(cand, ref, n)
            clipped += c
            total += t
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped / total)

    if any(p <= 0.0 for p in precisions):
        return 0.0
    log_mean = sum(math.log(p) for p in precisions) / max_n
    return bp * math.exp(log_mean)


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[-1]


def rouge_l_f1(candidate: list[str], reference: list[str]) -> float:
    if not candidate or not reference:
        return 0.0
    lcs = lcs_length(candidate, reference)
    if lcs == 0:
        return 0.0
    prec = lcs / len(candidate)
    rec = lcs / len(reference)
    if prec + rec == 0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


def main() -> None:
    args = parse_args()
    pred_path = Path(args.predictions).resolve()
    ref_path = Path(args.references).resolve()
    report_path = Path(args.output_report).resolve()
    samples_path = Path(args.output_samples).resolve()

    pred_rows = load_jsonl(pred_path)
    ref_rows = load_jsonl(ref_path)

    ref_map: dict[str, str] = {}
    for row in ref_rows:
        image_id = normalize_id(str(row.get("image_id", "")), args.match_mode)
        caption = str(row.get("caption", "")).strip()
        if image_id and caption and image_id not in ref_map:
            ref_map[image_id] = caption

    matched_pairs: list[tuple[list[str], list[str]]] = []
    per_sample: list[dict[str, Any]] = []
    unmatched = 0

    for row in pred_rows:
        image_id = normalize_id(str(row.get("image_id", "")), args.match_mode)
        pred_caption = str(row.get("caption", "")).strip()
        ref_caption = ref_map.get(image_id)
        if not image_id or not pred_caption or not ref_caption:
            unmatched += 1
            continue

        cand_toks = tokens(pred_caption)
        ref_toks = tokens(ref_caption)
        matched_pairs.append((cand_toks, ref_toks))

        b1 = corpus_bleu([(cand_toks, ref_toks)], max_n=1)
        b2 = corpus_bleu([(cand_toks, ref_toks)], max_n=2)
        rlf1 = rouge_l_f1(cand_toks, ref_toks)
        per_sample.append(
            {
                "image_id": image_id,
                "pred_caption": pred_caption,
                "ref_caption": ref_caption,
                "bleu1": b1,
                "bleu2": b2,
                "rougeL_f1": rlf1,
            }
        )

    bleu1 = corpus_bleu(matched_pairs, max_n=1)
    bleu2 = corpus_bleu(matched_pairs, max_n=2)
    rouge_l_avg = (
        sum(item["rougeL_f1"] for item in per_sample) / len(per_sample)
        if per_sample
        else 0.0
    )

    report = {
        "predictions": str(pred_path),
        "references": str(ref_path),
        "match_mode": args.match_mode,
        "pred_rows": len(pred_rows),
        "ref_rows": len(ref_rows),
        "matched_rows": len(per_sample),
        "unmatched_or_empty_rows": unmatched,
        "metrics": {
            "bleu1": bleu1,
            "bleu2": bleu2,
            "rougeL_f1_avg": rouge_l_avg,
        },
        "output_samples": str(samples_path),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with samples_path.open("w", encoding="utf-8") as handle:
        for item in per_sample:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

