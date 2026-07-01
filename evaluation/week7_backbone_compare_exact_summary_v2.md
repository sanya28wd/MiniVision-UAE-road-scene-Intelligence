# Week 7 Exact OCR: DeiT vs CLIP (base + tuned)

| Run | Vision Model | Epochs | Samples | OCR Loss | No-OCR Loss | OCR Mention | No-OCR Mention |
|---|---|---:|---:|---:|---:|---:|---:|
| deit | unknown | 5 | 35 | 0.1591 | 0.1057 | 1.0000 | 0.0000 |
| clip | unknown | 5 | 35 | 2.1520 | 2.5080 | 1.0000 | 0.0000 |
| clip | unknown | 10 | 35 | 2.2287 | 2.2788 | 1.0000 | 0.0000 |

Notes:
- Lower OCR loss is better.
- Higher OCR mention rate indicates stronger text grounding.
