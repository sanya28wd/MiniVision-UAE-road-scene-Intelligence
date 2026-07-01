# Week 6 CLIP Comparison

| Run | Epochs | Final Loss | Final Acc | Best Acc | Samples | Subset |
|---|---:|---:|---:|---:|---:|---|
| week6_captioning_report | 2 | 0.4422 | 0.8542 | 0.8542 | 48 | - |
| clip_8ep_unfrozen | 8 | 0.9642 | 0.6250 | 0.6250 | 48 | evaluation/week6_subset_indices.json |
| clip_8ep_frozen | 8 | 0.9749 | 0.6250 | 0.6250 | 48 | evaluation/week6_subset_indices.json |

Notes:
- Rows are sorted by `best_acc` descending, then `final_loss` ascending.
- For fair model comparisons, keep `subset_file` the same across runs.
