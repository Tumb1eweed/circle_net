# Table 4 with per-checkpoint F1 threshold selection

Run `python eval_table4_calibrated.py` with the original Table 4 data and checkpoints. Each run checks its SHA-256 digest against results/c2_tables/checkpoints.csv. The manifest's Full maps to Variant_6 and C2 maps to Full.

For each epoch-60 model choose the highest boundary probability threshold maximizing validation F1 on scan group 8. Freeze it for groups 9, 10 and 11. Group 9 was monitored during training. Each seed pools 121,500 query predictions across those three scans before computing pointwise metrics. AP sums precision times recall increments at distinct probability scores, with ties grouped. The fixed F1 column reproduces the original argmax decision. All metrics are percentages shown as mean ± sample standard deviation across seeds 42–44.

| Variant | Precision | Recall | F1 | AP | Fixed F1 |
|---|---:|---:|---:|---:|---:|
| Variant_1 | 71.72 ± 1.90 | 88.17 ± 2.51 | 79.06 ± 0.17 | 88.66 ± 0.77 | 81.17 ± 0.71 |
| Variant_2 | 74.65 ± 3.10 | 91.82 ± 1.17 | 82.31 ± 1.45 | 91.66 ± 1.21 | 84.51 ± 0.33 |
| Variant_3 | 75.57 ± 2.76 | 86.09 ± 1.80 | 80.45 ± 1.23 | 88.00 ± 1.92 | 80.85 ± 1.25 |
| Variant_4 | 72.64 ± 3.31 | 88.95 ± 1.69 | 79.92 ± 1.31 | 89.62 ± 0.80 | 80.43 ± 2.91 |
| Variant_5 | 77.07 ± 1.42 | 91.96 ± 0.70 | 83.86 ± 0.89 | 92.56 ± 0.32 | 85.59 ± 0.91 |
| Variant_6 | 79.99 ± 2.80 | 91.48 ± 1.60 | 85.31 ± 0.88 | 93.45 ± 0.70 | 85.49 ± 0.50 |
| Full | 79.43 ± 1.91 | 92.19 ± 1.69 | 85.31 ± 0.40 | 94.02 ± 0.72 | 84.88 ± 1.02 |

| Variant | Threshold 42 | Threshold 43 | Threshold 44 |
|---|---:|---:|---:|
| Variant_1 | 0.129553 | 0.300526 | 0.275503 |
| Variant_2 | 0.180278 | 0.362561 | 0.096250 |
| Variant_3 | 0.632765 | 0.383801 | 0.405028 |
| Variant_4 | 0.332725 | 0.321479 | 0.614734 |
| Variant_5 | 0.207660 | 0.342582 | 0.169705 |
| Variant_6 | 0.181031 | 0.652392 | 0.418908 |
| Full | 0.606223 | 0.734322 | 0.373363 |
