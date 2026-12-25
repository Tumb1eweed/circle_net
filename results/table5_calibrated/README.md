# Table 5 with frozen Table 4 thresholds

Run from the project root with the Table 4 checkpoints installed.

```bash
python eval_table4_calibrated.py
python eval_fit_bcde.py --center-archive data/circle_data/datacreat3.zip \
  --c2-only log/fit_c123 --calibrated --out log/table5_calibrated
```

The first command regenerates the [thresholds](../table4_calibrated/per_seed.csv) on validation group 8. The second uses the recorded thresholds unchanged for groups 9–11. It checks checkpoint digests and TP, FP and FN counts for every seed, variant and noise level. Group 9 was monitored during training.

The paper uses the hard protocol in summary.csv. Selected points receive uniform or learned weights. Each noise level is evaluated on the intersection of successful fits across all seven models for each seed. A fit needs ten selected points, a finite center and a finite positive radius. Across noise levels, 170, 165 and 170 of 240 positive patches qualify for seeds 42–44. The soft protocol uses all positives without thresholding.

In the raw logs Full denotes Variant_6 and C2 denotes the paper's Full. The display file table5.csv uses paper names. To obtain it, take the hard rows of summary.csv for each noise level in ascending order, multiply ad_c, ad_r and mse_r by 100 and round to six decimal places. All diagnostic errors are unscaled.
