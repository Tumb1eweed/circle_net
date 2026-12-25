# Circle fitting with Table 2 boundary thresholds

Run `bash run_table3_calibrated.sh` with the original checkpoints, data and Table 2 calibration file at `log/c2_tables/boundary/summary.json`. The script writes the raw table and per-patch fits to `log/table3_calibrated/fitting`. The display CSV in this directory multiplies all errors by 100 and rounds to six decimals. The per-seed CSV contains unscaled errors.

Hyper, LLS, RANSAC and RLTS share C2 points selected by the per-seed threshold maximizing validation F1 on group 8. PIE-NET uses its own calibrated edge predictions and PCA followed by LLS. Both models reproduce Table 2 confusion counts. RANSAC uses four times the estimated local radial noise scale after validation on group 8. RLTS uses the 70% trimmed Hyper approximation. C2 retains its continuous weights and two radius updates.

For each seed and scan, average over patches fitted by all six listed methods. Then average over seeds 42, 43 and 44. Hard selection requires at least ten points. The diagnostic C2 hard fit does not determine eligibility. There are 58–66 common patches per scan out of 80. Native scan groups 9–11 correspond to 0.1%, 0.5% and 1% noise. Group 9 was monitored during training. Changes in the shared sample can change the reported C2 and PIE-NET errors even when individual predictions are unchanged.
