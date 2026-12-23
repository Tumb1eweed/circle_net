# C2 quantitative evaluation

Native plane_10mm scans, groups 9, 10 and 11. Mean of seeds 42, 43 and 44 at epoch 60. Group 9 was monitored during training. These scans informed method development. No additional noise or retraining. Run `CENTER_ARCHIVE=path_to_datacreat3.zip bash run_c2_tables.sh` with the trained checkpoints installed. The available scans do not reproduce the 54-scan description in the manuscript. No C2 measurement for the 15 physical parts is available.

Classification is in percent over 121,500 queries per seed. All displayed fitting errors are multiplied by 100. AD uses raw coordinate units, MSE squared units. Table 2 calibrates score thresholds on group 8. Table 3 uses boundary probabilities of at least 0.5 for classical fits, two radius refinement steps on soft weights for C2 and the calibrated PIE-NET edge head followed by PCA and LLS for PIE-NET. RLTS is the 70% trimmed Hyper implementation. Tables 4 and 5 use argmax predictions and Table 5 restricts fitting to those points. Full is the point attention model before refinement. Each fit comparison uses its own common set of valid patches.

## Table 2

| Metric | Normal-based | Clustering-based | Geometry-based | EC-NET | PIE-NET | C2 |
|---|---:|---:|---:|---:|---:|---:|
| precision | 51.09 | 10.76 | 33.81 | 13.28 | 48.59 | 79.43 |
| recall | 73.81 | 15.75 | 66.30 | 17.96 | 77.30 | 92.19 |
| f1 | 60.38 | 12.79 | 44.79 | 15.27 | 59.65 | 85.31 |

## Table 3

| Method | 0.1% AD(c) | 0.1% AD(r) | 0.1% MSE(r) | 0.5% AD(c) | 0.5% AD(r) | 0.5% MSE(r) | 1% AD(c) | 1% AD(r) | 1% MSE(r) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hyper | 0.387418 | 0.438951 | 0.019889 | 0.499431 | 0.377315 | 0.001511 | 0.678002 | 0.523145 | 0.003659 |
| LLS | 0.305909 | 0.374433 | 0.002060 | 0.495813 | 0.402684 | 0.001723 | 0.655705 | 0.571933 | 0.004142 |
| RANSAC | 0.309690 | 0.371916 | 0.002050 | 0.499004 | 0.397801 | 0.001700 | 0.677100 | 0.561157 | 0.003999 |
| RLTS | 0.337584 | 0.325478 | 0.001217 | 0.528356 | 0.377468 | 0.001589 | 0.734638 | 0.546812 | 0.004298 |
| PIE-NET | 0.381966 | 0.632979 | 0.005801 | 1.075164 | 1.088023 | 0.022373 | 2.067681 | 1.881423 | 0.072580 |
| C2 | 0.440779 | 0.093297 | 0.000684 | 0.455316 | 0.089668 | 0.000138 | 0.430818 | 0.186994 | 0.000823 |

## Table 4

| Variant | precision | recall | f1 |
|---|---:|---:|---:|
| V1 | 78.57 ± 2.57 | 84.08 ± 3.05 | 81.17 ± 0.71 |
| V2 | 80.47 ± 1.76 | 89.03 ± 1.41 | 84.51 ± 0.33 |
| V3 | 76.57 ± 2.26 | 85.66 ± 0.49 | 80.85 ± 1.25 |
| V4 | 74.58 ± 6.88 | 87.77 ± 3.07 | 80.43 ± 2.91 |
| V5 | 82.82 ± 2.51 | 88.63 ± 2.20 | 85.59 ± 0.91 |
| Full | 80.73 ± 1.28 | 90.86 ± 1.41 | 85.49 ± 0.50 |
| C2 | 78.10 ± 2.28 | 93.00 ± 1.22 | 84.88 ± 1.02 |

## Table 5

| Method | 0.1% AD(c) | 0.1% AD(r) | 0.1% MSE(r) | 0.5% AD(c) | 0.5% AD(r) | 0.5% MSE(r) | 1% AD(c) | 1% AD(r) | 1% MSE(r) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 0.214171 | 0.180322 | 0.000400 | 0.470241 | 0.185410 | 0.000459 | 0.836468 | 0.193893 | 0.001084 |
| V2 | 0.277501 | 0.235143 | 0.000610 | 0.452671 | 0.263447 | 0.000765 | 0.697646 | 0.323183 | 0.001778 |
| V3 | 0.273265 | 0.142300 | 0.000231 | 0.489418 | 0.115133 | 0.000190 | 0.862304 | 0.138205 | 0.000800 |
| V4 | 0.236669 | 0.176923 | 0.000351 | 0.451486 | 0.178210 | 0.000549 | 0.762741 | 0.190134 | 0.001018 |
| V5 | 0.395639 | 0.161144 | 0.000301 | 0.472779 | 0.176509 | 0.000747 | 0.520791 | 0.165003 | 0.000812 |
| Full | 0.427077 | 0.168798 | 0.000315 | 0.469161 | 0.175955 | 0.000376 | 0.406995 | 0.151771 | 0.000330 |
| C2 | 0.445532 | 0.065932 | 0.000068 | 0.466521 | 0.086581 | 0.000128 | 0.419851 | 0.127403 | 0.000256 |

## Paired sample counts

| Seed | Table 3 at 0.1%, 0.5%, 1% | Table 5 at 0.1%, 0.5%, 1% |
|---|---|---|
| 42 | 61, 66, 65 | 57, 57, 50 |
| 43 | 62, 65, 74 | 57, 59, 50 |
| 44 | 61, 60, 56 | 56, 57, 49 |

For unfiltered soft fits over all 240 positives, see the soft rows of ablation.csv. The hard and soft results answer different questions. Table 4 reports sample standard deviations.
