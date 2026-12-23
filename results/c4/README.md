# Boundary-only center estimation

C4 estimates the center from the squared boundary probability during inference, or uniform weights over selected boundary points for the hard ablation. The teacher-mask schedule matches C2. Given that center, C4 initializes the radius using learned weights and the projected RMS distance, then runs both C2 radius updates. The backbone and gradient paths through the center remain shared. C2 and C4 each have 623,815 parameters. C2 remains the default.

## Evaluation

Compare C2 and C4 at epoch 60 across seeds 42, 43 and 44. C2_swap uses C2 weights with the C4 solver. C4_shared uses C4 weights with the C2 solver. These two controls require no retraining. The six paper controls use the names V1 through V5 and Full, where Full corresponds to Variant_6 in the manuscript.

The CSV files contain unscaled errors, precision, recall and F1 in percent, and sample standard deviations across training seeds. Each seed uses the same three plane_10mm scans, groups 9 through 11. Group 9 was monitored during validation. Groups 10 and 11 were excluded from training and validation. These scans have informed model development. Each noise level corresponds to one scan.

- Soft fitting uses all 240 positive patches. The plane_ad and normal_ad fields measure mean in-plane distance and mean absolute displacement along the ground-truth normal.
- Hard fitting uses argmax boundary selection and requires at least ten selected points. Pairwise comparisons share 194, 189 and 176 valid fits. Including the paper controls leaves 164, 165 and 162 valid fits. This changes the second seed by one patch relative to the existing C2 experiment files in this repository.

## Mean errors times 100 on all soft fits

| Noise | Variant | AD(c) | AD(r) | MSE(r) |
|---|---|---:|---:|---:|
| 0.1% | C2 | 0.449655 | 0.106873 | 0.000611 |
| 0.1% | C4 | 0.288426 | 0.111419 | 0.000222 |
| 0.5% | C2 | 0.480610 | 0.111279 | 0.000224 |
| 0.5% | C4 | 0.478341 | 0.116039 | 0.000236 |
| 1% | C2 | 0.459776 | 0.252534 | 0.001520 |
| 1% | C4 | 0.610506 | 0.256950 | 0.001669 |
| All | C2 | 0.463347 | 0.156895 | 0.000785 |
| All | C4 | 0.459091 | 0.161470 | 0.000709 |

Across all seeds C4 reduces the center error at 0.1% and increases it at 1% under both protocols. On the 0.1% scan, soft fitting reduces normal displacement from 0.368645 to 0.149111 while mean in-plane error increases from 0.223948 to 0.236153. The mean radius absolute error increases on all three scans under soft fitting.

## Reproduction

Run from the project root with the data, center archive and C2 checkpoints under log/fit_c123. The last command also needs the six paper control checkpoints.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CENTER_ARCHIVE=data/circle_data/datacreat3.zip
for seed in 42 43 44; do
  python train_v2.py --model C4 --seed "$seed" --out-dir "log/fit_c4/C4_seed$seed"
done
python eval_fit_bcde.py --center-archive "$CENTER_ARCHIVE" --c4-runs log/fit_c4 --out log/fit_c4/pair
python eval_fit_bcde.py --center-archive "$CENTER_ARCHIVE" --c4-runs log/fit_c4 --table5 --out log/fit_c4/table5
```
