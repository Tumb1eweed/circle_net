# Circle-Net center and radius refinement experiments

B adds a separate fitting-weight projection of concatenated patch tokens and contextual features.
C adds two iterations of shared learned radial and plane residual reweighting.
D combines B with a channel-wise interpolation gate between patch and contextual features.
E combines D and C. Full is the unchanged point-attention control. V1–V5 follow the existing ablation.

C1 learns separate center and radius weight factors from the same features and normalized radial and plane residuals. After each center solve, the radius is the weighted root mean square of the projected distances from that center.
C2 uses the same radius update and holds the initial fitted center fixed within the two refinement steps. Its initial estimator remains trainable.
C3 blends the current and proposed estimates using separate learned center and radius gates from pooled features, residuals and relative update magnitudes.
Each uses two iterations, with shared parameters across iterations.

All scores are means over seeds 42, 43 and 44 at epoch 60 with identical training groups 0–7, batch size 8, AdamW, 20 warmup epochs and center loss weight 0.5.
The native plane_10mm scans are groups 9, 10 and 11. Group 9 was monitored during training. All three scans informed the experiment design, so these comparisons are exploratory.
Classification uses all 243 patches. Precision, recall and F1 are percentages. Valid counts are mean hard fit counts out of 240 positive patches.
All fitting errors and signed radius bias in these tables are multiplied by 100. CSV values are unscaled. Overall scores pool samples within each seed before averaging seeds.

The hard protocol selects argmax boundary points and requires at least ten detections and a finite positive-radius fit for every model. The shared set may shrink when adding models. The soft protocol uses squared boundary probabilities on all 240 positive patches. Both apply learned weight factors where applicable. C, E and C1–C3 refine both fits.
The hard metrics in the training monitor use a different thresholded confidence calculation before refinement. All comparisons below use eval_fit_bcde.py and fixed final checkpoints.


## Findings

On all 240 positive patches, C1 has the lowest center AD and C2 has the lowest radius AD. C2 improves mean center AD by 3.77% and radius AD by 19.14% relative to Full, but radius MSE rises by 38.74%. Across seeds 42, 43 and 44, radius AD improves in all three, center AD in two and radius MSE in none. At 0.5% noise C2 improves all three errors relative to both Full and C.

Holding the soft estimator fixed, the 163, 163 and 161 shared patches have mean radius MSE of 0.000324 for Full and 0.000126 for C2. On the remaining patches the corresponding values are 0.001069 and 0.002165. The remaining patches include any positive patch where at least one of the 13 models fails the hard-fit criterion. See soft_diagnostics.csv for the per-seed breakdown and absolute radius error quantiles.

On hard fits, C1 and C2 both round to 0.000146 in the overall table. The unrounded means scaled by 100 are 0.000146042 and 0.000146442. Bold formatting uses unrounded scores.

## Hard fits

Average scored patches per seed 162.33

### all

| Model | precision | recall | f1 | valid | ad_c | ad_r | mse_r | bias_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 78.57 | 84.08 | 81.17 | 176.00 | 0.494288 | 0.185750 | 0.000627 | 0.140996 |
| V2 | 80.47 | 89.03 | 84.51 | 171.00 | 0.468572 | 0.272909 | 0.001026 | 0.271793 |
| V3 | 76.57 | 85.66 | 80.85 | 180.00 | 0.528819 | 0.131751 | 0.000392 | 0.110907 |
| V4 | 74.58 | 87.77 | 80.43 | 191.33 | 0.472371 | 0.181625 | 0.000625 | 0.178007 |
| V5 | **82.82** | 88.63 | 85.59 | 174.33 | 0.460806 | 0.168002 | 0.000616 | 0.158372 |
| Full | 80.73 | 90.86 | 85.49 | 185.00 | 0.435828 | 0.166486 | 0.000342 | 0.163837 |
| B | 80.54 | 91.61 | **85.72** | 183.33 | 0.490847 | 0.166381 | 0.000344 | 0.162330 |
| C | 80.34 | 91.02 | 85.34 | 183.67 | 0.563878 | 0.119561 | 0.000221 | 0.061183 |
| D | 80.43 | 90.97 | 85.37 | 182.33 | 0.518381 | 0.155157 | 0.000304 | 0.150038 |
| E | 79.77 | 91.46 | 85.20 | 188.00 | **0.430269** | 0.132040 | 0.000256 | 0.085875 |
| C1 | 80.00 | 92.13 | 85.63 | 184.33 | 0.457132 | 0.095349 | **0.000146** | 0.038769 |
| C2 | 78.10 | **93.00** | 84.88 | **196.67** | 0.444990 | **0.091837** | 0.000146 | 0.014675 |
| C3 | 78.33 | 92.11 | 84.62 | 193.67 | 0.489684 | 0.116176 | 0.000220 | 0.075256 |

### 0.1%

| Model | ad_c | ad_r | mse_r |
|---|---:|---:|---:|
| V1 | **0.212553** | 0.179602 | 0.000399 |
| V2 | 0.279200 | 0.236676 | 0.000616 |
| V3 | 0.272541 | 0.143336 | 0.000233 |
| V4 | 0.235095 | 0.177802 | 0.000353 |
| V5 | 0.394859 | 0.162147 | 0.000302 |
| Full | 0.428203 | 0.169363 | 0.000317 |
| B | 0.457004 | 0.167493 | 0.000318 |
| C | 0.604915 | 0.103457 | 0.000146 |
| D | 0.496725 | 0.155139 | 0.000271 |
| E | 0.466330 | 0.133368 | 0.000208 |
| C1 | 0.381545 | 0.072288 | 0.000084 |
| C2 | 0.444736 | **0.066223** | **0.000068** |
| C3 | 0.524683 | 0.107385 | 0.000155 |

### 0.5%

| Model | ad_c | ad_r | mse_r |
|---|---:|---:|---:|
| V1 | 0.471301 | 0.184588 | 0.000453 |
| V2 | 0.453135 | 0.264386 | 0.000770 |
| V3 | 0.488462 | 0.114740 | 0.000190 |
| V4 | **0.451118** | 0.178213 | 0.000551 |
| V5 | 0.472735 | 0.176439 | 0.000749 |
| Full | 0.468574 | 0.176604 | 0.000379 |
| B | 0.531695 | 0.175595 | 0.000374 |
| C | 0.610635 | 0.120687 | 0.000220 |
| D | 0.551338 | 0.167972 | 0.000350 |
| E | 0.458860 | 0.117984 | 0.000205 |
| C1 | 0.507169 | 0.098975 | 0.000155 |
| C2 | 0.467818 | **0.085969** | **0.000127** |
| C3 | 0.479066 | 0.121992 | 0.000217 |

### 1%

| Model | ad_c | ad_r | mse_r |
|---|---:|---:|---:|
| V1 | 0.836468 | 0.193893 | 0.001084 |
| V2 | 0.697646 | 0.323183 | 0.001778 |
| V3 | 0.862304 | 0.138205 | 0.000800 |
| V4 | 0.762741 | 0.190134 | 0.001018 |
| V5 | 0.520791 | 0.165003 | 0.000812 |
| Full | 0.406995 | 0.151771 | 0.000330 |
| B | 0.482535 | 0.154626 | 0.000338 |
| C | 0.464659 | 0.136620 | 0.000308 |
| D | 0.504798 | 0.140439 | 0.000289 |
| E | **0.356932** | 0.146593 | 0.000366 |
| C1 | 0.484412 | **0.116781** | **0.000205** |
| C2 | 0.419851 | 0.127403 | 0.000256 |
| C3 | 0.461625 | 0.119250 | 0.000294 |

## Soft fits

Average scored patches per seed 240.0

### all

| Model | precision | recall | f1 | valid | ad_c | ad_r | mse_r | bias_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 78.57 | 84.08 | 81.17 | 176.00 | 0.744598 | 0.646267 | 0.020713 | 0.611403 |
| V2 | 80.47 | 89.03 | 84.51 | 171.00 | 0.617001 | 0.647057 | 0.020091 | 0.644932 |
| V3 | 76.57 | 85.66 | 80.85 | 180.00 | 0.828742 | 0.670837 | 0.024841 | 0.654482 |
| V4 | 74.58 | 87.77 | 80.43 | 191.33 | 0.800121 | 0.685526 | 0.023802 | 0.682680 |
| V5 | **82.82** | 88.63 | 85.59 | 174.33 | 0.631053 | 0.530359 | 0.019256 | 0.518492 |
| Full | 80.73 | 90.86 | 85.49 | 185.00 | 0.481504 | 0.194031 | 0.000566 | 0.184917 |
| B | 80.54 | 91.61 | **85.72** | 183.33 | 0.528427 | 0.187320 | 0.000572 | 0.173176 |
| C | 80.34 | 91.02 | 85.34 | 183.67 | 0.568961 | 0.161473 | **0.000490** | 0.119933 |
| D | 80.43 | 90.97 | 85.37 | 182.33 | 0.533470 | 0.186505 | 0.000603 | 0.174938 |
| E | 79.77 | 91.46 | 85.20 | 188.00 | 0.487948 | 0.189136 | 0.000819 | 0.156403 |
| C1 | 80.00 | 92.13 | 85.63 | 184.33 | **0.459381** | 0.167618 | 0.000998 | 0.114766 |
| C2 | 78.10 | **93.00** | 84.88 | **196.67** | 0.463347 | **0.156895** | 0.000785 | 0.096614 |
| C3 | 78.33 | 92.11 | 84.62 | 193.67 | 0.503485 | 0.165299 | 0.000672 | 0.125664 |

### 0.1%

| Model | ad_c | ad_r | mse_r |
|---|---:|---:|---:|
| V1 | **0.328282** | 0.317847 | 0.004027 |
| V2 | 0.373701 | 0.319521 | 0.003718 |
| V3 | 0.426529 | 0.296303 | 0.004931 |
| V4 | 0.399487 | 0.344095 | 0.005536 |
| V5 | 0.495050 | 0.288466 | 0.004739 |
| Full | 0.409416 | 0.180976 | 0.000407 |
| B | 0.460689 | 0.168672 | 0.000351 |
| C | 0.540627 | 0.134605 | 0.000282 |
| D | 0.461565 | 0.166124 | 0.000352 |
| E | 0.457867 | 0.160098 | 0.000363 |
| C1 | 0.398528 | 0.119268 | 0.000823 |
| C2 | 0.449655 | **0.106873** | 0.000611 |
| C3 | 0.493835 | 0.126410 | **0.000257** |

### 0.5%

| Model | ad_c | ad_r | mse_r |
|---|---:|---:|---:|
| V1 | 0.640007 | 0.496471 | 0.012826 |
| V2 | 0.502000 | 0.439827 | 0.008550 |
| V3 | 0.767444 | 0.475083 | 0.013389 |
| V4 | 0.703558 | 0.492344 | 0.011881 |
| V5 | 0.546523 | 0.268992 | 0.003348 |
| Full | 0.514514 | 0.175138 | 0.000403 |
| B | 0.558997 | 0.166177 | 0.000362 |
| C | 0.604744 | 0.136689 | 0.000295 |
| D | 0.565734 | 0.163235 | 0.000370 |
| E | 0.489178 | 0.150163 | 0.000349 |
| C1 | 0.502048 | 0.115999 | 0.000247 |
| C2 | **0.480610** | **0.111279** | **0.000224** |
| C3 | 0.492318 | 0.129682 | 0.000279 |

### 1%

| Model | ad_c | ad_r | mse_r |
|---|---:|---:|---:|
| V1 | 1.265505 | 1.124483 | 0.045285 |
| V2 | 0.975302 | 1.181822 | 0.048005 |
| V3 | 1.292252 | 1.241125 | 0.056202 |
| V4 | 1.297320 | 1.220138 | 0.053988 |
| V5 | 0.851587 | 1.033618 | 0.049683 |
| Full | 0.520582 | 0.225978 | **0.000888** |
| B | 0.565596 | 0.227111 | 0.001003 |
| C | 0.561513 | **0.213125** | 0.000893 |
| D | 0.573111 | 0.230157 | 0.001087 |
| E | 0.516801 | 0.257147 | 0.001746 |
| C1 | 0.477567 | 0.267588 | 0.001923 |
| C2 | **0.459776** | 0.252534 | 0.001520 |
| C3 | 0.524303 | 0.239804 | 0.001480 |

## Reproduction

Use the project environment with the training HDF5 file installed and CENTER_ARCHIVE set to the annotated ZIP. To regenerate all checkpoints in fresh directories run

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 42 43 44; do
  for model in C1 C2 C3 B C D E point_attention fit concat_uniform fit_uniform concat_fit se_fit; do
    folder=$model
    case "$model" in
      point_attention) folder=full ;;
      fit) folder=center_only ;;
    esac
    python train_v2.py --model "$model" --seed "$seed" --center-archive "$CENTER_ARCHIVE" --out-dir "log/replay/${folder}_seed${seed}"
  done
done
python eval_fit_bcde.py --previous log/replay --controls log/replay --runs log/replay --geometry-runs log/replay --center-archive "$CENTER_ARCHIVE" --out results/replay
```

The reported run reused the 30 V1–V5, Full and B–E checkpoints. See checkpoints.csv for hashes and parameter counts, validity.csv for positive patch inclusion, per_seed.csv for paired scores and summary.csv for means and sample standard deviations.
