#!/usr/bin/env bash
# Run from the repository root with the reproduction environment active.
set -euo pipefail
: "${CENTER_ARCHIVE:?Set CENTER_ARCHIVE to datacreat3.zip}"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=log/c2_tables
mkdir -p "$out"
models=(log/fit_c123/C2_seed4{2,3,4}/last_model.pth)
python eval_native_boundary.py --ours "${models[@]}" \
    --pie log/native_boundary_20261211/pie_seed4{2,3,4}.pth \
    --ec log/native_boundary_20261211/ec_weights/generator.npz --out-dir "$out/boundary"
base=(python eval_classical_center_gt.py --native-noise --center-archive "$CENTER_ARCHIVE")
"${base[@]}" --mode calibrate --checkpoints "${models[@]}" --out "$out/cal.json"
for i in 0 1 2; do
    "${base[@]}" --mode test --checkpoints "${models[i]}" --ransac-config "$out/cal.json" --out "$out/fit$i.json"
done
python update_native_table3.py --fit-runs "$out"/fit{0,1,2}.json \
    --boundary-summary "$out/boundary/summary.json" --out-dir "$out/fitting"
python eval_fit_bcde.py --center-archive "$CENTER_ARCHIVE" --c2-only log/fit_c123 --out "$out/ablation"
python summarize_c2_tables.py
