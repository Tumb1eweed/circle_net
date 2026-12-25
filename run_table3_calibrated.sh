#!/usr/bin/env bash
set -euo pipefail
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=log/table3_calibrated
boundary=log/c2_tables/boundary/summary.json
models=(log/fit_c123/C2_seed4{2,3,4}/last_model.pth)
base=(python eval_classical_center_gt.py --native-noise --boundary-summary "$boundary"
      --center-archive "${CENTER_ARCHIVE:-data/circle_data/datacreat3.zip}")
mkdir -p "$out"
"${base[@]}" --mode calibrate --checkpoints "${models[@]}" --out "$out/cal.json"
for i in 0 1 2; do
    "${base[@]}" --mode test --checkpoints "${models[i]}" --ransac-config "$out/cal.json" --out "$out/fit$i.json" >"$out/fit$i.log"
done
python update_native_table3.py --fit-runs "$out"/fit{0,1,2}.json --boundary-summary "$boundary" --out-dir "$out/fitting"
