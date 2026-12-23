"""Audit and summarize classical fits against center-supervised attention."""

import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from eval_classical_center_gt import CLASSICAL, METHODS, METRICS, NATIVE_PLANE_10MM


def infer_units(archive):
    evidence = {}
    with zipfile.ZipFile(archive) as source:
        for shape in ("plane", "curve"):
            a = np.loadtxt(io.BytesIO(source.read(shape + "_3mm_gt_center.txt")))[:80]
            b = np.loadtxt(io.BytesIO(source.read(shape + "_10mm_gt_center.txt")))[:80]
            delta = float(np.median(b[:, 1] - a[:, 1]))
            evidence[shape] = {"3mm_center_y_median": float(np.median(a[:, 1])),
                               "10mm_center_y_median": float(np.median(b[:, 1])),
                               "median_y_difference": delta,
                               "implied_mm_per_coordinate_unit": 7.0 / delta}
    return {"status": "inferred, not independently confirmed",
            "most_likely_unit": "meter", "assumed_mm_per_unit": 1000,
            "basis": "assuming 3mm/10mm names refer to physical thickness; 7 mm corresponds to about 0.007 coordinates",
            "evidence": evidence,
            "published_table_comparison": "not directly comparable: local test uses two held-out scan groups plus extra patchwise noise; paper uses 54 full virtually scanned point clouds"}


def audit(results, methods=METHODS):
    checks = 0
    for result in results:
        native = result.get("native_noise", False)
        expected = len(NATIVE_PLANE_10MM) if native else 1 + len(result["noise_seeds"]) * len(result["noise_percent"])
        assert len(result["conditions"]) == expected
        if native:
            assert [c["noise_percent"] for c in result["conditions"]] == list(NATIVE_PLANE_10MM)
        for condition in result["conditions"]:
            fits = condition["fits"]
            common = sorted(set.intersection(*(set(fits[m]) for m in methods)), key=int)
            assert list(map(int, common)) == condition["common_ids"]
            assert len(common) == condition["common_valid_patches"]
            if native:
                group = NATIVE_PLANE_10MM[condition["noise_percent"]]
                expected_ids = {str(81 * group + hole) for hole in range(80)}
                assert set(fits["Attention+Center-soft"]) == expected_ids
                assert all(set(fits[m]) <= expected_ids for m in methods)
            assert condition["positive_patches"] == (80 if native else 160)
            for method in methods:
                assert len(fits[method]) == condition["coverage"][method]
                for key, ids in (("common_metrics", common),
                                 ("method_valid_metrics", list(fits[method]))):
                    assert len(ids) == condition[key][method]["patches"]
                    dc, dr = [], []
                    for i in ids:
                        fit = fits[method][i]
                        dc.append(np.linalg.norm(np.asarray(fit["center"]) - result["center_targets"][i]))
                        dr.append(fit["radius"] - result["radius_targets"][i])
                    measured = (np.mean(dc), np.abs(dr).mean(), np.square(dr).mean())
                    assert all(np.isfinite(measured))
                    for metric, value in zip(METRICS, measured):
                        assert np.isclose(condition[key][method][metric], value, rtol=0, atol=1e-12)
                    checks += 1
    return checks


def summarize(results, methods=METHODS):
    rows = []
    native = results[0].get("native_noise", False)
    for percent in noise_levels(results[0]):
        conditions = [[c for c in r["conditions"] if c["noise_percent"] == percent] for r in results]
        positive_patches = conditions[0][0]["positive_patches"]
        for method in methods:
            noise_key = "native_noise_percent" if native else "extra_noise_percent"
            row = {"method": method, noise_key: percent,
                   "training_checkpoints": len(results), "noise_draws": len(conditions[0]),
                   "positive_patches": positive_patches,
                   "common_patches_mean": float(np.mean([np.mean([c["common_valid_patches"] for c in runs]) for runs in conditions])),
                   "coverage_mean": float(np.mean([np.mean([c["coverage"][method] / positive_patches for c in runs]) for runs in conditions]))}
            for key, prefix in (("common_metrics", ""), ("method_valid_metrics", "method_valid_")):
                for metric in METRICS:
                    means = [np.mean([c[key][method][metric] for c in runs]) for runs in conditions]
                    row[prefix + metric] = float(np.mean(means))
                    row[prefix + metric + "_training_sd"] = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
            rows.append(row)
    return rows


def noise_levels(result):
    levels = result["noise_percent"]
    return levels if result.get("native_noise", False) else (0.0, *levels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    results = [json.loads(p.read_text()) for p in args.inputs]
    native = results[0].get("native_noise", False)
    noise_key = "native_noise_percent" if native else "extra_noise_percent"
    seeds = [r["checkpoint"]["seed"] for r in results]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated training seed")
    for r in results[1:]:
        if r.get("native_noise", False) != native:
            raise ValueError("Noise protocols differ between test runs")
        for key in ("center_targets", "radius_targets", "noise_seeds", "noise_percent", "test_scan_groups"):
            if r[key] != results[0][key]:
                raise ValueError(f"Mismatched protocol: {key}")
        if r["ransac_calibration"]["selected_multiplier"] != results[0]["ransac_calibration"]["selected_multiplier"]:
            raise ValueError("RANSAC settings differ between test runs")
    checks = audit(results)
    rows = summarize(results)
    comparisons = {}
    for percent in noise_levels(results[0]):
        selected = {r["method"]: r for r in rows if r[noise_key] == percent}
        comparisons[str(percent)] = {}
        for metric in METRICS:
            best = min(CLASSICAL, key=lambda m: selected[m][metric])
            comparisons[str(percent)][metric] = {
                "best_classical": best, "classical_error": selected[best][metric],
                "current_soft_error": selected["Attention+Center-soft"][metric],
                "current_soft_reduction_percent": 100 * (1 - selected["Attention+Center-soft"][metric] / selected[best][metric]),
                "current_hard_error": selected["Attention+Center-hard"][metric],
                "current_hard_reduction_percent": 100 * (1 - selected["Attention+Center-hard"][metric] / selected[best][metric])}
    summary = {"inputs": [str(p.resolve()) for p in args.inputs],
               "training_seeds": seeds, "noise_seeds": results[0]["noise_seeds"],
               "center_ground_truth": results[0]["center_ground_truth"],
               "test_scan_groups": results[0]["test_scan_groups"], "protocol": results[0]["protocol"],
               "ransac_calibration": results[0]["ransac_calibration"],
               "averaging": "average noise draws per checkpoint, then checkpoints; sample SD across checkpoint means",
               "native_noise": native, "audit_checks": checks, "rows": rows,
               "comparison_to_best_classical": comparisons}
    if native:
        summary["conditions_note"] = ("plane_10mm group 9 (0.1%) was monitored during training; "
                                      "groups 10 and 11 were held out. All weights use fixed epoch 60.")
    else:
        summary["unit_inference"] = infer_units(results[0]["center_ground_truth"]["archive"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out_dir / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if native:
        metric_names = {"ad_c": "AD(c)", "ad_r": "AD(r)", "mse_r": "MSE(r)"}
        lookup = {(r["method"], r[noise_key]): r for r in rows}
        with (args.out_dir / "comparison_table.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Method", *(f"{p:g}% {metric_names[k]}"
                                         for p in noise_levels(results[0]) for k in METRICS)])
            for method in METHODS:
                writer.writerow([method, *(lookup[method, p][k]
                                           for p in noise_levels(results[0]) for k in METRICS)])
    else:
        mm_rows = [{"method": r["method"], "extra_noise_percent": r["extra_noise_percent"],
                    "common_patches_mean": r["common_patches_mean"], "coverage_mean": r["coverage_mean"],
                    "ad_c_mm_inferred": 1000 * r["ad_c"], "ad_r_mm_inferred": 1000 * r["ad_r"],
                    "mse_r_mm2_inferred": 1e6 * r["mse_r"]} for r in rows]
        with (args.out_dir / "comparison_inferred_mm.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(mm_rows[0]))
            writer.writeheader()
            writer.writerows(mm_rows)
    for percent in comparisons:
        print('NATIVE NOISE' if native else 'EXTRA NOISE', percent)
        for row in rows:
            if str(row[noise_key]) == percent:
                print(row["method"], *[f'{row[k]:.8f}' for k in METRICS],
                      'coverage', f'{row["coverage_mean"]:.3f}',
                      'common', f'{row["common_patches_mean"]:.1f}')
        print(json.dumps(comparisons[percent]))
    print('AUDIT CHECKS', checks)


if __name__ == "__main__":
    main()
