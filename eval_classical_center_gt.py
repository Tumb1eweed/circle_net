"""Compare classical circle fits and the center-supervised attention model.

RANSAC's robust residual threshold multiplier is selected on validation data.
All test table errors use common valid patches and author-provided centers.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from circle_center_gt import load_center_ground_truth
from eval_all_fits_noise import hyper, lift, lls, project, ransac, rlts_approx
from model_refinement import EXPERIMENTS, CircleNetExperiment
from model_point_attention import CircleNetPointAttention
from repro_model import weighted_circle_fit
from train_v2 import BALANCED_GROUPS, CirclePatchesV2, RADII


CLASSICAL = ("Hyper", "LLS", "RANSAC", "RLTS-approx")
METHODS = (*CLASSICAL, "Attention+Center-soft", "Attention+Center-hard")
METRICS = ("ad_c", "ad_r", "mse_r")
MULTIPLIERS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
NATIVE_PLANE_10MM = {0.1: 9, 0.5: 10, 1.0: 11}
NATIVE_CALIBRATION_GROUP = 8


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if (config["groups"] != BALANCED_GROUPS or config["model_type"] not in ("point_attention", "C2", "C4")
            or not config.get("center_supervision") or checkpoint["epoch"] != 59):
        raise ValueError(f"Expected a center-supervised, balanced epoch-60 checkpoint: {path}")
    builder = CircleNetPointAttention if config["model_type"] == "point_attention" else EXPERIMENTS[config["model_type"]]
    model = builder().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "seed": config["args"]["seed"], "config": config}


@torch.inference_mode()
def extract_cases(model, dataset, query, context, centers, batch_size, device,
                  threshold=0.5, expected=None):
    cases, masks_by_batch = [], []
    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))
        q, c = query[start:end].to(device), context[start:end].to(device)
        if isinstance(model, CircleNetExperiment):
            logits, weights, normal, features = model(q, c, return_features=True)
            center, radius, _ = model.fit(q, logits, weights, normal, features=features)
        else:
            logits, weights, normal = model(q, c)
            center, radius, _ = model.fit(q, logits, weights, normal)
        probability = logits.softmax(-1)[..., 1]
        mask = probability >= threshold
        confidence = probability.square() * (0.05 + 0.95 * weights.sigmoid())
        if isinstance(model, CircleNetExperiment):
            hard_center, hard_radius, _ = model.solve_masked(
                q, probability.square() * mask, weights, normal, features)
        else:
            hard_center, hard_radius = weighted_circle_fit(q, confidence * mask, normal, ridge=1e-4)
        xyz, masks = q.cpu().numpy(), mask.cpu().numpy()
        masks_by_batch.append(masks)
        cc, rr = center.cpu().numpy(), radius.cpu().numpy()
        hc, hr = hard_center.cpu().numpy(), hard_radius.cpu().numpy()
        for j, index in enumerate(range(start, end)):
            code = int(dataset.radius_codes[index])
            if code < 0:
                continue
            cases.append({"id": dataset.ids[index], "target_center": centers[index],
                          "target_radius": float(RADII[code]), "radius_code": code,
                          "projection": project(xyz[j, masks[j]]),
                          "soft": (cc[j], float(rr[j])),
                          "hard": (hc[j], float(hr[j])) if masks[j].sum() >= 10 else None})
    if expected is not None:
        masks = np.concatenate(masks_by_batch)
        truth = dataset.labels.numpy() == 1
        for noise, group in NATIVE_PLANE_10MM.items():
            ix = np.asarray(dataset.ids) // 81 == group
            pred, gt = masks[ix], truth[ix]
            actual = dict(tp=int((pred & gt).sum()), fp=int((pred & ~gt).sum()), fn=int((~pred & gt).sum()))
            if actual != expected[noise]:
                raise ValueError(f"Table 2 boundary counts differ at {noise}%")
    return cases


def residual_scale(xy):
    """Estimate existing plus added radial noise from observations alone."""
    initial = hyper(xy)
    if initial is None:
        initial = lls(xy)
    extent = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
    if initial is None:
        return max(1e-6, 0.01 * extent)
    residual = np.linalg.norm(xy - initial[0], axis=1) - initial[1]
    mad = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    return max(mad, 0.001 * extent, 1e-6)


def finite_fit(fit):
    return (fit is not None and np.isfinite(fit[0]).all() and
            np.isfinite(fit[1]) and fit[1] > 0)


def stats(fits, targets, ids):
    if not ids:
        return {"patches": 0, "ad_c": None, "ad_r": None, "mse_r": None}
    center_errors, radius_errors = [], []
    for i in ids:
        fit = fits[i]
        target = targets[i]
        center_errors.append(np.linalg.norm(np.asarray(fit["center"]) - target["target_center"]))
        radius_errors.append(fit["radius"] - target["target_radius"])
    return {"patches": len(ids), "ad_c": float(np.mean(center_errors)),
            "ad_r": float(np.abs(radius_errors).mean()),
            "mse_r": float(np.square(radius_errors).mean())}


def score_cases(cases, multiplier, noise_seed):
    fits = {name: {} for name in METHODS}
    targets = {case["id"]: case for case in cases}
    for case in cases:
        i = case["id"]
        candidates = {"Attention+Center-soft": case["soft"], "Attention+Center-hard": case["hard"]}
        if case["projection"] is not None:
            origin, axes, xy = case["projection"]
            seed = noise_seed * 1000003 + i
            threshold = multiplier * residual_scale(xy)
            candidates.update({
                "Hyper": lift(hyper(xy), origin, axes),
                "LLS": lift(lls(xy), origin, axes),
                "RANSAC": lift(ransac(xy, np.random.default_rng(seed), threshold), origin, axes),
                "RLTS-approx": lift(rlts_approx(xy, np.random.default_rng(seed + 7919)), origin, axes),
            })
        for method, fit in candidates.items():
            if finite_fit(fit):
                fits[method][i] = {"center": np.asarray(fit[0]).tolist(), "radius": float(fit[1])}
    common = sorted(set.intersection(*(set(v) for v in fits.values())))
    pairwise = {}
    for method in CLASSICAL:
        ids = sorted(set(fits[method]) & set(fits["Attention+Center-hard"]))
        pairwise[method] = {name: stats(fits[name], targets, ids)
                            for name in (method, "Attention+Center-soft", "Attention+Center-hard")}
    return {"positive_patches": len(cases), "common_ids": common,
            "common_valid_patches": len(common),
            "coverage": {name: len(value) for name, value in fits.items()},
            "common_metrics": {name: stats(value, targets, common) for name, value in fits.items()},
            "method_valid_metrics": {name: stats(value, targets, sorted(value)) for name, value in fits.items()},
            "pairwise": pairwise, "fits": fits}


def noisy_inputs(dataset, percent, seed):
    generator = torch.Generator().manual_seed(seed)
    q_noise = torch.randn(dataset.query.shape, generator=generator)
    c_noise = torch.randn(dataset.context.shape, generator=generator)
    diagonal = (dataset.query.amax(1) - dataset.query.amin(1)).norm(dim=-1)
    sigma = (percent / 100 * diagonal)[:, None, None]
    return dataset.query + sigma * q_noise, dataset.context + sigma * c_noise


def boundary_threshold(args, checkpoint):
    if not args.boundary_summary:
        return 0.5
    summary = json.loads(args.boundary_summary.read_text())
    if not args.native_noise or summary["calibration_group"] != NATIVE_CALIBRATION_GROUP:
        raise ValueError("Expected native noise and Table 2 validation group")
    if checkpoint["sha256"] not in {hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                    for p in summary["models"]["ours"]}:
        raise ValueError("Unknown Table 2 checkpoint")
    return summary["calibration"]["Ours"][str(checkpoint["seed"])]["threshold"]


def calibrate(args, device):
    groups = ({"val": (NATIVE_CALIBRATION_GROUP,)} if args.native_noise else BALANCED_GROUPS)
    dataset = CirclePatchesV2("val", h5_path=args.hdf5, groups=groups)
    centers, metadata = load_center_ground_truth(dataset, args.center_archive, args.hdf5)
    scores = {str(k): [] for k in MULTIPLIERS}
    checkpoints = []
    for path in args.checkpoints:
        model, checkpoint = load_model(path, device)
        checkpoint["boundary_threshold"] = boundary_threshold(args, checkpoint)
        checkpoints.append(checkpoint)
        for percent in ((1.0,) if args.native_noise else (0.0, 0.5, 1.0)):
            query, context = ((dataset.query, dataset.context) if args.native_noise else
                              noisy_inputs(dataset, percent, 907))
            cases = extract_cases(model, dataset, query, context, centers, args.batch_size, device,
                                  checkpoint["boundary_threshold"])
            for case in cases:
                if case["projection"] is None:
                    for k in MULTIPLIERS:
                        scores[str(k)].append(2.0)
                    continue
                origin, axes, xy = case["projection"]
                scale = residual_scale(xy)
                for k in MULTIPLIERS:
                    fit = lift(ransac(xy, np.random.default_rng(907 * 1000003 + case["id"]), k * scale), origin, axes)
                    loss = 2.0
                    if finite_fit(fit):
                        loss = (np.linalg.norm(fit[0] - case["target_center"]) +
                                abs(fit[1] - case["target_radius"])) / case["target_radius"]
                    scores[str(k)].append(float(loss))
            print(json.dumps({"validation_checkpoint_seed": checkpoint["seed"],
                              "noise_percent": percent}), flush=True)
        del model
    means = {k: float(np.mean(v)) for k, v in scores.items()}
    best = min(means, key=means.get)
    output = {"selected_multiplier": float(best), "validation_scores": means,
              "native_noise": args.native_noise,
              "objective": "mean (center distance + absolute radius error) / nominal radius; invalid fit penalty 2",
              "validation_scan_groups": groups["val"],
              "validation_noise_seed": None if args.native_noise else 907,
              "validation_noise_percent": [1.0] if args.native_noise else [0, 0.5, 1.0],
              "test_used_for_selection": False,
              "threshold": "multiplier * max(radial residual MAD*1.4826 from Hyper/LLS, 0.001*projected bbox diagonal, 1e-6)",
              "checkpoints": checkpoints, "center_ground_truth": metadata}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected_multiplier": float(best), "validation_scores": means}), flush=True)


def test(args, device):
    if len(args.checkpoints) != 1 or args.ransac_config is None:
        raise ValueError("Test mode expects one checkpoint and --ransac-config")
    calibration = json.loads(args.ransac_config.read_text())
    model, checkpoint = load_model(args.checkpoints[0], device)
    if checkpoint["sha256"] not in {c["sha256"] for c in calibration["checkpoints"]}:
        raise ValueError("Checkpoint does not match validation calibration")
    threshold = boundary_threshold(args, checkpoint)
    calibrated = next(c for c in calibration["checkpoints"] if c["sha256"] == checkpoint["sha256"])
    if threshold != calibrated.get("boundary_threshold", 0.5):
        raise ValueError("RANSAC calibration used a different boundary threshold")
    if calibration.get("native_noise", False) != args.native_noise:
        raise ValueError("RANSAC calibration must use the same noise protocol")
    scan_groups = (tuple(NATIVE_PLANE_10MM.values()) if args.native_noise else BALANCED_GROUPS["test"])
    dataset = CirclePatchesV2("test", h5_path=args.hdf5, groups={"test": scan_groups})
    centers, metadata = load_center_ground_truth(dataset, args.center_archive, args.hdf5)
    if metadata["archive_sha256"] != calibration["center_ground_truth"]["archive_sha256"]:
        raise ValueError("Center source does not match validation calibration")
    output = {"checkpoint": checkpoint, "center_ground_truth": metadata,
              "ransac_calibration": calibration, "test_scan_groups": scan_groups,
              "native_noise": args.native_noise,
              "noise_seeds": [] if args.native_noise else args.seeds,
              "noise_percent": list(NATIVE_PLANE_10MM) if args.native_noise else args.noise_percent,
              "center_targets": {str(i): c.tolist() for i, c in zip(dataset.ids, centers)},
              "radius_targets": {str(i): float(RADII[int(code)])
                                 for i, code in zip(dataset.ids, dataset.radius_codes) if code >= 0},
              "protocol": {
                  "boundary_threshold": threshold,
                  "inputs": f"shared classical fit inputs (p>={threshold}, minimum 10)",
                  "soft": "current model learned soft mask and normal, scored on identical common patches",
                  "hard": "current model learned weights/normal restricted to same hard boundary points",
                  "noise": ("native plane_10mm scans; groups 9/10/11 = 0.1/0.5/1.0%; no added perturbation"
                            if args.native_noise else "independent added Gaussian l0/l1 XYZ noise, percent of original l0 bounding-box diagonal"),
                  "units": "original HDF5 coordinates; MSE uses squared coordinates",
                  "RLTS-approx": "existing 70%-trimmed Hyper approximation, 16 random starts, 6 iterations; not exact RLTS",
                  "PIE-NET": "not evaluated; compatible adapted checkpoint unavailable locally"},
              "conditions": []}

    def run(percent, seed, cases=None):
        if cases is None:
            query, context = noisy_inputs(dataset, percent, seed if seed is not None else 0)
            cases = extract_cases(model, dataset, query, context, centers, args.batch_size, device)
        result = score_cases(cases, calibration["selected_multiplier"], seed if seed is not None else 0)
        output["conditions"].append({"noise_percent": percent, "noise_seed": seed, **result})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps({"training_seed": checkpoint["seed"], "noise_percent": percent,
                          "noise_seed": seed, "common_patches": result["common_valid_patches"],
                          "metrics": result["common_metrics"]}), flush=True)

    if args.native_noise:
        expected = None
        if args.boundary_summary:
            details = json.loads(args.boundary_summary.read_text())["details"]
            expected = {p: details[f"{p:g}%"]["Ours"]["counts_by_seed"][str(checkpoint["seed"])]
                        for p in NATIVE_PLANE_10MM}
        cases = extract_cases(model, dataset, dataset.query, dataset.context, centers,
                              args.batch_size, device, threshold, expected)
        for percent, group in NATIVE_PLANE_10MM.items():
            run(percent, None, [case for case in cases if case["id"] // 81 == group])
    else:
        run(0.0, None)
        for seed in args.seeds:
            for percent in args.noise_percent:
                run(percent, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "test"), required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--center-archive", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, default=Path(__file__).resolve().parent / "data/circle_data/data.hdf5")
    parser.add_argument("--boundary-summary", type=Path, help="Table 2 summary with per-seed thresholds")
    parser.add_argument("--ransac-config", type=Path)
    parser.add_argument("--native-noise", action="store_true", help="evaluate the three original plane_10mm scans")
    parser.add_argument("--seeds", nargs="+", type=int, default=(101, 102, 103, 104, 105))
    parser.add_argument("--noise-percent", nargs="+", type=float, default=(0.1, 0.5, 1.0))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (calibrate if args.mode == "calibrate" else test)(args, device)


if __name__ == "__main__":
    main()
