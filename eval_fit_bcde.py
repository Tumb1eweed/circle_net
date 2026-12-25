"""Compare V1--V5, Full, B--E and optionally C1--C3 on the same three plane_10mm scans."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from circle_center_gt import load_center_ground_truth
from model_ablation import ABLATION_MODELS, CircleNetUniform
from model_point_attention import CircleNetPointAttention
from model_refinement import CircleNetExperiment, EXPERIMENTS, GEOMETRY_MODELS
from model_v2 import CircleNetV2
from repro_model import weighted_circle_fit
from train_v2 import BALANCED_GROUPS, CirclePatchesV2, RADII, ROOT

MODELS = {**ABLATION_MODELS, "fit": CircleNetV2,
          "point_attention": CircleNetPointAttention, **EXPERIMENTS}
BASE = {"V1": "concat_uniform", "V2": "fit_uniform", "V3": "concat_fit",
        "V4": "se_fit", "V5": "fit", "Full": "point_attention"}
SCANS = {"0.1%": 9, "0.5%": 10, "1%": 11}
SEEDS = (42, 43, 44)
METRICS = ("precision", "recall", "f1", "valid", "common", "ad_c", "ad_r", "mse_r", "bias_r")


def checkpoint(path, name, seed, meta, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    settings = dict(model=name, seed=seed, center_loss_weight=0.5, epochs=60,
                    batch_size=8, lr=3e-4, warmup_epochs=20, split_protocol="balanced")
    if (state["epoch"] != 59 or cfg["groups"] != BALANCED_GROUPS
            or cfg["center_supervision"]["archive_sha256"] != meta["archive_sha256"]
            or any(cfg["args"][k] != v for k, v in settings.items())):
        raise ValueError(f"Unexpected training protocol: {path}")
    model = MODELS[name]()
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, data, device, threshold=None):
    parts = []
    for idx in torch.arange(len(data)).split(8):
        q, context = data.query[idx].to(device), data.context[idx].to(device)
        experiment = isinstance(model, CircleNetExperiment)
        if experiment:
            logits, w, n, features = model(q, context, return_features=True)
        else:
            logits, w, n = model(q, context)
        probability = logits.softmax(-1)[..., 1]
        mask = logits.argmax(-1) == 1 if threshold is None else probability >= threshold
        multiplier = 1 if isinstance(model, CircleNetUniform) else 0.05 + 0.95 * w.sigmoid()
        results = [mask]
        for weight in (mask.float(), probability.square()):
            if experiment:
                c, r, _ = model.solve_masked(q, weight, w, n, features)
            else:
                c, r = weighted_circle_fit(q, weight * multiplier, n, ridge=1e-4)
            results.extend((c, r))
        parts.append([x.cpu() for x in results])
    return [torch.cat(x).numpy() for x in zip(*parts)]


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = CirclePatchesV2("test", groups={"test": tuple(SCANS.values())})
    centers, meta = load_center_ground_truth(data, args.center_archive, ROOT / "data/circle_data/data.hdf5")
    ids = np.asarray(data.ids)
    labels = data.labels.numpy() == 1
    positive = data.radius_codes.numpy() >= 0
    radii = RADII[data.radius_codes].numpy().astype(float)
    calibration = {}
    if args.calibrated:
        from eval_table4_calibrated import NAMES, OUT, REFERENCE
        with (OUT / "per_seed.csv").open() as f:
            calibration = {(r["variant"], int(r["seed"]), r["scope"]): r for r in csv.DictReader(f)}
        with (REFERENCE / "checkpoints.csv").open() as f:
            hashes = {(r["variant"], int(r["seed"])): r["sha256"] for r in csv.DictReader(f)}
    variants = BASE.copy()
    decoupling = args.c4_runs or args.swap_only
    if decoupling:
        if not args.table5:
            variants.clear()
        variants.update({"C2": "C2", "C2_swap": "C2"})
        if args.c4_runs:
            variants.update({"C4": "C4", "C4_shared": "C4"})
        normals = data.normals.numpy().astype(float)
        normals[positive] /= np.linalg.norm(normals[positive], axis=1, keepdims=True)
        metrics = (*METRICS, "plane_ad", "normal_ad")
    else:
        metrics = METRICS
    if args.c2_only:
        variants["C2"] = "C2"
    elif not decoupling and not args.base_only:
        variants.update({k: k for k in EXPERIMENTS if k not in GEOMETRY_MODELS and k != "C4"})
        if args.geometry_runs:
            variants.update({k: k for k in GEOMETRY_MODELS})
    rows, manifest, samples, diagnostics = [], [], [], []
    for seed in SEEDS:
        pred = {}
        for variant, name in variants.items():
            root, folder = args.runs, name
            if variant in ("V5", "Full"):
                root = args.previous
                folder = "full" if variant == "Full" else "center_only"
            elif variant in ("C4", "C4_shared"):
                root = args.c4_runs
            elif variant == "C2_swap" or variant in GEOMETRY_MODELS:
                root = args.geometry_runs
            elif variant in BASE:
                root = args.controls
            path = root / f"{folder}_seed{seed}" / "last_model.pth"
            model = checkpoint(path, name, seed, meta, device)
            if variant in ("C2_swap", "C4_shared"):
                swapped = MODELS["C4" if variant == "C2_swap" else "C2"]()
                swapped.load_state_dict(model.state_dict())
                model = swapped.to(device).eval()
            threshold = None
            if args.calibrated:
                if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[variant, seed]:
                    raise ValueError(f"Checkpoint differs from Table 4: {path}")
                threshold = float(calibration[NAMES[variant], seed, "all"]["threshold"])
            pred[variant] = predict(model, data, device, threshold)
            manifest.append(dict(variant=variant, seed=seed, parameters=sum(x.numel() for x in model.parameters()),
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        success = {k: positive & (m.sum(1) >= 10) & np.isfinite(c).all(1) & np.isfinite(r) & (r > 0)
                   for k, (m, c, r, _, _) in pred.items()}
        common = np.logical_and.reduce(list(success.values()))
        for j in np.flatnonzero(positive):
            samples.append(dict(seed=seed, patch=int(ids[j]), common=int(common[j]),
                                **{k: int(v[j]) for k, v in success.items()}))
        for scope, group in {"all": None, **SCANS}.items():
            chosen = np.ones(len(ids), bool) if group is None else ids // 81 == group
            for variant, (m, ch, rh, cs, rs) in pred.items():
                tp = int((m[chosen] & labels[chosen]).sum())
                n_pred, n_gt = int(m[chosen].sum()), int(labels[chosen].sum())
                if args.calibrated:
                    ref = calibration[NAMES[variant], seed, scope]
                    if (tp, n_pred-tp, n_gt-tp) != tuple(int(ref[k]) for k in ("tp", "fp", "fn")):
                        raise ValueError(f"Table 4 mask counts differ for {variant} {seed} {scope}")
                if args.geometry_runs:
                    for subset, eligible in (("all", positive), ("shared", common), ("excluded", positive & ~common)):
                        index = chosen & eligible
                        if not index.any():
                            continue
                        err = np.abs(rs[index] - radii[index])
                        diagnostics.append(dict(seed=seed, scope=scope, variant=variant, subset=subset,
                                                count=len(err), ad_c=np.linalg.norm(cs[index]-centers[index], axis=1).mean(),
                                                ad_r=err.mean(), mse_r=np.square(err).mean(), median=np.median(err),
                                                p95=np.quantile(err, 0.95), maximum=err.max()))
                for protocol, c, r, keep in (("hard", ch, rh, common), ("soft", cs, rs, positive)):
                    scored = chosen & keep
                    if not scored.any() or not np.isfinite(c[scored]).all() or not (r[scored] > 0).all() or not np.isfinite(r[scored]).all():
                        raise ValueError((seed, scope, variant, protocol))
                    error = r[scored] - radii[scored]
                    rows.append(dict(protocol=protocol, scope=scope, variant=variant, seed=seed,
                                     precision=100*tp/max(n_pred, 1), recall=100*tp/n_gt, f1=200*tp/(n_pred+n_gt),
                                     valid=int((success[variant] & chosen).sum()), common=int(scored.sum()),
                                     ad_c=np.linalg.norm(c[scored]-centers[scored], axis=1).mean(),
                                     ad_r=np.abs(error).mean(), mse_r=np.square(error).mean(), bias_r=error.mean()))
                    if decoupling:
                        delta = c[scored] - centers[scored]
                        height = np.sum(delta * normals[scored], axis=1)
                        planar = delta - height[:, None] * normals[scored]
                        rows[-1].update(plane_ad=np.linalg.norm(planar, axis=1).mean(),
                                        normal_ad=np.abs(height).mean())
        print("Evaluated seed", seed, "common hard fits", common.sum(), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "per_seed.csv", rows)
    save(args.out / "validity.csv", samples)
    save(args.out / "checkpoints.csv", manifest)
    if diagnostics:
        save(args.out / "soft_diagnostics.csv", diagnostics)
    summary = []
    for key in dict.fromkeys((r["protocol"], r["scope"], r["variant"]) for r in rows):
        group = [r for r in rows if (r["protocol"], r["scope"], r["variant"]) == key]
        row = dict(zip(("protocol", "scope", "variant"), key))
        for metric in metrics:
            values = [r[metric] for r in group]
            row[metric] = np.mean(values)
            row[metric+"_sd"] = np.std(values, ddof=1)
        summary.append(row)
    save(args.out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center-archive", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=ROOT / "log/ablation_current_20261211")
    parser.add_argument("--controls", type=Path, default=ROOT / "log/ablation_extended_20261212_fixed")
    parser.add_argument("--runs", type=Path, default=ROOT / "log/fit_bcde")
    parser.add_argument("--out", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--base-only", action="store_true")
    selection.add_argument("--geometry-runs", type=Path, help="include C1, C2 and C3 from this directory")
    selection.add_argument("--c2-only", type=Path, help="add only C2 to the six paper controls")
    selection.add_argument("--c4-runs", type=Path, help="compare C2, inference-only swap and trained C4")
    selection.add_argument("--swap-only", action="store_true", help="evaluate C2 with and without solver swap")
    parser.add_argument("--table5", action="store_true", help="include six paper controls in C4 comparison")
    parser.add_argument("--c2-runs", type=Path, default=ROOT / "log/fit_c123")
    parser.add_argument("--calibrated", action="store_true", help="freeze Table 4 thresholds for --c2-only")
    args = parser.parse_args()
    if args.calibrated and not args.c2_only:
        parser.error("--calibrated requires --c2-only")
    if args.c4_runs or args.swap_only:
        args.geometry_runs = args.c2_runs
    if args.c2_only:
        args.geometry_runs = args.c2_only
    evaluate(args)
