"""Re-evaluate the Table 4 checkpoints with Table 2 threshold selection."""
import csv
import hashlib

import numpy as np
import torch

from eval_fit_bcde import BASE, MODELS, SCANS, SEEDS, save
from eval_native_boundary import NATIVE_CALIBRATION_GROUP, counts, metrics, thresholds
from train_v2 import CirclePatchesV2, ROOT

OUT = ROOT / "results/table4_calibrated"
REFERENCE = ROOT / "results/c2_tables"
NAMES = {**{f"V{i}": f"Variant_{i}" for i in range(1, 6)}, "Full": "Variant_6", "C2": "Full"}


def average_precision(scores, truth):
    """Non-interpolated AP in percent, evaluated once per distinct score."""
    order = np.argsort(-scores.ravel(), kind="stable")
    sorted_scores = scores.ravel()[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(order) - 1]
    tp = np.cumsum(truth.ravel()[order])[ends]
    return 100 * np.dot(np.diff(tp, prepend=0), tp / (ends + 1)) / tp[-1]


def load(variant, seed, digest, device):
    name = BASE.get(variant, variant)
    folder, prefix = {
        "C2": ("fit_c123", "C2"),
        "Full": ("ablation_current_20261211", "full"),
        "V5": ("ablation_current_20261211", "center_only"),
    }.get(variant, ("ablation_extended_20261212_fixed", name))
    path = ROOT / "log" / folder / f"{prefix}_seed{seed}" / "last_model.pth"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected Table 4 checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = MODELS[name]()
    model.load_state_dict(state["model"])
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, data, device):
    logits = torch.cat([model(q.to(device), c.to(device))[0].cpu()
                        for q, c in zip(data.query.split(8), data.context.split(8))])
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid boundary logits")
    scores = logits.to(device).softmax(-1)[..., 1].cpu().numpy()
    return scores, logits.argmax(-1).numpy() == 1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = CirclePatchesV2("val", groups={"val": (NATIVE_CALIBRATION_GROUP,)})
    data = CirclePatchesV2("test", groups={"test": tuple(SCANS.values())})
    val_y, y = val.labels.numpy() == 1, data.labels.numpy() == 1
    groups = np.asarray(data.ids) // 81
    masks = {"all": groups >= 0, **{k: groups == v for k, v in SCANS.items()}}
    with (REFERENCE / "checkpoints.csv").open() as f:
        hashes = {(r["variant"], int(r["seed"])): r["sha256"] for r in csv.DictReader(f)}
    rows = []
    for key, variant in NAMES.items():
        for seed in SEEDS:
            model = load(key, seed, hashes[key, seed], device)
            t, vf = thresholds(predict(model, val, device)[0], val_y)
            scores, fixed = predict(model, data, device)
            for scope, ix in masks.items():
                s, truth = scores[ix], y[ix]
                stats = counts(s >= t, truth)
                rows.append(dict(variant=variant, seed=seed, scope=scope, threshold=t,
                                 val_f1=vf, **stats, **metrics(**stats),
                                 ap=average_precision(s, truth),
                                 fixed_f1=metrics(**counts(fixed[ix], truth))["f1"]))
        print(variant, "complete", flush=True)
    summary = []
    for scope in masks:
        for variant in NAMES.values():
            runs = [r for r in rows if r["variant"] == variant and r["scope"] == scope]
            item = dict(variant=variant, scope=scope)
            for metric in ("precision", "recall", "f1", "ap", "fixed_f1"):
                values = [r[metric] for r in runs]
                item[metric] = np.mean(values)
                item[metric + "_sd"] = np.std(values, ddof=1)
            summary.append(item)
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "per_seed.csv", rows)
    save(OUT / "summary.csv", summary)


if __name__ == "__main__":
    main()
