"""Table 2-style pointwise metrics on the original plane_10mm noise scans."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
import torch

from ec_boundary import EcBoundary
from eval_classical_center_gt import NATIVE_CALIBRATION_GROUP, NATIVE_PLANE_10MM, load_model
from pie_boundary import PieBoundary, geometry
from train_v2 import BALANCED_GROUPS, CirclePatchesV2


METRICS = ('precision', 'recall', 'f1')
NEIGHBORS = (8, 16, 32, 50)
METHODS = {
    'Normal-based': 'PCL tangent-plane angular-gap criterion, NumPy/SciPy port',
    'Clustering-based': 'local two-means baseline on curvature and normal variation',
    'Geometry-based': 'Belton–Lichti local curvature variance and tangent-plane confidence ellipse',
    'EC-NET': 'official model-200 weights, PyTorch generator; nearest source point mapping from 96 candidates',
    'PIE-NET': 'retrained PyTorch stage-1 binary edge head adapted to 2,000 points',
    'Ours': 'point attention with center supervision, fixed epoch 60',
}


def counts(pred, truth):
    return {'tp': int(np.count_nonzero(pred & truth)), 'fp': int(np.count_nonzero(pred & ~truth)),
            'fn': int(np.count_nonzero(~pred & truth))}


def metrics(tp, fp, fn):
    return {'precision': 100*tp/max(1, tp+fp), 'recall': 100*tp/max(1, tp+fn),
            'f1': 100*2*tp/max(1, 2*tp+fp+fn)}


def thresholds(scores, truth):
    """Validation-only thresholds, including the endpoints and all ties."""
    scores, truth = np.asarray(scores).ravel(), np.asarray(truth).ravel()
    valid = np.isfinite(scores)
    order = np.argsort(-scores[valid], kind='stable')
    if len(order) == 0:
        raise ValueError('Cannot calibrate a detector with no finite scores')
    ordered_scores, ordered_labels = scores[valid][order], truth[valid][order]
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(order) - 1]
    tp = np.cumsum(ordered_labels)[ends]
    f1 = 200 * tp / (ends + 1 + truth.sum())
    idx = int(f1.argmax())
    return float(ordered_scores[ends[idx]]), float(f1[idx])


def features(data):
    by_k = {k: [] for k in NEIGHBORS}
    for context in data.context.numpy():
        tree = cKDTree(context)
        _, nn = tree.query(context, k=max(NEIGHBORS)+1)
        for k in NEIGHBORS:
            indices = nn[:, 1:k+1]
            xyz = context[indices].astype(np.float64)
            centroid = xyz.mean(axis=1)
            centered = xyz - centroid[:, None, :]
            eig, basis = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / k)
            curvature = eig[:, 0].clip(min=0) / eig.sum(axis=-1).clip(min=1e-15)
            n = data.query.shape[1]
            tangent = basis[:n, :, 1:]
            relative = xyz[:n] - context[:n, None, :]
            projected = relative @ tangent
            angles = np.sort(np.arctan2(projected[..., 1], projected[..., 0]), axis=-1)
            gap = np.diff(angles, append=angles[:, :1] + 2*np.pi).max(axis=-1)
            normals = basis[:, :, 0]
            variation = (1 - np.abs(np.einsum('ni,nki->nk', normals[:n], normals[indices[:n]]))).mean(axis=1)
            local = np.column_stack((curvature[:n], variation))
            pos = np.einsum('ni,nij->nj', (context[:n] - centroid[:n]), tangent)
            ellipse = (pos**2 / eig[:n, 1:].clip(min=1e-15)).sum(axis=1)
            cv = curvature[indices[:n]].var(axis=1)
            by_k[k].append((gap, local, ellipse, cv))
    return {k: tuple(np.stack(v) for v in zip(*parts)) for k, parts in by_k.items()}


def geometric_scores(parts, method, setting):
    gap, local, ellipse, cv = parts
    if method == 'Normal-based':
        return gap
    if method == 'Clustering-based':
        # Distances to the two centroids produce a boundary-likeness score.
        scale, centers = setting
        distances = np.linalg.norm(local[..., None, :] / scale - centers, axis=-1)
        return distances[..., 0] - distances[..., 1]
    return np.maximum(ellipse / 5.991, cv / setting)


def calibrate_geometry(val, train, truth):
    decisions = {}
    for method in tuple(METHODS)[:3]:
        choices = []
        for k in NEIGHBORS:
            if method == 'Clustering-based':
                local = train[k][1].reshape(-1, 2)
                scale = local.std(axis=0).clip(min=1e-12)
                rng = np.random.default_rng(61)
                subset = local[rng.choice(len(local), min(20000, len(local)), replace=False)] / scale
                centers, _ = kmeans2(subset, 2, minit='++', seed=61)
                settings = [(scale, centers[centers.sum(axis=1).argsort()])]
            elif method == 'Geometry-based':
                settings = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
            else:
                settings = [None]
            for setting in settings:
                score = geometric_scores(val[k], method, setting)
                t, f = thresholds(score, truth)
                choices.append((f, k, setting, t))
        f, k, setting, t = max(choices, key=lambda item: item[0])
        decisions[method] = (k, setting, t, f)
    return decisions


@torch.inference_mode()
def deep_scores(data, pies, ours, ec, device):
    assert torch.equal(data.query, data.context[:, :data.query.shape[1]])
    result = {method: {} for method in ('EC-NET', 'PIE-NET', 'Ours')}
    if ec is not None:
        result['EC-NET']['200'] = np.concatenate([ec(c.to(device)).cpu().numpy() for c in data.context.split(8)])
    for ids in torch.arange(len(data)).split(8):
        context = data.context[ids].to(device)
        query = data.query[ids].to(device)
        if pies:
            pyramid = geometry(context)
            for seed, model in pies.items():
                logits = model(pyramid)[:, :query.shape[1]]
                result['PIE-NET'].setdefault(seed, []).append(logits.softmax(-1)[..., 1].cpu().numpy())
        for seed, model in ours.items():
            result['Ours'].setdefault(seed, []).append(model(query, context)[0].softmax(-1)[..., 1].cpu().numpy())
    for method in ('PIE-NET', 'Ours'):
        result[method] = {seed: np.concatenate(parts) for seed, parts in result[method].items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pie', type=Path, nargs='+', default=[])
    parser.add_argument('--ours', type=Path, nargs='+', required=True)
    parser.add_argument('--ec', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val = CirclePatchesV2('val', groups={'val': (NATIVE_CALIBRATION_GROUP,)})
    test = CirclePatchesV2('test', groups={'test': tuple(NATIVE_PLANE_10MM.values())})
    train = CirclePatchesV2('train', groups=BALANCED_GROUPS)
    datasets = (val, test)
    val_truth, test_truth = (data.labels.numpy().astype(bool) for data in datasets)
    val_features, test_features = map(features, datasets)
    decisions = calibrate_geometry(val_features, features(train), val_truth)
    model_scores = {}
    calibration = {}
    for method, (k, setting, t, f) in decisions.items():
        model_scores[method] = {'fixed': (geometric_scores(test_features[k], method, setting), t)}
        calibration[method] = {'neighbors': k, 'threshold': t, 'validation_f1': f,
                               'setting': [v.tolist() for v in setting] if isinstance(setting, tuple) else setting}
    pies, ours = {}, {}
    for path in args.pie:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['epoch'] != 60 or state['train_groups'] != BALANCED_GROUPS['train']:
            raise ValueError(f'Unexpected PIE-NET training protocol at {path}')
        model = PieBoundary().to(device).eval()
        model.load_state_dict(state['model'])
        pies[str(state['seed'])] = model
    for path in args.ours:
        model, meta = load_model(path, device)
        ours[str(meta['seed'])] = model
    if pies and set(pies) != set(ours):
        raise ValueError('Use matching training seeds for both trainable models')
    ec = EcBoundary(args.ec, device) if args.ec else None
    for method, predictions in deep_scores(val, pies, ours, ec, device).items():
        model_scores[method] = {}
        calibration[method] = {}
        # Fit score thresholds on a separate scan, then freeze for all test noise levels.
        calibration[method] = {seed: dict(zip(('threshold', 'validation_f1'), thresholds(score, val_truth)))
                               for seed, score in predictions.items()}
    for method, predictions in deep_scores(test, pies, ours, ec, device).items():
        model_scores[method].update({s: (score, calibration[method][s]['threshold']) for s, score in predictions.items()})
    group_ids = np.asarray(test.ids) // 81
    selections = {'pooled': np.ones(len(test), dtype=bool),
                  'held_out': np.isin(group_ids, BALANCED_GROUPS['test'])}
    selections.update({f'{p:g}%': group_ids == g for p, g in NATIVE_PLANE_10MM.items()})
    rows, details = [], {}
    for name, selection in selections.items():
        details[name] = {}
        for method, runs in model_scores.items():
            if not runs:
                continue
            stats = {seed: counts(score[selection] >= t, test_truth[selection])
                     for seed, (score, t) in runs.items()}
            for item in stats.values():
                assert item['tp'] + item['fn'] == int(test_truth[selection].sum())
            values = [metrics(**item) for item in stats.values()]
            details[name][method] = {'counts_by_seed': stats, 'metrics_by_seed': dict(zip(stats, values))}
            rows.append({'noise': name, 'method': method,
                         **{key: float(np.mean([m[key] for m in values])) for key in METRICS}})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/'summary.json').write_text(json.dumps({'methods': METHODS, 'calibration': calibration,
        'train_groups': BALANCED_GROUPS['train'], 'calibration_group': NATIVE_CALIBRATION_GROUP,
        'evaluation_groups': NATIVE_PLANE_10MM, 'scored_query_points': int(test_truth.size),
        'split_note': 'group 9 was monitored during Ours training; held_out uses groups 10 and 11 only',
        'positive_query_points': int(test_truth.sum()), 'averaging': 'micro over all scored points per checkpoint, then mean across seeds',
        'models': {'ec': str(args.ec), 'ours': list(map(str, args.ours)), 'pie': list(map(str, args.pie))},
        'details': details, 'rows': rows}, indent=2)+'\n')
    with (args.out_dir/'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['noise', 'method', *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    with (args.out_dir/'table2.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric (%)', *METHODS])
        pooled = {row['method']: row for row in rows if row['noise'] == 'pooled'}
        for key in METRICS:
            writer.writerow([key, *(f'{pooled[m][key]:.4f}' if m in pooled else '' for m in METHODS)])
    for row in rows:
        print(row['noise'], row['method'], *(f'{row[key]:.2f}' for key in METRICS))


if __name__ == '__main__':
    main()
