"""Add PCA + LLS on PIE-NET's own boundary predictions to the native-noise table."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from eval_classical_center_gt import CLASSICAL, METHODS, METRICS, NATIVE_CALIBRATION_GROUP, NATIVE_PLANE_10MM, finite_fit, lift, lls, project, stats
from eval_native_boundary import counts, deep_scores
from pie_boundary import PieBoundary
from summarize_classical_center_gt import audit, summarize
from train_v2 import BALANCED_GROUPS, CirclePatchesV2, RADII


PIE = 'PIE-NET stage 1 + PCA/LLS'
ALL_METHODS = (*CLASSICAL, PIE, *METHODS[len(CLASSICAL):])
TABLE_METHODS = (*CLASSICAL, PIE, 'Attention+Center-soft')


def update_run(run, data, probability, thresholds, boundary, seed):
    if not run.get('native_noise') or list(NATIVE_PLANE_10MM) != run['noise_percent']:
        raise ValueError('Expected saved fits on the three native noise scans')
    if run['test_scan_groups'] != list(NATIVE_PLANE_10MM.values()):
        raise ValueError('Saved fits and boundary evaluation use different scans')
    if set(map(str, data.ids)) != set(run['center_targets']):
        raise ValueError('Saved fit targets do not match the evaluated patches')
    xyz = data.query.numpy()
    labels = data.labels.numpy().astype(bool)
    predicted = probability >= thresholds
    codes = data.radius_codes.numpy()
    group_ids = np.asarray(data.ids) // 81
    run['protocol']['PIE-NET'] = (
        'Retrained stage-1 edge head; Table 2 validation threshold per seed; '
        'unweighted PCA and algebraic LLS on its own predicted boundary points, minimum 10')
    for condition in run['conditions']:
        percent = condition['noise_percent']
        selection = group_ids == NATIVE_PLANE_10MM[percent]
        actual = counts(predicted[selection], labels[selection])
        expected = boundary['details'][f'{percent:g}%']['PIE-NET']['counts_by_seed'][seed]
        if actual != expected:
            raise ValueError(f'PIE-NET boundaries differ from Table 2 at seed {seed}, noise {percent}%')
        fits = condition['fits']
        fits[PIE] = pie_fits = {}
        targets = {}
        for idx in np.flatnonzero(selection & (codes >= 0)):
            patch = str(data.ids[idx])
            radius = run['radius_targets'][patch]
            if radius != float(RADII[int(codes[idx])]):
                raise ValueError(f'Radius label changed for patch {patch}')
            targets[patch] = {'target_center': run['center_targets'][patch], 'target_radius': radius}
            projection = project(xyz[idx, predicted[idx]])
            if projection is None:
                continue
            origin, axes, points = projection
            fit = lift(lls(points), origin, axes)
            if finite_fit(fit):
                pie_fits[patch] = {'center': fit[0].tolist(), 'radius': float(fit[1])}
        common = sorted(set.intersection(*(set(v) for v in fits.values())), key=int)
        if not common:
            raise ValueError(f'No jointly fitted circles at seed {seed}, noise {percent}%')
        condition.update({'common_ids': [int(i) for i in common], 'common_valid_patches': len(common),
                          'common_metrics': {method: stats(values, targets, common)
                                             for method, values in fits.items()}})
        condition['coverage'][PIE] = len(pie_fits)
        condition['method_valid_metrics'][PIE] = stats(pie_fits, targets, sorted(pie_fits, key=int))
        shared = sorted(set(pie_fits) & set(fits['Attention+Center-soft']), key=int)
        condition['pairwise'][PIE] = {method: stats(fits[method], targets, shared)
                                      for method in (PIE, 'Attention+Center-soft')}
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-runs', nargs='+', type=Path, required=True)
    parser.add_argument('--boundary-summary', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    boundary = json.loads(args.boundary_summary.read_text())
    if boundary['calibration_group'] != NATIVE_CALIBRATION_GROUP:
        raise ValueError('Expected the separate Table 2 validation scan')
    if boundary['evaluation_groups'] != {str(p): g for p, g in NATIVE_PLANE_10MM.items()}:
        raise ValueError('Expected Table 2 results for all three plane_10mm native noise scans')
    data = CirclePatchesV2('test', groups={'test': tuple(NATIVE_PLANE_10MM.values())})
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pies, checkpoints = {}, {}
    for path in map(Path, boundary['models']['pie']):
        state = torch.load(path, map_location='cpu', weights_only=True)
        seed = str(state['seed'])
        if state['epoch'] != 60 or state['train_groups'] != BALANCED_GROUPS['train'] or seed in pies:
            raise ValueError(f'Unexpected PIE-NET training protocol: {path}')
        model = PieBoundary().to(device).eval()
        model.load_state_dict(state['model'])
        pies[seed] = model
        checkpoints[seed] = {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'threshold': boundary['calibration']['PIE-NET'][seed]['threshold']}
    if not pies:
        raise ValueError('No trained PIE-NET checkpoints in Table 2 summary')
    scores = deep_scores(data, pies, {}, None, device)['PIE-NET']
    runs = {}
    for path in args.fit_runs:
        run = json.loads(path.read_text())
        seed = str(run['checkpoint']['seed'])
        if seed not in pies or seed in runs:
            raise ValueError(f'Expected a unique saved fit run paired with a PIE-NET seed: {path}')
        runs[seed] = update_run(run, data, scores[seed], checkpoints[seed]['threshold'], boundary, seed)
    if set(runs) != set(pies):
        raise ValueError('Missing saved fits for one or more PIE-NET seeds')
    values = list(runs.values())
    checks = audit(values, ALL_METHODS)
    rows = summarize(values, ALL_METHODS)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/'summary.json').write_text(json.dumps({
        'fit_runs': [str(p.resolve()) for p in args.fit_runs],
        'boundary_summary': str(args.boundary_summary.resolve()), 'pie_checkpoints': checkpoints,
        'protocol': values[0]['protocol'], 'center_ground_truth': values[0]['center_ground_truth'],
        'scoring': 'mean per seed on the intersection of successful fits, then mean across paired seeds',
        'split': 'group 9 was monitored during Ours training; groups 10/11 were held out',
        'audit_checks': checks, 'rows': rows, 'runs': runs}, indent=2)+'\n')
    with (args.out_dir/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lookup = {(row['method'], row['native_noise_percent']): row for row in rows}
    with (args.out_dir/'table3.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Method', *(f'{p:g}% {m}' for p in NATIVE_PLANE_10MM
                                     for m in ('AD(c)', 'AD(r)', 'MSE(r)'))])
        for method in TABLE_METHODS:
            writer.writerow([method, *(lookup[method, p][m] for p in NATIVE_PLANE_10MM for m in METRICS)])
    print(f'Audited {checks} metric sets and matched all Table 2 PIE-NET confusion counts.')


if __name__ == '__main__':
    main()
