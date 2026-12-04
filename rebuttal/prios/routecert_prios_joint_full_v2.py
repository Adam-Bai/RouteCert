import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


CFG = dict(seed=20261026, retention=0.8, task_fraction=0.5,
           lam=0.125, nu=0.5, gamma=0.0625, residual=1e-8,
           source_fraction=0.7, calibration_limit=64, ceiling_quantile=0.95)
OLD_PROTOCOL_SHA = 'c367e93747c68748acb0a9cf93d2b746eff26ae7744d2128fcda636cb5c42917'
EXPECTED = {'PRIOS01', 'PRIOS02', 'PRIOS03', 'PRIOS04', 'PRIOS05', 'PRIOS06', 'PRIOS09'}
REQUIRED = {'early_v', 'late_v', 'L', 'response_mask', 'group_id',
            'pulse_id', 'onset_seconds', 'channel_names', 'subject', 'task', 'run'}
M = 1.125


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False, default=convert), encoding='utf-8')


def csvsave(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def text_scalar(x):
    x = np.asarray(x).item()
    return x.decode() if isinstance(x, bytes) else str(x)


def stable_seed(*parts):
    s = '|'.join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], 'little')


# Directed basic arithmetic on declared binary64 inputs. No transcendental
# function is needed in the formal gradient: the nonlinearity is polynomial.
def down(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), -np.inf)


def up(x):
    return np.nextafter(np.asarray(x, dtype=np.float64), np.inf)


def point(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite declared model input')
    return x, x


def add(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def sub(a, b):
    return down(a[0] - b[1]), up(a[1] - b[0])


def mul(a, b):
    v = np.stack([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return down(np.min(v, axis=0)), up(np.max(v, axis=0))


def matvec(A, x):
    v = point(np.zeros(A.shape[0]))
    for j in range(A.shape[1]):
        v = add(v, mul(point(A[:, j]), (x[0][j], x[1][j])))
    return v


def sqrt_upper(s):
    s = float(s)
    if not np.isfinite(s) or s < 0:
        raise ValueError('Invalid squared norm')
    if s == 0:
        return 0.0
    r = math.sqrt(s)
    sn, sd = s.as_integer_ratio()
    while True:
        rn, rd = r.as_integer_ratio()
        if rn * rn * sd >= sn * rd * rd:
            return r
        r = float(up(r))


def sqrt_lower_integer(k):
    r = math.sqrt(k)
    while True:
        rn, rd = r.as_integer_ratio()
        if rn * rn <= k * rd * rd:
            return r
        r = float(down(r))


def norm_upper(a):
    v = np.maximum(np.abs(a[0]), np.abs(a[1])).ravel()
    s = 0.0
    for x in v:
        s = float(up(s + float(up(x * x))))
    return sqrt_upper(s)


def positive_sum(values):
    s = 0.0
    for v in values:
        s = float(up(s + float(v)))
    return s


def loss_bound(numerator, k):
    denominator = float(down(M * sqrt_lower_integer(k)))
    return float(up(numerator / denominator))


def gradient_interval(x, u, L, q, pi, gamma=CFG['gamma'], nu=CFG['nu']):
    xx = point(x)
    b = add(sub(mul(point(M), xx), point(u)),
            mul(point(gamma), mul(mul(xx, xx), xx)))
    omega = sub(matvec(L, xx), q)
    z = mul(point(nu), matvec(L.T, mul(point(pi), omega)))
    return b, z, add(b, z), omega


def solve(u, L, q, pi, gamma=CFG['gamma'], nu=CFG['nu']):
    A = M * np.eye(len(u)) + nu * L.T @ (pi[:, None] * L)
    rhs = u + nu * L.T @ (pi * q)
    x = np.linalg.solve(A, rhs)

    def objective(v):
        e = L @ v - q
        return float(0.5 * M * (v @ v) - u @ v
                     + gamma * 0.25 * np.sum(v ** 4)
                     + nu * 0.5 * np.sum(pi * e * e))

    for iteration in range(100):
        g = A @ x + gamma * x ** 3 - rhs
        if np.linalg.norm(g) <= 1e-10:
            return x, iteration + 1
        H = A + np.diag(3 * gamma * x * x)
        step = np.linalg.solve(H, g)
        full = x - step
        full_gradient = A @ full + gamma * full ** 3 - rhs
        if np.linalg.norm(full_gradient) < 0.5 * np.linalg.norm(g):
            x = full
            continue
        f = objective(x)
        slope = float(g @ step)
        alpha = 1.0
        for _ in range(60):
            new = x - alpha * step
            if objective(new) <= f - 1e-4 * alpha * slope:
                break
            alpha *= 0.5
        if np.array_equal(new, x):
            return x, iteration + 1
        x = new
    return x, 100


def plan(subject, gid, source_mask):
    rng = np.random.default_rng(stable_seed(CFG['seed'], subject, gid))
    response = np.flatnonzero(source_mask)
    other = np.flatnonzero(~source_mask)
    if len(response) < 8:
        raise ValueError('Need at least eight common response channels')
    keep = min(len(response) - 1, max(4, math.ceil(CFG['retention'] * len(response))))
    selected = np.sort(np.r_[other, rng.choice(response, keep, replace=False)])
    response_positions = np.flatnonzero(source_mask[selected])
    a, b, c, d = rng.choice(response_positions, 4, replace=False)
    maps = []
    for swap_a, swap_b in ((True, False), (False, False), (False, True), (True, True)):
        ids = selected.copy()
        if swap_a:
            ids[a], ids[b] = ids[b], ids[a]
        if swap_b:
            ids[c], ids[d] = ids[d], ids[c]
        maps.append(ids)
    pi = np.zeros(len(selected))
    task = np.sort(rng.choice(response_positions,
                              max(2, math.floor(CFG['task_fraction'] * keep)), replace=False))
    pi[task] = 1
    assert len(selected) < len(source_mask) and 0 < len(task) < len(selected)
    assert np.array_equal(maps[1], selected)
    assert len({tuple(x) for x in maps}) == 4
    return selected, maps, pi


def episode(row, cache, scale, slope, intercept, baselines=False):
    started = time.perf_counter()
    selected, maps, pi = cache['plan']
    truth_included = any(np.array_equal(ids, selected) for ids in maps)
    misspecified = [ids for ids in maps if not np.array_equal(ids, selected)]
    misspecified_admits_truth = any(np.array_equal(ids, selected) for ids in misspecified)
    if not truth_included or misspecified_admits_truth:
        raise ValueError('Controlled transport-family membership audit failed')
    L = row['L'][np.ix_(selected, selected)]
    early = np.where(row['mask'], row['early'], 0.0) / scale
    u = slope * early[selected] + intercept
    u[~row['mask'][selected]] = 0.0
    qpoint = cache['qpoint']
    qinterval = cache['qinterval']
    references, updates, fields, gradients = [], [], [], []
    max_residual = 0.0
    max_iterations = 0
    curvature_change = 0.0
    for ids in maps:
        reference = cache['mu'][ids]
        qi = qinterval[0][ids], qinterval[1][ids]
        field = gradient_interval(reference, u, L, qi, pi)
        x, iterations = solve(u, L, qpoint[ids], pi)
        residual = norm_upper(gradient_interval(x, u, L, qi, pi)[2])
        if residual > CFG['residual']:
            raise ArithmeticError(f'FAIL_CLOSED_SOLVER_RESIDUAL {residual:.6g}')
        curvature_change = max(curvature_change,
                               float(np.max(3 * CFG['gamma'] * np.abs(x * x - reference * reference))))
        references.append(reference)
        updates.append(x)
        fields.append(field)
        gradients.append(field[2])
        max_residual = max(max_residual, residual)
        max_iterations = max(max_iterations, iterations)

    nominal = references[0]
    gpoint = (M * nominal - u + CFG['gamma'] * nominal ** 3
              + CFG['nu'] * L.T @ (pi * (L @ nominal - qpoint[maps[0]])))
    zpoint = CFG['nu'] * L.T @ (pi * (L @ nominal - qpoint[maps[0]]))
    epsg = norm_upper(sub(gradients[0], point(gpoint)))
    epsz = norm_upper(sub(fields[0][1], point(zpoint)))
    rhog = max(norm_upper(sub(g, gradients[0])) for g in gradients[1:])
    rhoz = max(norm_upper(sub(f[1], fields[0][1])) for f in fields[1:])
    B = max(norm_upper(f[0]) for f in fields)
    k = int(pi.sum())
    joint = loss_bound(positive_sum([norm_upper(point(gpoint)), epsg, rhog, CFG['residual']]), k)
    separated = loss_bound(positive_sum([B, norm_upper(point(zpoint)), epsz, rhoz,
                                        CFG['residual']]), k)
    point_bound = loss_bound(positive_sum([norm_upper(point(gpoint)), epsg, CFG['residual']]), k)
    naive = loss_bound(positive_sum([norm_upper(point(gpoint)), epsg, rhoz, CFG['residual']]), k)

    # The original theorem compares each P's OWN transported reference to its
    # minimizer. The operational reference is fixed at nominal P. Audit that
    # distinct target too, using gradients at the SAME nominal carried state.
    anchor_gradient = max(norm_upper(gradient_interval(
        nominal, u, L, (qinterval[0][ids], qinterval[1][ids]), pi)[2]) for ids in maps)
    anchor = loss_bound(positive_sum([anchor_gradient, CFG['residual']]), k)
    segment_state_bound = max(float(up(np.max(np.abs(ref))
        + float(up(norm_upper(g) / M)))) for ref, g in zip(references, gradients))
    Lnorm = norm_upper(point(L))
    curvature_upper = positive_sum([M, float(up(CFG['nu'] * float(up(Lnorm * Lnorm)))),
        float(up(3 * CFG['gamma'] * float(up(segment_state_bound * segment_state_bound))))])
    task = pi.astype(bool)
    predictions = dict(reuse=np.maximum(nominal[task], 0),
                       update=np.maximum(updates[0][task], 0))
    if baselines:
        zeroL = np.zeros_like(L)
        for name, l, p, gamma, nu in (
            ('no_graph_current', zeroL, pi, CFG['gamma'], 0.0),
            ('linear_graph', L, pi, 0.0, CFG['nu']),
            ('full_space_penalty', L, np.ones_like(pi), CFG['gamma'], CFG['nu'])):
            x, _ = solve(u, l, qpoint[maps[0]], p, gamma=gamma, nu=nu)
            residual = norm_upper(gradient_interval(x, u, l,
                (qinterval[0][maps[0]], qinterval[1][maps[0]]), p, gamma, nu)[2])
            if residual > CFG['residual']:
                raise ArithmeticError('FAIL_CLOSED_BASELINE_SOLVER_RESIDUAL ' + name)
            predictions[name] = np.maximum(x[task], 0)
    raw = float(np.linalg.norm(L @ np.eye(len(cache['mu']))[maps[0]]
                               - cache['L'][maps[0]], ord='fro'))
    null = 1.0 - pi
    task_null_z = norm_upper(gradient_interval(np.zeros_like(u), np.zeros_like(u),
        L, point(-null), pi, gamma=0.0)[1])
    result = dict(pulse_id=row['pid'], group_id=row['gid'], source_nodes=len(cache['mu']),
                  target_nodes=len(selected), task_nodes=k, transport_candidates=4,
                  true_transport_index=1, nominal_transport_index=0,
                  C_joint=joint, C_separated=separated, C_point=point_bound,
                  C_naive_rhoz_for_rhog=naive, C_fixed_reference=anchor,
                  rho_g_upper=rhog, rho_z_upper=rhoz, epsilon_g_upper=epsg,
                  nuisance_B_upper=B, nominal_z_upper=norm_upper(point(zpoint)),
                  gradient_score=norm_upper(point(gpoint)), operator_defect_score=raw,
                  omega_score=norm_upper(fields[0][3]), z_score=norm_upper(fields[0][1]),
                  early_change_score=float(np.linalg.norm(u - nominal)),
                  curvature_lower=M, uniform_segment_curvature_upper=curvature_upper,
                  nonlinear_curvature_change=curvature_change,
                  maximum_solver_residual_upper=max_residual,
                  maximum_solver_iterations=max_iterations, task_null_z_upper=task_null_z,
                  finite_family_truth_included=truth_included,
                  misspecified_family_membership='REFUSE_TRUTH_EXCLUDED_BY_CONSTRUCTION',
                  runtime_seconds=time.perf_counter() - started)
    return result, predictions, references, updates, task


def mae_interval(a, y):
    lo, hi = sub(point(a), point(y))
    low = np.where(lo > 0, lo, np.where(hi < 0, -hi, 0.0))
    high = np.maximum(np.abs(lo), np.abs(hi))
    s, t = 0.0, 0.0
    for a, b in zip(low, high):
        s, t = max(0.0, float(down(s + a))), float(up(t + b))
    return max(0.0, float(down(s / len(y)))), float(up(t / len(y)))


def delta_interval(a, b):
    lo, hi = float(down(a[0] - b[1])), float(up(a[1] - b[0]))
    return (0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))), max(abs(lo), abs(hi))


def inventory(root):
    items = []
    for path in sorted(root.rglob('*_features.npz')):
        with np.load(path, allow_pickle=False) as z:
            if not REQUIRED.issubset(z.files):
                raise ValueError('SCHEMA_MISSING ' + str(path) + ' ' + str(REQUIRED - set(z.files)))
            item = dict(path=path, subject=text_scalar(z['subject']), task=text_scalar(z['task']),
                        run=text_scalar(z['run']), channels=list(map(str, z['channel_names'])))
            if item['task'] not in ('SPESclin', 'SPESprop'):
                raise ValueError('Unexpected task ' + item['task'])
            items.append(item)
    if not items:
        raise FileNotFoundError('No *_features.npz under explicit feature root')
    return items


def rows_for(items, phase):
    rows = []
    for item in items:
        if item['task'] != phase:
            continue
        with np.load(item['path'], allow_pickle=False) as z:
            early, L = z['early_v'], z['L']
            mask, gid, pid, onset = z['response_mask'], z['group_id'], z['pulse_id'], z['onset_seconds']
            late = z['late_v'] if phase == 'SPESclin' else None
        if mask.dtype != np.bool_ or early.ndim != 2 or L.shape != (len(early), early.shape[1], early.shape[1]):
            raise ValueError('Invalid feature dimensions or response mask type')
        if mask.shape != early.shape or not np.isfinite(L).all():
            raise ValueError('Invalid mask or operator')
        if not np.isfinite(early[mask]).all() or (late is not None and not np.isfinite(late[mask]).all()):
            raise ValueError('Nonfinite response-channel features')
        for i in range(len(early)):
            row = dict(path=item['path'], index=i, subject=item['subject'], run=item['run'],
                       gid=str(gid[i]), pid=str(pid[i]), onset=float(onset[i]),
                       early=early[i], L=L[i], mask=mask[i])
            if late is not None:
                row['late'] = late[i]
            rows.append(row)
    if len({x['pid'] for x in rows}) != len(rows):
        raise ValueError('Duplicate pulse identifiers')
    return rows


def prepare_source(subject, source):
    groups = {}
    for r in source:
        groups.setdefault(r['gid'], []).append(r)
    training, calibration, caches = [], [], {}
    for gid, rows in sorted(groups.items()):
        if len(rows) < 3:
            continue
        rows = sorted(rows, key=lambda r: (r['run'], r['onset'], r['pid']))
        if not all(np.array_equal(r['mask'], rows[0]['mask']) for r in rows):
            raise ValueError('Source group changes response mask')
        cut = max(2, min(len(rows) - 1, math.floor(CFG['source_fraction'] * len(rows))))
        train, cal = rows[:cut], rows[cut:]
        training.extend(train)
        calibration.extend(cal)
        caches[gid] = dict(train=train, mask=rows[0]['mask'])
    positive = np.concatenate([r['late'][r['mask']] for r in training]) if training else np.array([])
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if not len(positive):
        raise ValueError('No valid source-only scale')
    scale = float(np.median(positive))
    x = np.concatenate([r['early'][r['mask']] / scale for r in training])
    y = np.concatenate([r['late'][r['mask']] / scale for r in training])
    xc, yc = x - x.mean(), y - y.mean()
    slope = float(np.mean(xc * yc) / (np.mean(xc * xc) + 0.125))
    intercept = float(y.mean() - slope * x.mean())
    for gid, c in caches.items():
        c['mu'] = np.mean([np.where(r['mask'], r['late'], 0.0) / scale for r in c['train']], axis=0)
        c['L'] = np.mean([r['L'] for r in c['train']], axis=0)
        c['qpoint'] = c['L'] @ c['mu']
        c['qinterval'] = matvec(c['L'], point(c['mu']))
        c['plan'] = plan(subject, gid, c['mask'])
    calibration.sort(key=lambda r: (r['gid'], r['run'], r['onset'], r['pid']))
    if len(calibration) > CFG['calibration_limit']:
        ids = np.linspace(0, len(calibration) - 1, CFG['calibration_limit'], dtype=int)
        calibration = [calibration[i] for i in ids]
    return scale, slope, intercept, caches, calibration


def patient(subject, items, out):
    if not all(i['channels'] == items[0]['channels'] for i in items):
        raise ValueError('Channel identities/order differ: do not silently realign')
    source = rows_for(items, 'SPESclin')
    target = rows_for(items, 'SPESprop')
    scale, slope, intercept, caches, calibration = prepare_source(subject, source)
    counts = {}
    for r in target:
        counts[r['gid']] = counts.get(r['gid'], 0) + 1
    target = [r for r in target if r['gid'] in caches and counts[r['gid']] >= 2]
    target.sort(key=lambda r: (r['run'], r['onset'], r['pid']))
    if not target or not calibration:
        raise ValueError('No eligible target or source-calibration rows')
    for r in target:
        if not np.array_equal(r['mask'], caches[r['gid']]['mask']):
            raise ValueError('Source-target mask mismatch')

    cal = []
    for i, r in enumerate(calibration):
        cal.append(episode(r, caches[r['gid']], scale, slope, intercept)[0]['C_fixed_reference'])
        if (i + 1) % 20 == 0:
            print(subject, 'source calibration', i + 1, '/', len(calibration), flush=True)
    ceiling = float(np.quantile(cal, CFG['ceiling_quantile']))
    fit = dict(subject=subject, source_scale_v=scale, pooled_slope=slope, pooled_intercept=intercept,
               source_calibration_widths=cal, frozen_width_ceiling=ceiling,
               channels=items[0]['channels'], groups={gid: dict(
                   source_training_pulse_ids=[r['pid'] for r in c['train']],
                   retained_source_indices=c['plan'][0], candidate_maps=c['plan'][1],
                   task_mask=c['plan'][2], cached_state=c['mu'], source_operator=c['L'])
                   for gid, c in caches.items()})
    save(out / (subject + '_SOURCE_FIT_AND_CONTRACT.json'), fit)
    trials = []
    for i, r in enumerate(target):
        trials.append(episode(r, caches[r['gid']], scale, slope, intercept, baselines=True))
        if (i + 1) % 20 == 0:
            print(subject, 'target decisions', i + 1, '/', len(target), flush=True)
    decisions = [t[0] for t in trials]
    update = np.array([d['C_fixed_reference'] > ceiling for d in decisions])
    K = int(update.sum())
    selection = {'robust_fixed_reference_gate': update.tolist()}
    for name, key in [('operator_defect_same_count', 'operator_defect_score'),
                      ('gradient_same_count', 'gradient_score'),
                      ('early_change_same_count', 'early_change_score'),
                      ('omega_same_count', 'omega_score'), ('z_same_count', 'z_score')]:
        ranked = sorted(range(len(target)), key=lambda i: (-decisions[i][key], target[i]['pid']))
        chosen = np.zeros(len(target), bool)
        chosen[ranked[:K]] = True
        selection[name] = chosen.tolist()
    snapshot = dict(subject=subject, target_late_features_decoded=False, ceiling=ceiling,
                    decisions=decisions, selections=selection,
                    nominal_forecasts=[dict(pulse_id=r['pid'], **t[1]) for r, t in zip(target, trials)])
    snap = out / (subject + '_DECISIONS_BEFORE_TARGET_LOSS.json')
    save(snap, snapshot)
    snapshot_sha = sha(snap)
    print(subject, 'decisions frozen; NOW decode target late responses', flush=True)

    late_by_file = {}
    for r in target:
        if r['path'] not in late_by_file:
            with np.load(r['path'], allow_pickle=False) as z:
                late_by_file[r['path']] = z['late_v']
    losses = {name: [] for name in ['reuse', 'update', 'no_graph_current', 'linear_graph', 'full_space_penalty']}
    ratio = []
    for r, trial in zip(target, trials):
        d, pred, references, updates, task = trial
        selected = caches[r['gid']]['plan'][0]
        y = late_by_file[r['path']][r['index']][selected][task] / scale
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite target late response')
        d['subject'] = subject
        d['width_admitted'] = d['C_fixed_reference'] <= ceiling
        d['matched_joint_checks'] = d['matched_separated_checks'] = d['fixed_reference_checks'] = 0
        d['point_true_map_exceedance'] = d['naive_rhoz_true_map_exceedance'] = False
        nominal_loss = mae_interval(pred['reuse'], y)
        for j, (old, new) in enumerate(zip(references, updates)):
            a = mae_interval(np.maximum(old[task], 0), y)
            b = mae_interval(np.maximum(new[task], 0), y)
            delta = delta_interval(a, b)
            anchored = delta_interval(nominal_loss, b)
            if delta[1] > d['C_joint'] or delta[1] > d['C_separated'] or anchored[1] > d['C_fixed_reference']:
                raise ArithmeticError('FAIL_CLOSED_LOSS_BOUND_CHECK ' + r['pid'])
            d['matched_joint_checks'] += 1
            d['matched_separated_checks'] += 1
            d['fixed_reference_checks'] += 1
            if j == 1:
                d['point_true_map_exceedance'] = delta[0] > d['C_point']
                d['naive_rhoz_true_map_exceedance'] = delta[0] > d['C_naive_rhoz_for_rhog']
                d['true_map_loss_displacement_upper'] = delta[1]
        delta_nominal = abs(float(np.mean(np.abs(pred['update'] - y)))
                            - float(np.mean(np.abs(pred['reuse'] - y))))
        d['nominal_loss_displacement'] = delta_nominal
        if delta_nominal > 0:
            ratio.append(d['C_fixed_reference'] / delta_nominal)
        for name in losses:
            losses[name].append(float(np.mean(np.abs(pred[name] - y))) * scale * 1e6)
    if sha(snap) != snapshot_sha:
        raise RuntimeError('Decision snapshot changed after target decoding')
    a, b = np.asarray(losses['reuse']), np.asarray(losses['update'])
    methods = dict(always_reuse=float(a.mean()), always_refresh_nominal=float(b.mean()),
                   no_graph_current=float(np.mean(losses['no_graph_current'])),
                   linear_graph=float(np.mean(losses['linear_graph'])),
                   full_space_penalty=float(np.mean(losses['full_space_penalty'])),
                   random_same_count_expectation=float(((1 - K / len(a)) * a + K / len(a) * b).mean()))
    for name, use in selection.items():
        methods[name] = float(np.where(use, b, a).mean())
    csvsave(out / (subject + '_TRIAL_AUDIT.csv'), decisions)
    save(out / (subject + '_METHODS.json'), methods)
    report = dict(subject=subject, target_pulses=len(target), admitted=len(target) - K,
                  refused=K, refused_but_reused=0, candidate_checks=4 * len(target),
                  median_fixed_reference_width_uV=float(np.median([d['C_fixed_reference'] for d in decisions])) * scale * 1e6,
                  median_positive_nominal_bound_over_displacement=float(np.median(ratio)) if ratio else None,
                  max_nonlinear_curvature_change=max(d['nonlinear_curvature_change'] for d in decisions),
                  median_runtime_seconds=float(np.median([d['runtime_seconds'] for d in decisions])),
                  decision_snapshot_sha256=snapshot_sha,
                  point_true_map_exceedances=sum(d['point_true_map_exceedance'] for d in decisions),
                  naive_rhoz_true_map_exceedances=sum(d['naive_rhoz_true_map_exceedance'] for d in decisions),
                  methods=methods)
    save(out / (subject + '_SUMMARY.json'), report)
    print(subject, 'complete:', len(target), 'trials;', K, 'refusals', flush=True)
    return report, decisions


def self_test():
    if np.finfo(np.float64).nmant != 52 or np.nextafter(0., 1.) == 0:
        raise RuntimeError('Unsupported floating-point environment')
    # Nonlinear b(P) changes while rho_z=0: the naive substitution must fail.
    mu = np.array([0., 0., 2.])
    maps = [np.array([0, 1]), np.array([0, 2])]
    L, u, pi = np.zeros((2, 2)), np.zeros(2), np.array([0., 1.])
    grad = [gradient_interval(mu[ids], u, L, point(np.zeros(2)), pi)[2] for ids in maps]
    radius = norm_upper(sub(grad[1], grad[0]))
    good = loss_bound(positive_sum([norm_upper(grad[0]), radius, CFG['residual']]), 1)
    bad = loss_bound(positive_sum([norm_upper(grad[0]), CFG['residual']]), 1)
    if not bad < 2 <= good:
        raise AssertionError('Naive-radius counterexample failed')
    rng = np.random.default_rng(1926)
    for n in (4, 9, 17):
        L = rng.normal(size=(n, n)) / n
        u, q = rng.normal(size=n), rng.normal(size=n)
        pi = (np.arange(n) % 2).astype(float)
        x, _ = solve(u, L, q, pi)
        if norm_upper(gradient_interval(x, u, L, point(q), pi)[2]) > CFG['residual']:
            raise AssertionError('Nonlinear solver smoke test failed')
    return dict(status='PASS_SYNTHETIC_NUMERICAL_SMOKE_TEST',
                naive_rhoz_radius=0.0, actual_counterexample_loss_displacement=2.0,
                naive_bound=bad, correct_joint_bound=good,
                scope='Synthetic test only; not patient evidence')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', type=Path)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--fixture-test', action='store_true')
    args = parser.parse_args(argv)
    np.seterr(over='raise', invalid='raise', divide='raise', under='ignore')
    smoke = self_test()
    if args.self_test:
        print(json.dumps(smoke, indent=2))
        return 0
    if args.features is None:
        parser.error('--features is required for a feature replay')
    root = args.features.resolve()
    old = root / 'PROTOCOL.json'
    if not args.fixture_test and (not old.is_file() or sha(old) != OLD_PROTOCOL_SHA):
        raise ValueError('SOURCE_PROTOCOL_HASH_MISMATCH: verify the explicit feature root; do not bypass')
    items = inventory(root)
    subjects = sorted({i['subject'] for i in items})
    if not args.fixture_test and set(subjects) != EXPECTED:
        raise ValueError('Unexpected patient inventory: ' + repr(subjects))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = root.parent / ('routecert_prios_joint_nonlinear_transport_' + stamp)
    out.mkdir(exist_ok=False)
    source = globals().get('SOURCE')
    if source is None and '__file__' in globals() and Path(__file__).is_file():
        source = Path(__file__).read_text(encoding='utf-8')
    if source:
        (out / 'experiment.py').write_text(source, encoding='utf-8')
    hashes = {str(i['path']): sha(i['path']) for i in items}
    hashes[str(old)] = sha(old) if old.is_file() else 'FIXTURE_ONLY'
    save(out / 'PROTOCOL.json', dict(config=CFG, input_root=str(root), input_sha256=hashes,
        population=subjects, smoke_test=smoke, fixture_only=args.fixture_test,
        prior_target_results_seen=True, status='FROZEN_BEFORE_NEW_FIT_AND_TARGET_LOSS',
        scope='Post-submission exploratory reanalysis; real response features with CONTROLLED sensor retention/correspondence intervention',
        objective='F_P(x)=||x-u||^2/2+lambda||x||^2/2+gamma sum(x_i^4)/4+nu||L_plus x-P L_minus mu||_Pi^2/2',
        curvature='H=(1+lambda)I+3gamma diag(x_i^2)+nu L_plus^T Pi L_plus >=1.125 I globally',
        transport='Four predeclared rectangular selection/permutation maps. Truth included BY CONSTRUCTION, not by a calibrated natural confidence set. Nominal map deliberately differs from truth.',
        task_geometry='Source-independent seeded half of retained non-stimulation channels; not anatomical ROI or learned optimal projector',
        canonical_target='For EVERY P in the finite family: |loss(xhat_P,y)-loss(P mu,y)|; original joint and separated bounds plus fixed solver residual',
        operational_target='For EVERY P: |loss(xhat_P,y)-loss(P_hat mu,y)|; common-anchor gradient bound. Do not confuse with canonical matched-reference target.',
        utility='Gate uses the common-anchor robust bound, refuses reuse above source-only q95, and recomputes the nominal adapter. No claim that refreshing identifies the true transport.',
        primary='Patient-macro MAE: robust fixed-reference gate minus aligned operator defect with IDENTICAL per-patient refresh counts. Baseline is ||L_plus P_hat-P_hat L_minus||_F. No gain required for audit completion.',
        arithmetic='IEEE binary64 correctly rounded elementary operations, gradual underflow, directed nextafter enclosures, exact-rational square-root checks; realized inputs are declared model quantities, not certified brain connectivity',
        nonclaims=['Not original lockbox confirmation', 'No natural node birth/death', 'No clinical efficacy', 'No E/NE model fitting', 'No measured online speedup', 'No formal population/mixing coverage']))
    save(out / 'STATUS.json', dict(status='RUNNING', output=str(out)))
    print('OUTPUT:', out, flush=True)
    reports, decisions, errors = [], [], []
    for subject in subjects:
        try:
            report, rows = patient(subject, [i for i in items if i['subject'] == subject], out)
            reports.append(report)
            decisions.extend(rows)
        except Exception as e:
            errors.append(dict(subject=subject, error=repr(e)))
            print('FAILED', subject, repr(e), flush=True)
            save(out / 'ERRORS.json', errors)
    unchanged = all(sha(Path(p)) == h for p, h in hashes.items() if h != 'FIXTURE_ONLY')
    all_complete = len(reports) == len(subjects) and not errors and unchanged
    checks = dict(all_patients_completed=all_complete, inputs_unchanged=unchanged,
        finite_family_membership_verified=bool(decisions) and all(d['finite_family_truth_included'] for d in decisions),
        nonzero_transport_gradient_radius=bool(decisions) and max(d['rho_g_upper'] for d in decisions) > 1e-8,
        genuinely_rectangular=bool(decisions) and all(d['target_nodes'] < d['source_nodes'] for d in decisions),
        nontrivial_task_projection=bool(decisions) and all(0 < d['task_nodes'] < d['target_nodes'] for d in decisions),
        nonlinear_response_exercised=bool(decisions) and max(d['nonlinear_curvature_change'] for d in decisions) > 1e-8,
        all_candidate_bound_checks=bool(decisions) and all(d['matched_joint_checks'] == d['matched_separated_checks'] == d['fixed_reference_checks'] == 4 for d in decisions),
        task_null_structural_forcing_removed=bool(decisions) and max(d['task_null_z_upper'] for d in decisions) < 1e-10,
        all_numerical_solver_contracts=bool(decisions) and max(d['maximum_solver_residual_upper'] for d in decisions) <= CFG['residual'])
    method_names = list(reports[0]['methods']) if reports else []
    macro = {m: float(np.mean([r['methods'][m] for r in reports])) for m in method_names}
    comparison = None
    if reports:
        differences = np.array([r['methods']['robust_fixed_reference_gate'] - r['methods']['operator_defect_same_count'] for r in reports])
        rng = np.random.default_rng(CFG['seed'])
        means = differences[rng.integers(len(differences), size=(5000, len(differences)))].mean(axis=1)
        comparison = dict(patient_macro_difference_uV_equivalent=float(differences.mean()),
            descriptive_patient_bootstrap_95_interval=np.quantile(means, [.025, .975]),
            patients_favoring_robust=int((differences < 0).sum()),
            patients_favoring_operator_defect=int((differences > 0).sum()), ties=int((differences == 0).sum()))
    summary = dict(status=('SYNTHETIC_FIXTURE_ONLY' if args.fixture_test else 'EXPLORATORY_JOINT_AUDIT_COMPLETE') if all(checks.values()) else 'FAIL_OR_INCOMPLETE_DO_NOT_CLAIM_CLOSURE',
        output=str(out), patient_count=len(reports), target_pulses=len(decisions),
        per_patient=reports, hard_checks=checks, patient_macro_methods_uV_equivalent=macro,
        primary=comparison, errors=errors, formal_mixing_coverage='NOT_INSTANTIATED',
        claim_boundary='Controlled nonidentity/uncertain transport and nonlinear posterior on real response features, not natural correspondence change or confirmation of unique predictive superiority')
    save(out / 'SUMMARY.json', summary)
    csvsave(out / 'ALL_TRIAL_AUDIT.csv', decisions)
    save(out / 'STATUS.json', dict(status=summary['status'], output=str(out)))
    manifest = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    save(out / 'OUTPUT_SHA256.json', manifest)
    print('\nSUMMARY\n' + json.dumps(summary, indent=2, ensure_ascii=False,
                                     default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)), flush=True)
    print('\nOUTPUT:', out, flush=True)
    return 0 if all(checks.values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
