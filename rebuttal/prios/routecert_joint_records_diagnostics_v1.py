import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


GATE = 'robust_fixed_reference_gate'
OPERATOR = 'operator_defect_same_count'
TOL = 1e-9


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    def clean(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    default=clean, allow_nan=False), encoding='utf-8')


def csvwrite(path, rows):
    if rows:
        with Path(path).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def close(a, b, label):
    a, b = float(a), float(b)
    if not np.isfinite([a, b]).all() or abs(a - b) > TOL * max(1., abs(a), abs(b)):
        raise ValueError(f'REPLAY_MISMATCH {label}: {a} versus {b}')


def average(values):
    return float(np.mean(values)) if len(values) else None


def rank(a):
    _, inv, count = np.unique(np.asarray(a), return_inverse=True, return_counts=True)
    starts = np.cumsum(count) - count
    return (starts + (count - 1) / 2)[inv].astype(float)


def spearman(a, b):
    if len(a) < 3:
        return None
    a, b = rank(a), rank(b)
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else None


def norm(v):
    return float(np.linalg.norm(v))


def unique_index(rows, key):
    result = {str(r[key]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate identifiers: ' + key)
    return result


def gradients(cache, early, mask, Lfull, fit, config, decision):
    ids = np.asarray(cache['retained_source_indices'], int)
    maps = [np.asarray(p, int) for p in cache['candidate_maps']]
    pi = np.asarray(cache['task_mask'], float)
    mu, Lminus = np.asarray(cache['cached_state'], float), np.asarray(cache['source_operator'], float)
    L = Lfull[np.ix_(ids, ids)]
    q = Lminus @ mu
    u = fit['pooled_slope'] * (np.where(mask, early, 0.) / fit['source_scale_v'])[ids] + fit['pooled_intercept']
    u[~mask[ids]] = 0.
    m, nu, gamma = 1 + config['lam'], config['nu'], config['gamma']
    nominal = int(decision['nominal_transport_index'])
    true_index = int(decision['true_transport_index'])
    x0 = mu[maps[nominal]]

    def parts(x, p):
        linear = m * x - u
        quartic = gamma * x ** 3
        b = linear + quartic
        omega = L @ x - q[p]
        z = nu * L.T @ (pi * omega)
        return linear, quartic, b, z, b + z

    matched = [parts(mu[p], p) for p in maps]
    anchored = [parts(x0, p) for p in maps]
    lin, nonlinear, b, z, g = anchored[nominal]
    anchor_norms = np.array([norm(t[4]) for t in anchored])
    rg = np.array([norm(t[4] - matched[nominal][4]) for t in matched])
    rz = np.array([norm(t[3] - matched[nominal][3]) for t in matched])
    close(norm(g), decision['gradient_score'], 'nominal gradient norm')
    close(norm(z), decision['nominal_z_upper'], 'nominal z norm')
    for value, upper, label in [(rg.max(), decision['rho_g_upper'], 'rho_g'),
                                (rz.max(), decision['rho_z_upper'], 'rho_z')]:
        if value > float(upper) + TOL * max(1., abs(value)):
            raise ValueError('Replayed radius exceeds stored enclosure: ' + label)
    k = int(pi.sum())
    replay_bound = (anchor_norms.max() + config['residual']) / (m * math.sqrt(k))
    close(replay_bound, decision['C_fixed_reference'], 'fixed-reference bound')
    maximum = float(anchor_norms.max())
    worst = np.flatnonzero(np.abs(anchor_norms - maximum) <= TOL * max(1., maximum))
    candidates = []
    for j in range(len(maps)):
        candidates.append(dict(candidate=j, nominal=(j == nominal), controlled_truth=(j == true_index),
            fixed_anchor_gradient_norm=float(anchor_norms[j]),
            matched_reference_gradient_norm=norm(matched[j][4]),
            matched_reference_b_norm=norm(matched[j][2]),
            matched_reference_z_norm=norm(matched[j][3]),
            canonical_gradient_change_from_nominal=float(rg[j]),
            canonical_z_change_from_nominal=float(rz[j]),
            certificate_worst_within_float_tolerance=(j in worst)))
    denominator = norm(b) * norm(z)
    cancellation_den = norm(b) + norm(z)
    joint_terms = np.array([float(decision['gradient_score']), float(decision['epsilon_g_upper']),
                            float(decision['rho_g_upper']), float(config['residual'])])
    joint_shares = joint_terms / joint_terms.sum()
    fields = dict(replayed_nominal_gradient_norm=norm(g), nominal_b_norm=norm(b),
        nominal_linear_nuisance_norm=norm(lin), nominal_quartic_nuisance_norm=norm(nonlinear),
        nominal_z_norm=norm(z), cosine_b_z=float(b @ z / denominator) if denominator else None,
        cancellation_ratio=norm(g) / cancellation_den if cancellation_den else None,
        worst_certificate_candidate=';'.join(map(str, worst.tolist())),
        unique_worst_certificate_candidate=int(worst[0]) if len(worst) == 1 else None,
        nominal_is_worst_certificate_candidate=bool(nominal in worst),
        controlled_truth_is_worst_certificate_candidate=bool(true_index in worst),
        fixed_anchor_worst_gradient_norm=maximum,
        fixed_anchor_uplift_fraction=(maximum - norm(g)) / maximum if maximum else 0.,
        joint_nominal_gradient_budget_fraction=float(joint_shares[0]),
        joint_epsilon_g_budget_fraction=float(joint_shares[1]),
        joint_rho_g_budget_fraction=float(joint_shares[2]),
        joint_solver_budget_fraction=float(joint_shares[3]))
    return fields, candidates, pi.astype(bool), ids


def patient(subject, report, root, protocol, feature_inventory):
    snapshot_path = root / (subject + '_DECISIONS_BEFORE_TARGET_LOSS.json')
    fit_path = root / (subject + '_SOURCE_FIT_AND_CONTRACT.json')
    snap, fit = read(snapshot_path), read(fit_path)
    if digest(snapshot_path) != report['decision_snapshot_sha256']:
        raise ValueError('Snapshot hash differs from original summary: ' + subject)
    if snap['target_late_features_decoded'] is not False:
        raise ValueError('Unexpected snapshot provenance')
    decisions, forecasts = snap['decisions'], unique_index(snap['nominal_forecasts'], 'pulse_id')
    order = [str(d['pulse_id']) for d in decisions]
    if len(set(order)) != len(order) or set(order) != set(forecasts):
        raise ValueError('Snapshot identifier mismatch')
    with (root / (subject + '_TRIAL_AUDIT.csv')).open(newline='', encoding='utf-8') as f:
        audits = unique_index(list(csv.DictReader(f)), 'pulse_id')
    if set(audits) != set(order):
        raise ValueError('Trial CSV identifier mismatch')
    selection = {name: np.asarray(v, bool) for name, v in snap['selections'].items()}
    if any(v.shape != (len(order),) for v in selection.values()):
        raise ValueError('Selection vector length mismatch')
    gate = selection[GATE]
    if int(gate.sum()) != report['refused'] or any(int(v.sum()) != int(gate.sum()) for v in selection.values()):
        raise ValueError('Original equal-budget constraint mismatch')

    records = {}
    for path, subj, task in feature_inventory:
        if subj != subject or task != 'SPESprop':
            continue
        with np.load(path, allow_pickle=False) as z:
            pid, gid = z['pulse_id'], z['group_id']
            early, L, mask, late = z['early_v'], z['L'], z['response_mask'], z['late_v']
        for i in range(len(pid)):
            key = str(pid[i])
            if key not in forecasts:
                continue
            if key in records:
                raise ValueError('Duplicate target feature identifier')
            records[key] = dict(gid=str(gid[i]), early=early[i], L=L[i], mask=mask[i], late=late[i])
    if set(records) != set(order):
        raise ValueError('Cannot join all original target records')

    rows, candidate_rows, gradient_rows = [], [], []
    losses = {name: [] for name in ['reuse', 'update', 'no_graph_current', 'linear_graph', 'full_space_penalty']}
    for i, d in enumerate(decisions):
        pid, gid = str(d['pulse_id']), str(d['group_id'])
        r, pred = records[pid], forecasts[pid]
        if r['gid'] != gid:
            raise ValueError('Stimulus group mismatch')
        for key in ['C_fixed_reference', 'C_joint', 'rho_g_upper', 'gradient_score', 'operator_defect_score']:
            close(d[key], audits[pid][key], 'snapshot versus audit ' + key)
        grad, candidates, task, ids = gradients(fit['groups'][gid], r['early'], r['mask'], r['L'], fit, protocol['config'], d)
        y = r['late'][ids][task] / fit['source_scale_v']
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite existing target feature')
        factor = fit['source_scale_v'] * 1e6
        for name in losses:
            v = np.asarray(pred[name], float)
            if v.shape != y.shape or not np.isfinite(v).all():
                raise ValueError('Saved prediction dimensions or values invalid')
            losses[name].append(float(np.mean(np.abs(v - y))) * factor)
        gain = losses['reuse'][-1] - losses['update'][-1]
        original_delta = abs(gain) / factor
        close(original_delta, audits[pid]['nominal_loss_displacement'], 'original loss displacement')
        close(int(gate[i]), int(float(d['C_fixed_reference']) > float(snap['ceiling'])), 'original threshold decision')
        row = dict(subject=subject, pulse_id=pid, group_id=gid,
            reuse_MAE_uV_equivalent=losses['reuse'][-1], update_MAE_uV_equivalent=losses['update'][-1],
            signed_update_gain_uV_equivalent=gain, absolute_loss_change_uV_equivalent=abs(gain),
            C_fixed_reference=float(d['C_fixed_reference']), C_joint=float(d['C_joint']),
            gradient_score=float(d['gradient_score']), operator_defect_score=float(d['operator_defect_score']),
            early_change_score=float(d['early_change_score']), omega_score=float(d['omega_score']), z_score=float(d['z_score']),
            rho_g_upper=float(d['rho_g_upper']), rho_z_upper=float(d['rho_z_upper']),
            source_width_ceiling=float(snap['ceiling']), **grad)
        row.update({'selected_' + name: bool(v[i]) for name, v in selection.items()})
        rows.append(row)
        gradient_rows.append(dict(subject=subject, pulse_id=pid, group_id=gid, **grad))
        candidate_rows.extend(dict(subject=subject, pulse_id=pid, group_id=gid, **c) for c in candidates)

    a, b = np.asarray(losses['reuse']), np.asarray(losses['update'])
    gain = a - b
    reconstructed = {'always_reuse': float(a.mean()), 'always_refresh_nominal': float(b.mean())}
    for name in ['no_graph_current', 'linear_graph', 'full_space_penalty']:
        reconstructed[name] = float(np.mean(losses[name]))
    K, N = int(gate.sum()), len(order)
    reconstructed['random_same_count_expectation'] = float(((1 - K / N) * a + K / N * b).mean())
    reconstructed.update({name: float(np.where(v, b, a).mean()) for name, v in selection.items()})
    for name, value in reconstructed.items():
        close(value, report['methods'][name], 'original method MAE ' + subject + ' ' + name)
    pairs = []
    for name, v in selection.items():
        if name == GATE:
            continue
        both, only_gate, only_other = gate & v, gate & ~v, ~gate & v
        union = int((gate | v).sum())
        gap = float((gain[v].sum() - gain[gate].sum()) / N)
        close(gap, reconstructed[GATE] - reconstructed[name], 'exclusive-set gain decomposition')
        pairs.append(dict(subject=subject, comparator=name, N=N, K=K,
            identical_selected_sets=bool(np.array_equal(gate, v)), overlap=int(both.sum()),
            jaccard=float(both.sum() / union) if union else None,
            gate_only_count=int(only_gate.sum()), comparator_only_count=int(only_other.sum()),
            gate_only_mean_gain=average(gain[only_gate]), comparator_only_mean_gain=average(gain[only_other]),
            gate_only_total_gain=float(gain[only_gate].sum()), comparator_only_total_gain=float(gain[only_other].sum()),
            gate_minus_comparator_MAE=gap))
    associations = {}
    for label, key in [('certificate', 'C_fixed_reference'), ('gradient', 'gradient_score'),
                       ('operator_defect', 'operator_defect_score'), ('early_change', 'early_change_score')]:
        score = [r[key] for r in rows]
        associations[label + '_versus_signed_gain'] = spearman(score, gain)
        associations[label + '_versus_absolute_change'] = spearman(score, np.abs(gain))
    summary = dict(subject=subject, target_pulses=N, updates=K,
        original_method_MAEs_reproduced=True,
        selected_mean_gain=average(gain[gate]), unselected_mean_gain=average(gain[~gate]),
        selected_helpful=int((gain[gate] > 0).sum()), selected_harmful=int((gain[gate] < 0).sum()),
        unselected_helpful=int((gain[~gate] > 0).sum()),
        gradient_selected_set_identical=bool(np.array_equal(gate, selection['gradient_same_count'])),
        operator_selected_set_identical=bool(np.array_equal(gate, selection[OPERATOR])),
        gate_minus_operator_MAE=reconstructed[GATE] - reconstructed[OPERATOR],
        median_policy_worst_case_uplift_fraction=float(np.median([r['fixed_anchor_uplift_fraction'] for r in rows])),
        median_joint_rhog_budget_fraction=float(np.median([r['joint_rho_g_budget_fraction'] for r in rows])),
        nominal_is_certificate_worst_count=sum(r['nominal_is_worst_certificate_candidate'] for r in rows),
        controlled_truth_is_certificate_worst_count=sum(r['controlled_truth_is_worst_certificate_candidate'] for r in rows),
        unique_worst_certificate_candidate_counts={str(j): sum(r['unique_worst_certificate_candidate'] == j for r in rows) for j in range(4)},
        worst_candidate_tie_count=sum(r['unique_worst_certificate_candidate'] is None for r in rows),
        rank_associations_descriptive=associations)
    return summary, rows, candidate_rows, gradient_rows, pairs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    print('VERIFY_EXISTING_OUTPUT_HASHES', flush=True)
    ledger = read(root / 'OUTPUT_SHA256.json')
    original_hashes = {str(root / 'OUTPUT_SHA256.json'): digest(root / 'OUTPUT_SHA256.json')}
    for name, expected in ledger.items():
        if Path(name).name != name:
            raise ValueError('Unexpected output-manifest path')
        path = root / name
        if digest(path) != expected:
            raise ValueError('ORIGINAL_OUTPUT_HASH_MISMATCH ' + name)
        original_hashes[str(path)] = expected
    original = read(root / 'SUMMARY.json')
    protocol = read(root / 'PROTOCOL.json')
    if original['status'] not in ('EXPLORATORY_JOINT_AUDIT_COMPLETE', 'SYNTHETIC_FIXTURE_ONLY'):
        raise ValueError('Original experiment not complete')
    features = Path(protocol['input_root']).resolve()
    print('VERIFY_EXISTING_FEATURE_HASHES', flush=True)
    input_hashes = {}
    inventory = []
    for name, expected in protocol['input_sha256'].items():
        path = Path(name).resolve()
        if not path.is_relative_to(features):
            raise ValueError('Input outside the explicitly recorded feature root')
        if digest(path) != expected:
            raise ValueError('ORIGINAL_FEATURE_HASH_MISMATCH ' + name)
        input_hashes[str(path)] = expected
        if path.name.endswith('_features.npz'):
            with np.load(path, allow_pickle=False) as z:
                scalar = lambda x: x.item().decode() if isinstance(x.item(), bytes) else str(x.item())
                inventory.append((path, scalar(z['subject']), scalar(z['task'])))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = root.parent / ('routecert_joint_record_diagnostics_' + stamp)
    out.mkdir(exist_ok=False)
    print('OUTPUT:', out, flush=True)
    if '__file__' in globals() and Path(__file__).is_file():
        (out / 'diagnostics.py').write_text(Path(__file__).read_text(encoding='utf-8'), encoding='utf-8')
    summaries, rows, candidates, decompositions, pairs = [], [], [], [], []
    for report in original['per_patient']:
        subject = report['subject']
        print('READ_ONLY_DIAGNOSIS', subject, flush=True)
        s, r, c, g, p = patient(subject, report, root, protocol, inventory)
        summaries.append(s)
        rows.extend(r)
        candidates.extend(c)
        decompositions.extend(g)
        pairs.extend(p)
    unchanged = all(digest(Path(p)) == h for p, h in {**original_hashes, **input_hashes}.items())
    if not unchanged:
        raise RuntimeError('Input file changed during read-only diagnostic')
    csvwrite(out / 'TRIAL_GAIN_AND_SELECTIONS.csv', rows)
    csvwrite(out / 'CANDIDATE_GRADIENT_REPLAY.csv', candidates)
    csvwrite(out / 'GRADIENT_DECOMPOSITION.csv', decompositions)
    csvwrite(out / 'SELECTED_SET_COMPARISONS.csv', pairs)
    csvwrite(out / 'PRIOS06_ALL_RECORDS.csv', [r for r in rows if r['subject'] == 'PRIOS06'])
    summary = dict(status='POSTHOC_RECORD_DIAGNOSTICS_COMPLETE' if original['status'] == 'EXPLORATORY_JOINT_AUDIT_COMPLETE' else 'SYNTHETIC_RECORD_DIAGNOSTICS_ONLY',
        original_experiment=str(root), output=str(out), patients=len(summaries), target_pulses=len(rows),
        original_hashes_verified=True, original_files_unchanged=unchanged,
        models_refit=False, optimizer_called=False, thresholds_changed=False, selections_changed=False,
        new_counterfactual_predictions_generated=False, raw_recording_files_opened=False,
        gradient_provenance='Deterministic floating-point replay from frozen coefficients, cached states, maps and existing feature arrays; not a newly certified enclosure.',
        worst_candidate_definition='Candidate maximizing the fixed-reference GRADIENT BOUND, not the candidate with highest physiological prediction error. Ties retained.',
        unavailable=['Alternative-candidate posterior predictions were not saved; true-map versus nominal-update predictive gain is NOT computed.',
                     'Original epsilon_z was not saved as a separate field; it is not imputed.',
                     'Ratios of b/linear/quartic/z vector norms are not additive budget shares. Only the explicitly summed joint-certificate terms have budget fractions.',
                     'Canonical rho_g belongs to the matched-reference joint bound; fixed-anchor worst-case uplift, not canonical rho_g alone, drives the operational gate.'],
        interpretation='Post-evaluation descriptive diagnostics only. Associations are not causal explanations or independent confirmation. No threshold search or new policy selection.',
        per_patient=summaries,
        operator_selection_comparisons=[p for p in pairs if p['comparator'] == OPERATOR],
        patient_macro_gate_minus_operator_reproduced=float(np.mean([s['gate_minus_operator_MAE'] for s in summaries])),
        exact_gradient_selection_matches=sum(s['gradient_selected_set_identical'] for s in summaries),
        matches_among_patients_with_updates=sum(s['gradient_selected_set_identical'] and s['updates'] > 0 for s in summaries),
        patients_with_updates=sum(s['updates'] > 0 for s in summaries))
    close(summary['patient_macro_gate_minus_operator_reproduced'], original['primary']['patient_macro_difference_uV_equivalent'], 'original patient-macro primary contrast')
    write(out / 'SUMMARY.json', summary)
    write(out / 'INPUT_SHA256.json', {**original_hashes, **input_hashes})
    write(out / 'OUTPUT_SHA256.json', {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print('\nSUMMARY\n' + json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print('\nOUTPUT:', out, flush=True)


if __name__ == '__main__':
    main()
