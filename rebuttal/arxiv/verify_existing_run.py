#!/usr/bin/env python3
"""Read-only audit of a completed joint run. Does not read dataset or labels.

Reconstructs membership, ceilings, decisions and baseline selections from saved
arrays. Loss-enclosure counts are copied from the existing summary, not rerun.
Hashes establish consistency with saved manifests, not external timestamps.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

EXPECTED_SOURCE_SHA = 'efccf545fec0b5283c192ca41caa48277c108e11b3071afae7958ac6eed5ec30'
SCORES = ['raw_drift', 'operator_defect', 'omega', 'z', 'gradient',
          'entropy', 'random', 'refined_fixed', 'original_joint']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(root, source=None):
    root = root.resolve()
    results = {}
    def check(name, condition):
        results[name] = bool(condition)
    protocol = read(root/'protocol.json')
    summary = read(root/'summary.json')
    status = read(root/'STATUS.json')
    check('completed', status.get('complete') is True and
          summary.get('status') == 'JOINT_EXPLORATORY_AUDIT_COMPLETE')
    check('recorded_script_version', protocol.get('script_sha256') == EXPECTED_SOURCE_SHA)
    check('evaluation_2019', summary.get('evaluation_year') == 2019)
    check('calibration_2017', protocol.get('calibration_width_year') == 2017)
    check('no_2020_label_parsing_reported', summary.get('2020_labels_parsed') is False)
    cache = {}
    def digest(path):
        path = path.resolve()
        if path not in cache:
            h = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1048576), b''):
                    h.update(block)
            cache[path] = h.hexdigest()
        return cache[path]
    if source is not None:
        check('provided_source_matches', digest(source) == EXPECTED_SOURCE_SHA)
    manifest_details = {}
    for manifest_name in ['PRE_OUTCOME_SHA256.json', 'output_sha256_manifest.json']:
        manifest = read(root/manifest_name)
        missing, bad = [], []
        for index, (name, expected) in enumerate(manifest.items(), 1):
            path = (root/name).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Unsafe manifest path: '+name)
            if not path.is_file():
                missing.append(name)
            elif digest(path) != expected:
                bad.append(name)
            if index % 25 == 0:
                print(f'Checking {manifest_name}: {index}/{len(manifest)}',
                      file=sys.stderr, flush=True)
        manifest_details[manifest_name] = {
            'files': len(manifest), 'missing': missing, 'mismatched': bad}
        check(manifest_name+'__content_matches', not missing and not bad)
    pre = read(root/'PRE_OUTCOME_SHA256.json')
    final = read(root/'output_sha256_manifest.json')
    check('pre_manifest_is_in_final_manifest',
          final.get('PRE_OUTCOME_SHA256.json') == digest(root/'PRE_OUTCOME_SHA256.json'))
    for name, value in pre.items():
        check('pre_final_agree__'+name, final.get(name) == value)
    required = ['protocol.json', '2017/recent_nonlinear/family_main.npz',
                '2019/cases.json', '2019/evaluator_only_truth.json',
                '2019/decisions_before_outcomes.json']
    for name in required:
        check('pre_manifest_contains__'+name, name in pre)
    membership = {}
    for year in ['2017', '2019']:
        folder = root/year
        truth = read(folder/'evaluator_only_truth.json')['true_key']
        cases = read(folder/'cases.json')
        main = cases['recent_nonlinear__main']['keys']
        wide = cases['recent_nonlinear__wide']['keys']
        check(year+'__main_keys', main == [0, 2, 4, 6])
        check(year+'__wide_keys', wide == list(range(8)))
        check(year+'__nested', set(main).issubset(wide))
        check(year+'__truth_in_main_and_wide', truth in main and truth in wide)
        metadata = read(folder/'transition_metadata.json')
        membership[year] = {'evaluator_true_key': truth,
            'main_keys': main, 'wide_keys': wide,
            'main_subset_of_wide': set(main).issubset(wide),
            'queries': metadata['queries'],
            'sampling_unit': 'one global alias key for this transition; not per-node draws'}
        for case, desc in cases.items():
            reference_ids = None
            for key in desc['keys']:
                with np.load(folder/desc['folder']/f'candidate_{key}.npz',
                             allow_pickle=False) as z:
                    ids = z['node_ids'].copy()
                check(year+'__query_count__'+case+'__'+str(key),
                      len(ids) == metadata['queries'] and len(np.unique(ids)) == len(ids))
                if reference_ids is None:
                    reference_ids = ids
                else:
                    check(year+'__aligned_ids__'+case+'__'+str(key),
                          np.array_equal(ids, reference_ids))
            if desc['family'] != 'point':
                check(year+'__supported_truth__'+case, truth in desc['keys'])
        for variant in sorted({v['folder'] for v in cases.values()}):
            values = list(read(folder/variant/'candidate_diagnostics.json').values())
            check(year+'__solver_contract__'+variant,
                  all(np.isfinite(v['full_residual_upper']) and
                      0 <= v['full_residual_upper'] <= protocol['solver_epsilon']
                      and v['curvature_lower'] == 1.0 for v in values))
    with np.load(root/'2017/recent_nonlinear/family_main.npz', allow_pickle=False) as z:
        recalculated = {str(q): float(np.quantile(z['fixed'], q))
                        for q in [.5, .8, .95]}
    decisions = read(root/'2019/decisions_before_outcomes.json')
    check('summary_decisions_match_saved', summary['decisions'] == decisions)
    check('summary_cases_match_saved', summary['case_definitions'] == read(root/'2019/cases.json'))
    budget_report, endpoint_counts = {}, {}
    n = int(summary['evaluation_nodes'])
    for case, desc in summary['case_definitions'].items():
        folder = root/'2019'/desc['folder']
        family = desc['family']
        d = decisions[case]
        supported = family != 'point'
        for q, stored in d['common_primary_ceilings'].items():
            check(case+'__calibration_ceiling__'+q,
                  np.isclose(stored, recalculated[q], rtol=16*np.finfo(float).eps, atol=0))
        with np.load(folder/f'family_{family}.npz', allow_pickle=False) as z:
            bounds = {key: z[key].copy() for key in z.files}
        def action(fixed, refreshed, ceiling):
            a = np.where(fixed <= ceiling, 0, np.where(refreshed <= ceiling, 1, 2)).astype(np.int8)
            if not supported:
                a[:] = 2
            return a
        ceiling = d['common_primary_ceilings']['0.8']
        actual = np.load(folder/f'actions_{family}.npy', allow_pickle=False)
        expected = action(bounds['fixed'], bounds['refreshed'], ceiling)
        check(case+'__primary_gate', np.array_equal(actual, expected))
        check(case+'__saved_action_counts',
              int((actual == 0).sum()) == d['admit_reuse'] and
              int((actual == 1).sum()) == d['certified_refresh'] and
              int((actual == 2).sum()) == d['unresolved_refusal'])
        original = np.load(folder/f'original_actions_{family}.npy', allow_pickle=False)
        check(case+'__original_gate', np.array_equal(original,
              action(bounds['original_best_fixed'], bounds['original_best_refreshed'], ceiling)))
        for q, cq in d['common_primary_ceilings'].items():
            saved = np.load(folder/f'actions_{family}_q{q}.npy', allow_pickle=False)
            check(case+'__curve_gate__'+q, np.array_equal(saved,
                  action(bounds['fixed'], bounds['refreshed'], cq)))
        with np.load(folder/'nominal_baselines.npz', allow_pickle=False) as z:
            scores = {key: z[key].copy() for key in SCORES[:-2]}
        scores['refined_fixed'] = bounds['fixed']
        scores['original_joint'] = bounds['original_joint_fixed']
        policies_name = f'2019/{desc["folder"]}/policies_{family}_before_outcomes.npz'
        check(case+'__policies_in_pre_manifest', policies_name in pre)
        check(case+'__bounds_in_pre_manifest',
              f'2019/{desc["folder"]}/family_{family}.npz' in pre)
        check(case+'__actions_in_pre_manifest',
              f'2019/{desc["folder"]}/actions_{family}.npy' in pre)
        check(case+'__scores_in_pre_manifest',
              f'2019/{desc["folder"]}/nominal_baselines.npz' in pre)
        check(case+'__nominal_outputs_in_pre_manifest',
              f'2019/{desc["folder"]}/candidate_0.npz' in pre)
        counts, matched_counts = {}, {}
        with np.load(root/policies_name, allow_pickle=False) as z:
            for name, score in scores.items():
                check(case+'__finite_score__'+name, len(score) == n and np.isfinite(score).all())
                order = np.argsort(-score, kind='stable')
                choose = np.zeros(n, bool)
                choose[order[:math.ceil(.2*n)]] = True
                saved = z[name+'__20pct']
                check(case+'__20pct_selection__'+name, np.array_equal(choose, saved))
                counts[name] = int(saved.sum())
                abstain, refresh = int((actual == 2).sum()), int((actual == 1).sum())
                matched = np.zeros(n, np.int8)
                matched[order[:abstain]] = 2
                matched[order[abstain:abstain+refresh]] = 1
                saved_matched = z[name+'__matched']
                check(case+'__matched_selection__'+name, np.array_equal(matched, saved_matched))
                matched_counts[name] = {'refresh': int((saved_matched == 1).sum()),
                                        'abstain': int((saved_matched == 2).sum())}
        check(case+'__same_exact_budget', set(counts.values()) == {math.ceil(.2*n)})
        budget_report[case] = {'20pct_output_replacements': counts,
                               'matched_action_counts': matched_counts}
        c = summary['interval_checks'][case]
        check(case+'__recorded_candidate_count', c['candidate_count'] == len(desc['keys']))
        check(case+'__recorded_membership', c['truth_in_family'] ==
              (membership['2019']['evaluator_true_key'] in desc['keys']))
        check(case+'__zero_recorded_enclosure_exceedances',
              c['certified_fixed_bound_violations'] == 0 and
              c['not_proved_by_interval_check'] == 0 and
              all(v == 0 for v in c['original_upper_enclosure_exceedances'].values()))
        endpoint_counts[case] = {
            'nodes': n, 'candidates': len(desc['keys']),
            'node_candidate_comparisons_per_uniform_branch': n*len(desc['keys']),
            'family_contract_supported': supported,
            'fixed_proven_violations': c['certified_fixed_bound_violations'],
            'fixed_not_enclosed': c['not_proved_by_interval_check'],
            'original_branch_counts': c['original_upper_enclosure_exceedances'],
            'truth_fixed_not_enclosed': c['truth_fixed_bound_not_enclosed'],
            'counts_source': 'existing frozen summary, not loss recomputation',
            'moving_and_refreshed_refinement':
                'original evaluator aborts on any upper-endpoint exceedance; no separate count saved'}
    with np.load(root/'2019/recent_nonlinear/family_main.npz', allow_pickle=False) as z:
        main = {key: z[key].copy() for key in ['moving', 'fixed', 'refreshed']}
    with np.load(root/'2019/recent_nonlinear/family_wide.npz', allow_pickle=False) as z:
        check('nested_widths_monotone', all(np.all(z[key] >= main[key]) for key in main))
    marker = root.parent/'2019_OUTCOMES_OPENED.json'
    marker_data = read(marker) if marker.is_file() else None
    failed = [name for name, passed in results.items() if not passed]
    return {
        'status': 'SAVED_ARTIFACT_CONSISTENCY_PASS' if not failed else 'SAVED_ARTIFACT_CONSISTENCY_FAIL',
        'run_root': str(root), 'checks': len(results), 'failed_checks': failed,
        'manifests': manifest_details, 'membership': membership,
        'endpoint_counts': endpoint_counts, 'baseline_budgets': budget_report,
        'label_exposure_marker': marker_data,
        'threshold_reconstruction_rtol': 16*np.finfo(float).eps,
        'does_not_reopen_labels_or_rerun_model': True,
        'limits': ['hashes are not externally trusted timestamps',
                   'source-order audit supports within-program freeze ordering, not independent preregistration',
                   'one evaluator alias key per transition, not independent node-level correspondence trials',
                   'loss-violation counts are existing evaluator records, not recomputed here',
                   'original coarse branches and residual refinement remain distinct',
                   'equal output replacement counts do not establish equal computation cost']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--source-script', type=Path,
                        help='Optional original archived source, not the public path-only adaptation')
    args = parser.parse_args()
    report = audit(args.run_root, args.source_script)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if not report['failed_checks'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
