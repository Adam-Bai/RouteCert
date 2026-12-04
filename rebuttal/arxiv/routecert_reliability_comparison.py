#!/usr/bin/env python3
"""Exploratory same-predictor reliability comparison, extending joint audit v2.

The source audit is imported, not edited. A temporary prediction hook exports
the actually observed full cached logits; no evaluator-only true key is read.
2017 labels fit baseline parameters; 2019 labels evaluate frozen policies.
"""
import csv, gzip, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy import sparse
from scipy.special import expit, logsumexp

SEED = 20261029
BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.50)
GN_CONFIGS = [(k, a) for k in (1, 2, 4, 8) for a in (.1, .5, .9)]

def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def table(p, rows):
    with Path(p).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def prob(z):
    return np.exp(z-logsumexp(z, axis=1, keepdims=True))

def ce(z, y):
    return logsumexp(z, axis=1)-z[np.arange(len(y)), y]

def order(score):
    score = np.asarray(score, float)
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError('Nonfinite or malformed score')
    # Shared, label-independent tie breaking for every method.
    tie = np.random.default_rng(SEED).permutation(len(score))
    return np.lexsort((tie, score))  # low uncertainty first

def aurc(score, error):
    e = np.asarray(error, float)[order(score)]
    return float(np.mean(np.cumsum(e)/np.arange(1, len(e)+1)))

def labels_for(path, wanted):
    wanted = np.asarray(wanted, np.int64)
    if not len(wanted) or np.any(np.diff(wanted) <= 0):
        raise ValueError('Label IDs must be nonempty and strictly increasing')
    out = []; j = 0
    with gzip.open(path, 'rt') as f:
        for i, line in enumerate(f):
            if i == wanted[j]:
                out.append(int(line.strip())); j += 1
                if j == len(wanted): break
    if j != len(wanted): raise ValueError('Missing requested calibration labels')
    return np.asarray(out, np.int64)

def energy_prop(logits, graph, k, a):
    confidence = logsumexp(logits, axis=1)
    for _ in range(k): confidence = a*confidence+(1-a)*(graph@confidence)
    return -confidence

def basic_scores(logits):
    p = prob(logits); top = np.sort(p, axis=1)
    return {'MSP': 1-p.max(1),
            'entropy': -np.sum(p*np.log(np.maximum(p, 1e-300)), axis=1),
            'Energy_T1': -logsumexp(logits, axis=1),
            'probability_margin': -(top[:, -1]-top[:, -2])}

def sirc(msp_bad, latent_l1, a, b):
    # log(-C) is monotone in SIRC uncertainty and avoids exp overflow.
    return np.log(np.maximum(msp_bad, 1e-300))+np.logaddexp(0., -b*(latent_l1-a))

def tcp_fit(x, target, train, valid, epochs=80):
    """Adapted TCP-MLP: one 64-unit tanh layer; NOT full ConfidNet."""
    mu = x[train].mean(0); sd = np.maximum(x[train].std(0), 1e-6)
    x = (x-mu)/sd
    rng = np.random.default_rng(SEED); width = 64
    theta = [rng.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], width)),
             np.zeros(width), rng.normal(0, 1/np.sqrt(width), width), np.zeros(1)]
    m = [np.zeros_like(v) for v in theta]; v = [a.copy() for a in m]
    best = None; best_loss = float('inf'); step = 0
    def forward(xx):
        h = np.tanh(xx@theta[0]+theta[1]); return h, expit(h@theta[2]+theta[3][0])
    for epoch in range(epochs):
        perm = rng.permutation(train)
        for start in range(0, len(perm), 512):
            ii = perm[start:start+512]; xx = x[ii]; h, pred = forward(xx)
            delta = 2*(pred-target[ii])*pred*(1-pred)/len(ii)
            dh = delta[:, None]*theta[2][None, :]*(1-h*h)
            grad = [xx.T@dh+1e-5*theta[0], dh.sum(0),
                    h.T@delta+1e-5*theta[2], np.array([delta.sum()])]
            step += 1
            for j in range(4):
                m[j] = .9*m[j]+.1*grad[j]; v[j] = .999*v[j]+.001*grad[j]**2
                theta[j] -= .001*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        loss = float(np.mean((forward(x[valid])[1]-target[valid])**2))
        if loss < best_loss:
            best_loss = loss; best = [z.copy() for z in theta]; best_epoch = epoch+1
    model = {'mean': mu, 'scale': sd, 'W1': best[0], 'b1': best[1],
             'W2': best[2], 'b2': best[3]}
    return model, {'epochs': epochs, 'selected_epoch': best_epoch, 'validation_MSE': best_loss}

def tcp_predict(x, model):
    x = (x-model['mean'])/model['scale']
    return expit(np.tanh(x@model['W1']+model['b1'])@model['W2']+model['b2'][0])

def load_inputs(root):
    with np.load(root/'reliability_inputs.npz', allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    if not np.array_equal(d['ids'][d['query']], d['node_ids']):
        raise ValueError('Query IDs inconsistent')
    with np.load(root/'recent_nonlinear/candidate_0.npz', allow_pickle=False) as z:
        if not np.array_equal(z['node_ids'], d['node_ids']): raise ValueError('Prediction ID mismatch')
        if not np.allclose(z['reuse'], d['logits'][d['query']], rtol=2e-12, atol=2e-12):
            raise ValueError('Exported cached logits do not reproduce actual cached predictions')
    graph = sparse.load_npz(root/'reliability_graph.npz').tocsr()
    if graph.shape != (len(d['ids']), len(d['ids'])) or np.min(graph.data) < -1e-12:
        raise ValueError('Malformed propagation graph')
    return d, graph

def feature_input(d):
    z = d['logits'][d['query']]; p = prob(z)
    return np.column_stack((z-z.mean(1, keepdims=True), p, np.log1p(d['latent_l1'])))

def prepare(calroot, evalroot, label_path):
    t = time.perf_counter(); cal, gc = load_inputs(calroot); eva, ge = load_inputs(evalroot)
    y = labels_for(label_path, cal['node_ids'])  # Only 2017 labels.
    if np.any(y < 0) or np.any(y >= cal['logits'].shape[1]): raise ValueError('Bad calibration labels')
    rng = np.random.default_rng(SEED); split = rng.permutation(len(y))
    ntrain = int(.7*len(y)); train, valid = split[:ntrain], split[ntrain:]
    if min(len(train), len(valid)) < 2: raise ValueError('Calibration cohort too small')
    cs = basic_scores(cal['logits'][cal['query']]); es = basic_scores(eva['logits'][eva['query']])
    errors = (cal['logits'][cal['query']].argmax(1) != y).astype(float)
    trials = []; best = None
    for k, a in GN_CONFIGS:
        ss = energy_prop(cal['logits'], gc, k, a)[cal['query']]
        val = aurc(ss[valid], errors[valid]); trials.append({'K': k, 'alpha': a, 'validation_AURC': val})
        if best is None or val < best[0]: best = (val, k, a)
    tick = time.perf_counter()
    es['GNNSafe_score_frozen'] = energy_prop(eva['logits'], ge, best[1], best[2])[eva['query']]
    timings = {'GNNSafe_score_frozen_seconds': time.perf_counter()-tick}
    s2 = cal['latent_l1'][train]; sd = max(float(s2.std()), 1e-12)
    a, b = float(s2.mean())-3*sd, 1/sd
    es['SIRC_MSP_stateL1'] = sirc(es['MSP'], eva['latent_l1'], a, b)
    x = feature_input(cal); target = prob(cal['logits'][cal['query']])[np.arange(len(y)), y]
    tick = time.perf_counter(); model, fit = tcp_fit(x, target, train, valid)
    timings['TCP_MLP_fit_seconds'] = time.perf_counter()-tick
    tick = time.perf_counter(); es['TCP_MLP_adapted'] = 1-tcp_predict(feature_input(eva), model)
    timings['TCP_MLP_apply_seconds'] = time.perf_counter()-tick
    folder = evalroot/'recent_nonlinear'
    with np.load(folder/'nominal_baselines.npz', allow_pickle=False) as z:
        for key in ('raw_drift', 'operator_defect', 'omega', 'z', 'gradient', 'random'):
            es[key] = z[key].copy()
    with np.load(folder/'family_main.npz', allow_pickle=False) as z:
        es['RouteCert_original_joint'] = z['original_joint_fixed'].copy()
        es['RouteCert_original_best_valid'] = z['original_best_fixed'].copy()
        es['RouteCert_refined'] = z['fixed'].copy()
    action = np.load(folder/'actions_main.npy', allow_pickle=False)
    reject, refresh = int((action == 2).sum()), int((action == 1).sum())
    out = evalroot.parent/'reliability_comparison'; out.mkdir(exist_ok=False)
    dump(out/'STATUS.json', {'stage': 'FREEZE_BASELINES_BEFORE_2019_LABELS', 'complete': False})
    np.savez_compressed(out/'tcp_model.npz', **model)
    orders = {name: order(score) for name, score in es.items()}
    policies = {}; counts = {}
    for name, score in es.items():
        if len(score) != len(action): raise ValueError('Score row mismatch: '+name)
        desc = orders[name][::-1]
        for budget in BUDGETS:
            n = int(math.ceil(budget*len(action))); choose = np.zeros(len(action), bool); choose[desc[:n]] = True
            policies[name+'__'+str(budget)] = choose
            if int(choose.sum()) != n: raise AssertionError('Unequal refresh budget')
        matched = np.zeros(len(action), np.int8); matched[desc[:reject]] = 2
        matched[desc[reject:reject+refresh]] = 1
        if int((matched == 2).sum()) != reject or int((matched == 1).sum()) != refresh:
            raise AssertionError('Matched-action counts differ')
        policies[name+'__matched'] = matched
        counts[name] = {'refresh': refresh, 'reject': reject}
    np.savez_compressed(out/'scores_before_2019_labels.npz', **es)
    np.savez_compressed(out/'orders_before_2019_labels.npz', **orders)
    np.savez_compressed(out/'policies_before_2019_labels.npz', **policies)
    np.savez_compressed(out/'calibration_split.npz', train_ids=cal['node_ids'][train], valid_ids=cal['node_ids'][valid])
    dump(out/'protocol.json', {
        'status': 'ADDITIONAL_EXPLORATORY_COMPARISON_ALREADY_EXPOSED_2019_COHORT',
        'calibration_labels': '2017 only; 70% train / 30% validation, fixed seed',
        'evaluation_labels': '2019; no fresh-heldout or preregistration claim',
        'score_direction': 'higher means more uncertain / higher refresh priority',
        'primary_refresh_budget': .20, 'other_budgets': BUDGETS,
        'primary_case': 'recent_nonlinear__main', 'GNNSafe_selected': {'K': best[1], 'alpha': best[2]},
        'GNNSafe_trials': trials, 'GNNSafe_graph': 'native full undirected graph with self loops; mean-neighbor propagation',
        'SIRC': {'S1': 'MSP', 'S2': 'L1 norm of actual node state before graph readout', 'a': a, 'b': b},
        'TCP_MLP': {'architecture': 'centered logits + probabilities + log1p(state L1), tanh64, sigmoid1',
                    'target': 'cached true-class probability', 'fit': fit,
                    'scope': 'adapted learned failure-prediction baseline, NOT a full ConfidNet reproduction'},
        'matched_counts': counts, 'methods': list(es), 'timings': timings,
        'preparation_seconds': time.perf_counter()-t,
        'evaluation': 'all methods use the SAME nominal cached and nominal updated outputs; never oracle-aligned updates',
        'nonclaims': ['not an OOD detection benchmark', 'not fresh confirmatory data',
                      'not independent-node inference', 'not a compute-saving deployment test',
                      'GNNSafe is its scoring rule on the common frozen predictor, not its original training benchmark'],
        'references': {'GNNSafe': 'https://github.com/qitianwu/GraphOOD-GNNSafe',
                       'Energy': 'https://arxiv.org/abs/2010.03759',
                       'SIRC': 'https://arxiv.org/abs/2207.07506',
                       'TCP_target': 'https://arxiv.org/abs/1910.04851'}})
    dump(out/'BASELINE_FREEZE_SHA256.json', {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'STATUS.json'})
    print('BASELINES FROZEN; 2019 outcomes have not been passed to comparison code:', out, flush=True)
    return out

def evaluate_comparison(evalroot, labels):
    out = evalroot.parent/'reliability_comparison'
    manifest = json.loads((out/'BASELINE_FREEZE_SHA256.json').read_text())
    for name, digest in manifest.items():
        if sha(out/name) != digest: raise ValueError('Frozen artifact changed: '+name)
    folder = evalroot/'recent_nonlinear'
    with np.load(folder/'candidate_0.npz', allow_pickle=False) as z:
        reuse, update = z['reuse'].copy(), z['updated'].copy()
    with np.load(out/'scores_before_2019_labels.npz', allow_pickle=False) as z: scores = {k: z[k].copy() for k in z.files}
    with np.load(out/'orders_before_2019_labels.npz', allow_pickle=False) as z: orders = {k: z[k].copy() for k in z.files}
    with np.load(out/'policies_before_2019_labels.npz', allow_pickle=False) as z: policies = {k: z[k].copy() for k in z.files}
    if len(labels) != len(reuse): raise ValueError('Evaluation label count mismatch')
    loss0, loss1 = ce(reuse, labels), ce(update, labels)
    err0, err1 = (reuse.argmax(1) != labels).astype(float), (update.argmax(1) != labels).astype(float)
    refresh_rows = []; rc_rows = []; summary_rows = []; matched_rows = []
    for name, score in scores.items():
        ii = orders[name]; risk = np.cumsum(err0[ii])/np.arange(1, len(ii)+1)
        riskce = np.cumsum(loss0[ii])/np.arange(1, len(ii)+1)
        for coverage in np.linspace(.05, 1., 20):
            n = min(len(ii), max(1, int(math.ceil(coverage*len(ii)))))
            rc_rows.append({'method': name, 'coverage': n/len(ii), 'error_risk': float(risk[n-1]), 'CE_risk': float(riskce[n-1])})
        summary_rows.append({'method': name, 'AURC_error': float(risk.mean()), 'AURC_CE': float(riskce.mean())})
        for budget in BUDGETS:
            choose = policies[name+'__'+str(budget)]
            ll = np.where(choose, loss1, loss0); ee = np.where(choose, err1, err0)
            refresh_rows.append({'method': name, 'budget': budget, 'refreshed': int(choose.sum()),
                'CE': float(ll.mean()), 'accuracy': float(1-ee.mean()),
                'CE_gain_vs_reuse': float(loss0.mean()-ll.mean())})
        a = policies[name+'__matched']; emit = a != 2; use = a == 1
        matched_rows.append({'method': name, 'refreshed': int(use.sum()), 'rejected': int((~emit).sum()),
            'coverage': float(emit.mean()), 'CE': float(np.where(use, loss1, loss0)[emit].mean()) if emit.any() else None,
            'accuracy': float(1-np.where(use, err1, err0)[emit].mean()) if emit.any() else None})
    refs = [{'method': 'always_reuse', 'CE': float(loss0.mean()), 'accuracy': float(1-err0.mean())},
            {'method': 'always_update_nominal', 'CE': float(loss1.mean()), 'accuracy': float(1-err1.mean())}]
    with np.load(folder/'nominal_baselines.npz', allow_pickle=False) as z:
        for name in ('feature_only', 'current_graph_feature', 'one_step', 'fixed_K'):
            logits = z[name]
            refs.append({'method': name, 'CE': float(ce(logits, labels).mean()), 'accuracy': float((logits.argmax(1) == labels).mean())})
    table(out/'refresh_budget.csv', refresh_rows); table(out/'risk_coverage.csv', rc_rows)
    table(out/'ranking_summary.csv', summary_rows); table(out/'matched_actions.csv', matched_rows)
    table(out/'reference_predictions.csv', refs)
    groups = {}
    for name, score in scores.items():
        for other, old in groups.items():
            if np.array_equal(orders[name], orders[other]):
                old.append(name); break
        else: groups[name] = []
    dump(out/'identical_ranking_groups.json', {k: [k]+v for k, v in groups.items() if v})
    selected = [r for r in refresh_rows if r['budget'] == .20]
    result = {'status': 'EXPLORATORY_COMPARISON_COMPLETE', 'evaluation_rows': len(labels),
        'same_refresh_counts': all(len({r['refreshed'] for r in refresh_rows if r['budget'] == b}) == 1 for b in BUDGETS),
        'same_matched_action_counts': len({(r['refreshed'], r['rejected']) for r in matched_rows}) == 1,
        'primary_20pct': sorted(selected, key=lambda r: r['CE']),
        'risk_ranking': sorted(summary_rows, key=lambda r: r['AURC_error']),
        'references': refs, 'statistical_note': 'One dependent temporal graph; descriptive comparisons only. No node-iid p-values or confidence intervals.'}
    dump(out/'summary.json', result)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8})
        show = ['MSP', 'Energy_T1', 'GNNSafe_score_frozen', 'SIRC_MSP_stateL1', 'TCP_MLP_adapted',
                'raw_drift', 'gradient', 'RouteCert_original_joint', 'RouteCert_refined']
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
        for name in show:
            rr = [r for r in refresh_rows if r['method'] == name]; cc = [r for r in rc_rows if r['method'] == name]
            ax[0].plot([r['budget'] for r in rr], [r['CE'] for r in rr], '.-', label=name)
            ax[1].plot([r['coverage'] for r in cc], [r['error_risk'] for r in cc], label=name)
        ax[0].set(xlabel='Refreshed output fraction', ylabel='Mean classification CE')
        ax[1].set(xlabel='Retained cached-prediction fraction', ylabel='Classification error risk')
        ax[1].legend(fontsize=6); fig.savefig(out/'reliability_comparison.pdf'); fig.savefig(out/'reliability_comparison.png', dpi=300); plt.close(fig)
        plot_status = 'created'
    except ImportError: plot_status = 'matplotlib missing; numeric results complete'
    dump(out/'STATUS.json', {'stage': 'COMPLETE', 'complete': True, 'plots': plot_status})
    dump(out/'output_sha256_manifest.json', {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'output_sha256_manifest.json'})
    print('\nRELIABILITY_COMPARISON:', out, '\n'+json.dumps(result, indent=2), flush=True)

def install_hooks(mod, label_path):
    original_audit, original_freeze, original_eval = mod.audit_transition, mod.freeze_decisions, mod.evaluate
    def audit(*args, **kwargs):
        if kwargs: raise ValueError('Unexpected source audit call signature')
        _, _, _, ids, _, R, _, years, root, stamp = args
        original_prediction = mod.SparseEnvelope.prediction; captured = [False]
        def prediction(obj, x):
            value = original_prediction(obj, x)
            if not captured[0]:
                tick = time.perf_counter()
                if stamp not in (2017, 2019): raise ValueError('Unexpected cohort')
                query = np.flatnonzero(years[ids] == stamp)
                full = R@x
                if value[0].shape != full[query].shape or not np.allclose(value[0], full[query], rtol=2e-12, atol=2e-12):
                    raise ValueError('Hook did not capture actual first nominal reuse prediction')
                np.savez_compressed(root/'reliability_inputs.npz', ids=ids, query=query,
                    node_ids=ids[query], logits=full, latent_l1=np.abs(x[query]).sum(1))
                graph = (2*R-sparse.eye(len(ids), format='csr')).tocsr(); graph.eliminate_zeros()
                sparse.save_npz(root/'reliability_graph.npz', graph)
                dump(root/'reliability_export_metadata.json', {
                    'export_seconds': time.perf_counter()-tick,
                    'captured_input': 'actual first nominal reference state passed to readout',
                    'evaluator_key_accessed_by_extension': False})
                captured[0] = True
                print(stamp, 'exported actual FULL-GRAPH cached logits; no evaluator key read', flush=True)
            return value
        mod.SparseEnvelope.prediction = prediction
        try: result = original_audit(*args)
        finally: mod.SparseEnvelope.prediction = original_prediction
        if not captured[0]: raise RuntimeError('Source audit did not expose expected prediction call')
        return result
    def freeze(calroot, evalroot):
        result = original_freeze(calroot, evalroot)
        out = prepare(calroot, evalroot, label_path)
        source_text = globals().get('RUN_SOURCE')
        if source_text is None: source_text = Path(__file__).read_text()
        (out/'comparison_driver.py').write_text(source_text)
        manifest_path = out/'BASELINE_FREEZE_SHA256.json'
        manifest = json.loads(manifest_path.read_text()); manifest['comparison_driver.py'] = sha(out/'comparison_driver.py')
        dump(manifest_path, manifest)
        return result
    def evaluate(evalroot, labels):
        result = original_eval(evalroot, labels)
        evaluate_comparison(evalroot, labels)
        return result
    mod.audit_transition, mod.freeze_decisions, mod.evaluate = audit, freeze, evaluate

def locate_source(repo):
    explicit = os.environ.get('RC_JOINT_SOURCE')
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file(): raise FileNotFoundError('RC_JOINT_SOURCE='+str(p))
        return p
    direct = repo/'run_joint_correspondence.py'
    if direct.is_file(): return direct
    hits = []
    for folder, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in {'.git', 'exports', 'results', 'data', '.venv', '__pycache__'}]
        if len(Path(folder).relative_to(repo).parts) > 6: dirs[:] = []; continue
        if 'run_joint_correspondence.py' in files: hits.append(Path(folder)/'run_joint_correspondence.py')
    unique = {}
    for p in hits: unique.setdefault(sha(p), p)
    if len(unique) != 1:
        raise RuntimeError('Cannot uniquely locate joint audit v2. Set RC_JOINT_SOURCE. Candidates: '+str(hits))
    return next(iter(unique.values()))

def load_module(path):
    spec = importlib.util.spec_from_file_location('routecert_original_joint', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for name in ('audit_transition', 'freeze_decisions', 'evaluate', 'SparseEnvelope', 'main'):
        if not hasattr(mod, name): raise ValueError('Incompatible joint audit source: '+name)
    return mod

def self_test():
    assert abs(aurc(np.array([0., 1.]), np.array([0., 1.]))-.25) < 1e-12
    assert abs(aurc(np.array([1., 0.]), np.array([0., 1.]))-.75) < 1e-12
    z = np.array([[1000., -1000.], [0., 0.], [-1., 2.]])
    assert all(np.isfinite(v).all() for v in basic_scores(z).values())
    graph = sparse.csr_matrix([[.5, .5], [.5, .5]])
    e = np.array([[2., 0.], [0., 0.]])
    manual = -.5*(logsumexp(e, axis=1)+graph@logsumexp(e, axis=1))
    assert np.allclose(energy_prop(e, graph, 1, .5), manual)
    rng = np.random.default_rng(SEED); x = rng.normal(size=(120, 5)); target = expit(x[:, 0])
    model, info = tcp_fit(x, target, np.arange(80), np.arange(80, 120), epochs=20)
    assert np.mean((tcp_predict(x, model)-target)**2) < .04
    assert np.isfinite(sirc(np.array([0., 1.]), np.array([-1e5, 1e5]), 0., 1.)).all()
    print('PASS_SYNTHETIC_COMPONENT_TESTS; no real labels read', flush=True)

def main():
    if '--self-test' in sys.argv: self_test(); return
    repo = Path(os.environ.get('RC_RUN_ROOT', '.')).resolve()
    if not repo.is_dir(): raise FileNotFoundError(str(repo))
    source = locate_source(repo); mod = load_module(source)
    if not os.environ.get('RC_ARXIV_ROOT') or not os.environ.get('RC_BASE_MODEL'):
        raise ValueError('Set RC_ARXIV_ROOT and RC_BASE_MODEL for a data replay')
    root = Path(os.environ['RC_ARXIV_ROOT'])
    base = Path(os.environ['RC_BASE_MODEL'])
    for p in (root/'raw/node-label.csv.gz', base, base.parent/'protocol_frozen_before_training.json', base.parent/'output_sha256_manifest.json'):
        if not p.is_file(): raise FileNotFoundError('Required original input missing: '+str(p))
    self_test()
    if os.environ.get('RC_FOREGROUND') != '1':
        logs = repo/'logs/reliability_comparison'; logs.mkdir(parents=True, exist_ok=True)
        log = logs/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.log')
        pid = os.fork()
        if pid:
            (logs/'latest.log').write_text(str(log)+'\n')
            (logs/'latest.pid').write_text(str(pid)+'\n')
            print('BACKGROUND_STARTED\nPID='+str(pid)+'\nLOG='+str(log), flush=True)
            return
        os.setsid()
        fd = os.open(log, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
        os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
        fd = os.open(os.devnull, os.O_RDONLY); os.dup2(fd, 0); os.close(fd)
        print('BACKGROUND_WORKER_STARTED', os.getpid(), flush=True)
    parent = repo/'results/routecert_reliability_comparison'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    parent.mkdir(parents=True, exist_ok=False)
    driver_text = globals().get('RUN_SOURCE')
    if driver_text is None: driver_text = Path(__file__).read_text()
    (parent/'comparison_driver.py').write_text(driver_text)
    dump(parent/'extension_protocol.json', {'source': str(source), 'source_sha256': sha(source),
        'cohort_already_exposed': True, 'control': 'read 2017 labels for baseline fitting; freeze before passing 2019 labels',
        'not_claimed': 'new preregistered or sealed evaluation', 'seed': SEED})
    install_hooks(mod, root/'raw/node-label.csv.gz')
    print('ORIGINAL_SOURCE:', source, '\nCOMPARISON_PARENT:', parent, flush=True)
    sys.argv = [str(source), '--root', str(root), '--base-model', str(base),
                '--out-parent', str(parent), '--allow-exposed-evaluation']
    started = time.perf_counter(); mod.main()
    dump(parent/'extension_runtime.json', {
        'whole_replay_and_comparison_seconds': time.perf_counter()-started,
        'scope': 'shared full audit plus comparison; not per-method online cost or measured compute savings'})
    print('ALL_DONE. Comparison summaries:', *parent.glob('*/reliability_comparison/summary.json'), flush=True)

if __name__ == '__main__': main()
