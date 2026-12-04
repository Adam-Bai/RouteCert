import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np


def fixture():
    root = Path(tempfile.mkdtemp(prefix='routecert_joint_fixture_'))
    inputs = root / 'features'
    inputs.mkdir()
    (inputs / 'PROTOCOL.json').write_text(json.dumps({'scope': 'SYNTHETIC FIXTURE ONLY'}))
    rng = np.random.default_rng(27)
    for subject in ('SYNTHETIC_A', 'SYNTHETIC_B'):
        for phase, count in (('SPESclin', 6), ('SPESprop', 3)):
            E, Y, LL, MASK, G, P = [], [], [], [], [], []
            for group in range(3):
                for i in range(count):
                    n = 12
                    mask = np.ones(n, bool)
                    mask[:2] = False
                    w = rng.uniform(0, 1, (n, n))
                    w = (w + w.T) / 2
                    w[:2] = 0
                    w[:, :2] = 0
                    np.fill_diagonal(w, 0)
                    degree = w.sum(axis=1)
                    d = np.zeros(n)
                    d[degree > 0] = 1 / np.sqrt(degree[degree > 0])
                    L = np.diag((degree > 0).astype(float)) - d[:, None] * w * d[None, :]
                    early = rng.uniform(0.3, 2, n) * 1e-4
                    late = (0.7 * early + rng.uniform(0.1, 1.2, n) * 1e-4)
                    early[~mask] = late[~mask] = np.nan
                    E.append(early)
                    Y.append(late)
                    LL.append(L)
                    MASK.append(mask)
                    G.append(subject + '_g' + str(group))
                    P.append(subject + '_' + phase + '_' + str(group) + '_' + str(i))
            np.savez_compressed(inputs / (subject + '_' + phase + '_features.npz'),
                subject=subject, task=phase, run='run1',
                channel_names=np.array(['CH' + str(j) for j in range(12)]),
                early_v=np.asarray(E), late_v=np.asarray(Y), L=np.asarray(LL),
                response_mask=np.asarray(MASK), group_id=np.asarray(G), pulse_id=np.asarray(P),
                onset_seconds=np.arange(len(E), dtype=float))
    return inputs


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('joint', Path(__file__).with_name('routecert_prios_joint_full_v2.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = fixture()
    print('SYNTHETIC FEATURE ROOT', root)
    module.main(['--features', str(root), '--fixture-test'])
    output = next(root.parent.glob('routecert_prios_joint_nonlinear_transport_*'))
    summary = json.loads((output / 'SUMMARY.json').read_text())
    assert summary['status'] == 'SYNTHETIC_FIXTURE_ONLY', summary
    assert summary['patient_count'] == 2
    assert summary['target_pulses'] == 18
    assert all(summary['hard_checks'].values())
    for path in output.glob('*_TRIAL_AUDIT.csv'):
        assert path.stat().st_size > 1000
    print('PASS_END_TO_END_SYNTHETIC_FIXTURE', output)
