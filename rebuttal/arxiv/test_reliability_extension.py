import gzip, importlib.util, json, tempfile
from pathlib import Path
import numpy as np

workspace = Path(__file__).resolve().parent
def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

ext = load('comparison_extension', workspace/'routecert_reliability_comparison.py')
mod = ext.load_module(workspace/'run_joint_correspondence.py')
root = Path(tempfile.mkdtemp(prefix='routecert-reliability-extension-'))
years = np.repeat([2016, 2017, 2019], 8)
labels = np.tile(np.arange(3), 8)
label_path = root/'labels.csv.gz'
with gzip.open(label_path, 'wt') as f: f.write('\n'.join(map(str, labels))+'\n')
ext.install_hooks(mod, label_path)
rng = np.random.default_rng(123)
edges = np.array([(i, i+1) for i in range(23)]+[(i, (i+3)%24) for i in range(24)])
previous = None
for stamp, nold, nnew in [(2017, 8, 16), (2019, 16, 24)]:
    oldids = np.arange(nold); ids = np.arange(nnew)
    oldL, _ = mod.build_graph(oldids, years, edges)
    L, R = mod.build_graph(ids, years, edges)
    oldstate = rng.normal(size=(nold, 3)); S = rng.normal(size=(nnew, 3))
    case = root/str(stamp)
    mod.audit_transition(oldids, oldL, oldstate, ids, L, R, S, years, case, stamp)
mod.freeze_decisions(root/'2017', root/'2019')
mod.evaluate(root/'2019', labels[years == 2019])
report = json.loads((root/'reliability_comparison/summary.json').read_text())
assert report['same_refresh_counts'] and report['same_matched_action_counts']
assert len(report['primary_20pct']) == 16
ext.dump(root/'TEST_RESULT.json', {'scope': 'SYNTHETIC_HOOK_INTEGRATION_ONLY', 'passed': True,
    'evaluation_rows': report['evaluation_rows'], 'methods': len(report['primary_20pct'])})
print('INTEGRATION_TEST_PASS:', root)
