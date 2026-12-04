# Quickstart

## Level A: entry points and Python syntax

```bash
python reproduce.py verify
```

## Level B: controlled smoke reproduction

```bash
python reproduce.py smoke
```

## Level C: full controlled suites

```bash
python reproduce.py theorem-suite -- \
  --mode full --replicates 200 \
  --out-dir outputs/theorem_suite --overwrite

python reproduce.py necessity-falsification -- \
  --mode full --replicates 200 \
  --out-dir outputs/necessity_falsification --overwrite

python reproduce.py robust-transport -- \
  --mode full --replicates 200 \
  --out-dir outputs/robust_transport --overwrite

python reproduce.py certified-radius -- \
  --out-dir outputs/certified_radius --overwrite
```

## Level D: grounded audits using included compact evidence

```bash
python reproduce.py operational-audit -- \
  --traffic-root \
  evidence/results/realworld_metr_la/traffic_routecert_v4_prelockbox_n1440 \
  --robust-root \
  evidence/results/synthetic/robust_transport_gate_and_stability_recovery_v1 \
  --exact-root \
  evidence/results/realworld_metr_la/traffic_intertwining_exact_v2_prelockbox_v4_n1440 \
  --out-dir outputs/operational_audit \
  --split validation --overwrite

python reproduce.py rectangular-transport -- \
  --mechanism-root \
  evidence/results/pems_bay_routecert_mechanism_gate_v1 \
  --out-dir outputs/rectangular_transport \
  --overwrite
```

The natural PEMS-BAY replay is intentionally not part of the smoke
command. It requires the upstream dataset and the frozen split
protocol documented in `DATASETS.md`.
