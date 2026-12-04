# Anonymous Supplementary Code and Data

This archive accompanies the anonymous RouteCert submission. It is
organized for confidential peer review and contains the paper-facing
implementation, controlled and grounded evidence, immutable manifests,
and explicit claim boundaries.

## Start here

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-routecert.txt
python reproduce.py verify
python reproduce.py list
python reproduce.py smoke
```

`verify` checks every file against `FILE_MANIFEST.json` and compiles
every Python implementation file. `smoke` reruns compact versions of
the theorem, necessity, and robust-transport suites in a temporary
directory.

## Reviewer-facing commands

The public commands deliberately omit historical stage numbers:

```bash
python reproduce.py theorem-suite -- --help
python reproduce.py necessity-falsification -- --help
python reproduce.py robust-transport -- --help
python reproduce.py operational-audit -- --help
python reproduce.py rectangular-transport -- --help
python reproduce.py certified-radius -- --help
python reproduce.py reviewer-closure -- --help
```

`CLAIM_TO_COMMAND.md` maps each manuscript claim to its command,
evidence directory, and nonclaim. `EVIDENCE_INDEX.md` inventories the
frozen decisions included in this archive.

## Directory layout

- `reproduce.py`: stable reviewer-facing command dispatcher.
- `experiments/`: clean, claim-oriented entry points without internal
  stage numbers or revision suffixes.
- `implementation/`: provenance-preserving research implementation.
  Historical stage names are retained only here so frozen evidence can
  be traced to the generating source.
- `evidence/`: compact controlled, grounded, numerical, and boundary
  evidence; no raw protected dataset is included.
- `contracts/`: declared finite-sample contract template.
- `environment/`: recorded execution environment.
- `requirements-routecert.txt`: portable dependency ranges.
- `FILE_MANIFEST.json`: size and SHA256 for every packaged file.
- `ANONYMITY_AND_SAFETY_QA.json`: fail-closed packaging audit.

## Evidence boundary

The package distinguishes:

1. exact controlled falsification;
2. exposed METR-LA development/validation certificate diagnostics;
3. artificial rectangular sensor-retention on frozen PEMS-BAY
   adapter-fit mechanisms;
4. a frozen natural PEMS-BAY risk-feature experiment;
5. EEG, finance, and TGB boundary or negative evidence.

The PEMS-BAY natural study does not instantiate a full conditional
certificate. The rectangular audit is not naturally occurring sensor
birth/death. METR-LA certificate diagnostics are development-only.
No negative endpoint is replaced post hoc.

## Protected and third-party data

Raw traffic, EEG, finance, and TGB datasets are not redistributed.
See `DATASETS.md` for acquisition, checksum, split, and license
boundaries. The included controlled suites generate their own inputs.

## Confidential-review license

See `LICENSE_REVIEW_ONLY.txt`. Third-party data remain governed by
their upstream terms.
