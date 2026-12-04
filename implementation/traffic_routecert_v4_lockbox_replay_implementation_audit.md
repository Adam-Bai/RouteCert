# Traffic ROUTECERT V4 one-time replay implementation audit

Audited: 2026-07-19 UTC

## Deliverables

- `142c_attach_traffic_routecert_v4_lockbox_replay.py`
  - SHA256: `f7dd5742791ef59df0a7eacd0ea8fde7f2de4e373b165b69fa5d9ba4b1bbed39`
- `143_open_and_replay_traffic_routecert_v4_lockbox_once.py`
  - SHA256: `2c4d815cb9f100d0713b76a9871dc48a0ecc725a75fdfa385fad3896bfe75f22`

## Static checks

- Both scripts compile under Python 3.12.
- The replay CLI has no overwrite, recovery, or rerun option.
- Existing output, incomplete output, or lockbox-open marker causes refusal.
- The replay executable verifies the base seal, protocol, generator, analysis
  module, raw-contract hashes, and its own pre-lockbox executable attestation.
- The irreversible `STARTED_DO_NOT_RERUN` marker is atomically committed before
  `load_contract` or episode generation.

## End-to-end mock replay

A sealed mock contract exercised the complete path without reading real data:

- executable attachment completed before opening;
- global lockbox job IDs were reproduced exactly;
- balanced frozen regime counts were enforced;
- compact and dense audit tensors were persisted;
- exact `L`, `D`, `omega`, `z`, and `b` reconstruction passed;
- frozen continuous and binary models replayed;
- paired moving-block bootstrap and Holm correction completed;
- final JSON, CSV, Markdown, environment, and SHA256 outputs were generated;
- the marker transitioned from `STARTED_DO_NOT_RERUN` to
  `COMPLETE_DO_NOT_RERUN`;
- a second execution was refused before data access.

The mock result has no scientific meaning; it validates execution behavior
only. The real lockbox remains unopened until the Ubuntu replay is invoked.
