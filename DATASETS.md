# Dataset acquisition, redistribution, and split boundaries

Raw third-party datasets are not redistributed in this confidential
review package. Controlled and numerical suites are self-generating.
Included CSV/JSON files are compact audit outputs, not raw datasets.

## METR-LA

- Role: exposed traffic mechanism and development/validation
  certificate diagnostics.
- Raw files expected by the implementation:
  `data/traffic_real/metr-la.h5` and the DCRNN-format
  `data/sensor_graph/adj_mx.pkl`.
- Preprocessing entry point:
  `python reproduce.py metr-la-preprocess`.
- Chronology: the preprocessing source declares a chronological
  70/10/20 train/validation/test split. Paper-facing certificate audits
  in this package use only the declared development/validation
  contract.
- Redistribution: raw sensor observations and adjacency assets are not
  included; obtain them from the public METR-LA/DCRNN source cited in
  the paper and retain the upstream terms.

## PEMS-BAY

- Role: frozen natural risk-feature study and grounded artificial
  rectangular-transport falsification.
- Downloader:
  `python reproduce.py pems-bay-download -- <package-root>`.
- Pinned archive SHA256:
  `f59f810b3ed12e40514dbe30aeb916996415c442818992e0071baf7b51f84845`.
- Expected members: `distances_bay.csv`,
  `sensor_locations_bay.csv`, and `pems_bay.h5`.
- Frozen chronological partition:
  model train 55%, adapter fit 15%, validation 10%, calibration 10%,
  lockbox 10%, with the embargo rules implemented by
  `pems-bay-preprocess`.
- Redistribution: the upstream archive is not included. The downloader
  records its SHA256 and inventory before any modeling stage.

## TGB (`tgbl-wiki`)

- Role: external mechanism and negative/boundary evidence.
- Loader: `py-tgb==2.2.0`.
- Preflight: `python reproduce.py tgb-preflight -- --help`.
- Redistribution: TGB-managed raw data are not repackaged. Package code
  and compact development metrics are included.

## EEG

- Role: external boundary and observability audits; no downstream
  utility claim is made.
- Source family: CHB-MIT Scalp EEG Database as cited in the paper.
- Expected local raw-data root:
  `~/routecert_data/chbmit_eeg_raw`, or an explicit CLI path where the
  relevant script permits it.
- Redistribution: EDF recordings are excluded and remain governed by
  the upstream PhysioNet terms.

## Finance

- Role: negative/boundary evidence only.
- Redistribution: the underlying market/industry data are not included
  because redistribution rights are not asserted by this submission.
  The included code and frozen boundary summaries do not imply public
  availability of the source data.

## Protected-outcome rule

Scripts that seal or replay a lockbox are included for auditability,
but must not be used to retune a threshold, feature, endpoint, or model.
The included package does not claim a newly rerunnable protected
evaluation.
