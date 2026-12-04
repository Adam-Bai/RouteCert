from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_protocol_frozen"
)
DEFAULT_EXACT_PRELOCKBOX_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_prelockbox_v4_n1440"
)
DEFAULT_GENERATOR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_protocol"
    / "119_build_traffic_intertwining_exact_benchmark_v2_frozen.py"
)
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_execution_seal"
)

EXPECTED_GENERATOR_SHA256 = (
    "22f4daa8634d1f96ff0e974a9d341af524da8e01501fc8643fe3a182e07e6acb"
)
PRIMARY_COMPARISONS = (
    "delta_mse_augmented_minus_core",
    "delta_aurc_augmented_minus_core",
    "delta_risk50_augmented_minus_core",
    "delta_direct_aurc_routecert_minus_confidence",
    "delta_direct_risk50_routecert_minus_confidence",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a read-only execution seal for the one-time Traffic V4 "
            "lockbox replay. No lockbox signal, episode, label, or performance "
            "asset is read or generated."
        )
    )
    parser.add_argument("--protocol-root", type=Path, default=DEFAULT_PROTOCOL_ROOT)
    parser.add_argument(
        "--exact-prelockbox-root", type=Path, default=DEFAULT_EXACT_PRELOCKBOX_ROOT
    )
    parser.add_argument("--generator-script", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def verify_protocol_output_manifest(protocol_root: Path) -> dict[str, str]:
    manifest_path = protocol_root / "output_sha256.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path)
    required = {"file", "sha256"}
    if not required.issubset(manifest.columns):
        raise RuntimeError("Malformed protocol output manifest")
    verified: dict[str, str] = {}
    for row in manifest.itertuples(index=False):
        path = protocol_root / str(row.file)
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        expected = str(row.sha256)
        if actual != expected:
            raise RuntimeError(
                f"Frozen protocol output hash mismatch: {path.name}: "
                f"expected={expected} actual={actual}"
            )
        verified[path.name] = actual
    return verified


def main() -> None:
    args = parse_args()
    protocol_root = resolve(args.protocol_root)
    exact_root = resolve(args.exact_prelockbox_root)
    generator = resolve(args.generator_script)
    out_dir = resolve(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(
            f"Execution seal already exists or path is occupied: {out_dir}. "
            "It must never be overwritten."
        )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_dir.with_name(out_dir.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(
            f"Stale seal temporary directory requires manual audit: {temporary}"
        )
    temporary.mkdir(parents=True, exist_ok=False)

    try:
        protocol_path = protocol_root / "FROZEN_PROTOCOL.json"
        exact_manifest_path = exact_root / "manifest.json"
        exact_table_path = exact_root / "episode_certificate_table.csv"
        for path in (protocol_path, exact_manifest_path, exact_table_path, generator):
            if not path.exists():
                raise FileNotFoundError(path)

        verified_protocol_outputs = verify_protocol_output_manifest(protocol_root)
        protocol = read_json(protocol_path)
        if protocol.get("status") != "FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE":
            raise RuntimeError("Protocol is not in the frozen pre-lockbox state")
        if int(protocol.get("protected_rows_read", -1)) != 0:
            raise RuntimeError("Frozen protocol reports protected-row access")
        if not all(bool(value) for value in protocol.get("hard_checks", {}).values()):
            raise RuntimeError("Frozen protocol hard checks are not all true")

        generator_hash = sha256_file(generator)
        if generator_hash != EXPECTED_GENERATOR_SHA256:
            raise RuntimeError(
                "Frozen generator hash mismatch: "
                f"expected={EXPECTED_GENERATOR_SHA256} actual={generator_hash}"
            )

        exact_manifest = read_json(exact_manifest_path)
        exact_table = pd.read_csv(exact_table_path)
        if len(exact_table) != 1440:
            raise RuntimeError(f"Expected 1440 pre-lockbox episodes; got {len(exact_table)}")
        observed_splits = set(exact_table["split"].astype(str).unique())
        expected_splits = {"inner_train", "validation", "calibration"}
        if observed_splits != expected_splits:
            raise RuntimeError(f"Unexpected pre-lockbox splits: {sorted(observed_splits)}")
        if list(exact_root.glob("lockbox*")):
            raise RuntimeError("Pre-lockbox root unexpectedly contains a lockbox output")

        counts = exact_table.groupby(["split", "intended_regime"]).size()
        if len(counts) != 9 or not bool((counts == 160).all()):
            raise RuntimeError(f"Unexpected pre-lockbox cell counts:\n{counts}")
        config = exact_manifest["config"]
        if int(config["episodes_per_split_per_regime"]) != 160:
            raise RuntimeError("Frozen episode count is not 160 per split/regime")
        if int(config["seed"]) != 20260717:
            raise RuntimeError("Frozen generator seed mismatch")
        split_ranges = exact_manifest["splits"]
        calibration_end = int(split_ranges["calibration"]["end"])
        lockbox_start = int(split_ranges["lockbox"]["start"])
        lockbox_end = int(split_ranges["lockbox"]["end"])
        if not calibration_end < lockbox_start < lockbox_end:
            raise RuntimeError("Chronological lockbox boundary is invalid")

        episodes_per_regime = 160
        regimes = ("retrieve", "repair", "reset")
        expected_lockbox_rows = episodes_per_regime * len(regimes)
        prelockbox_rows = 3 * expected_lockbox_rows
        global_episode_id_start = prelockbox_rows
        global_episode_id_end_inclusive = (
            global_episode_id_start + expected_lockbox_rows - 1
        )
        bootstrap_replicates = 5000
        bootstrap_seed = 20260720
        block_length = int(math.ceil(math.sqrt(expected_lockbox_rows)))

        seal = {
            "created_utc": utc_now(),
            "status": "SEALED_PRE_LOCKBOX_DO_NOT_RETUNE",
            "data_access": {
                "lockbox_signal_read": False,
                "lockbox_episode_generated": False,
                "lockbox_label_read": False,
                "lockbox_performance_read": False,
            },
            "frozen_protocol": {
                "root": str(protocol_root),
                "FROZEN_PROTOCOL_sha256": sha256_file(protocol_path),
                "verified_output_hashes": verified_protocol_outputs,
            },
            "generator": {
                "path": str(generator),
                "sha256": generator_hash,
                "seed": 20260717,
                "split": "lockbox",
                "episodes_per_regime": episodes_per_regime,
                "regimes": list(regimes),
                "expected_rows": expected_lockbox_rows,
                "global_episode_id_start": global_episode_id_start,
                "global_episode_id_end_inclusive": global_episode_id_end_inclusive,
                "lockbox_anchor_start": lockbox_start,
                "lockbox_anchor_end_exclusive": lockbox_end,
                "selection": (
                    "Use the frozen four-split job list, preserve global episode IDs "
                    "and RNG seeds, and execute only jobs whose split equals lockbox."
                ),
            },
            "one_time_guard": {
                "marker_name": "LOCKBOX_OPENED_DO_NOT_RERUN.json",
                "marker_written_before_first_lockbox_make_episode": True,
                "rerun_after_marker": "forbidden, including after partial failure",
                "output_directory_must_not_exist": True,
            },
            "evaluation": {
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": bootstrap_seed,
                "moving_block_length": block_length,
                "block_rule": "ceil(sqrt(expected_lockbox_rows)) frozen before opening",
                "primary_comparisons": list(PRIMARY_COMPARISONS),
                "direction": "negative for every primary delta",
                "confidence_level": 0.95,
                "multiplicity": "Holm over the five primary comparisons",
                "individual_pass": (
                    "point estimate < 0, percentile 95% CI upper < 0, "
                    "and Holm-adjusted one-sided p < 0.05"
                ),
                "overall_pass": (
                    "The first three model-complementarity comparisons must pass. "
                    "The two direct ROUTECERT-versus-confidence comparisons are "
                    "co-primary descriptive confirmation and are reported without "
                    "changing the model-complementarity decision."
                ),
            },
            "secondary_endpoints": [
                "binary Brier, log loss, ROC-AUC, and average precision",
                "risk at 20% and 80% coverage",
                "direct ROUTECERT versus raw graph drift",
                "results stratified by intended regime",
            ],
            "non_claims": [
                "No significant increment beyond a baseline already containing raw graph drift.",
                "No primary binary Brier success claim.",
                "No deployment-ready natural traffic guarantee.",
            ],
            "exact_prelockbox_source": {
                "root": str(exact_root),
                "manifest_sha256": sha256_file(exact_manifest_path),
                "episode_table_sha256": sha256_file(exact_table_path),
            },
            "mutation_policy": (
                "No model, coefficient, affine calibrator, feature, transform, B bound, "
                "epsilon_z, m lower bound, threshold, endpoint, bootstrap setting, "
                "direction, multiplicity rule, generator seed, episode count, or "
                "lockbox success rule may change after this seal."
            ),
        }
        seal_path = temporary / "LOCKBOX_EXECUTION_SEAL.json"
        write_json(seal_path, seal)
        seal_hash = sha256_file(seal_path)
        (temporary / "LOCKBOX_EXECUTION_SEAL.sha256").write_text(
            f"{seal_hash}  LOCKBOX_EXECUTION_SEAL.json\n", encoding="utf-8"
        )
        status_lines = [
            "# Traffic ROUTECERT V4 lockbox execution seal",
            "",
            f"Sealed at: {seal['created_utc']}",
            "",
            "Decision: **SEALED_PRE_LOCKBOX_DO_NOT_RETUNE**",
            "",
            "- Lockbox signal read: False",
            "- Lockbox episodes generated: False",
            "- Lockbox performance read: False",
            f"- Expected one-time episodes: {expected_lockbox_rows}",
            f"- Global episode IDs: {global_episode_id_start}--{global_episode_id_end_inclusive}",
            f"- Bootstrap replicates: {bootstrap_replicates}",
            f"- Bootstrap seed: {bootstrap_seed}",
            f"- Moving block length: {block_length}",
            f"- Seal SHA256: {seal_hash}",
            "",
            "The next program may create the lockbox-open marker once and then execute the frozen replay. It must never offer --overwrite or a rerun path.",
        ]
        (temporary / "FROZEN_STATUS.md").write_text(
            "\n".join(status_lines) + "\n", encoding="utf-8"
        )
        write_json(
            temporary / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "pandas": pd.__version__,
            },
        )
        output_manifest = []
        for path in sorted(temporary.iterdir()):
            if path.is_file() and path.name != "output_sha256.csv":
                output_manifest.append(
                    {
                        "file": path.name,
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
        pd.DataFrame(output_manifest).to_csv(
            temporary / "output_sha256.csv", index=False
        )
        os.replace(temporary, out_dir)
        print(json.dumps(seal, indent=2, ensure_ascii=False, default=str))
        print(f"Output: {out_dir}")
    except Exception:
        # No lockbox object is touched by this sealer. Removing its incomplete
        # temporary output is safe and avoids a misleading partial seal.
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


if __name__ == "__main__":
    main()
