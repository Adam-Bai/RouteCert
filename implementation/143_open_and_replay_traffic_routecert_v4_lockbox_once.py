from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEAL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_execution_seal"
)
DEFAULT_PROTOCOL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_protocol_frozen"
)
DEFAULT_GENERATOR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_intertwining_exact_v2_protocol"
    / "119_build_traffic_intertwining_exact_benchmark_v2_frozen.py"
)
DEFAULT_ANALYSIS_MODULE = ROOT / "implementation" / "140_analyze_traffic_routecert_v4_prelockbox.py"
DEFAULT_OUT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_once_n480"
)

EPS = 1e-12
NUMERIC_TOLERANCE = 2e-5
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
            "Open and replay the frozen Traffic ROUTECERT V4 lockbox exactly once. "
            "There is intentionally no overwrite, recovery, or rerun option."
        )
    )
    parser.add_argument("--seal-root", type=Path, default=DEFAULT_SEAL_ROOT)
    parser.add_argument("--protocol-root", type=Path, default=DEFAULT_PROTOCOL_ROOT)
    parser.add_argument("--generator-script", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--analysis-module", type=Path, default=DEFAULT_ANALYSIS_MODULE)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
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


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, payload)
    os.replace(temporary, path)


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    # Dataclass decoration resolves annotations through ``sys.modules``
    # during module execution. Register first, and remove a partial module if
    # execution fails so preflight remains clean and deterministic.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def verify_csv_manifest(root: Path, manifest_name: str) -> dict[str, str]:
    manifest_path = root / manifest_name
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path)
    if not {"file", "sha256"}.issubset(manifest.columns):
        raise RuntimeError(f"Malformed output manifest: {manifest_path}")
    verified: dict[str, str] = {}
    for row in manifest.itertuples(index=False):
        path = root / str(row.file)
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        expected = str(row.sha256)
        if actual != expected:
            raise RuntimeError(
                f"Hash mismatch: {path}: expected={expected} actual={actual}"
            )
        verified[path.name] = actual
    return verified


def restore_graph(
    diagonal: np.ndarray,
    edge_values: np.ndarray,
    edge_target: np.ndarray,
    edge_source: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    graph = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    graph[edge_target, edge_source] = edge_values
    np.fill_diagonal(graph, diagonal)
    graph = np.maximum(graph, 0.0)
    return graph / np.maximum(graph.sum(axis=1, keepdims=True), EPS)


def normalized_laplacian(graph: np.ndarray) -> np.ndarray:
    adjacency = np.maximum(0.5 * (graph + graph.T), 0.0)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    inverse = np.zeros_like(degree)
    positive = degree > EPS
    inverse[positive] = 1.0 / np.sqrt(degree[positive])
    normalized = inverse[:, None] * adjacency * inverse[None, :]
    laplacian = np.eye(graph.shape[0], dtype=np.float64) - normalized
    return 0.5 * (laplacian + laplacian.T)


def bounded_absolute(value: float) -> float:
    return float(min(abs(value), 1.0))


def horizon_quantities(
    graph: np.ndarray,
    prediction_head: np.ndarray,
    reference: np.ndarray,
    star: np.ndarray,
    future_target: np.ndarray,
) -> dict[str, float]:
    reference_state = reference.copy()
    star_state = star.copy()
    rollout_row = prediction_head.copy()
    reference_losses = []
    star_losses = []
    lipschitz_terms = []
    for target_state in future_target:
        reference_state = graph @ reference_state
        star_state = graph @ star_state
        rollout_row = rollout_row @ graph
        target_scalar = float(prediction_head @ target_state)
        reference_losses.append(
            bounded_absolute(float(prediction_head @ reference_state) - target_scalar)
        )
        star_losses.append(
            bounded_absolute(float(prediction_head @ star_state) - target_scalar)
        )
        lipschitz_terms.append(float(np.linalg.norm(rollout_row)))
    reference_risk = float(np.mean(reference_losses))
    star_risk = float(np.mean(star_losses))
    return {
        "horizon_reference_risk": reference_risk,
        "horizon_star_risk": star_risk,
        "horizon_loss_displacement": abs(star_risk - reference_risk),
        "rollout_lipschitz": float(np.mean(lipschitz_terms)),
    }


def apply_affine(calibrator: dict[str, float], prediction: np.ndarray) -> np.ndarray:
    value = float(calibrator["intercept"]) + float(calibrator["slope"]) * prediction
    return np.clip(
        value,
        float(calibrator["clip_lower"]),
        float(calibrator["clip_upper"]),
    )


def direction(column: str) -> str:
    return "negative"


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    names = list(p_values)
    order = sorted(range(len(names)), key=lambda index: p_values[names[index]])
    adjusted = np.zeros(len(names), dtype=np.float64)
    running = 0.0
    total = len(names)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (total - rank) * p_values[names[original_index]])
        running = max(running, candidate)
        adjusted[original_index] = running
    return {name: float(adjusted[index]) for index, name in enumerate(names)}


def summarize_bootstrap(replicates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    primary_p: dict[str, float] = {}
    for column in [value for value in replicates.columns if value != "replicate"]:
        values = pd.to_numeric(replicates[column], errors="coerce").dropna().to_numpy(
            dtype=np.float64
        )
        if len(values) == 0:
            continue
        unfavorable = int(np.sum(values >= 0.0))
        p_value = float((unfavorable + 1) / (len(values) + 1))
        if column in PRIMARY_COMPARISONS:
            primary_p[column] = p_value
        rows.append(
            {
                "comparison": column,
                "family": "primary" if column in PRIMARY_COMPARISONS else "secondary",
                "direction": direction(column),
                "n_valid": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "favorable_fraction": float(np.mean(values < 0.0)),
                "p_one_sided": p_value,
            }
        )
    adjusted = holm_adjust(primary_p)
    for row in rows:
        row["holm_primary_p"] = adjusted.get(row["comparison"])
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    seal_root = resolve(args.seal_root)
    protocol_root = resolve(args.protocol_root)
    generator_path = resolve(args.generator_script)
    analysis_path = resolve(args.analysis_module)
    contract_path = resolve(args.contract)
    metadata_path = resolve(args.metadata)
    out_dir = resolve(args.out_dir)
    marker_path = seal_root / "LOCKBOX_OPENED_DO_NOT_RERUN.json"
    attestation_path = seal_root / "LOCKBOX_REPLAY_EXECUTABLE_ATTESTATION.json"
    attestation_sha_path = seal_root / "LOCKBOX_REPLAY_EXECUTABLE_ATTESTATION.sha256"
    output_temporary = out_dir.with_name(out_dir.name + ".incomplete")
    script_path = Path(__file__).resolve()
    script_hash = sha256_file(script_path)

    # ================================================================
    # Preflight: every check below is metadata/hash only. The opened
    # marker is written before load_contract or make_episode.
    # ================================================================
    if marker_path.exists():
        raise RuntimeError(
            f"LOCKBOX ALREADY OPENED OR A PRIOR ATTEMPT STARTED: {marker_path}. "
            "Rerun is forbidden."
        )
    if out_dir.exists() or output_temporary.exists():
        raise FileExistsError(
            "Lockbox output or incomplete output already exists. Rerun is forbidden: "
            f"{out_dir}, {output_temporary}"
        )
    for path in (
        seal_root / "LOCKBOX_EXECUTION_SEAL.json",
        seal_root / "LOCKBOX_EXECUTION_SEAL.sha256",
        attestation_path,
        attestation_sha_path,
        seal_root / "output_sha256.csv",
        protocol_root / "FROZEN_PROTOCOL.json",
        protocol_root / "output_sha256.csv",
        generator_path,
        analysis_path,
        contract_path,
        metadata_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    verified_seal_outputs = verify_csv_manifest(seal_root, "output_sha256.csv")
    verified_protocol_outputs = verify_csv_manifest(protocol_root, "output_sha256.csv")
    seal_path = seal_root / "LOCKBOX_EXECUTION_SEAL.json"
    seal = read_json(seal_path)
    attestation = read_json(attestation_path)
    protocol_path = protocol_root / "FROZEN_PROTOCOL.json"
    protocol = read_json(protocol_path)
    if seal.get("status") != "SEALED_PRE_LOCKBOX_DO_NOT_RETUNE":
        raise RuntimeError("Execution seal is not frozen")
    if protocol.get("status") != "FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE":
        raise RuntimeError("Model protocol is not frozen")
    if any(bool(value) for value in seal.get("data_access", {}).values()):
        raise RuntimeError("Seal reports prior lockbox access")
    if attestation.get("status") != (
        "SEALED_REPLAY_EXECUTABLE_ATTACHED_PRE_LOCKBOX"
    ):
        raise RuntimeError("Replay executable attestation is not frozen")
    if any(bool(value) for value in attestation.get("data_access", {}).values()):
        raise RuntimeError("Replay attestation reports prior lockbox access")
    attestation_sha_line = attestation_sha_path.read_text(
        encoding="utf-8"
    ).strip().split()
    if len(attestation_sha_line) != 2:
        raise RuntimeError("Malformed replay executable attestation SHA256 file")
    if attestation_sha_line[1] != attestation_path.name:
        raise RuntimeError("Attestation SHA256 filename differs")
    if sha256_file(attestation_path) != attestation_sha_line[0]:
        raise RuntimeError("Replay executable attestation hash differs")
    if attestation["base_execution_seal"]["sha256"] != sha256_file(seal_path):
        raise RuntimeError("Attestation points to a different base execution seal")
    if attestation["replay_executable"]["sha256"] != script_hash:
        raise RuntimeError("Running replay executable differs from attached hash")
    if sha256_file(protocol_path) != seal["frozen_protocol"]["FROZEN_PROTOCOL_sha256"]:
        raise RuntimeError("Frozen protocol hash differs from the execution seal")
    if sha256_file(generator_path) != seal["generator"]["sha256"]:
        raise RuntimeError("Frozen generator hash differs from the execution seal")
    source_analysis_hash = protocol["source_hashes"]["analysis_module"]["sha256"]
    if sha256_file(analysis_path) != source_analysis_hash:
        raise RuntimeError("Analysis module differs from frozen protocol")
    exact_manifest_path = Path(protocol["source_hashes"]["contract_summary"]["path"])
    # contract_summary belongs to the reconstructed ROUTECERT root; its source
    # exact manifest is recorded in the seal and used below.
    prelockbox_manifest_path = Path(
        seal["exact_prelockbox_source"]["root"]
    ) / "manifest.json"
    if sha256_file(prelockbox_manifest_path) != seal["exact_prelockbox_source"][
        "manifest_sha256"
    ]:
        raise RuntimeError("Exact pre-lockbox manifest differs from seal")
    prelockbox_manifest = read_json(prelockbox_manifest_path)
    if sha256_file(contract_path) != prelockbox_manifest["contract_sha256"]:
        raise RuntimeError("Raw contract hash differs from frozen generator input")
    expected_metadata_hash = prelockbox_manifest.get("metadata_sha256")
    if expected_metadata_hash and sha256_file(metadata_path) != expected_metadata_hash:
        raise RuntimeError("Metadata hash differs from frozen generator input")
    if tuple(seal["evaluation"]["primary_comparisons"]) != PRIMARY_COMPARISONS:
        raise RuntimeError("Primary comparison list differs from executable")

    generator = load_module(generator_path, "frozen_traffic_generator119")
    analysis = load_module(analysis_path, "frozen_traffic_analysis140")
    opened_utc = utc_now()
    opened_marker = {
        "status": "STARTED_DO_NOT_RERUN",
        "opened_utc": opened_utc,
        "seal_sha256": sha256_file(seal_path),
        "frozen_protocol_sha256": sha256_file(protocol_path),
        "replay_script": str(script_path),
        "replay_script_sha256": script_hash,
        "output": str(out_dir),
        "message": (
            "The lockbox attempt has started. Any failure is part of the audit. "
            "Automatic or manual rerun is forbidden."
        ),
    }
    atomic_json(marker_path, opened_marker)

    # From this point onward, every exception deliberately leaves the STARTED
    # marker in place and the incomplete output available for forensic audit.
    output_temporary.mkdir(parents=True, exist_ok=False)
    event_log = output_temporary / "LOCKBOX_AUDIT.log"

    def log(message: str) -> None:
        stamp = utc_now()
        line = f"{stamp} {message}"
        print(line, flush=True)
        with event_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log("LOCKBOX OPENED: marker committed before raw contract load")
    log(f"seal_sha256={sha256_file(seal_path)}")
    log(f"replay_script_sha256={script_hash}")

    config = generator.Config(
        seed=int(seal["generator"]["seed"]),
        episodes_per_split_per_regime=int(
            seal["generator"]["episodes_per_regime"]
        ),
    )
    contract = generator.load_contract(contract_path, metadata_path, config)
    residual = contract["residual"]
    innovation = contract["innovation"]
    timestamps_ns = contract["timestamps_ns"]
    static_graph = contract["static_graph"]
    edge_target, edge_source = generator.edge_support(static_graph)
    split_ranges = generator.make_split_ranges(contract["train_end"], config)
    lockbox_bounds = split_ranges["lockbox"]
    if int(lockbox_bounds[0]) != int(seal["generator"]["lockbox_anchor_start"]):
        raise RuntimeError("Lockbox start differs from seal")
    if int(lockbox_bounds[1]) != int(seal["generator"]["lockbox_anchor_end_exclusive"]):
        raise RuntimeError("Lockbox end differs from seal")
    all_jobs = generator.build_job_list(split_ranges, config, None)
    selected_jobs = [
        (global_episode_id, job)
        for global_episode_id, job in enumerate(all_jobs)
        if job[0] == "lockbox"
    ]
    expected_rows = int(seal["generator"]["expected_rows"])
    if len(selected_jobs) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} lockbox jobs; got {len(selected_jobs)}")
    selected_ids = [value[0] for value in selected_jobs]
    if selected_ids[0] != int(seal["generator"]["global_episode_id_start"]):
        raise RuntimeError("First global episode ID differs from seal")
    if selected_ids[-1] != int(seal["generator"]["global_episode_id_end_inclusive"]):
        raise RuntimeError("Last global episode ID differs from seal")
    log(
        f"job_contract_verified rows={len(selected_jobs)} "
        f"global_ids={selected_ids[0]}--{selected_ids[-1]}"
    )

    scalar_rows: list[dict[str, Any]] = []
    compact_entries: list[dict[str, np.ndarray]] = []
    full_audit_entries: list[dict[str, np.ndarray]] = []
    for local_index, (global_episode_id, (split, regime, anchor)) in enumerate(
        selected_jobs
    ):
        episode_seed = (
            config.seed
            + 1_000_003 * (global_episode_id + 1)
            + 10_007 * (generator.SPLITS.index(split) + 1)
            + 101 * (generator.REGIMES.index(regime) + 1)
        )
        rng = np.random.default_rng(episode_seed)
        save_full = local_index < int(config.full_matrix_audit_episodes)
        scalar, arrays = generator.make_episode(
            episode_id=global_episode_id,
            split=split,
            regime=regime,
            anchor=anchor,
            residual=residual,
            innovation=innovation,
            timestamps_ns=timestamps_ns,
            static_graph=static_graph,
            edge_target=edge_target,
            edge_source=edge_source,
            rng=rng,
            config=config,
            save_full_matrices=save_full,
        )
        scalar["episode_seed"] = episode_seed
        scalar["full_matrix_audit_saved"] = int(save_full)
        scalar["lockbox_local_index"] = local_index
        scalar_rows.append(scalar)
        compact_entries.append(
            {key: value for key, value in arrays.items() if not key.endswith("_full")}
        )
        if save_full:
            audit_entry = {
                key: value for key, value in arrays.items() if key.endswith("_full")
            }
            audit_entry["episode_id"] = np.asarray(
                global_episode_id, dtype=np.int64
            )
            full_audit_entries.append(audit_entry)
        if local_index == 0 or (local_index + 1) % 80 == 0:
            log(
                f"generated {local_index + 1}/{expected_rows} "
                f"global_id={global_episode_id} regime={regime}"
            )

    scalar_frame = pd.DataFrame(scalar_rows)
    generator.validate_hard_contract(scalar_frame)
    if set(scalar_frame["split"].astype(str).unique()) != {"lockbox"}:
        raise RuntimeError("Generated table contains a non-lockbox split")
    regime_counts = scalar_frame["intended_regime"].value_counts().to_dict()
    expected_regime_count = int(seal["generator"]["episodes_per_regime"])
    if any(int(regime_counts.get(regime, 0)) != expected_regime_count for regime in generator.REGIMES):
        raise RuntimeError(f"Lockbox regime counts differ from seal: {regime_counts}")
    compact = generator.stack_arrays(compact_entries)
    dense_audit = generator.stack_arrays(full_audit_entries)
    scalar_frame.to_csv(
        output_temporary / "lockbox_episode_certificate_table.csv", index=False
    )
    np.savez_compressed(
        output_temporary / "lockbox_episodes_compact.npz", **compact
    )
    np.savez_compressed(
        output_temporary / "lockbox_full_matrix_audit.npz", **dense_audit
    )
    np.savez_compressed(
        output_temporary / "graph_contract.npz",
        static_graph=static_graph.astype(np.float32),
        edge_target=edge_target.astype(np.int64),
        edge_source=edge_source.astype(np.int64),
    )
    log("exact lockbox generation complete and hard contract passed")

    # ================================================================
    # Frozen ROUTECERT reconstruction
    # ================================================================
    n_nodes = static_graph.shape[0]
    error_budget = protocol["error_budget"]
    nu = float(error_budget["nu"])
    m_lower = float(error_budget["m_lower"])
    b_upper = float(error_budget["B_calibration_upper"])
    epsilon_z = float(error_budget["epsilon_z_total_conditional"])
    reconstructed_rows = []
    for index, source_row in scalar_frame.iterrows():
        graph_old = restore_graph(
            compact["old_diag"][index],
            compact["old_edges"][index],
            edge_target,
            edge_source,
            n_nodes,
        )
        graph_current = restore_graph(
            compact["true_diag"][index],
            compact["true_edges"][index],
            edge_target,
            edge_source,
            n_nodes,
        )
        l_prev = normalized_laplacian(graph_old)
        l_current = normalized_laplacian(graph_current)
        defect = l_current - l_prev
        mu_prev = np.asarray(compact["mu_prev"][index], dtype=np.float64)
        mu_transport = np.asarray(
            compact["mu_transport"][index], dtype=np.float64
        )
        mu_star = np.asarray(compact["mu_star"][index], dtype=np.float64)
        omega = defect @ mu_prev
        z = nu * l_current.T @ omega
        h_diag = np.asarray(compact["h_diag"][index], dtype=np.float64)
        gradient = h_diag * (mu_transport - mu_star)
        b = gradient - z
        stored_omega = np.asarray(compact["omega_prior"][index], dtype=np.float64)
        stored_z = np.asarray(compact["z_true"][index], dtype=np.float64)
        stored_b = np.asarray(compact["b_true"][index], dtype=np.float64)
        head = np.asarray(compact["prediction_head"][index], dtype=np.float64)
        future_target = np.asarray(
            compact["future_target_residual"][index], dtype=np.float64
        )
        horizon = horizon_quantities(
            graph_current, head, mu_transport, mu_star, future_target
        )
        certificate = (
            horizon["rollout_lipschitz"]
            * (b_upper + float(np.linalg.norm(z)) + epsilon_z)
            / m_lower
        )
        reconstructed_rows.append(
            {
                **source_row.to_dict(),
                "omega_norm_reconstructed": float(np.linalg.norm(omega)),
                "z_norm_reconstructed": float(np.linalg.norm(z)),
                "b_norm_reconstructed": float(np.linalg.norm(b)),
                "omega_vector_error": float(np.linalg.norm(omega - stored_omega)),
                "z_vector_error": float(np.linalg.norm(z - stored_z)),
                "b_vector_error": float(np.linalg.norm(b - stored_b)),
                "mu_transport_identity_error": float(
                    np.linalg.norm(mu_transport - mu_prev)
                ),
                "certificate_routecert_frozen_calibration": certificate,
                **horizon,
            }
        )
    evaluation = pd.DataFrame(reconstructed_rows).sort_values(
        ["anchor_index", "episode_id"]
    ).reset_index(drop=True)
    reconstruction_checks = {
        "omega_vector_error_max": float(evaluation["omega_vector_error"].max()),
        "z_vector_error_max": float(evaluation["z_vector_error"].max()),
        "b_vector_error_max": float(evaluation["b_vector_error"].max()),
        "identity_transport_error_max": float(
            evaluation["mu_transport_identity_error"].max()
        ),
    }
    if max(reconstruction_checks.values()) > NUMERIC_TOLERANCE:
        raise RuntimeError(f"Lockbox reconstruction mismatch: {reconstruction_checks}")
    evaluation.to_csv(
        output_temporary / "lockbox_routecert_episode_contract.csv", index=False
    )
    log(f"ROUTECERT reconstruction passed: {reconstruction_checks}")

    # ================================================================
    # Frozen model application
    # ================================================================
    # The frozen analysis module constructs the historical
    # ``log_development_routecert`` feature unconditionally. The lockbox
    # protocol uses only ``log_frozen_routecert``; this same-value alias is
    # solely an API-compatibility field and does not enter a frozen model.
    evaluation["certificate_routecert_development"] = evaluation[
        "certificate_routecert_frozen_calibration"
    ]
    evaluation = analysis.add_features(evaluation)
    evaluation["log_frozen_routecert"] = np.log1p(
        np.maximum(
            evaluation["certificate_routecert_frozen_calibration"].to_numpy(
                dtype=np.float64
            ),
            0.0,
        )
    )
    frozen_models = protocol["models"]
    continuous = frozen_models["continuous_primary"]
    core_model = continuous["core"]
    augmented_model = continuous["core_plus_routecert"]
    core_matrix = evaluation.loc[:, core_model["features"]].to_numpy(
        dtype=np.float64
    )
    augmented_matrix = evaluation.loc[:, augmented_model["features"]].to_numpy(
        dtype=np.float64
    )
    core_raw = analysis.predict_ridge(core_model, core_matrix)
    augmented_raw = analysis.predict_ridge(augmented_model, augmented_matrix)
    core_prediction = apply_affine(
        continuous["core_affine_calibrator"], core_raw
    )
    augmented_prediction = apply_affine(
        continuous["routecert_affine_calibrator"], augmented_raw
    )
    target = evaluation["horizon_loss_displacement"].to_numpy(dtype=np.float64)
    confidence_score = evaluation["confidence_risk"].to_numpy(dtype=np.float64)
    direct_routecert = evaluation[
        "certificate_routecert_frozen_calibration"
    ].to_numpy(dtype=np.float64)
    raw_drift = evaluation["raw_graph_drift"].to_numpy(dtype=np.float64)

    binary_protocol = frozen_models["binary_secondary"]
    severe_threshold = float(binary_protocol["severe_threshold"])
    severe = (target >= severe_threshold).astype(np.int64)
    core_binary_model = binary_protocol["core"]
    augmented_binary_model = binary_protocol["core_plus_routecert"]
    core_probability_raw = analysis.predict_logistic(
        core_binary_model,
        evaluation.loc[:, core_binary_model["features"]].to_numpy(dtype=np.float64),
    )
    augmented_probability_raw = analysis.predict_logistic(
        augmented_binary_model,
        evaluation.loc[:, augmented_binary_model["features"]].to_numpy(
            dtype=np.float64
        ),
    )
    core_logit = np.log(
        np.clip(core_probability_raw, 1e-9, 1 - 1e-9)
        / np.clip(1 - core_probability_raw, 1e-9, 1 - 1e-9)
    )[:, None]
    augmented_logit = np.log(
        np.clip(augmented_probability_raw, 1e-9, 1 - 1e-9)
        / np.clip(1 - augmented_probability_raw, 1e-9, 1 - 1e-9)
    )[:, None]
    core_probability = analysis.predict_logistic(
        binary_protocol["core_platt"], core_logit
    )
    augmented_probability = analysis.predict_logistic(
        binary_protocol["routecert_platt"], augmented_logit
    )

    predictions = evaluation[
        [
            "episode_id",
            "anchor_index",
            "intended_regime",
            "horizon_loss_displacement",
        ]
    ].copy()
    predictions["severe_failure"] = severe
    predictions["core_prediction"] = core_prediction
    predictions["augmented_prediction"] = augmented_prediction
    predictions["core_probability"] = core_probability
    predictions["augmented_probability"] = augmented_probability
    predictions["confidence_score"] = confidence_score
    predictions["direct_routecert"] = direct_routecert
    predictions["raw_graph_drift"] = raw_drift
    predictions.to_csv(output_temporary / "lockbox_predictions.csv", index=False)

    continuous_metrics = pd.DataFrame(
        [
            {
                "model": "core",
                **analysis.continuous_metrics(target, core_prediction),
            },
            {
                "model": "core_plus_routecert",
                **analysis.continuous_metrics(target, augmented_prediction),
            },
        ]
    )
    continuous_metrics.to_csv(
        output_temporary / "lockbox_continuous_metrics.csv", index=False
    )
    binary_metrics = {
        "core": analysis.binary_metrics(severe, core_probability),
        "core_plus_routecert": analysis.binary_metrics(
            severe, augmented_probability
        ),
    }
    write_json(output_temporary / "lockbox_binary_metrics.json", binary_metrics)
    direct_metrics = pd.DataFrame(
        [
            {
                "score": "confidence",
                **analysis.selective_metrics(target, confidence_score),
            },
            {
                "score": "raw_graph_drift",
                **analysis.selective_metrics(target, raw_drift),
            },
            {
                "score": "direct_routecert",
                **analysis.selective_metrics(target, direct_routecert),
            },
        ]
    )
    direct_metrics.to_csv(
        output_temporary / "lockbox_direct_score_metrics.csv", index=False
    )

    # ================================================================
    # Frozen one-time paired moving-block bootstrap
    # ================================================================
    bootstrap_replicates = int(seal["evaluation"]["bootstrap_replicates"])
    bootstrap_seed = int(seal["evaluation"]["bootstrap_seed"])
    block_length = int(seal["evaluation"]["moving_block_length"])
    rng = np.random.default_rng(bootstrap_seed)
    bootstrap_rows = []
    for replicate in range(bootstrap_replicates):
        index = analysis.moving_block_indices(len(evaluation), block_length, rng)
        current_target = target[index]
        core_metric = analysis.continuous_metrics(
            current_target, core_prediction[index]
        )
        augmented_metric = analysis.continuous_metrics(
            current_target, augmented_prediction[index]
        )
        confidence_metric = analysis.selective_metrics(
            current_target, confidence_score[index]
        )
        routecert_metric = analysis.selective_metrics(
            current_target, direct_routecert[index]
        )
        raw_metric = analysis.selective_metrics(
            current_target, raw_drift[index]
        )
        core_binary = analysis.binary_metrics(
            severe[index], core_probability[index]
        )
        augmented_binary = analysis.binary_metrics(
            severe[index], augmented_probability[index]
        )
        bootstrap_rows.append(
            {
                "replicate": replicate,
                "delta_mse_augmented_minus_core": augmented_metric["mse"]
                - core_metric["mse"],
                "delta_aurc_augmented_minus_core": augmented_metric["aurc"]
                - core_metric["aurc"],
                "delta_risk50_augmented_minus_core": augmented_metric["risk_at_50"]
                - core_metric["risk_at_50"],
                "delta_direct_aurc_routecert_minus_confidence": routecert_metric[
                    "aurc"
                ]
                - confidence_metric["aurc"],
                "delta_direct_risk50_routecert_minus_confidence": routecert_metric[
                    "risk_at_50"
                ]
                - confidence_metric["risk_at_50"],
                "delta_brier_augmented_minus_core": augmented_binary["brier"]
                - core_binary["brier"],
                "delta_logloss_augmented_minus_core": augmented_binary["log_loss"]
                - core_binary["log_loss"],
                "delta_auc_augmented_minus_core": augmented_binary["auc"]
                - core_binary["auc"],
                "delta_ap_augmented_minus_core": augmented_binary[
                    "average_precision"
                ]
                - core_binary["average_precision"],
                "delta_direct_aurc_routecert_minus_raw_drift": routecert_metric[
                    "aurc"
                ]
                - raw_metric["aurc"],
                "delta_direct_risk50_routecert_minus_raw_drift": routecert_metric[
                    "risk_at_50"
                ]
                - raw_metric["risk_at_50"],
            }
        )
        if replicate == 0 or (replicate + 1) % 1000 == 0:
            log(f"bootstrap {replicate + 1}/{bootstrap_replicates}")
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(
        output_temporary / "lockbox_paired_block_bootstrap_replicates.csv",
        index=False,
    )
    bootstrap_summary = summarize_bootstrap(bootstrap)
    bootstrap_summary.to_csv(
        output_temporary / "lockbox_paired_block_bootstrap_summary.csv",
        index=False,
    )

    lookup = bootstrap_summary.set_index("comparison")
    primary_results: dict[str, dict[str, Any]] = {}
    for comparison in PRIMARY_COMPARISONS:
        row = lookup.loc[comparison]
        point = float(bootstrap[comparison].mean())
        passed = bool(
            point < 0.0
            and float(row["ci_upper_95"]) < 0.0
            and float(row["holm_primary_p"]) < 0.05
        )
        primary_results[comparison] = {
            "point_delta": point,
            "ci_lower_95": float(row["ci_lower_95"]),
            "ci_upper_95": float(row["ci_upper_95"]),
            "p_one_sided": float(row["p_one_sided"]),
            "holm_primary_p": float(row["holm_primary_p"]),
            "passed": passed,
        }
    complementarity_pass = bool(
        all(primary_results[name]["passed"] for name in PRIMARY_COMPARISONS[:3])
    )
    direct_confirmation_pass = bool(
        all(primary_results[name]["passed"] for name in PRIMARY_COMPARISONS[3:])
    )

    regime_rows = []
    for regime, indices in evaluation.groupby("intended_regime").groups.items():
        index = np.asarray(list(indices), dtype=np.int64)
        core_metric = analysis.continuous_metrics(target[index], core_prediction[index])
        augmented_metric = analysis.continuous_metrics(
            target[index], augmented_prediction[index]
        )
        regime_rows.append(
            {
                "regime": regime,
                "rows": len(index),
                "core_mse": core_metric["mse"],
                "augmented_mse": augmented_metric["mse"],
                "delta_mse": augmented_metric["mse"] - core_metric["mse"],
                "core_aurc": core_metric["aurc"],
                "augmented_aurc": augmented_metric["aurc"],
                "delta_aurc": augmented_metric["aurc"] - core_metric["aurc"],
            }
        )
    pd.DataFrame(regime_rows).to_csv(
        output_temporary / "lockbox_regime_secondary.csv", index=False
    )

    report = {
        "created_utc": utc_now(),
        "status": "LOCKBOX_REPLAY_COMPLETE_DO_NOT_RERUN",
        "scope": protocol["scope"],
        "rows": len(evaluation),
        "global_episode_id_start": int(evaluation["episode_id"].min()),
        "global_episode_id_end": int(evaluation["episode_id"].max()),
        "regime_counts": {
            str(key): int(value)
            for key, value in evaluation["intended_regime"].value_counts().items()
        },
        "reconstruction_checks": reconstruction_checks,
        "primary_results": primary_results,
        "model_complementarity_pass": complementarity_pass,
        "direct_routecert_confidence_confirmation_pass": direct_confirmation_pass,
        "binary_metrics_secondary": binary_metrics,
        "non_claims_preserved": protocol["non_claims"],
        "seal_sha256": sha256_file(seal_path),
        "replay_attestation_sha256": sha256_file(attestation_path),
        "protocol_sha256": sha256_file(protocol_path),
        "generator_sha256": sha256_file(generator_path),
        "replay_script_sha256": script_hash,
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "block_length": block_length,
            "multiplicity": "Holm over five frozen primary comparisons",
        },
        "interpretation": (
            "The overall model-complementarity decision is determined by the "
            "first three frozen comparisons. Direct ROUTECERT-versus-confidence "
            "is co-primary descriptive confirmation and does not alter that decision."
        ),
    }
    write_json(output_temporary / "FINAL_LOCKBOX_REPORT.json", report)
    status_lines = [
        "# Traffic ROUTECERT V4 one-time lockbox replay",
        "",
        f"Completed at: {report['created_utc']}",
        "",
        "Decision: **"
        + (
            "LOCKBOX_COMPLEMENTARITY_PASS"
            if complementarity_pass
            else "LOCKBOX_COMPLEMENTARITY_NOT_CONFIRMED"
        )
        + "**",
        "",
        f"- Episodes: {len(evaluation)}",
        f"- Global IDs: {report['global_episode_id_start']}--{report['global_episode_id_end']}",
        f"- Model complementarity pass: {complementarity_pass}",
        f"- Direct ROUTECERT/confidence confirmation: {direct_confirmation_pass}",
        "",
        "The lockbox has been opened and this replay must never be rerun.",
        "The raw-drift, binary-Brier, and natural-deployment non-claims remain frozen regardless of outcome.",
    ]
    (output_temporary / "FINAL_LOCKBOX_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    write_json(
        output_temporary / "lockbox_generation_manifest.json",
        {
            "created_utc": utc_now(),
            "generator": str(generator_path),
            "generator_sha256": sha256_file(generator_path),
            "config": asdict(config),
            "contract": str(contract_path),
            "contract_sha256": sha256_file(contract_path),
            "metadata": str(metadata_path),
            "metadata_sha256": sha256_file(metadata_path),
            "split_ranges": split_ranges,
            "selected_split": "lockbox",
            "global_episode_ids": [selected_ids[0], selected_ids[-1]],
            "rows": len(selected_jobs),
            "selection_policy": seal["generator"]["selection"],
        },
    )
    write_json(
        output_temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )
    output_manifest = []
    for path in sorted(output_temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_manifest.append(
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    pd.DataFrame(output_manifest).to_csv(
        output_temporary / "output_sha256.csv", index=False
    )
    os.replace(output_temporary, out_dir)
    complete_marker = {
        **opened_marker,
        "status": "COMPLETE_DO_NOT_RERUN",
        "completed_utc": utc_now(),
        "final_report": str(out_dir / "FINAL_LOCKBOX_REPORT.json"),
        "final_report_sha256": sha256_file(out_dir / "FINAL_LOCKBOX_REPORT.json"),
        "model_complementarity_pass": complementarity_pass,
        "direct_routecert_confidence_confirmation_pass": direct_confirmation_pass,
    }
    atomic_json(marker_path, complete_marker)
    log_message = (
        "LOCKBOX COMPLETE. RERUN FORBIDDEN. "
        f"model_complementarity_pass={complementarity_pass}"
    )
    print(log_message)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
