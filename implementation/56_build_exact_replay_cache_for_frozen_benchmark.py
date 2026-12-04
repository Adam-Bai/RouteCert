from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_SCRIPT = (
    ROOT
    / "implementation"
    / "54_build_frozen_matched_drift_rpr_benchmark.py"
)

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "frozen_matched_drift_benchmark.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_benchmark_v1_frozen"
    / "replay_cache_v1"
)

CACHE_PATH = OUT_DIR / "exact_replay_cache.npz"

MANIFEST_PATH = OUT_DIR / "exact_replay_manifest.csv"

AUDIT_PATH = OUT_DIR / "replay_integrity_audit.csv"

METADATA_PATH = OUT_DIR / "replay_cache_metadata.json"

ATOL = 1e-10
RTOL = 1e-10


def load_source_module():
    if not SOURCE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing frozen builder: {SOURCE_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "frozen_rpr_builder",
        SOURCE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load frozen benchmark builder."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def effective_rank(
    matrix: np.ndarray,
) -> float:
    singular_values = np.linalg.svd(
        matrix,
        compute_uv=False,
    )

    singular_values = singular_values[
        singular_values > 1e-12
    ]

    if len(singular_values) == 0:
        return 0.0

    weights = singular_values / singular_values.sum()

    entropy = -float(
        np.sum(weights * np.log(weights + 1e-12))
    )

    return float(np.exp(entropy))


def rank_one_energy_ratio(
    matrix: np.ndarray,
) -> float:
    singular_values = np.linalg.svd(
        matrix,
        compute_uv=False,
    )

    energy = np.square(singular_values)

    if float(energy.sum()) < 1e-12:
        return 1.0

    return float(energy[0] / energy.sum())


def replay_candidate(
    module,
    rng: np.random.Generator,
    regime: str,
    candidate_id: int,
) -> tuple[dict, dict[str, np.ndarray]]:
    """
    Exact reimplementation of script 54's evaluate_candidate logic.

    The random draws occur in the same order as the frozen builder:
        old truth -> transport -> current truth -> historical pairs
        -> local pairs -> evaluation pairs.

    No new random draw is inserted.
    """
    old_truth = module.stable_symmetric_operator(
        rng=rng,
        n_nodes=module.N_NODES,
    )

    transport = module.make_permutation(
        rng=rng,
        n_nodes=module.N_NODES,
    )

    transported_truth = (
        transport @ old_truth @ transport.T
    )

    current_truth, true_residual = (
        module.build_current_operator(
            rng=rng,
            regime=regime,
            transported_truth=transported_truth,
        )
    )

    x_hist, y_hist = module.simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=module.N_HISTORY,
        noise_std=module.NOISE_STD,
    )

    old_estimate = module.ridge_operator(
        x=x_hist,
        y=y_hist,
        ridge=module.RIDGE,
    )

    retrieved = (
        transport
        @ old_estimate
        @ transport.T
    )

    x_local, y_local = module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=module.N_LOCAL,
        noise_std=module.NOISE_STD,
    )

    reset = module.ridge_operator(
        x=x_local,
        y=y_local,
        ridge=module.RIDGE,
    )

    residual_estimate = reset - retrieved

    repaired = retrieved + module.rank_truncate(
        residual_estimate,
        rank=module.REPAIR_RANK,
    )

    x_eval, y_eval = module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=module.N_EVAL,
        noise_std=module.NOISE_STD,
    )

    losses = {
        "retrieve": module.prediction_mse(
            retrieved,
            x_eval,
            y_eval,
        ),
        "repair": module.prediction_mse(
            repaired,
            x_eval,
            y_eval,
        ),
        "reset": module.prediction_mse(
            reset,
            x_eval,
            y_eval,
        ),
    }

    oracle_action = min(losses, key=losses.get)

    sorted_losses = sorted(losses.values())

    local_residual = y_local - reset @ x_local

    observable_transport_defect = float(
        np.linalg.norm(
            module.laplacian(reset) @ transport
            - transport @ module.laplacian(old_estimate),
            ord="fro",
        )
    )

    true_transport_defect = float(
        np.linalg.norm(
            module.laplacian(current_truth) @ transport
            - transport @ module.laplacian(old_truth),
            ord="fro",
        )
    )

    row = {
        "candidate_id": candidate_id,
        "regime_hidden": regime,
        "oracle_action": oracle_action,
        "expected_action": module.EXPECTED_ACTION[regime],
        "oracle_matches_expected": int(
            oracle_action == module.EXPECTED_ACTION[regime]
        ),
        "loss_retrieve": losses["retrieve"],
        "loss_repair": losses["repair"],
        "loss_reset": losses["reset"],
        "oracle_loss": losses[oracle_action],
        "oracle_margin": float(
            sorted_losses[1] - sorted_losses[0]
        ),
        "obs_apparent_raw_drift": float(
            np.linalg.norm(
                reset - old_estimate,
                ord="fro",
            )
        ),
        "obs_transport_defect": observable_transport_defect,
        "obs_transport_residual_norm": float(
            np.linalg.norm(
                residual_estimate,
                ord="fro",
            )
        ),
        "obs_residual_effective_rank": effective_rank(
            residual_estimate
        ),
        "obs_residual_rank1_energy": rank_one_energy_ratio(
            residual_estimate
        ),
        "obs_local_fit_mse": float(
            np.mean(np.square(local_residual))
        ),
        "obs_local_gram_condition": float(
            np.linalg.cond(
                x_local @ x_local.T
                + module.RIDGE
                * np.eye(module.N_NODES)
            )
        ),
        "obs_transport_identity_distance": float(
            np.linalg.norm(
                transport - np.eye(module.N_NODES),
                ord="fro",
            )
        ),
        "truth_apparent_raw_drift": float(
            np.linalg.norm(
                current_truth - old_truth,
                ord="fro",
            )
        ),
        "truth_transport_defect": true_transport_defect,
        "truth_transport_residual_norm": float(
            np.linalg.norm(
                current_truth - transported_truth,
                ord="fro",
            )
        ),
        "truth_residual_effective_rank": effective_rank(
            true_residual
        ),
        "truth_residual_rank1_energy": rank_one_energy_ratio(
            true_residual
        ),
        "truth_transport_identity_distance": float(
            np.linalg.norm(
                transport - np.eye(module.N_NODES),
                ord="fro",
            )
        ),
    }

    arrays = {
        "old_truth": old_truth,
        "current_truth": current_truth,
        "old_estimate": old_estimate,
        "reset_estimate": reset,
        "transport": transport,
        "x_eval": x_eval,
        "y_eval": y_eval,
    }

    return row, arrays


def compare_scalar_columns(
    original: pd.DataFrame,
    replayed: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["candidate_id"]

    merged = original.merge(
        replayed,
        on=keys,
        how="inner",
        suffixes=("_frozen", "_replay"),
        validate="one_to_one",
    )

    if len(merged) != len(original):
        raise RuntimeError(
            "Replay merge lost benchmark rows. "
            f"frozen={len(original)}, merged={len(merged)}"
        )

    scalar_columns = [
        column
        for column in original.columns
        if column not in {"split"}
        and column != "candidate_id"
        and pd.api.types.is_numeric_dtype(
            original[column]
        )
    ]

    rows = []

    for column in scalar_columns:
        frozen = merged[f"{column}_frozen"].to_numpy(
            dtype=np.float64
        )

        replay = merged[f"{column}_replay"].to_numpy(
            dtype=np.float64
        )

        difference = np.abs(frozen - replay)

        rows.append(
            {
                "column": column,
                "max_abs_difference": float(
                    np.nanmax(difference)
                ),
                "mean_abs_difference": float(
                    np.nanmean(difference)
                ),
                "allclose": bool(
                    np.allclose(
                        frozen,
                        replay,
                        atol=ATOL,
                        rtol=RTOL,
                        equal_nan=True,
                    )
                ),
            }
        )

    text_columns = [
        "regime_hidden",
        "oracle_action",
        "expected_action",
    ]

    for column in text_columns:
        equal = (
            merged[f"{column}_frozen"]
            == merged[f"{column}_replay"]
        )

        rows.append(
            {
                "column": column,
                "max_abs_difference": np.nan,
                "mean_abs_difference": np.nan,
                "allclose": bool(equal.all()),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing frozen benchmark: {BENCHMARK_PATH}"
        )

    if CACHE_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite cache: {CACHE_PATH}"
        )

    module = load_source_module()

    benchmark = pd.read_csv(BENCHMARK_PATH)

    required = {
        "candidate_id",
        "regime_hidden",
        "split",
    }

    missing = required.difference(benchmark.columns)

    if missing:
        raise RuntimeError(
            f"Missing benchmark columns: {sorted(missing)}"
        )

    if benchmark["candidate_id"].duplicated().any():
        raise RuntimeError(
            "Frozen benchmark has duplicated candidate IDs."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_ids = set(
        benchmark["candidate_id"].astype(int).tolist()
    )

    accepted_per_regime = (
        benchmark.groupby("regime_hidden")
        .size()
        .to_dict()
    )

    expected_regime_order = [
        "recurrent",
        "repairable",
        "novel",
    ]

    for regime in expected_regime_order:
        if regime not in accepted_per_regime:
            raise RuntimeError(
                f"Missing regime in benchmark: {regime}"
            )

    drift_lower, drift_upper = module.derive_common_band()

    rng = np.random.default_rng(module.SEED)

    replay_rows = []
    replay_arrays = []

    global_candidate_id = 0

    generation_audit = []

    for regime in expected_regime_order:
        required_count = int(accepted_per_regime[regime])

        accepted_count = 0
        attempts = 0
        matched_selected = 0

        while accepted_count < required_count:
            row, arrays = replay_candidate(
                module=module,
                rng=rng,
                regime=regime,
                candidate_id=global_candidate_id,
            )

            current_id = global_candidate_id
            global_candidate_id += 1
            attempts += 1

            drift = float(row["truth_apparent_raw_drift"])

            accepted = (
                drift_lower
                <= drift
                <= drift_upper
            )

            if accepted:
                accepted_count += 1

                if current_id in selected_ids:
                    replay_rows.append(row)

                    replay_arrays.append(
                        {
                            "candidate_id": current_id,
                            **arrays,
                        }
                    )

                    matched_selected += 1

        generation_audit.append(
            {
                "regime": regime,
                "attempts_replayed": attempts,
                "accepted_replayed": accepted_count,
                "selected_rows_recovered": matched_selected,
            }
        )

    replayed = pd.DataFrame(replay_rows)

    if len(replayed) != len(benchmark):
        raise RuntimeError(
            "Did not recover every frozen benchmark row. "
            f"recovered={len(replayed)}, "
            f"expected={len(benchmark)}"
        )

    replayed = replayed.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    benchmark_sorted = benchmark.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    audit = compare_scalar_columns(
        original=benchmark_sorted,
        replayed=replayed,
    )

    audit.to_csv(AUDIT_PATH, index=False)

    if not bool(audit["allclose"].all()):
        print("\n===== REPLAY INTEGRITY AUDIT =====")
        print(audit.to_string(index=False))

        failed = audit[~audit["allclose"]]

        raise RuntimeError(
            "Exact replay verification failed for columns: "
            f"{failed['column'].tolist()}"
        )

    replay_array_map = {
        int(item["candidate_id"]): item
        for item in replay_arrays
    }

    ordered_arrays = [
        replay_array_map[int(candidate_id)]
        for candidate_id in benchmark_sorted[
            "candidate_id"
        ].tolist()
    ]

    np.savez_compressed(
        CACHE_PATH,
        candidate_id=benchmark_sorted[
            "candidate_id"
        ].to_numpy(dtype=np.int64),
        old_truth=np.stack(
            [item["old_truth"] for item in ordered_arrays]
        ).astype(np.float32),
        current_truth=np.stack(
            [item["current_truth"] for item in ordered_arrays]
        ).astype(np.float32),
        old_estimate=np.stack(
            [item["old_estimate"] for item in ordered_arrays]
        ).astype(np.float32),
        reset_estimate=np.stack(
            [
                item["reset_estimate"]
                for item in ordered_arrays
            ]
        ).astype(np.float32),
        transport=np.stack(
            [item["transport"] for item in ordered_arrays]
        ).astype(np.float32),
        x_eval=np.stack(
            [item["x_eval"] for item in ordered_arrays]
        ).astype(np.float32),
        y_eval=np.stack(
            [item["y_eval"] for item in ordered_arrays]
        ).astype(np.float32),
    )

    manifest = benchmark_sorted[
        [
            "candidate_id",
            "split",
            "regime_hidden",
            "oracle_action",
            "expected_action",
            "oracle_matches_expected",
        ]
    ].copy()

    manifest.to_csv(MANIFEST_PATH, index=False)

    metadata = {
        "cache_type": "exact replay companion",
        "frozen_builder": str(SOURCE_SCRIPT),
        "frozen_benchmark": str(BENCHMARK_PATH),
        "generator_seed": int(module.SEED),
        "replay_seed": int(module.SEED),
        "common_truth_raw_drift_band": [
            float(drift_lower),
            float(drift_upper),
        ],
        "n_rows": int(len(benchmark_sorted)),
        "candidate_id_min": int(
            benchmark_sorted["candidate_id"].min()
        ),
        "candidate_id_max": int(
            benchmark_sorted["candidate_id"].max()
        ),
        "arrays": [
            "old_truth",
            "current_truth",
            "old_estimate",
            "reset_estimate",
            "transport",
            "x_eval",
            "y_eval",
        ],
        "integrity_tolerance": {
            "atol": ATOL,
            "rtol": RTOL,
        },
        "generation_audit": generation_audit,
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n===== EXACT REPLAY CACHE BUILT =====")
    print(
        "The original frozen benchmark was regenerated from "
        "the original deterministic candidate stream."
    )

    print("\n===== GENERATION AUDIT =====")
    print(
        pd.DataFrame(generation_audit).to_string(
            index=False
        )
    )

    print("\n===== REPLAY INTEGRITY AUDIT =====")
    print(audit.to_string(index=False))

    print(
        "\n[OK] Cache: "
        f"{CACHE_PATH}"
    )
    print(
        "[OK] Manifest: "
        f"{MANIFEST_PATH}"
    )
    print(
        "[OK] Integrity audit: "
        f"{AUDIT_PATH}"
    )
    print(
        "[OK] Metadata: "
        f"{METADATA_PATH}"
    )


if __name__ == "__main__":
    main()
