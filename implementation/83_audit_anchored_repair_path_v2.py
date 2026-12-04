from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "frozen_masked_repair_v2_benchmark.csv"
)

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "64_calibrate_masked_repair_v2_matched_drift.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_repair_path_audit_v2"
)

CACHE_PATH = OUT_DIR / "anchored_train_val_replay.npz"

# This is an audit, not alpha tuning.
# Test rows are excluded before replay.
ALPHA_GRID = [0.00, 0.25, 0.50, 0.75, 1.00]

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair",
    "novel": "reset",
}

ACTION_ORDER = ["retrieve", "repair", "reset"]

ATOL = 1e-10
RTOL = 1e-10


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing module: {path}")

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module: {name}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def operator_mse(
    operator: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    """
    simulate_pairs returns X,Y with shape [node, sample].
    """
    prediction = operator @ x_eval

    return float(np.mean((prediction - y_eval) ** 2))


def replay_episode(
    calibration_module,
    diagnostic_module,
    source_module,
    row: pd.Series,
) -> dict[str, np.ndarray | float]:
    """
    Exact replay of the frozen V2 episode, including its original
    masked low-rank Repair operator.

    All randomness is reconstructed solely from episode_seed.
    """
    rng = np.random.default_rng(int(row["episode_seed"]))

    old_truth = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T

    regime = str(row["regime"])
    novel_mix = float(row["novel_mix"])

    if regime == "recurrent":
        current_truth = transported_truth

    elif regime == "repairable":
        current_truth, _ = source_module.current_operator(
            rng=rng,
            regime="repairable",
            transported_truth=transported_truth,
            delta_norm=calibration_module.DELTA_NORM,
            repair_rank=calibration_module.REPAIR_RANK,
        )

    elif regime == "novel":
        current_truth, _ = calibration_module.build_novel_truth(
            source_module=source_module,
            rng=rng,
            transported_truth=transported_truth,
            novel_mix=novel_mix,
        )

    else:
        raise ValueError(f"Unknown regime: {regime}")

    x_history, y_history = source_module.simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=source_module.N_HISTORY,
        noise_std=calibration_module.NOISE_STD,
    )

    old_estimate = source_module.ridge_operator(
        x=x_history,
        y=y_history,
        ridge=source_module.RIDGE,
    )

    retrieve = transport @ old_estimate @ transport.T

    x_local, y_local = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=calibration_module.N_LOCAL,
        noise_std=calibration_module.NOISE_STD,
    )

    observation_mask = source_module.make_output_observation_mask(
        rng=rng,
        n_nodes=source_module.N_NODES,
        n_samples=calibration_module.N_LOCAL,
        observation_probability=(
            calibration_module.OBSERVATION_PROBABILITY
        ),
    )

    reset, _ = source_module.masked_rowwise_ridge_operator(
        x=x_local,
        y=y_local,
        observation_mask=observation_mask,
        ridge=source_module.RIDGE,
    )

    repair, _ = diagnostic_module.masked_lowrank_residual_repair(
        retrieve=retrieve,
        x_local=x_local,
        y_local=y_local,
        observation_mask=observation_mask,
        rank=calibration_module.REPAIR_RANK,
        ridge_penalty=diagnostic_module.MASKED_REPAIR_LAMBDA,
        max_iter=diagnostic_module.MASKED_REPAIR_MAX_ITER,
        tolerance=diagnostic_module.MASKED_REPAIR_TOL,
        rank_truncate=source_module.rank_truncate,
    )

    x_eval, y_eval = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=source_module.N_EVAL,
        noise_std=calibration_module.NOISE_STD,
    )

    return {
        "retrieve": retrieve.astype(np.float64),
        "repair": repair.astype(np.float64),
        "reset": reset.astype(np.float64),
        "x_eval": x_eval.astype(np.float64),
        "y_eval": y_eval.astype(np.float64),
    }


def build_or_load_replay() -> tuple[dict, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # Strictly exclude frozen test before any episode replay.
    frame = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    frame = frame.sort_values(
        ["split", "regime", "candidate_id"]
    ).reset_index(drop=True)

    if CACHE_PATH.exists():
        cache = np.load(CACHE_PATH, allow_pickle=True)

        required = {
            "retrieve",
            "repair",
            "reset",
            "x_eval",
            "y_eval",
            "candidate_id",
        }

        if required.issubset(set(cache.files)):
            cached_ids = cache["candidate_id"].astype(np.int64)

            if np.array_equal(
                cached_ids,
                frame["candidate_id"].to_numpy(dtype=np.int64),
            ):
                print(f"[OK] Loaded replay cache: {CACHE_PATH}")

                return (
                    {key: cache[key] for key in cache.files},
                    frame,
                )

        print("[WARN] Existing cache mismatches current frame; rebuilding.")

    calibration_module = load_module(
        CALIBRATION_SCRIPT,
        "masked_repair_v2_calibration",
    )

    diagnostic_module = calibration_module.load_diagnostic_module()
    source_module = diagnostic_module.load_source_module()

    replayed = []

    print("\n===== REPLAY ANCHORED R/P/Z TRAIN+VAL =====")
    print("Frozen test rows are excluded before replay.")
    print(f"Episodes to replay: {len(frame)}")

    for index, (_, row) in enumerate(frame.iterrows(), start=1):
        replayed.append(
            replay_episode(
                calibration_module=calibration_module,
                diagnostic_module=diagnostic_module,
                source_module=source_module,
                row=row,
            )
        )

        if index % 250 == 0 or index == len(frame):
            print(f"[OK] Replayed {index}/{len(frame)}")

    payload = {
        "retrieve": np.stack(
            [item["retrieve"] for item in replayed],
            axis=0,
        ),
        "repair": np.stack(
            [item["repair"] for item in replayed],
            axis=0,
        ),
        "reset": np.stack(
            [item["reset"] for item in replayed],
            axis=0,
        ),
        "x_eval": np.stack(
            [item["x_eval"] for item in replayed],
            axis=0,
        ),
        "y_eval": np.stack(
            [item["y_eval"] for item in replayed],
            axis=0,
        ),
        "candidate_id": frame["candidate_id"].to_numpy(
            dtype=np.int64
        ),
        "episode_seed": frame["episode_seed"].astype(
            "uint64"
        ).to_numpy(),
        "split": frame["split"].to_numpy(dtype=str),
        "regime": frame["regime"].to_numpy(dtype=str),
        "novel_mix": frame["novel_mix"].to_numpy(
            dtype=np.float64
        ),
    }

    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[OK] Saved replay cache: {CACHE_PATH}")

    return payload, frame


def replay_integrity_audit(
    payload: dict,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    alpha=1 must exactly reproduce old frozen branch losses.
    If not, interpretation stops.
    """
    losses_r = []
    losses_p = []
    losses_z = []

    for index in range(len(frame)):
        losses_r.append(
            operator_mse(
                payload["retrieve"][index],
                payload["x_eval"][index],
                payload["y_eval"][index],
            )
        )

        losses_p.append(
            operator_mse(
                payload["repair"][index],
                payload["x_eval"][index],
                payload["y_eval"][index],
            )
        )

        losses_z.append(
            operator_mse(
                payload["reset"][index],
                payload["x_eval"][index],
                payload["y_eval"][index],
            )
        )

    replay = pd.DataFrame(
        {
            "candidate_id": payload["candidate_id"],
            "replay_loss_retrieve": losses_r,
            "replay_loss_repair": losses_p,
            "replay_loss_reset": losses_z,
        }
    )

    merged = frame.merge(
        replay,
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    checks = []

    for frozen_column, replay_column in [
        ("loss_retrieve", "replay_loss_retrieve"),
        ("loss_repair_masked", "replay_loss_repair"),
        ("loss_reset", "replay_loss_reset"),
    ]:
        difference = np.abs(
            merged[frozen_column].to_numpy(dtype=np.float64)
            - merged[replay_column].to_numpy(dtype=np.float64)
        )

        checks.append(
            {
                "quantity": frozen_column,
                "max_abs_difference": float(difference.max()),
                "mean_abs_difference": float(difference.mean()),
                "allclose": bool(
                    np.allclose(
                        difference,
                        0.0,
                        atol=ATOL,
                        rtol=RTOL,
                    )
                ),
            }
        )

    audit = pd.DataFrame(checks)

    if not audit["allclose"].all():
        raise RuntimeError(
            "Anchored replay failed integrity audit.\n"
            + audit.to_string(index=False)
        )

    return audit


def evaluate_alpha(
    payload: dict,
    frame: pd.DataFrame,
    alpha: float,
) -> pd.DataFrame:
    retrieve = payload["retrieve"]
    repair = payload["repair"]
    reset = payload["reset"]

    anchored_repair = retrieve + alpha * (repair - retrieve)

    loss_r = np.empty(len(frame), dtype=np.float64)
    loss_p = np.empty(len(frame), dtype=np.float64)
    loss_z = np.empty(len(frame), dtype=np.float64)

    for index in range(len(frame)):
        x_eval = payload["x_eval"][index]
        y_eval = payload["y_eval"][index]

        loss_r[index] = operator_mse(
            retrieve[index],
            x_eval,
            y_eval,
        )

        loss_p[index] = operator_mse(
            anchored_repair[index],
            x_eval,
            y_eval,
        )

        loss_z[index] = operator_mse(
            reset[index],
            x_eval,
            y_eval,
        )

    stack = np.column_stack([loss_r, loss_p, loss_z])
    oracle_index = np.argmin(stack, axis=1)

    result = pd.DataFrame(
        {
            "candidate_id": payload["candidate_id"],
            "episode_seed": payload["episode_seed"],
            "split": payload["split"],
            "regime": payload["regime"],
            "novel_mix": payload["novel_mix"],
            "alpha": alpha,
            "expected_action": [
                EXPECTED_ACTION[str(regime)]
                for regime in payload["regime"]
            ],
            "loss_retrieve": loss_r,
            "loss_repair": loss_p,
            "loss_reset": loss_z,
            "oracle_action": np.asarray(
                ACTION_ORDER,
                dtype=object,
            )[oracle_index],
            "oracle_loss": stack[
                np.arange(len(stack)),
                oracle_index,
            ],
        }
    )

    result["oracle_matches_expected"] = (
        result["oracle_action"]
        == result["expected_action"]
    ).astype(int)

    for action, column in [
        ("retrieve", "loss_retrieve"),
        ("repair", "loss_repair"),
        ("reset", "loss_reset"),
    ]:
        result[f"always_{action}_regret"] = (
            result[column] - result["oracle_loss"]
        )

    result["repair_minus_retrieve"] = (
        result["loss_repair"] - result["loss_retrieve"]
    )

    return result


def summarize(
    result: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (split, alpha, regime), group in result.groupby(
        ["split", "alpha", "regime"],
        sort=True,
    ):
        row = {
            "split": split,
            "alpha": alpha,
            "regime": regime,
            "n": len(group),
            "expected_action": group["expected_action"].iloc[0],
            "expected_action_fraction": float(
                group["oracle_matches_expected"].mean()
            ),
            "mean_loss_retrieve": float(
                group["loss_retrieve"].mean()
            ),
            "mean_loss_repair": float(
                group["loss_repair"].mean()
            ),
            "mean_loss_reset": float(
                group["loss_reset"].mean()
            ),
            "mean_repair_minus_retrieve": float(
                group["repair_minus_retrieve"].mean()
            ),
        }

        for action in ACTION_ORDER:
            row[f"oracle_{action}_fraction"] = float(
                np.mean(group["oracle_action"] == action)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def static_regret_summary(
    result: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (split, alpha), group in result.groupby(
        ["split", "alpha"],
        sort=True,
    ):
        for action in ACTION_ORDER:
            rows.append(
                {
                    "split": split,
                    "alpha": alpha,
                    "policy": f"always_{action}",
                    "mean_regret": float(
                        group[f"always_{action}_regret"].mean()
                    ),
                    "median_regret": float(
                        group[f"always_{action}_regret"].median()
                    ),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing benchmark: {BENCHMARK_PATH}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload, frame = build_or_load_replay()

    print("\n===== ANCHORED R/P/Z REPLAY INTEGRITY =====")
    integrity = replay_integrity_audit(payload, frame)
    print(integrity.to_string(index=False))

    all_results = []

    print("\n===== EVALUATE ANCHORED REPAIR INTERPOLATION =====")
    print(
        "No model is trained and no alpha is selected in this audit."
    )
    print(
        "The frozen test split is absent from replay and analysis."
    )

    for alpha in ALPHA_GRID:
        result = evaluate_alpha(
            payload=payload,
            frame=frame,
            alpha=alpha,
        )

        all_results.append(result)
        print(f"[OK] Evaluated alpha={alpha:.2f}")

    all_results_frame = pd.concat(
        all_results,
        ignore_index=True,
    )

    summary = summarize(all_results_frame)
    regrets = static_regret_summary(all_results_frame)

    all_results_frame.to_csv(
        OUT_DIR / "anchored_alpha_episode_losses.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "anchored_alpha_regime_summary.csv",
        index=False,
    )

    regrets.to_csv(
        OUT_DIR / "anchored_alpha_static_regrets.csv",
        index=False,
    )

    integrity.to_csv(
        OUT_DIR / "replay_integrity_audit.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Anchored R/P/Z semantics audit on existing frozen "
            "synthetic train/validation episodes only."
        ),
        "test_usage": "Frozen test excluded before replay.",
        "retrieve_anchor": (
            "transported historical ridge operator"
        ),
        "reset_anchor": (
            "masked row-wise local ridge operator"
        ),
        "repair_anchor": (
            "existing masked low-rank residual repair operator"
        ),
        "repair_path": (
            "A_P(alpha) = A_R + alpha * (A_P_masked - A_R)"
        ),
        "alpha_grid": ALPHA_GRID,
        "selection_policy": (
            "None. This is a branch-semantics audit, not tuning."
        ),
        "hard_integrity_requirement": (
            "alpha=1 replay must match frozen R/P/Z losses."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    validation = summary[
        summary["split"].eq("val")
    ].copy()

    validation_regrets = regrets[
        regrets["split"].eq("val")
    ].copy()

    print("\n===== VALIDATION ANCHORED REGIME SUMMARY =====")
    print(
        validation.sort_values(
            ["alpha", "regime"]
        ).to_string(index=False)
    )

    print("\n===== VALIDATION ANCHORED STATIC REGRET =====")
    print(
        validation_regrets.sort_values(
            ["alpha", "mean_regret", "policy"]
        ).to_string(index=False)
    )

    print("\n===== REPORTING RULE =====")
    print(
        "- alpha=1 must replay the old frozen masked-repair branches "
        "exactly; otherwise stop interpretation."
    )
    print(
        "- A meaningful anchored Repair path requires Repair to be "
        "uniquely selected more often in repairable episodes than "
        "in recurrent and novel episodes."
    )
    print(
        "- This audit establishes branch geometry only. It does not "
        "fit a Gate or choose an alpha."
    )

    print(
        "\n[OK] Validation/all episode results: "
        f"{OUT_DIR / 'anchored_alpha_episode_losses.csv'}"
    )
    print(
        "[OK] Regime summary: "
        f"{OUT_DIR / 'anchored_alpha_regime_summary.csv'}"
    )
    print(
        "[OK] Static regret summary: "
        f"{OUT_DIR / 'anchored_alpha_static_regrets.csv'}"
    )


if __name__ == "__main__":
    main()
