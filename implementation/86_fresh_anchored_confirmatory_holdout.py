from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "64_calibrate_masked_repair_v2_matched_drift.py"
)

SCRIPT_83 = (
    ROOT
    / "implementation"
    / "83_audit_anchored_repair_path_v2.py"
)

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "frozen_masked_repair_v2_benchmark.csv"
)

ANCHOR_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_repair_path_audit_v2"
    / "anchored_alpha_episode_losses.csv"
)

PARTITION_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_alpha_trainonly_selection_v1"
    / "internal_train_episode_partition.csv"
)

ALPHA_PROTOCOL_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_alpha_trainonly_selection_v1"
    / "protocol.json"
)

RECOMMENDATION_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "matched_drift_calibration"
    / "recommended_candidate.json"
)

CALIBRATION_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "matched_drift_calibration"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "fresh_anchored_confirmatory_holdout_v1"
)

# ------------------------------------------------------------
# Fully frozen post-design confirmation protocol.
# ------------------------------------------------------------
FROZEN_ALPHA = 0.50

FRESH_GENERATION_SEED = 20261010
N_ACCEPTED_PER_REGIME = 900
MAX_ATTEMPTS_PER_REGIME = 30000

ACTION_ORDER = np.array(
    ["retrieve", "repair", "reset"],
    dtype=object,
)

FEATURES = [
    "obs_transport_defect",
    "obs_naive_residual_norm",
    "obs_mean_row_observations",
    "masked_repair_delta_norm",
]

MODEL_CONFIG = {
    "C": 1.0,
    "max_iter": 5000,
    "solver": "lbfgs",
    "random_state": 20261009,
}

BOOTSTRAP_SEED = 20261011
BOOTSTRAP_REPEATS = 5000

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair",
    "novel": "reset",
}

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


def load_frozen_drift_configuration() -> tuple[float, float, float]:
    metadata = json.loads(
        RECOMMENDATION_PATH.read_text(encoding="utf-8")
    )

    selected = metadata["recommended_candidate"]
    novel_mix = float(selected["novel_mix"])

    summary_path = (
        CALIBRATION_DIR
        / f"regime_summary_mix_{novel_mix:.2f}.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing calibration summary: {summary_path}"
        )

    summary = pd.read_csv(summary_path)

    drift_lower = float(summary["raw_drift_q10"].max())
    drift_upper = float(summary["raw_drift_q90"].min())

    if drift_lower >= drift_upper:
        raise RuntimeError(
            "Frozen drift interval is empty: "
            f"[{drift_lower}, {drift_upper}]"
        )

    return novel_mix, drift_lower, drift_upper


def operator_mse(
    operator: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> float:
    prediction = operator @ x_eval
    return float(np.mean((prediction - y_eval) ** 2))


def fresh_oracle(
    loss_retrieve: float,
    loss_repair: float,
    loss_reset: float,
) -> tuple[str, float]:
    losses = np.array(
        [loss_retrieve, loss_repair, loss_reset],
        dtype=np.float64,
    )

    index = int(np.argmin(losses))

    return str(ACTION_ORDER[index]), float(losses[index])


def fit_frozen_gate() -> Pipeline:
    alpha_protocol = json.loads(
        ALPHA_PROTOCOL_PATH.read_text(encoding="utf-8")
    )

    selected_alpha = float(alpha_protocol["selected_alpha"])

    if not np.isclose(selected_alpha, FROZEN_ALPHA):
        raise RuntimeError(
            "Alpha mismatch between frozen protocol and script: "
            f"{selected_alpha} != {FROZEN_ALPHA}"
        )

    benchmark = pd.read_csv(BENCHMARK_PATH)
    anchored = pd.read_csv(ANCHOR_PATH)
    partition = pd.read_csv(PARTITION_PATH)

    benchmark = benchmark[
        benchmark["split"].eq("train")
    ].copy()

    anchored = anchored[
        anchored["split"].eq("train")
        & np.isclose(anchored["alpha"], FROZEN_ALPHA)
    ].copy()

    selection_ids = partition[
        partition["internal_partition"].eq("selection")
    ][["candidate_id"]].copy()

    frame = anchored[
        [
            "candidate_id",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].merge(
        benchmark[["candidate_id"] + FEATURES],
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        selection_ids,
        on="candidate_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != 1350:
        raise RuntimeError(
            f"Expected 1350 frozen selection rows, got {len(frame)}"
        )

    loss_matrix = frame[
        ["loss_retrieve", "loss_repair", "loss_reset"]
    ].to_numpy(dtype=np.float64)

    labels = ACTION_ORDER[np.argmin(loss_matrix, axis=1)]

    unique = sorted(set(labels.tolist()))

    if unique != sorted(ACTION_ORDER.tolist()):
        raise RuntimeError(
            "Selection labels do not contain all actions: "
            f"{unique}"
        )

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(**MODEL_CONFIG),
            ),
        ]
    )

    model.fit(frame[FEATURES], labels)

    return model


def make_fresh_holdout():
    """
    Generate completely new, non-overlapping seeds under the same
    frozen generator, calibration parameters, novel mix, and drift band.

    No existing validation or frozen-test episode is used.
    """
    calibration_module = load_module(
        CALIBRATION_SCRIPT,
        "masked_repair_v2_calibration",
    )

    script83 = load_module(
        SCRIPT_83,
        "anchored_path_module",
    )

    diagnostic_module = calibration_module.load_diagnostic_module()
    source_module = diagnostic_module.load_source_module()

    old_benchmark = pd.read_csv(BENCHMARK_PATH)
    old_seeds = set(
        old_benchmark["episode_seed"]
        .astype("uint64")
        .tolist()
    )

    novel_mix, drift_lower, drift_upper = (
        load_frozen_drift_configuration()
    )

    master_rng = np.random.default_rng(FRESH_GENERATION_SEED)

    accepted_rows = []
    construction_rows = []

    global_candidate_id = 0

    print("\n===== GENERATE FRESH POST-DESIGN HOLDOUT =====")
    print(f"Generation seed: {FRESH_GENERATION_SEED}")
    print(f"Accepted episodes per regime: {N_ACCEPTED_PER_REGIME}")
    print(f"Frozen novel mix: {novel_mix:.2f}")
    print(
        "Frozen truth raw-drift band: "
        f"[{drift_lower:.6f}, {drift_upper:.6f}]"
    )

    for regime in ["recurrent", "repairable", "novel"]:
        accepted = 0
        attempts = 0

        while accepted < N_ACCEPTED_PER_REGIME:
            attempts += 1

            if attempts > MAX_ATTEMPTS_PER_REGIME:
                raise RuntimeError(
                    f"Exceeded max attempts for {regime}: "
                    f"{accepted}/{N_ACCEPTED_PER_REGIME}"
                )

            episode_seed = int(
                master_rng.integers(
                    0,
                    2**63 - 1,
                    dtype=np.int64,
                )
            )

            if episode_seed in old_seeds:
                continue

            seed_row = pd.Series(
                {
                    "episode_seed": episode_seed,
                    "regime": regime,
                    "novel_mix": novel_mix,
                }
            )

            # This reconstructs the exact historical generator and
            # provides the frozen truth-drift acceptance statistic.
            old_branch_episode = calibration_module.evaluate_episode(
                diagnostic_module=diagnostic_module,
                source_module=source_module,
                rng=np.random.default_rng(episode_seed),
                regime=regime,
                novel_mix=novel_mix,
                episode_id=global_candidate_id,
            )

            truth_drift = float(
                old_branch_episode["truth_apparent_raw_drift"]
            )

            if not (drift_lower <= truth_drift <= drift_upper):
                continue

            replay = script83.replay_episode(
                calibration_module=calibration_module,
                diagnostic_module=diagnostic_module,
                source_module=source_module,
                row=seed_row,
            )

            # Hard consistency check: replayed alpha=1 branch losses
            # must equal the independently reconstructed old branches.
            loss_r_alpha1 = operator_mse(
                replay["retrieve"],
                replay["x_eval"],
                replay["y_eval"],
            )

            loss_p_alpha1 = operator_mse(
                replay["repair"],
                replay["x_eval"],
                replay["y_eval"],
            )

            loss_z = operator_mse(
                replay["reset"],
                replay["x_eval"],
                replay["y_eval"],
            )

            original_checks = [
                np.isclose(
                    loss_r_alpha1,
                    float(old_branch_episode["loss_retrieve"]),
                    atol=ATOL,
                    rtol=RTOL,
                ),
                np.isclose(
                    loss_p_alpha1,
                    float(old_branch_episode["loss_repair_masked"]),
                    atol=ATOL,
                    rtol=RTOL,
                ),
                np.isclose(
                    loss_z,
                    float(old_branch_episode["loss_reset"]),
                    atol=ATOL,
                    rtol=RTOL,
                ),
            ]

            if not all(original_checks):
                raise RuntimeError(
                    "Fresh replay integrity failure for seed "
                    f"{episode_seed}: {original_checks}"
                )

            anchored_repair = (
                replay["retrieve"]
                + FROZEN_ALPHA
                * (replay["repair"] - replay["retrieve"])
            )

            loss_r = loss_r_alpha1
            loss_p = operator_mse(
                anchored_repair,
                replay["x_eval"],
                replay["y_eval"],
            )
            loss_z = loss_z

            oracle_action, oracle_loss = fresh_oracle(
                loss_retrieve=loss_r,
                loss_repair=loss_p,
                loss_reset=loss_z,
            )

            accepted_rows.append(
                {
                    "fresh_candidate_id": global_candidate_id,
                    "episode_seed": episode_seed,
                    "regime": regime,
                    "novel_mix": novel_mix,
                    "expected_action": EXPECTED_ACTION[regime],
                    "oracle_action": oracle_action,
                    "oracle_loss": oracle_loss,
                    "loss_retrieve": loss_r,
                    "loss_repair": loss_p,
                    "loss_reset": loss_z,
                    "truth_apparent_raw_drift": truth_drift,
                    "truth_transport_residual_norm": float(
                        old_branch_episode[
                            "truth_transport_residual_norm"
                        ]
                    ),
                    "obs_transport_defect": float(
                        old_branch_episode[
                            "obs_transport_defect"
                        ]
                    ),
                    "obs_naive_residual_norm": float(
                        old_branch_episode[
                            "obs_naive_residual_norm"
                        ]
                    ),
                    "obs_mean_row_observations": float(
                        old_branch_episode[
                            "obs_mean_row_observations"
                        ]
                    ),
                    "masked_repair_delta_norm": float(
                        old_branch_episode[
                            "masked_repair_delta_norm"
                        ]
                    ),
                    "alpha1_loss_retrieve": loss_r_alpha1,
                    "alpha1_loss_repair": loss_p_alpha1,
                    "alpha1_loss_reset": loss_z,
                }
            )

            accepted += 1
            global_candidate_id += 1

            if accepted % 150 == 0:
                print(
                    f"[{regime}] accepted "
                    f"{accepted}/{N_ACCEPTED_PER_REGIME} "
                    f"after {attempts} attempts"
                )

        construction_rows.append(
            {
                "regime": regime,
                "accepted": accepted,
                "attempts": attempts,
                "acceptance_rate": accepted / attempts,
            }
        )

        print(
            f"[OK] {regime}: {accepted}/{N_ACCEPTED_PER_REGIME} "
            f"accepted after {attempts} attempts"
        )

    holdout = pd.DataFrame(accepted_rows)

    if holdout["episode_seed"].duplicated().any():
        raise RuntimeError("Fresh holdout contains duplicate seeds.")

    overlap = set(holdout["episode_seed"].tolist()) & old_seeds

    if overlap:
        raise RuntimeError(
            f"Fresh holdout overlaps old benchmark seeds: {len(overlap)}"
        )

    expected_n = 3 * N_ACCEPTED_PER_REGIME

    if len(holdout) != expected_n:
        raise RuntimeError(
            f"Expected {expected_n} fresh rows, got {len(holdout)}"
        )

    return (
        holdout,
        pd.DataFrame(construction_rows),
        {
            "novel_mix": novel_mix,
            "drift_lower": drift_lower,
            "drift_upper": drift_upper,
        },
    )


def evaluate_frozen_gate(
    model: Pipeline,
    holdout: pd.DataFrame,
):
    probabilities_raw = model.predict_proba(holdout[FEATURES])

    learned_order = model.named_steps["classifier"].classes_.tolist()

    reorder = [
        learned_order.index(action)
        for action in ACTION_ORDER
    ]

    probabilities = probabilities_raw[:, reorder]

    predicted = ACTION_ORDER[
        np.argmax(probabilities, axis=1)
    ]

    output = holdout.copy()

    output["predicted_action"] = predicted

    for index, action in enumerate(ACTION_ORDER):
        output[f"p_{action}"] = probabilities[:, index]

    loss_lookup = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    chosen_loss = np.asarray(
        [
            output.iloc[index][loss_lookup[action]]
            for index, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )

    output["chosen_loss"] = chosen_loss
    output["triage_regret"] = (
        output["chosen_loss"] - output["oracle_loss"]
    )

    summary = {
        "n": int(len(output)),
        "action_accuracy": float(
            accuracy_score(
                output["oracle_action"],
                output["predicted_action"],
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                output["oracle_action"],
                output["predicted_action"],
            )
        ),
        "macro_f1": float(
            f1_score(
                output["oracle_action"],
                output["predicted_action"],
                labels=ACTION_ORDER.tolist(),
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                output["oracle_action"],
                probabilities,
                labels=ACTION_ORDER.tolist(),
            )
        ),
        "mean_triage_regret": float(
            output["triage_regret"].mean()
        ),
        "median_triage_regret": float(
            output["triage_regret"].median()
        ),
        "positive_regret_fraction": float(
            np.mean(output["triage_regret"] > 1e-12)
        ),
    }

    cm = confusion_matrix(
        output["oracle_action"],
        output["predicted_action"],
        labels=ACTION_ORDER.tolist(),
    )

    confusion_rows = []

    for true_index, true_action in enumerate(ACTION_ORDER):
        for pred_index, pred_action in enumerate(ACTION_ORDER):
            confusion_rows.append(
                {
                    "true_action": true_action,
                    "predicted_action": pred_action,
                    "count": int(cm[true_index, pred_index]),
                }
            )

    regime_rows = []

    for regime, group in output.groupby("regime", sort=True):
        regime_rows.append(
            {
                "regime": regime,
                "n": int(len(group)),
                "expected_action": EXPECTED_ACTION[regime],
                "oracle_expected_fraction": float(
                    np.mean(
                        group["oracle_action"]
                        == EXPECTED_ACTION[regime]
                    )
                ),
                "gate_action_accuracy": float(
                    np.mean(
                        group["predicted_action"]
                        == group["oracle_action"]
                    )
                ),
                "mean_triage_regret": float(
                    group["triage_regret"].mean()
                ),
                "predicted_retrieve_fraction": float(
                    np.mean(
                        group["predicted_action"].eq("retrieve")
                    )
                ),
                "predicted_repair_fraction": float(
                    np.mean(
                        group["predicted_action"].eq("repair")
                    )
                ),
                "predicted_reset_fraction": float(
                    np.mean(
                        group["predicted_action"].eq("reset")
                    )
                ),
            }
        )

    return (
        output,
        pd.DataFrame([summary]),
        pd.DataFrame(confusion_rows),
        pd.DataFrame(regime_rows),
    )


def static_regrets(holdout: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for action, column in [
        ("retrieve", "loss_retrieve"),
        ("repair", "loss_repair"),
        ("reset", "loss_reset"),
    ]:
        regret = (
            holdout[column].to_numpy(dtype=np.float64)
            - holdout["oracle_loss"].to_numpy(dtype=np.float64)
        )

        rows.append(
            {
                "policy": f"always_{action}",
                "mean_regret": float(regret.mean()),
                "median_regret": float(np.median(regret)),
                "positive_regret_fraction": float(
                    np.mean(regret > 1e-12)
                ),
            }
        )

    return pd.DataFrame(rows)


def paired_bootstrap(
    gate_regret: np.ndarray,
    baseline_regret: np.ndarray,
) -> pd.DataFrame:
    """
    Reports gate minus static-policy regret.
    Negative values favor the frozen Gate.
    """
    if len(gate_regret) != len(baseline_regret):
        raise RuntimeError("Paired arrays have unequal lengths.")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(gate_regret)
    observed = float(
        np.mean(gate_regret - baseline_regret)
    )

    values = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)

    for repeat in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, n, size=n)
        values[repeat] = np.mean(
            gate_regret[indices]
            - baseline_regret[indices]
        )

    lower, upper = np.quantile(values, [0.025, 0.975])

    return pd.DataFrame(
        [
            {
                "comparison": "frozen_gate_minus_always_reset",
                "observed_mean_difference": observed,
                "bootstrap_ci_95_lower": float(lower),
                "bootstrap_ci_95_upper": float(upper),
                "bootstrap_repeats": BOOTSTRAP_REPEATS,
            }
        ]
    )


def main() -> None:
    required_paths = [
        CALIBRATION_SCRIPT,
        SCRIPT_83,
        BENCHMARK_PATH,
        ANCHOR_PATH,
        PARTITION_PATH,
        ALPHA_PROTOCOL_PATH,
        RECOMMENDATION_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if any(OUT_DIR.iterdir()):
        raise FileExistsError(
            "Confirmatory output directory is non-empty. "
            "Refusing to overwrite a post-design holdout run."
        )

    print("\n===== FRESH ANCHORED CONFIRMATORY HOLDOUT =====")
    print("No old validation rows are used.")
    print("No old frozen test rows are used.")
    print("Alpha, features, classifier, and C are frozen.")
    print(
        "Gate training uses only the prior frozen-train "
        "selection partition."
    )

    model = fit_frozen_gate()

    holdout, construction, frozen_world = make_fresh_holdout()

    results, summary, confusion, by_regime = evaluate_frozen_gate(
        model=model,
        holdout=holdout,
    )

    static = static_regrets(results)

    reset_regret = (
        results["loss_reset"].to_numpy(dtype=np.float64)
        - results["oracle_loss"].to_numpy(dtype=np.float64)
    )

    bootstrap = paired_bootstrap(
        gate_regret=results["triage_regret"].to_numpy(
            dtype=np.float64
        ),
        baseline_regret=reset_regret,
    )

    holdout.to_csv(
        OUT_DIR / "fresh_holdout_manifest_and_losses.csv",
        index=False,
    )

    results.to_csv(
        OUT_DIR / "fresh_holdout_gate_predictions.csv",
        index=False,
    )

    construction.to_csv(
        OUT_DIR / "fresh_generation_construction.csv",
        index=False,
    )

    summary.to_csv(
        OUT_DIR / "fresh_gate_summary.csv",
        index=False,
    )

    confusion.to_csv(
        OUT_DIR / "fresh_gate_confusion.csv",
        index=False,
    )

    by_regime.to_csv(
        OUT_DIR / "fresh_gate_regime_breakdown.csv",
        index=False,
    )

    static.to_csv(
        OUT_DIR / "fresh_static_regret.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT_DIR / "fresh_gate_vs_reset_bootstrap.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "One-shot post-design confirmatory synthetic holdout."
        ),
        "fresh_generation_seed": FRESH_GENERATION_SEED,
        "accepted_per_regime": N_ACCEPTED_PER_REGIME,
        "max_attempts_per_regime": MAX_ATTEMPTS_PER_REGIME,
        "old_validation_usage": "none",
        "old_frozen_test_usage": "none",
        "gate_training_data": (
            "Previously frozen old-train selection partition only."
        ),
        "frozen_alpha": FROZEN_ALPHA,
        "frozen_features": FEATURES,
        "classifier": {
            "type": (
                "StandardScaler + multinomial LogisticRegression"
            ),
            **MODEL_CONFIG,
        },
        "generator": {
            "novel_mix": frozen_world["novel_mix"],
            "truth_raw_drift_lower": frozen_world["drift_lower"],
            "truth_raw_drift_upper": frozen_world["drift_upper"],
            "same_noise": True,
            "same_partial_observability": True,
            "same_transport_generator": True,
            "same_low_rank_repair_operator": True,
        },
        "fresh_seed_overlap_with_old_benchmark": 0,
        "alpha1_replay_integrity": (
            "Checked for every accepted fresh episode."
        ),
        "primary_metric": "mean_triage_regret",
        "primary_comparison": (
            "frozen Gate versus always_reset"
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== FRESH HOLDOUT CONSTRUCTION =====")
    print(construction.to_string(index=False))

    print("\n===== FRESH HOLDOUT GATE SUMMARY =====")
    print(summary.to_string(index=False))

    print("\n===== FRESH HOLDOUT BY REGIME =====")
    print(
        by_regime.sort_values("regime").to_string(index=False)
    )

    print("\n===== FRESH HOLDOUT CONFUSION =====")
    print(
        confusion.sort_values(
            ["true_action", "predicted_action"]
        ).to_string(index=False)
    )

    print("\n===== FRESH HOLDOUT STATIC REGRET =====")
    print(
        static.sort_values(
            ["mean_regret", "policy"]
        ).to_string(index=False)
    )

    print("\n===== FRESH GATE VS ALWAYS-RESET BOOTSTRAP =====")
    print(bootstrap.to_string(index=False))

    print("\n===== REPORTING RULE =====")
    print(
        "- This is a single post-design holdout. "
        "Do not change alpha, features, C, rank, lambda, or seed."
    )
    print(
        "- The primary claim requires frozen-Gate mean triage regret "
        "below always_reset and a fully negative paired-bootstrap CI."
    )
    print(
        "- Any weakness here must be reported as a limitation, "
        "not repaired by another holdout search."
    )

    print(
        "\n[OK] Protocol: "
        f"{OUT_DIR / 'protocol.json'}"
    )
    print(
        "[OK] Predictions: "
        f"{OUT_DIR / 'fresh_holdout_gate_predictions.csv'}"
    )
    print(
        "[OK] Static regret: "
        f"{OUT_DIR / 'fresh_static_regret.csv'}"
    )


if __name__ == "__main__":
    main()
