from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b_operator_rpr_innertrain_v1"
)

FIT_PATH = SOURCE_DIR / "inner_fit_operator_landscape.csv"
DEV_PATH = SOURCE_DIR / "inner_dev_operator_landscape.csv"

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b_selective_gate_innerfit_to_innerdev_v1"
)

SEED = 20261018
ACTIONS = np.asarray(
    ["retrieve", "repair", "reset"],
    dtype=object,
)

# All are causal quantities computed before future target time.
FEATURES = [
    "operator_disagreement_rz",
    "repair_delta_norm",
    "repair_objective",
    "repair_accepted_steps",
]

# A higher threshold means a more conservative policy:
# uncertain predictions revert to Reset.
CONFIDENCE_GRID = np.asarray(
    [0.00, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    dtype=np.float64,
)

BLOCK_BOOTSTRAP_REPEATS = 5000
EPS = 1e-12


def validate_frame(
    frame: pd.DataFrame,
    label: str,
) -> None:
    required = {
        "anchor_index",
        "calendar_date",
        "oracle_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
        *FEATURES,
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"{label} missing columns: {sorted(missing)}"
        )

    unknown = set(frame["oracle_action"]) - set(ACTIONS)

    if unknown:
        raise RuntimeError(
            f"{label} contains unknown actions: {sorted(unknown)}"
        )

    if not frame["anchor_index"].is_monotonic_increasing:
        raise RuntimeError(
            f"{label} must be chronologically sorted."
        )

    if not np.isfinite(
        frame[FEATURES].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError(
            f"{label} has non-finite gate features."
        )


def make_gate() -> Pipeline:
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="lbfgs",
                    class_weight="balanced",
                    multi_class="multinomial",
                    random_state=SEED,
                ),
            ),
        ]
    )


def action_losses(
    frame: pd.DataFrame,
    predicted: np.ndarray,
) -> np.ndarray:
    columns = {
        "retrieve": "loss_retrieve",
        "repair": "loss_repair",
        "reset": "loss_reset",
    }

    return np.asarray(
        [
            float(frame.iloc[i][columns[action]])
            for i, action in enumerate(predicted)
        ],
        dtype=np.float64,
    )


def selective_prediction(
    gate: Pipeline,
    frame: pd.DataFrame,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    probability = gate.predict_proba(frame[FEATURES])

    learned_actions = gate.named_steps[
        "classifier"
    ].classes_.tolist()

    reorder = [
        learned_actions.index(action)
        for action in ACTIONS
    ]

    probability = probability[:, reorder]

    best_index = np.argmax(probability, axis=1)
    confidence = np.max(probability, axis=1)

    predicted = ACTIONS[best_index].copy()

    predicted[confidence < threshold] = "reset"

    return predicted, confidence


def policy_frame(
    gate: Pipeline,
    frame: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    predicted, confidence = selective_prediction(
        gate=gate,
        frame=frame,
        threshold=threshold,
    )

    chosen_loss = action_losses(
        frame=frame,
        predicted=predicted,
    )

    oracle_loss = np.minimum.reduce(
        [
            frame["loss_retrieve"].to_numpy(),
            frame["loss_repair"].to_numpy(),
            frame["loss_reset"].to_numpy(),
        ]
    )

    reset_loss = frame["loss_reset"].to_numpy(
        dtype=np.float64
    )

    output = frame[
        [
            "anchor_index",
            "timestamp",
            "calendar_date",
            "oracle_action",
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].copy()

    output["threshold"] = threshold
    output["predicted_action"] = predicted
    output["confidence"] = confidence
    output["chosen_loss"] = chosen_loss
    output["oracle_loss"] = oracle_loss
    output["gate_regret"] = chosen_loss - oracle_loss
    output["gate_minus_reset_loss"] = (
        chosen_loss - reset_loss
    )

    return output


def day_block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    seed: int,
) -> dict:
    daily = (
        frame.groupby("calendar_date", sort=True)[metric]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(daily) < 5:
        raise RuntimeError(
            "Too few daily blocks for bootstrap."
        )

    rng = np.random.default_rng(seed)

    samples = np.empty(
        BLOCK_BOOTSTRAP_REPEATS,
        dtype=np.float64,
    )

    n_days = len(daily)

    for i in range(BLOCK_BOOTSTRAP_REPEATS):
        index = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        samples[i] = daily[index].mean()

    low, high = np.quantile(samples, [0.025, 0.975])

    return {
        "metric": metric,
        "mean_anchor_level": float(frame[metric].mean()),
        "median_anchor_level": float(frame[metric].median()),
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(low),
        "bootstrap_ci_95_upper": float(high),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": BLOCK_BOOTSTRAP_REPEATS,
    }


def summarize_policy(
    frame: pd.DataFrame,
) -> dict:
    counts = (
        frame["predicted_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    return {
        "threshold": float(frame["threshold"].iloc[0]),
        "mean_gate_regret": float(frame["gate_regret"].mean()),
        "median_gate_regret": float(
            frame["gate_regret"].median()
        ),
        "mean_gate_minus_reset_loss": float(
            frame["gate_minus_reset_loss"].mean()
        ),
        "median_gate_minus_reset_loss": float(
            frame["gate_minus_reset_loss"].median()
        ),
        "retrieve_fraction": float(
            counts["retrieve"] / len(frame)
        ),
        "repair_fraction": float(
            counts["repair"] / len(frame)
        ),
        "reset_fraction": float(
            counts["reset"] / len(frame)
        ),
    }


def main() -> None:
    for path in [FIT_PATH, DEV_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is non-empty: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    fit = pd.read_csv(FIT_PATH).sort_values(
        "anchor_index"
    ).reset_index(drop=True)

    dev = pd.read_csv(DEV_PATH).sort_values(
        "anchor_index"
    ).reset_index(drop=True)

    validate_frame(fit, "inner_fit")
    validate_frame(dev, "inner_dev")

    # Strict temporal nesting:
    # first 70% fits classifier;
    # final 30% only selects the confidence threshold.
    cut = int(np.floor(0.70 * len(fit)))

    gate_train = fit.iloc[:cut].copy()
    gate_select = fit.iloc[cut:].copy()

    if len(gate_train) < 100 or len(gate_select) < 50:
        raise RuntimeError(
            "Insufficient nested fit/select anchors."
        )

    gate = make_gate()

    gate.fit(
        gate_train[FEATURES],
        gate_train["oracle_action"],
    )

    selection_rows = []

    for threshold in CONFIDENCE_GRID:
        policy = policy_frame(
            gate=gate,
            frame=gate_select,
            threshold=float(threshold),
        )

        summary = summarize_policy(policy)

        summary["selection_gate_minus_reset_day_mean"] = (
            policy.groupby(
                "calendar_date",
                sort=True,
            )["gate_minus_reset_loss"]
            .mean()
            .mean()
        )

        selection_rows.append(summary)

    selection = pd.DataFrame(selection_rows)

    # Primary selection objective:
    # minimize mean loss relative to always Reset.
    # Tie-break conservatively by choosing the largest threshold.
    minimum = selection[
        "selection_gate_minus_reset_day_mean"
    ].min()

    tied = selection[
        np.isclose(
            selection[
                "selection_gate_minus_reset_day_mean"
            ],
            minimum,
            atol=1e-12,
        )
    ].copy()

    selected_threshold = float(
        tied["threshold"].max()
    )

    dev_policy = policy_frame(
        gate=gate,
        frame=dev,
        threshold=selected_threshold,
    )

    dev_summary = summarize_policy(dev_policy)

    dev_bootstrap = pd.DataFrame(
        [
            day_block_bootstrap(
                dev_policy,
                "gate_minus_reset_loss",
                seed=SEED + 1,
            ),
            day_block_bootstrap(
                dev_policy,
                "gate_regret",
                seed=SEED + 2,
            ),
        ]
    )

    selection.to_csv(
        OUT_DIR / "nested_threshold_selection.csv",
        index=False,
    )

    dev_policy.to_csv(
        OUT_DIR / "inner_dev_gate_policy.csv",
        index=False,
    )

    pd.DataFrame([dev_summary]).to_csv(
        OUT_DIR / "inner_dev_gate_summary.csv",
        index=False,
    )

    dev_bootstrap.to_csv(
        OUT_DIR / "inner_dev_day_block_bootstrap.csv",
        index=False,
    )

    coefficient = gate.named_steps["classifier"].coef_

    coefficient_frame = pd.DataFrame(
        coefficient,
        index=gate.named_steps["classifier"].classes_,
        columns=FEATURES,
    ).reset_index(names="action")

    coefficient_frame.to_csv(
        OUT_DIR / "gate_coefficients.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Traffic-B selective action gate from nested inner-fit "
            "to untouched inner-dev."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "gate_training_window": (
            "First 70% of inner-fit anchors."
        ),
        "threshold_selection_window": (
            "Final 30% of inner-fit anchors."
        ),
        "evaluation_window": "Entire inner-dev anchor range.",
        "features": FEATURES,
        "classifier": (
            "StandardScaler + balanced multinomial "
            "logistic regression."
        ),
        "confidence_grid": CONFIDENCE_GRID.tolist(),
        "default_action_under_uncertainty": "reset",
        "threshold_objective": (
            "Minimize day-mean gate-minus-always-reset loss "
            "on nested selection window."
        ),
        "uncertainty": (
            "Calendar-day block bootstrap."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC-B SELECTIVE GATE =====")
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print(
        f"Gate train anchors: {len(gate_train)}, "
        f"threshold-selection anchors: {len(gate_select)}, "
        f"inner-dev anchors: {len(dev)}"
    )
    print(f"Selected threshold: {selected_threshold:.2f}")

    print("\n===== NESTED THRESHOLD SELECTION =====")
    print(selection.round(6).to_string(index=False))

    print("\n===== INNER-DEV GATE SUMMARY =====")
    print(
        pd.DataFrame([dev_summary])
        .round(6)
        .to_string(index=False)
    )

    print("\n===== INNER-DEV DAY-BLOCK BOOTSTRAP =====")
    print(dev_bootstrap.round(6).to_string(index=False))

    print("\n===== GATE ACTION CONFUSION =====")
    confusion = pd.crosstab(
        dev_policy["oracle_action"],
        dev_policy["predicted_action"],
        dropna=False,
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    print(confusion.to_string())

    print("\n===== DECISION RULE =====")
    print(
        "- Gate succeeds only if gate-minus-reset loss has "
        "a day-block 95% CI entirely below zero."
    )
    print(
        "- Action accuracy alone is not sufficient."
    )
    print(
        "- Failure means the R/P/Z oracle geometry exists but is "
        "not identifiable from this causal feature set."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
