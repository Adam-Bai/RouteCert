from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

B2_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_tqr3_b2_belief_value_v1"
    / "evaluation_policy.csv"
)

CERT_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b21_unrepairability_certificate_v1"
    / "evaluation_certificate_predictions.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b22_hierarchical_policy_audit_v1"
)

SEED = 20261130
BOOTSTRAP_REPEATS = 5000

ACTIONS = ["retrieve", "repair", "reset"]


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

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    values = np.empty(BOOTSTRAP_REPEATS)

    for index in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(
            0,
            n_days,
            size=n_days,
        )
        values[index] = daily[sample].mean()

    lower, upper = np.quantile(
        values,
        [0.025, 0.975],
    )

    return {
        "metric": metric,
        "mean_anchor_level": float(frame[metric].mean()),
        "median_anchor_level": float(frame[metric].median()),
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
    }


def evaluate_policy(
    frame: pd.DataFrame,
    action_column: str,
    prefix: str,
) -> pd.DataFrame:
    output = frame.copy()

    action = output[action_column]

    output[f"{prefix}_chosen_loss"] = np.select(
        [
            action.eq("retrieve"),
            action.eq("repair"),
        ],
        [
            output["loss_retrieve"],
            output["loss_repair"],
        ],
        default=output["loss_reset"],
    )

    output[f"{prefix}_oracle_loss"] = np.minimum.reduce(
        [
            output["loss_retrieve"],
            output["loss_repair"],
            output["loss_reset"],
        ]
    )

    output[f"{prefix}_policy_minus_reset"] = (
        output[f"{prefix}_chosen_loss"]
        - output["loss_reset"]
    )

    output[f"{prefix}_policy_regret"] = (
        output[f"{prefix}_chosen_loss"]
        - output[f"{prefix}_oracle_loss"]
    )

    return output


def summary(
    frame: pd.DataFrame,
    action_column: str,
    prefix: str,
) -> dict:
    counts = (
        frame[action_column]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    return {
        "policy": prefix,
        "n_episodes": int(len(frame)),
        "mean_policy_minus_reset": float(
            frame[f"{prefix}_policy_minus_reset"].mean()
        ),
        "mean_policy_regret": float(
            frame[f"{prefix}_policy_regret"].mean()
        ),
        "action_accuracy": float(
            np.mean(
                frame[action_column]
                == frame["oracle_action"]
            )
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
        "reset_recall": float(
            np.mean(
                frame.loc[
                    frame["oracle_action"].eq("reset"),
                    action_column,
                ].eq("reset")
            )
        ),
        "false_reset_rate": float(
            np.mean(
                frame.loc[
                    ~frame["oracle_action"].eq("reset"),
                    action_column,
                ].eq("reset")
            )
        ),
    }


def main() -> None:
    for path in [B2_PATH, CERT_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    b2 = pd.read_csv(B2_PATH)
    certificate = pd.read_csv(CERT_PATH)

    required_b2 = {
        "episode_id",
        "calendar_date",
        "oracle_action",
        "predicted_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
    }

    required_certificate = {
        "episode_id",
        "predicted_reset",
        "reset_probability",
    }

    missing_b2 = required_b2 - set(b2.columns)
    missing_certificate = (
        required_certificate - set(certificate.columns)
    )

    if missing_b2:
        raise RuntimeError(
            f"B2 missing columns: {sorted(missing_b2)}"
        )

    if missing_certificate:
        raise RuntimeError(
            "Certificate missing columns: "
            f"{sorted(missing_certificate)}"
        )

    certificate = certificate[
        [
            "episode_id",
            "predicted_reset",
            "reset_probability",
        ]
    ].copy()

    frame = b2.merge(
        certificate,
        on="episode_id",
        how="inner",
        validate="one_to_one",
    )

    if len(frame) != len(b2):
        raise RuntimeError(
            "Episode merge was incomplete: "
            f"{len(frame)} merged / {len(b2)} B2 episodes."
        )

    # Frozen B2 policy: selected in B2 calibration.
    frame["b2_action"] = frame["predicted_action"]

    # Frozen B2.1 certificate: threshold selected in certificate calibration.
    frame["b22_action"] = np.where(
        frame["predicted_reset"].eq(1),
        "reset",
        frame["b2_action"],
    )

    frame = evaluate_policy(
        frame,
        action_column="b2_action",
        prefix="b2",
    )

    frame = evaluate_policy(
        frame,
        action_column="b22_action",
        prefix="b22",
    )

    summaries = pd.DataFrame(
        [
            summary(
                frame,
                action_column="b2_action",
                prefix="b2",
            ),
            summary(
                frame,
                action_column="b22_action",
                prefix="b22",
            ),
        ]
    )

    bootstrap = pd.DataFrame(
        [
            {
                "policy": "b2",
                **day_block_bootstrap(
                    frame,
                    metric="b2_policy_minus_reset",
                    seed=SEED + 1,
                ),
            },
            {
                "policy": "b22",
                **day_block_bootstrap(
                    frame,
                    metric="b22_policy_minus_reset",
                    seed=SEED + 2,
                ),
            },
            {
                "policy": "b2",
                **day_block_bootstrap(
                    frame,
                    metric="b2_policy_regret",
                    seed=SEED + 3,
                ),
            },
            {
                "policy": "b22",
                **day_block_bootstrap(
                    frame,
                    metric="b22_policy_regret",
                    seed=SEED + 4,
                ),
            },
        ]
    )

    regime_rows = []

    for regime, subset in frame.groupby(
        "intended_regime",
        sort=True,
    ):
        for action_column, prefix in [
            ("b2_action", "b2"),
            ("b22_action", "b22"),
        ]:
            regime_rows.append(
                {
                    "regime": regime,
                    "policy": prefix,
                    "n": int(len(subset)),
                    "action_accuracy": float(
                        np.mean(
                            subset[action_column]
                            == subset["oracle_action"]
                        )
                    ),
                    "mean_policy_minus_reset": float(
                        subset[
                            f"{prefix}_policy_minus_reset"
                        ].mean()
                    ),
                    "mean_policy_regret": float(
                        subset[
                            f"{prefix}_policy_regret"
                        ].mean()
                    ),
                    "predicted_reset_fraction": float(
                        np.mean(
                            subset[action_column].eq("reset")
                        )
                    ),
                }
            )

    regime_profile = pd.DataFrame(regime_rows)

    confusion_b2 = pd.crosstab(
        frame["oracle_action"],
        frame["b2_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    confusion_b22 = pd.crosstab(
        frame["oracle_action"],
        frame["b22_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    changed = frame[
        frame["b2_action"] != frame["b22_action"]
    ].copy()

    changed_summary = (
        changed.groupby(
            ["oracle_action", "b2_action", "b22_action"],
            dropna=False,
        )
        .agg(
            n=("episode_id", "size"),
            mean_b2_minus_reset=(
                "b2_policy_minus_reset",
                "mean",
            ),
            mean_b22_minus_reset=(
                "b22_policy_minus_reset",
                "mean",
            ),
            mean_delta=(
                "b22_policy_minus_reset",
                lambda x: float(
                    np.mean(
                        x.to_numpy()
                        - changed.loc[
                            x.index,
                            "b2_policy_minus_reset",
                        ].to_numpy()
                    )
                ),
            ),
            mean_reset_probability=(
                "reset_probability",
                "mean",
            ),
        )
        .reset_index()
    )

    frame.to_csv(
        OUT_DIR / "evaluation_hierarchical_policy.csv",
        index=False,
    )

    summaries.to_csv(
        OUT_DIR / "policy_summary.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUT_DIR / "policy_day_block_bootstrap.csv",
        index=False,
    )

    regime_profile.to_csv(
        OUT_DIR / "regime_profile.csv",
        index=False,
    )

    confusion_b2.to_csv(
        OUT_DIR / "b2_action_confusion.csv"
    )

    confusion_b22.to_csv(
        OUT_DIR / "b22_action_confusion.csv"
    )

    changed_summary.to_csv(
        OUT_DIR / "gate_changed_episode_summary.csv",
        index=False,
    )

    protocol = {
        "policy": (
            "B2.2 hierarchical composition of independently "
            "calibration-frozen B2 action-value policy and "
            "B2.1 unrepairability Reset certificate."
        ),
        "rule": (
            "Reset if B2.1 certificate predicts unrepairable; "
            "otherwise retain B2 selected action."
        ),
        "evaluation_tuning": "none",
        "b2_selection": (
            "Previously frozen B2 calibration selection."
        ),
        "certificate_selection": (
            "Previously frozen B2.1 calibration threshold."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        __import__("json").dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== B2 vs B2.2 POLICY SUMMARY =====")
    print(summaries.round(6).to_string(index=False))

    print("\n===== B2 vs B2.2 DAY-BLOCK BOOTSTRAP =====")
    print(bootstrap.round(6).to_string(index=False))

    print("\n===== B2 ACTION CONFUSION =====")
    print(confusion_b2.to_string())

    print("\n===== B2.2 ACTION CONFUSION =====")
    print(confusion_b22.to_string())

    print("\n===== B2 vs B2.2 REGIME PROFILE =====")
    print(regime_profile.round(6).to_string(index=False))

    print("\n===== EPISODES CHANGED BY RESET CERTIFICATE =====")
    print(changed_summary.round(6).to_string(index=False))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
