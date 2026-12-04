from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DIAGNOSTIC_SCRIPT = (
    ROOT
    / "implementation"
    / "62_diagnose_masked_lowrank_repair_v2.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "masked_repair_anchor_robustness"
)

SEED = 20260728
N_EPISODES_PER_REGIME = 120

# Frozen discovery anchor from script 62.
ANCHOR = {
    "name": "anchor",
    "n_local": 48,
    "observation_probability": 0.45,
    "noise_std": 0.18,
    "delta_norm": 0.55,
    "repair_rank": 1,
}

# Direct one-coordinate neighbors around the discovery anchor.
# The final entry is deliberately a residual-complexity stress test,
# not a direct numerical neighbor.
CONFIGURATIONS = [
    ANCHOR,
    {
        **ANCHOR,
        "name": "n_local_minus",
        "n_local": 36,
    },
    {
        **ANCHOR,
        "name": "n_local_plus",
        "n_local": 60,
    },
    {
        **ANCHOR,
        "name": "obs_minus",
        "observation_probability": 0.35,
    },
    {
        **ANCHOR,
        "name": "obs_plus",
        "observation_probability": 0.55,
    },
    {
        **ANCHOR,
        "name": "noise_minus",
        "noise_std": 0.14,
    },
    {
        **ANCHOR,
        "name": "noise_plus",
        "noise_std": 0.22,
    },
    {
        **ANCHOR,
        "name": "delta_minus",
        "delta_norm": 0.45,
    },
    {
        **ANCHOR,
        "name": "delta_plus",
        "delta_norm": 0.65,
    },
    {
        **ANCHOR,
        "name": "rank2_stress",
        "repair_rank": 2,
    },
]

ACTIONS = [
    "retrieve",
    "repair_masked",
    "reset",
]

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair_masked",
    "novel": "reset",
}


def load_module():
    if not DIAGNOSTIC_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing diagnostic script: {DIAGNOSTIC_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "masked_repair_diagnostic",
        DIAGNOSTIC_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load masked repair module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def add_oracle_fields(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    loss_columns = {
        "retrieve": "loss_retrieve",
        "repair_masked": "loss_repair_masked",
        "reset": "loss_reset",
    }

    loss_matrix = output[
        [
            loss_columns[action]
            for action in ACTIONS
        ]
    ].to_numpy()

    output["masked_oracle_action"] = np.array(
        ACTIONS,
        dtype=object,
    )[np.argmin(loss_matrix, axis=1)]

    output["masked_oracle_loss"] = np.min(
        loss_matrix,
        axis=1,
    )

    for action, column in loss_columns.items():
        output[f"always_{action}_regret"] = (
            output[column] - output["masked_oracle_loss"]
        )

    output["expected_action"] = output["regime"].map(
        EXPECTED_ACTION
    )

    output["expected_action_match"] = (
        output["masked_oracle_action"]
        == output["expected_action"]
    ).astype(int)

    return output


def summarize_regimes(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for config_name, config_frame in frame.groupby(
        "config_name",
        sort=False,
    ):
        for regime, regime_frame in config_frame.groupby(
            "regime",
            sort=False,
        ):
            row = {
                "config_name": config_name,
                "regime": regime,
                "n_episodes": int(len(regime_frame)),
                "expected_action_fraction": float(
                    regime_frame["expected_action_match"].mean()
                ),
            }

            for action in ACTIONS:
                row[f"oracle_fraction_{action}"] = float(
                    regime_frame["masked_oracle_action"]
                    .eq(action)
                    .mean()
                )
                row[f"mean_loss_{action}"] = float(
                    regime_frame[f"loss_{action}"].mean()
                )

            row["mean_oracle_margin"] = float(
                (
                    regime_frame[
                        [
                            "loss_retrieve",
                            "loss_repair_masked",
                            "loss_reset",
                        ]
                    ]
                    .apply(
                        lambda row: (
                            np.sort(row.to_numpy())[1]
                            - np.sort(row.to_numpy())[0]
                        ),
                        axis=1,
                    )
                    .mean()
                )
            )

            rows.append(row)

    return pd.DataFrame(rows)


def summarize_configurations(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for config_name, config_frame in frame.groupby(
        "config_name",
        sort=False,
    ):
        metadata = config_frame.iloc[0]

        by_regime = {
            regime: subset
            for regime, subset in config_frame.groupby("regime")
        }

        row = {
            "config_name": config_name,
            "n_local": int(metadata["n_local"]),
            "observation_probability": float(
                metadata["observation_probability"]
            ),
            "noise_std": float(metadata["noise_std"]),
            "delta_norm": float(metadata["delta_norm"]),
            "repair_rank": int(metadata["repair_rank"]),
            "recurrent_expected_fraction": float(
                by_regime["recurrent"][
                    "expected_action_match"
                ].mean()
            ),
            "repairable_expected_fraction": float(
                by_regime["repairable"][
                    "expected_action_match"
                ].mean()
            ),
            "novel_expected_fraction": float(
                by_regime["novel"][
                    "expected_action_match"
                ].mean()
            ),
            "always_retrieve_regret": float(
                config_frame["always_retrieve_regret"].mean()
            ),
            "always_repair_regret": float(
                config_frame["always_repair_masked_regret"].mean()
            ),
            "always_reset_regret": float(
                config_frame["always_reset_regret"].mean()
            ),
            "mean_oracle_margin": float(
                (
                    config_frame[
                        [
                            "loss_retrieve",
                            "loss_repair_masked",
                            "loss_reset",
                        ]
                    ]
                    .apply(
                        lambda row: (
                            np.sort(row.to_numpy())[1]
                            - np.sort(row.to_numpy())[0]
                        ),
                        axis=1,
                    )
                    .mean()
                )
            ),
        }

        row["minimum_expected_fraction"] = min(
            row["recurrent_expected_fraction"],
            row["repairable_expected_fraction"],
            row["novel_expected_fraction"],
        )

        row["passes_action_stability"] = bool(
            row["minimum_expected_fraction"] >= 0.85
        )

        row["passes_all_actions_nontrivial"] = bool(
            min(
                row["always_retrieve_regret"],
                row["always_repair_regret"],
                row["always_reset_regret"],
            )
            >= 0.015
        )

        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    module = load_module()
    source_module = module.load_source_module()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    rows = []
    episode_id = 0

    print("\n===== MASKED REPAIR ANCHOR ROBUSTNESS AUDIT =====")
    print(
        "This is a local robustness check around the v2 discovery "
        "anchor. It does not alter v1 and does not use any test split."
    )

    for config in CONFIGURATIONS:
        for regime in [
            "recurrent",
            "repairable",
            "novel",
        ]:
            for _ in range(N_EPISODES_PER_REGIME):
                row = module.evaluate_episode(
                    module=source_module,
                    rng=rng,
                    regime=regime,
                    config=config,
                    episode_id=episode_id,
                )

                rows.append(row)
                episode_id += 1

        print(
            "[OK] completed "
            f"{config['name']}: "
            f"n_local={config['n_local']}, "
            f"obs={config['observation_probability']:.2f}, "
            f"noise={config['noise_std']:.2f}, "
            f"delta={config['delta_norm']:.2f}, "
            f"rank={config['repair_rank']}"
        )

    frame = add_oracle_fields(pd.DataFrame(rows))

    regime_summary = summarize_regimes(frame)
    config_summary = summarize_configurations(frame)

    frame.to_csv(
        OUT_DIR / "episode_level_anchor_robustness.csv",
        index=False,
    )

    regime_summary.to_csv(
        OUT_DIR / "regime_level_anchor_robustness.csv",
        index=False,
    )

    config_summary.to_csv(
        OUT_DIR / "configuration_level_anchor_robustness.csv",
        index=False,
    )

    ranked = config_summary.sort_values(
        [
            "passes_action_stability",
            "passes_all_actions_nontrivial",
            "minimum_expected_fraction",
            "always_reset_regret",
            "mean_oracle_margin",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            False,
        ],
    )

    ranked.to_csv(
        OUT_DIR / "ranked_anchor_neighbors.csv",
        index=False,
    )

    print("\n===== CONFIGURATION-LEVEL SUMMARY =====")
    print(
        ranked[
            [
                "config_name",
                "n_local",
                "observation_probability",
                "noise_std",
                "delta_norm",
                "repair_rank",
                "recurrent_expected_fraction",
                "repairable_expected_fraction",
                "novel_expected_fraction",
                "minimum_expected_fraction",
                "always_retrieve_regret",
                "always_repair_regret",
                "always_reset_regret",
                "mean_oracle_margin",
                "passes_action_stability",
                "passes_all_actions_nontrivial",
            ]
        ].to_string(index=False)
    )

    print("\n===== REPAIRABLE-REGIME DETAIL =====")
    print(
        regime_summary[
            regime_summary["regime"].eq("repairable")
        ][
            [
                "config_name",
                "expected_action_fraction",
                "oracle_fraction_retrieve",
                "oracle_fraction_repair_masked",
                "oracle_fraction_reset",
                "mean_loss_retrieve",
                "mean_loss_repair_masked",
                "mean_loss_reset",
                "mean_oracle_margin",
            ]
        ]
        .sort_values("expected_action_fraction", ascending=False)
        .to_string(index=False)
    )

    anchor = config_summary[
        config_summary["config_name"].eq("anchor")
    ].iloc[0]

    direct_neighbor_names = [
        "n_local_minus",
        "n_local_plus",
        "obs_minus",
        "obs_plus",
        "noise_minus",
        "noise_plus",
        "delta_minus",
        "delta_plus",
    ]

    neighbors = config_summary[
        config_summary["config_name"].isin(
            direct_neighbor_names
        )
    ]

    print("\n===== DIRECT-NEIGHBOR ROBUSTNESS =====")
    print(
        f"Anchor min expected-action fraction: "
        f"{anchor['minimum_expected_fraction']:.3f}"
    )
    print(
        "Direct neighbors passing action stability: "
        f"{int(neighbors['passes_action_stability'].sum())}"
        f"/{len(neighbors)}"
    )
    print(
        "Direct-neighbor mean repairable expected fraction: "
        f"{neighbors['repairable_expected_fraction'].mean():.3f}"
    )

    print(
        "\n===== DECISION RULE ====="
        "\n- If the anchor and most direct neighbors pass, freeze "
        "the masked-repair world and move to matched-drift calibration."
        "\n- If only the anchor passes, widen or redesign the "
        "information regime before treating it as a general finding."
        "\n- Rank-2 is a boundary stress test, not required to pass."
    )

    print(
        "\n[OK] Episode results: "
        f"{OUT_DIR / 'episode_level_anchor_robustness.csv'}"
    )
    print(
        "[OK] Regime summary: "
        f"{OUT_DIR / 'regime_level_anchor_robustness.csv'}"
    )
    print(
        "[OK] Config summary: "
        f"{OUT_DIR / 'configuration_level_anchor_robustness.csv'}"
    )
    print(
        "[OK] Ranked configurations: "
        f"{OUT_DIR / 'ranked_anchor_neighbors.csv'}"
    )


if __name__ == "__main__":
    main()
