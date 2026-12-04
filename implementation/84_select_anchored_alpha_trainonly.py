from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_repair_path_audit_v2"
    / "anchored_alpha_episode_losses.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "anchored_alpha_trainonly_selection_v1"
)

SEED = 20261008
CANDIDATE_ALPHAS = [0.00, 0.25, 0.50, 0.75, 1.00]

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair",
    "novel": "reset",
}

ACTION_ORDER = np.array(
    ["retrieve", "repair", "reset"],
    dtype=object,
)

LOSS_COLUMNS = {
    "retrieve": "loss_retrieve",
    "repair": "loss_repair",
    "reset": "loss_reset",
}


def recompute_oracle(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    losses = output[
        [
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].to_numpy(dtype=np.float64)

    output["fresh_oracle_action"] = ACTION_ORDER[
        np.argmin(losses, axis=1)
    ]

    output["fresh_matches_expected"] = (
        output["fresh_oracle_action"]
        == output["expected_action"]
    ).astype(int)

    expected_loss = np.array(
        [
            row[LOSS_COLUMNS[row["expected_action"]]]
            for _, row in output.iterrows()
        ],
        dtype=np.float64,
    )

    best_alternative = []

    for _, row in output.iterrows():
        expected = row["expected_action"]
        alternatives = [
            row[column]
            for action, column in LOSS_COLUMNS.items()
            if action != expected
        ]
        best_alternative.append(min(alternatives))

    output["expected_action_margin"] = (
        np.asarray(best_alternative, dtype=np.float64)
        - expected_loss
    )

    return output


def assign_internal_split(
    episode_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Deterministic regime-stratified split within the old frozen train set.
    No validation or test episodes are used.
    """
    rng = np.random.default_rng(SEED)
    pieces = []

    for regime, group in episode_metadata.groupby(
        "regime",
        sort=True,
    ):
        ids = group["candidate_id"].to_numpy(dtype=np.int64).copy()
        rng.shuffle(ids)

        n_select = len(ids) // 2

        split_map = pd.DataFrame(
            {
                "candidate_id": ids,
                "internal_partition": (
                    ["selection"] * n_select
                    + ["confirmation"] * (len(ids) - n_select)
                ),
            }
        )

        pieces.append(split_map)

    return pd.concat(pieces, ignore_index=True)


def phase_summary(
    frame: pd.DataFrame,
    alpha: float,
    partition: str,
) -> tuple[dict, pd.DataFrame]:
    subset = frame[
        np.isclose(frame["alpha"], alpha)
        & frame["internal_partition"].eq(partition)
    ].copy()

    if len(subset) == 0:
        raise RuntimeError(
            f"No rows for alpha={alpha}, partition={partition}"
        )

    rows = []

    for regime in EXPECTED_ACTION:
        group = subset[subset["regime"].eq(regime)].copy()

        if len(group) == 0:
            raise RuntimeError(
                f"Missing regime={regime} for alpha={alpha}, "
                f"partition={partition}"
            )

        rows.append(
            {
                "alpha": alpha,
                "partition": partition,
                "regime": regime,
                "n": int(len(group)),
                "expected_action": EXPECTED_ACTION[regime],
                "expected_fraction": float(
                    group["fresh_matches_expected"].mean()
                ),
                "mean_expected_action_margin": float(
                    group["expected_action_margin"].mean()
                ),
                "median_expected_action_margin": float(
                    group["expected_action_margin"].median()
                ),
                "oracle_retrieve_fraction": float(
                    np.mean(
                        group["fresh_oracle_action"].eq("retrieve")
                    )
                ),
                "oracle_repair_fraction": float(
                    np.mean(
                        group["fresh_oracle_action"].eq("repair")
                    )
                ),
                "oracle_reset_fraction": float(
                    np.mean(
                        group["fresh_oracle_action"].eq("reset")
                    )
                ),
            }
        )

    table = pd.DataFrame(rows)

    score = {
        "alpha": alpha,
        "partition": partition,
        "min_expected_fraction": float(
            table["expected_fraction"].min()
        ),
        "mean_expected_fraction": float(
            table["expected_fraction"].mean()
        ),
        "min_mean_expected_margin": float(
            table["mean_expected_action_margin"].min()
        ),
        "mean_expected_action_margin": float(
            table["mean_expected_action_margin"].mean()
        ),
    }

    return score, table


def static_regret_summary(
    frame: pd.DataFrame,
    alpha: float,
    partition: str,
) -> pd.DataFrame:
    subset = frame[
        np.isclose(frame["alpha"], alpha)
        & frame["internal_partition"].eq(partition)
    ].copy()

    losses = subset[
        [
            "loss_retrieve",
            "loss_repair",
            "loss_reset",
        ]
    ].to_numpy(dtype=np.float64)

    oracle = np.min(losses, axis=1)

    rows = []

    for action, column in LOSS_COLUMNS.items():
        regret = subset[column].to_numpy(dtype=np.float64) - oracle

        rows.append(
            {
                "alpha": alpha,
                "partition": partition,
                "policy": f"always_{action}",
                "mean_regret": float(regret.mean()),
                "median_regret": float(np.median(regret)),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing input: {INPUT_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(INPUT_PATH)

    required = [
        "candidate_id",
        "split",
        "regime",
        "alpha",
        "expected_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
    ]

    missing = [column for column in required if column not in raw.columns]

    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")

    # Absolute protocol rule: validation and test are discarded here.
    train = raw[raw["split"].eq("train")].copy()

    if len(train) == 0:
        raise RuntimeError("No frozen-train rows found.")

    observed_alphas = sorted(
        train["alpha"].drop_duplicates().astype(float).tolist()
    )

    if not np.allclose(
        observed_alphas,
        CANDIDATE_ALPHAS,
        atol=1e-12,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Candidate alpha grid differs from frozen protocol. "
            f"observed={observed_alphas}, "
            f"expected={CANDIDATE_ALPHAS}"
        )

    # One metadata row per original frozen train episode.
    episode_metadata = (
        train[
            [
                "candidate_id",
                "regime",
                "expected_action",
            ]
        ]
        .drop_duplicates()
        .sort_values("candidate_id")
        .reset_index(drop=True)
    )

    expected_n = 2700

    if len(episode_metadata) != expected_n:
        raise RuntimeError(
            "Unexpected frozen-train episode count: "
            f"{len(episode_metadata)} != {expected_n}"
        )

    if episode_metadata["candidate_id"].duplicated().any():
        raise RuntimeError("candidate_id is not unique in metadata.")

    for regime, expected_action in EXPECTED_ACTION.items():
        actual = episode_metadata.loc[
            episode_metadata["regime"].eq(regime),
            "expected_action",
        ].drop_duplicates().tolist()

        if actual != [expected_action]:
            raise RuntimeError(
                f"Expected-action mismatch for {regime}: {actual}"
            )

    internal_split = assign_internal_split(episode_metadata)

    train = train.merge(
        internal_split,
        on="candidate_id",
        how="inner",
        validate="many_to_one",
    )

    if len(train) != len(raw[raw["split"].eq("train")]):
        raise RuntimeError("Internal split merge changed row count.")

    train = recompute_oracle(train)

    stored_action_ok = (
        train["oracle_action"].to_numpy(dtype=object)
        == train["fresh_oracle_action"].to_numpy(dtype=object)
    ).all()

    if not stored_action_ok:
        raise RuntimeError(
            "Stored oracle action does not equal fresh argmin."
        )

    print("\n===== TRAIN-ONLY ANCHORED ALPHA SELECTION =====")
    print("Validation usage: none")
    print("Frozen test usage: none")
    print(f"Selection seed: {SEED}")
    print(f"Candidate grid: {CANDIDATE_ALPHAS}")

    print("\n===== INTERNAL PARTITION COUNTS =====")
    print(
        train[
            [
                "candidate_id",
                "regime",
                "internal_partition",
            ]
        ]
        .drop_duplicates()
        .groupby(
            ["internal_partition", "regime"],
            sort=True,
        )
        .size()
        .rename("n")
        .reset_index()
        .to_string(index=False)
    )

    selection_scores = []
    selection_tables = []
    confirmation_tables = []

    for alpha in CANDIDATE_ALPHAS:
        score, table = phase_summary(
            frame=train,
            alpha=alpha,
            partition="selection",
        )

        selection_scores.append(score)
        selection_tables.append(table)

        _, confirmation_table = phase_summary(
            frame=train,
            alpha=alpha,
            partition="confirmation",
        )

        confirmation_tables.append(confirmation_table)

    selection_scores = pd.DataFrame(selection_scores)
    selection_table = pd.concat(
        selection_tables,
        ignore_index=True,
    )

    confirmation_table = pd.concat(
        confirmation_tables,
        ignore_index=True,
    )

    # Predeclared lexicographic selection:
    # 1. strongest worst-regime phase recovery;
    # 2. strongest average phase recovery;
    # 3. largest weakest-regime expected-action margin;
    # 4. smallest alpha as conservative final tie-break.
    ranked = selection_scores.sort_values(
        [
            "min_expected_fraction",
            "mean_expected_fraction",
            "min_mean_expected_margin",
            "alpha",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    selected_alpha = float(ranked.iloc[0]["alpha"])

    selected_confirmation = confirmation_table[
        np.isclose(
            confirmation_table["alpha"],
            selected_alpha,
        )
    ].copy()

    selected_selection = selection_table[
        np.isclose(
            selection_table["alpha"],
            selected_alpha,
        )
    ].copy()

    static_confirmation = static_regret_summary(
        frame=train,
        alpha=selected_alpha,
        partition="confirmation",
    )

    phase_margin_check = float(
        selected_confirmation["min"]()
        if False
        else selected_confirmation[
            "mean_expected_action_margin"
        ].min()
    )

    protocol = {
        "scope": (
            "Frozen train split only. No validation or frozen test "
            "rows are included in selection or confirmation."
        ),
        "candidate_alphas": CANDIDATE_ALPHAS,
        "internal_split": {
            "seed": SEED,
            "method": (
                "deterministic 50/50 candidate_id shuffle within "
                "each regime"
            ),
        },
        "selection_rule": [
            "maximize minimum expected-action fraction across regimes",
            "maximize mean expected-action fraction across regimes",
            "maximize minimum regime mean expected-action margin",
            "choose smaller alpha under complete tie",
        ],
        "selected_alpha": selected_alpha,
        "selection_partition": "selection",
        "internal_confirmation_partition": "confirmation",
        "selection_note": (
            "The prior external validation alpha analysis remains "
            "exploratory and is not used here."
        ),
    }

    selection_scores.to_csv(
        OUT_DIR / "selection_alpha_scores.csv",
        index=False,
    )

    selection_table.to_csv(
        OUT_DIR / "selection_regime_geometry.csv",
        index=False,
    )

    confirmation_table.to_csv(
        OUT_DIR / "confirmation_regime_geometry.csv",
        index=False,
    )

    static_confirmation.to_csv(
        OUT_DIR / "selected_alpha_confirmation_static_regret.csv",
        index=False,
    )

    internal_split.to_csv(
        OUT_DIR / "internal_train_episode_partition.csv",
        index=False,
    )

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== SELECTION SCOREBOARD =====")
    print(ranked.to_string(index=False))

    print("\n===== SELECTED ALPHA =====")
    print(
        f"alpha_dagger={selected_alpha:.2f} "
        "(selected using internal frozen-train selection only)"
    )

    print("\n===== SELECTED-ALPHA SELECTION GEOMETRY =====")
    print(
        selected_selection.sort_values("regime").to_string(
            index=False
        )
    )

    print("\n===== SELECTED-ALPHA INTERNAL CONFIRMATION =====")
    print(
        selected_confirmation.sort_values("regime").to_string(
            index=False
        )
    )

    print("\n===== SELECTED-ALPHA CONFIRMATION STATIC REGRET =====")
    print(
        static_confirmation.sort_values(
            ["mean_regret", "policy"]
        ).to_string(index=False)
    )

    print("\n===== FREEZE RULE =====")
    print(
        "alpha_dagger is now frozen for the anchored branch family. "
        "Do not retune it using validation or test."
    )
    print(
        "Next evaluation may use the previously explored validation "
        "only as descriptive evidence; final confirmation remains "
        "the untouched frozen test."
    )

    print(
        "\n[OK] Scores: "
        f"{OUT_DIR / 'selection_alpha_scores.csv'}"
    )
    print(
        "[OK] Selection geometry: "
        f"{OUT_DIR / 'selection_regime_geometry.csv'}"
    )
    print(
        "[OK] Confirmation geometry: "
        f"{OUT_DIR / 'confirmation_regime_geometry.csv'}"
    )
    print(
        "[OK] Protocol: "
        f"{OUT_DIR / 'protocol.json'}"
    )


if __name__ == "__main__":
    main()
