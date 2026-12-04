from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODULE_PATH = (
    ROOT
    / "implementation"
    / "122_eeg_sr4_operator_rpz_feasibility.py"
)

CANDIDATE_PATH = (
    ROOT
    / "results"
    / "eeg_a_trainonly_memory_candidates_v1"
    / "eeg_a_trainonly_candidates.csv"
)

OUT_DIR = (
    ROOT
    / "results"
    / "eeg_sr4_information_symmetry_audit_v1"
)

SEED = 20270218
ACTIONS = ["retrieve", "repair", "reset"]


def load_sr4_module():
    spec = importlib.util.spec_from_file_location(
        "eeg_sr4_module",
        MODULE_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load SR4 module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(OUT_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    module = load_sr4_module()
    candidates = pd.read_csv(CANDIDATE_PATH)

    cache: dict[tuple[str, str], dict] = {}
    rows = []

    for regime_index, regime in enumerate(ACTIONS):
        for candidate_index, (_, row) in enumerate(
            candidates.iterrows()
        ):
            key = (
                str(row["patient"]),
                str(row["recording"]),
            )

            if key not in cache:
                cache[key] = module.load_recording(*key)

            rng = np.random.default_rng(
                SEED
                + 1000003 * regime_index
                + 1009 * candidate_index
            )

            item = module.build_episode(
                intended_regime=regime,
                row=row,
                record=cache[key],
                rng=rng,
            )

            item["raw_draw_index"] = 0
            item["accepted_under_sr4_rule"] = bool(
                item["oracle_action"] == regime
                and item["oracle_margin"]
                >= module.MIN_ORACLE_MARGIN
            )

            rows.append(item)

    frame = pd.DataFrame(rows)

    frame["retrieve_minus_reset"] = (
        frame["loss_retrieve"]
        - frame["loss_reset"]
    )

    frame["repair_minus_reset"] = (
        frame["loss_repair"]
        - frame["loss_reset"]
    )

    frame["best_nonreset_minus_reset"] = np.minimum(
        frame["retrieve_minus_reset"],
        frame["repair_minus_reset"],
    )

    oracle_table = pd.crosstab(
        frame["intended_regime"],
        frame["oracle_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    summary = (
        frame.groupby(
            "intended_regime",
            dropna=False,
        )
        .agg(
            n=("chunk_id", "size"),
            accepted_fraction=(
                "accepted_under_sr4_rule",
                "mean",
            ),
            retrieve_oracle_fraction=(
                "oracle_action",
                lambda value: float(
                    np.mean(value == "retrieve")
                ),
            ),
            repair_oracle_fraction=(
                "oracle_action",
                lambda value: float(
                    np.mean(value == "repair")
                ),
            ),
            reset_oracle_fraction=(
                "oracle_action",
                lambda value: float(
                    np.mean(value == "reset")
                ),
            ),
            mean_margin=("oracle_margin", "mean"),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
            mean_operator_error_retrieve=(
                "operator_error_retrieve_fro",
                "mean",
            ),
            mean_operator_error_repair=(
                "operator_error_repair_fro",
                "mean",
            ),
            mean_operator_error_reset=(
                "operator_error_reset_fro",
                "mean",
            ),
            mean_state_offset_retrieve=(
                "state_offset_retrieve_fro",
                "mean",
            ),
            mean_state_offset_repair=(
                "state_offset_repair_fro",
                "mean",
            ),
            mean_state_offset_reset=(
                "state_offset_reset_fro",
                "mean",
            ),
            mean_retrieve_minus_reset=(
                "retrieve_minus_reset",
                "mean",
            ),
            mean_repair_minus_reset=(
                "repair_minus_reset",
                "mean",
            ),
            mean_best_nonreset_minus_reset=(
                "best_nonreset_minus_reset",
                "mean",
            ),
        )
        .reset_index()
    )

    operator_rank = (
        frame[
            [
                "intended_regime",
                "operator_error_retrieve_fro",
                "operator_error_repair_fro",
                "operator_error_reset_fro",
            ]
        ]
        .melt(
            id_vars="intended_regime",
            var_name="path",
            value_name="operator_error",
        )
        .groupby(
            ["intended_regime", "path"],
            dropna=False,
        )
        .agg(
            mean_operator_error=("operator_error", "mean"),
            median_operator_error=("operator_error", "median"),
        )
        .reset_index()
    )

    state_rank = (
        frame[
            [
                "intended_regime",
                "state_offset_retrieve_fro",
                "state_offset_repair_fro",
                "state_offset_reset_fro",
            ]
        ]
        .melt(
            id_vars="intended_regime",
            var_name="path",
            value_name="state_offset",
        )
        .groupby(
            ["intended_regime", "path"],
            dropna=False,
        )
        .agg(
            mean_state_offset=("state_offset", "mean"),
            median_state_offset=("state_offset", "median"),
        )
        .reset_index()
    )

    frame.to_csv(
        OUT_DIR / "sr4_raw_draws_all_regimes.csv",
        index=False,
    )

    oracle_table.to_csv(
        OUT_DIR / "sr4_raw_intended_vs_oracle.csv"
    )

    summary.to_csv(
        OUT_DIR / "sr4_information_symmetry_summary.csv",
        index=False,
    )

    operator_rank.to_csv(
        OUT_DIR / "sr4_operator_error_by_path.csv",
        index=False,
    )

    state_rank.to_csv(
        OUT_DIR / "sr4_state_offset_by_path.csv",
        index=False,
    )

    print("\n===== EEG-SR4 RAW INTENDED vs ORACLE =====")
    print(oracle_table.to_string())

    print("\n===== EEG-SR4 INFORMATION-SYMMETRY SUMMARY =====")
    print(summary.round(6).to_string(index=False))

    print("\n===== EEG-SR4 OPERATOR ERROR BY PATH =====")
    print(operator_rank.round(6).to_string(index=False))

    print("\n===== EEG-SR4 STATE OFFSET BY PATH =====")
    print(state_rank.round(6).to_string(index=False))

    print(
        "\n[OK] Raw-draw forensic audit written to: "
        f"{OUT_DIR}"
    )


if __name__ == "__main__":
    main()
