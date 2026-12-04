from __future__ import annotations

import importlib.util
import json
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
    / "eeg_sr4_mechanism_calibration_sweep_v1"
)

# Strictly train-only patient-disjoint feasibility protocol.
CALIBRATION_PATIENTS = ["chb01", "chb03", "chb05"]
HELDOUT_PATIENTS = ["chb08", "chb10"]

LATENT_SCALE_GRID = [0.45, 0.70, 0.95]
BACKGROUND_WEIGHT_GRID = [0.05, 0.10, 0.20]

SEED = 20270224
ACTIONS = ["retrieve", "repair", "reset"]


def load_module():
    spec = importlib.util.spec_from_file_location(
        "eeg_sr4_module",
        MODULE_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load SR4 module.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def evaluate_split(
    module,
    candidates: pd.DataFrame,
    split_name: str,
    latent_scale: float,
    background_weight: float,
    seed_offset: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    module.LATENT_SCALE = float(latent_scale)
    module.BACKGROUND_WEIGHT = float(background_weight)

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
                + seed_offset
                + 1000003 * regime_index
                + 1009 * candidate_index
            )

            item = module.build_episode(
                intended_regime=regime,
                row=row,
                record=cache[key],
                rng=rng,
            )

            item["split"] = split_name
            item["latent_scale"] = latent_scale
            item["background_weight"] = background_weight
            item["oracle_matches_intended"] = bool(
                item["oracle_action"] == regime
            )

            rows.append(item)

    frame = pd.DataFrame(rows)

    summary = (
        frame.groupby("intended_regime", dropna=False)
        .agg(
            n=("chunk_id", "size"),
            intended_alignment=(
                "oracle_matches_intended",
                "mean",
            ),
            median_margin=("oracle_margin", "median"),
            mean_margin=("oracle_margin", "mean"),
            retrieve_oracle_fraction=(
                "oracle_action",
                lambda x: float(np.mean(x == "retrieve")),
            ),
            repair_oracle_fraction=(
                "oracle_action",
                lambda x: float(np.mean(x == "repair")),
            ),
            reset_oracle_fraction=(
                "oracle_action",
                lambda x: float(np.mean(x == "reset")),
            ),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair=("loss_repair", "mean"),
            mean_loss_reset=("loss_reset", "mean"),
        )
        .reset_index()
    )

    summary["split"] = split_name
    summary["latent_scale"] = latent_scale
    summary["background_weight"] = background_weight

    return frame, summary


def score_configuration(
    summary: pd.DataFrame,
) -> dict:
    alignment = summary["intended_alignment"].to_numpy(
        dtype=np.float64
    )

    median_margin = summary["median_margin"].to_numpy(
        dtype=np.float64
    )

    mean_margin = summary["mean_margin"].to_numpy(
        dtype=np.float64
    )

    return {
        "min_intended_alignment": float(alignment.min()),
        "mean_intended_alignment": float(alignment.mean()),
        "min_median_margin": float(median_margin.min()),
        "mean_median_margin": float(median_margin.mean()),
        "min_mean_margin": float(mean_margin.min()),
        "mean_mean_margin": float(mean_margin.mean()),
    }


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(OUT_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    module = load_module()
    candidates = pd.read_csv(CANDIDATE_PATH)

    calibration = candidates[
        candidates["patient"].isin(CALIBRATION_PATIENTS)
    ].copy()

    heldout = candidates[
        candidates["patient"].isin(HELDOUT_PATIENTS)
    ].copy()

    if len(calibration) == 0 or len(heldout) == 0:
        raise RuntimeError(
            "Patient-disjoint train-only split is empty."
        )

    grid_rows = []
    calibration_episode_rows = []

    grid_index = 0

    for latent_scale in LATENT_SCALE_GRID:
        for background_weight in BACKGROUND_WEIGHT_GRID:
            frame, summary = evaluate_split(
                module=module,
                candidates=calibration,
                split_name="calibration_patients",
                latent_scale=latent_scale,
                background_weight=background_weight,
                seed_offset=100000 * grid_index,
            )

            metrics = score_configuration(summary)

            row = {
                "latent_scale": latent_scale,
                "background_weight": background_weight,
                "n_calibration_chunks": int(len(calibration)),
                **metrics,
            }

            grid_rows.append(row)
            calibration_episode_rows.append(frame)

            grid_index += 1

    grid = pd.DataFrame(grid_rows)

    # Lexicographic selection:
    # 1) maximize weakest intended-regime alignment;
    # 2) maximize weakest median action margin;
    # 3) maximize mean alignment;
    # 4) prefer lower latent intervention strength on ties.
    grid = grid.sort_values(
        by=[
            "min_intended_alignment",
            "min_median_margin",
            "mean_intended_alignment",
            "latent_scale",
            "background_weight",
        ],
        ascending=[
            False,
            False,
            False,
            True,
            False,
        ],
    ).reset_index(drop=True)

    grid["selected"] = False
    grid.loc[0, "selected"] = True

    selected = grid.iloc[0].to_dict()

    selected_latent = float(selected["latent_scale"])
    selected_background = float(selected["background_weight"])

    heldout_frame, heldout_summary = evaluate_split(
        module=module,
        candidates=heldout,
        split_name="heldout_train_only_patients",
        latent_scale=selected_latent,
        background_weight=selected_background,
        seed_offset=9000000,
    )

    heldout_score = score_configuration(heldout_summary)

    heldout_oracle_table = pd.crosstab(
        heldout_frame["intended_regime"],
        heldout_frame["oracle_action"],
    ).reindex(
        index=ACTIONS,
        columns=ACTIONS,
        fill_value=0,
    )

    calibration_grid_episodes = pd.concat(
        calibration_episode_rows,
        ignore_index=True,
    )

    decision = {
        "selection_scope": (
            "train-only calibration patients "
            f"{CALIBRATION_PATIENTS}"
        ),
        "heldout_scope": (
            "patient-disjoint train-only feasibility patients "
            f"{HELDOUT_PATIENTS}"
        ),
        "selected_latent_scale": selected_latent,
        "selected_background_weight": selected_background,
        "calibration_score": {
            key: float(value)
            for key, value in selected.items()
            if key.startswith("min_")
            or key.startswith("mean_")
        },
        "heldout_score": heldout_score,
        "heldout_candidate_mechanism_admissible": bool(
            heldout_score["min_intended_alignment"] >= 0.60
            and heldout_score["min_median_margin"] >= 0.002
        ),
        "interpretation": (
            "This is generator calibration only. It does not train "
            "a policy and does not use EEG validation/test data."
        ),
    }

    grid.to_csv(
        OUT_DIR / "mechanism_calibration_grid.csv",
        index=False,
    )

    calibration_grid_episodes.to_csv(
        OUT_DIR / "calibration_grid_raw_episodes.csv",
        index=False,
    )

    heldout_frame.to_csv(
        OUT_DIR / "heldout_train_only_raw_episodes.csv",
        index=False,
    )

    heldout_summary.to_csv(
        OUT_DIR / "heldout_train_only_summary.csv",
        index=False,
    )

    heldout_oracle_table.to_csv(
        OUT_DIR / "heldout_train_only_intended_vs_oracle.csv"
    )

    (
        OUT_DIR / "decision.json"
    ).write_text(
        json.dumps(decision, indent=2),
        encoding="utf-8",
    )

    print("\n===== EEG-SR4 CALIBRATION GRID =====")
    print(
        grid[
            [
                "latent_scale",
                "background_weight",
                "min_intended_alignment",
                "mean_intended_alignment",
                "min_median_margin",
                "mean_median_margin",
                "selected",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== EEG-SR4 HELD-OUT TRAIN-ONLY SUMMARY =====")
    print(
        heldout_summary
        .round(6)
        .to_string(index=False)
    )

    print("\n===== EEG-SR4 HELD-OUT TRAIN-ONLY INTENDED vs ORACLE =====")
    print(heldout_oracle_table.to_string())

    print("\n===== EEG-SR4 CALIBRATION DECISION =====")
    print(json.dumps(decision, indent=2))

    print(f"\n[OK] Results written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
