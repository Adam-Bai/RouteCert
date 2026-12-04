from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "64_calibrate_masked_repair_v2_matched_drift.py"
)

CALIBRATION_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "matched_drift_calibration"
)

RECOMMENDATION_PATH = (
    CALIBRATION_DIR
    / "recommended_candidate.json"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
)

GENERATION_SEED = 20260730
SPLIT_SEED = 20260731

N_ACCEPTED_PER_REGIME = 1800
MAX_ATTEMPTS_PER_REGIME = 30000

REPLAY_AUDIT_PER_REGIME = 25
ATOL = 1e-10
RTOL = 1e-10

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair_masked",
    "novel": "reset",
}

SPLIT_FRACTIONS = {
    "train": 0.50,
    "val": 0.25,
    "test": 0.25,
}


def load_calibration_module():
    if not CALIBRATION_SCRIPT.exists():
        raise FileNotFoundError(
            f"Missing calibration script: {CALIBRATION_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "masked_repair_v2_calibration",
        CALIBRATION_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load v2 calibration module."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_frozen_configuration() -> tuple[dict, float, float, float]:
    if not RECOMMENDATION_PATH.exists():
        raise FileNotFoundError(
            f"Missing recommendation: {RECOMMENDATION_PATH}"
        )

    metadata = json.loads(
        RECOMMENDATION_PATH.read_text(encoding="utf-8")
    )

    anchor = metadata["development_anchor"]
    selected = metadata["recommended_candidate"]

    novel_mix = float(selected["novel_mix"])

    summary_path = (
        CALIBRATION_DIR
        / f"regime_summary_mix_{novel_mix:.2f}.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing selected calibration summary: {summary_path}"
        )

    summary = pd.read_csv(summary_path)

    lower = float(summary["raw_drift_q10"].max())
    upper = float(summary["raw_drift_q90"].min())

    if lower >= upper:
        raise RuntimeError(
            f"Frozen common drift interval is empty: "
            f"[{lower:.6f}, {upper:.6f}]"
        )

    return anchor, novel_mix, lower, upper


def add_static_policy_regrets(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    for action, loss_column in [
        ("retrieve", "loss_retrieve"),
        ("repair_masked", "loss_repair_masked"),
        ("reset", "loss_reset"),
    ]:
        output[f"always_{action}_regret"] = (
            output[loss_column] - output["oracle_loss"]
        )

    return output


def assign_splits(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    pieces = []

    for regime, group in frame.groupby(
        "regime",
        sort=True,
    ):
        shuffled = group.sample(
            frac=1.0,
            random_state=int(
                rng.integers(0, 2**31 - 1)
            ),
        ).reset_index(drop=True)

        n_total = len(shuffled)
        n_train = int(
            round(SPLIT_FRACTIONS["train"] * n_total)
        )
        n_val = int(
            round(SPLIT_FRACTIONS["val"] * n_total)
        )
        n_test = n_total - n_train - n_val

        if min(n_train, n_val, n_test) <= 0:
            raise RuntimeError(
                f"Invalid split allocation for {regime}: "
                f"{n_train}, {n_val}, {n_test}"
            )

        shuffled["split"] = (
            ["train"] * n_train
            + ["val"] * n_val
            + ["test"] * n_test
        )

        pieces.append(shuffled)

    return pd.concat(pieces, ignore_index=True)


def compare_replay_rows(
    original: pd.DataFrame,
    replayed: pd.DataFrame,
) -> pd.DataFrame:
    key = "candidate_id"

    merged = original.merge(
        replayed,
        on=key,
        suffixes=("_frozen", "_replay"),
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(original):
        raise RuntimeError(
            "Replay audit merge lost rows. "
            f"original={len(original)}, merged={len(merged)}"
        )

    audited_columns = [
        "oracle_matches_expected",
        "loss_retrieve",
        "loss_repair_masked",
        "loss_reset",
        "oracle_loss",
        "oracle_margin",
        "truth_apparent_raw_drift",
        "truth_transport_residual_norm",
        "truth_transport_defect",
        "obs_transport_defect",
        "obs_naive_residual_norm",
        "obs_mean_row_observations",
        "masked_repair_delta_norm",
    ]

    rows = []

    for column in audited_columns:
        left = merged[f"{column}_frozen"].to_numpy(
            dtype=np.float64
        )
        right = merged[f"{column}_replay"].to_numpy(
            dtype=np.float64
        )

        absolute_difference = np.abs(left - right)

        rows.append(
            {
                "column": column,
                "max_abs_difference": float(
                    np.max(absolute_difference)
                ),
                "mean_abs_difference": float(
                    np.mean(absolute_difference)
                ),
                "allclose": bool(
                    np.allclose(
                        left,
                        right,
                        atol=ATOL,
                        rtol=RTOL,
                    )
                ),
            }
        )

    for column in [
        "regime",
        "oracle_action",
        "expected_action",
    ]:
        equality = (
            merged[f"{column}_frozen"]
            == merged[f"{column}_replay"]
        )

        rows.append(
            {
                "column": column,
                "max_abs_difference": np.nan,
                "mean_abs_difference": np.nan,
                "allclose": bool(equality.all()),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    calibration_module = load_calibration_module()

    anchor, novel_mix, drift_lower, drift_upper = (
        load_frozen_configuration()
    )

    # Guard against silently drifting from the selected calibration world.
    required_anchor = {
        "n_local": calibration_module.N_LOCAL,
        "observation_probability": (
            calibration_module.OBSERVATION_PROBABILITY
        ),
        "noise_std": calibration_module.NOISE_STD,
        "delta_norm": calibration_module.DELTA_NORM,
        "repair_rank": calibration_module.REPAIR_RANK,
    }

    if anchor != required_anchor:
        raise RuntimeError(
            "Calibration recommendation anchor and script-64 "
            "development anchor disagree.\n"
            f"recommendation={anchor}\n"
            f"script64={required_anchor}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if (
        OUT_DIR / "frozen_masked_repair_v2_benchmark.csv"
    ).exists():
        raise FileExistsError(
            "Frozen benchmark already exists. Refusing to overwrite."
        )

    master_rng = np.random.default_rng(GENERATION_SEED)

    accepted_frames = []
    construction_rows = []

    candidate_id = 0

    print("\n===== BUILD FROZEN MASKED-REPAIR v2 BENCHMARK =====")
    print(f"Generation seed: {GENERATION_SEED}")
    print(
        "Frozen development anchor: "
        f"n_local={anchor['n_local']}, "
        f"obs={anchor['observation_probability']}, "
        f"noise={anchor['noise_std']}, "
        f"delta={anchor['delta_norm']}, "
        f"rank={anchor['repair_rank']}"
    )
    print(
        "Frozen novel mix: "
        f"{novel_mix:.2f}"
    )
    print(
        "Frozen common truth raw-drift interval: "
        f"[{drift_lower:.6f}, {drift_upper:.6f}]"
    )

    for regime in [
        "recurrent",
        "repairable",
        "novel",
    ]:
        accepted_rows = []
        attempts = 0

        while (
            len(accepted_rows) < N_ACCEPTED_PER_REGIME
            and attempts < MAX_ATTEMPTS_PER_REGIME
        ):
            episode_seed = int(
                master_rng.integers(
                    0,
                    np.iinfo(np.uint64).max,
                    dtype=np.uint64,
                )
            )

            episode_rng = np.random.default_rng(episode_seed)

            row = calibration_module.evaluate_episode(
                diagnostic_module=calibration_module.load_diagnostic_module(),
                source_module=calibration_module.load_diagnostic_module().load_source_module(),
                rng=episode_rng,
                regime=regime,
                novel_mix=novel_mix,
                episode_id=candidate_id,
            )

            row["candidate_id"] = candidate_id
            row["episode_seed"] = episode_seed
            row["generation_regime"] = regime
            row["accepted_by_frozen_drift_band"] = int(
                drift_lower
                <= float(row["truth_apparent_raw_drift"])
                <= drift_upper
            )

            candidate_id += 1
            attempts += 1

            if row["accepted_by_frozen_drift_band"] == 1:
                accepted_rows.append(row)

        if len(accepted_rows) < N_ACCEPTED_PER_REGIME:
            raise RuntimeError(
                f"Failed to collect enough accepted episodes for "
                f"{regime}: accepted={len(accepted_rows)}, "
                f"attempts={attempts}"
            )

        accepted_frame = pd.DataFrame(accepted_rows)

        construction_rows.append(
            {
                "regime": regime,
                "attempts": attempts,
                "accepted": int(len(accepted_frame)),
                "acceptance_rate": float(
                    len(accepted_frame) / attempts
                ),
                "expected_action_fraction": float(
                    accepted_frame[
                        "oracle_matches_expected"
                    ].mean()
                ),
                "mean_truth_raw_drift": float(
                    accepted_frame[
                        "truth_apparent_raw_drift"
                    ].mean()
                ),
                "std_truth_raw_drift": float(
                    accepted_frame[
                        "truth_apparent_raw_drift"
                    ].std()
                ),
            }
        )

        accepted_frames.append(accepted_frame)

        print(
            f"[OK] {regime}: "
            f"accepted={len(accepted_frame)}, "
            f"attempts={attempts}"
        )

    benchmark = pd.concat(
        accepted_frames,
        ignore_index=True,
    )

    benchmark = add_static_policy_regrets(benchmark)

    benchmark = assign_splits(
        frame=benchmark,
        rng=np.random.default_rng(SPLIT_SEED),
    )

    benchmark = benchmark.sort_values(
        "candidate_id"
    ).reset_index(drop=True)

    construction = pd.DataFrame(construction_rows)

    # --------------------------------------------------------
    # Independent replay integrity audit.
    # Every audited episode is regenerated only from episode_seed.
    # --------------------------------------------------------
    audit_samples = []

    audit_rng = np.random.default_rng(20260732)

    for regime in [
        "recurrent",
        "repairable",
        "novel",
    ]:
        regime_rows = benchmark[
            benchmark["regime"].eq(regime)
        ]

        sampled_indices = audit_rng.choice(
            regime_rows.index.to_numpy(),
            size=REPLAY_AUDIT_PER_REGIME,
            replace=False,
        )

        for index in sampled_indices:
            original_row = benchmark.loc[index]

            replay_rng = np.random.default_rng(
                int(original_row["episode_seed"])
            )

            replayed = calibration_module.evaluate_episode(
                diagnostic_module=calibration_module.load_diagnostic_module(),
                source_module=calibration_module.load_diagnostic_module().load_source_module(),
                rng=replay_rng,
                regime=str(original_row["regime"]),
                novel_mix=novel_mix,
                episode_id=int(original_row["candidate_id"]),
            )

            replayed["candidate_id"] = int(
                original_row["candidate_id"]
            )

            audit_samples.append(replayed)

    replay_audit = compare_replay_rows(
        original=benchmark[
            benchmark["candidate_id"].isin(
                [
                    row["candidate_id"]
                    for row in audit_samples
                ]
            )
        ].copy(),
        replayed=pd.DataFrame(audit_samples),
    )

    if not bool(replay_audit["allclose"].all()):
        print("\n===== REPLAY INTEGRITY FAILURE =====")
        print(replay_audit.to_string(index=False))

        raise RuntimeError(
            "Independent per-episode replay audit failed."
        )

    # --------------------------------------------------------
    # Benchmark audits.
    # --------------------------------------------------------
    split_regime_audit = (
        benchmark.groupby(
            ["split", "regime"],
            as_index=False,
        )
        .agg(
            n_episodes=("candidate_id", "size"),
            expected_action_fraction=(
                "oracle_matches_expected",
                "mean",
            ),
            mean_truth_raw_drift=(
                "truth_apparent_raw_drift",
                "mean",
            ),
            std_truth_raw_drift=(
                "truth_apparent_raw_drift",
                "std",
            ),
            q10_truth_raw_drift=(
                "truth_apparent_raw_drift",
                lambda x: float(x.quantile(0.10)),
            ),
            q90_truth_raw_drift=(
                "truth_apparent_raw_drift",
                lambda x: float(x.quantile(0.90)),
            ),
            mean_loss_retrieve=("loss_retrieve", "mean"),
            mean_loss_repair_masked=(
                "loss_repair_masked",
                "mean",
            ),
            mean_loss_reset=("loss_reset", "mean"),
            mean_oracle_margin=("oracle_margin", "mean"),
        )
    )

    static_policy_audit = (
        benchmark.groupby("split", as_index=False)
        .agg(
            n_episodes=("candidate_id", "size"),
            always_retrieve_regret=(
                "always_retrieve_regret",
                "mean",
            ),
            always_repair_masked_regret=(
                "always_repair_masked_regret",
                "mean",
            ),
            always_reset_regret=(
                "always_reset_regret",
                "mean",
            ),
        )
    )

    # Gate receives only these columns. It never receives regime,
    # oracle action, losses, true geometry, or episode seed.
    observable_columns = [
        "candidate_id",
        "split",
        "obs_transport_defect",
        "obs_naive_residual_norm",
        "obs_mean_row_observations",
        "masked_repair_delta_norm",
    ]

    # Held back from all learned gate inputs.
    oracle_columns = [
        "candidate_id",
        "split",
        "regime",
        "oracle_action",
        "expected_action",
        "oracle_matches_expected",
        "loss_retrieve",
        "loss_repair_masked",
        "loss_reset",
        "oracle_loss",
        "oracle_margin",
        "always_retrieve_regret",
        "always_repair_masked_regret",
        "always_reset_regret",
        "truth_apparent_raw_drift",
        "truth_transport_residual_norm",
        "truth_transport_defect",
        "episode_seed",
    ]

    benchmark.to_csv(
        OUT_DIR / "frozen_masked_repair_v2_benchmark.csv",
        index=False,
    )

    benchmark[observable_columns].to_csv(
        OUT_DIR / "gate_observable_features.csv",
        index=False,
    )

    benchmark[oracle_columns].to_csv(
        OUT_DIR / "oracle_and_replay_metadata.csv",
        index=False,
    )

    construction.to_csv(
        OUT_DIR / "benchmark_construction_audit.csv",
        index=False,
    )

    split_regime_audit.to_csv(
        OUT_DIR / "benchmark_split_regime_audit.csv",
        index=False,
    )

    static_policy_audit.to_csv(
        OUT_DIR / "static_policy_regret_audit.csv",
        index=False,
    )

    replay_audit.to_csv(
        OUT_DIR / "per_episode_replay_integrity_audit.csv",
        index=False,
    )

    metadata = {
        "generator": "masked low-rank residual repair v2",
        "generation_seed": GENERATION_SEED,
        "split_seed": SPLIT_SEED,
        "replay_audit_seed": 20260732,
        "n_nodes": int(
            calibration_module.load_diagnostic_module()
            .load_source_module()
            .N_NODES
        ),
        "n_accepted_per_regime": N_ACCEPTED_PER_REGIME,
        "frozen_anchor": anchor,
        "frozen_novel_mix": novel_mix,
        "frozen_truth_raw_drift_band": [
            drift_lower,
            drift_upper,
        ],
        "splits": SPLIT_FRACTIONS,
        "replay_protocol": (
            "Each accepted episode stores an independent "
            "episode_seed. Replaying evaluate_episode with the "
            "stored regime, novel_mix, candidate_id, and "
            "episode_seed reproduces its benchmark statistics."
        ),
        "observable_gate_columns": observable_columns,
        "oracle_only_columns": oracle_columns,
    }

    (
        OUT_DIR / "frozen_benchmark_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n===== FROZEN MASKED-REPAIR v2 BENCHMARK =====")
    print(
        f"Total accepted episodes: {len(benchmark)}"
    )

    print("\n===== CONSTRUCTION AUDIT =====")
    print(construction.to_string(index=False))

    print("\n===== SPLIT / REGIME AUDIT =====")
    print(split_regime_audit.to_string(index=False))

    print("\n===== STATIC POLICY REGRET AUDIT =====")
    print(static_policy_audit.to_string(index=False))

    print("\n===== PER-EPISODE REPLAY INTEGRITY =====")
    print(replay_audit.to_string(index=False))

    print("\n===== DECISION RULE =====")
    print(
        "The frozen test split exists but must not be used until "
        "the gate protocol, diagnostics, and all ablations are "
        "pre-committed on train/validation."
    )
    print(
        "The next stage audits whether raw drift remains "
        "uninformative while transport-aware and observability-aware "
        "diagnostics recover the three actions."
    )

    print(
        "\n[OK] Frozen benchmark: "
        f"{OUT_DIR / 'frozen_masked_repair_v2_benchmark.csv'}"
    )
    print(
        "[OK] Gate observables: "
        f"{OUT_DIR / 'gate_observable_features.csv'}"
    )
    print(
        "[OK] Oracle/replay metadata: "
        f"{OUT_DIR / 'oracle_and_replay_metadata.csv'}"
    )
    print(
        "[OK] Metadata: "
        f"{OUT_DIR / 'frozen_benchmark_metadata.json'}"
    )


if __name__ == "__main__":
    main()
