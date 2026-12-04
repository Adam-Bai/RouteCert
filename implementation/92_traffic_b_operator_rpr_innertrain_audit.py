from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CONTRACT_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_raw_contract.npz"
)

METADATA_PATH = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "data_contract_v1"
    / "metr_la_data_contract_metadata.json"
)

OLD_OPERATOR_SCRIPT = (
    ROOT / "implementation" / "73_audit_metr_la_rpr_action_landscape_valonly.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_b_operator_rpr_innertrain_v1"
)

# ------------------------------------------------------------
# Frozen exploratory protocol.
# Uses original train split only.
# No outer validation. No test.
# ------------------------------------------------------------
SEED = 20261017

INNER_TRAIN_FRACTION = 0.80

HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
ANCHOR_STRIDE = 24

# Inherited from the old operator audit. No tuning here.
RIDGE = 10.0
REPAIR_RANK = 1
REPAIR_LAMBDA = 0.25
REPAIR_ITERS = 60

ACTIONS = ["retrieve", "repair", "reset"]
EPS = 1e-8

BLOCK_BOOTSTRAP_REPEATS = 5000


def load_old_module():
    if not OLD_OPERATOR_SCRIPT.exists():
        raise FileNotFoundError(OLD_OPERATOR_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "traffic_operator_audit",
        OLD_OPERATOR_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import old operator audit.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def make_pair_block(
    normalized: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = normalized[start:end]
    y = normalized[start + HORIZON:end + HORIZON]

    if len(x) != len(y):
        raise RuntimeError("Pair block alignment failed.")

    return x, y


def action_row(
    normalized: np.ndarray,
    timestamps: pd.DatetimeIndex,
    anchor: int,
    module,
) -> dict:
    """
    At anchor t, all operator-estimation pairs satisfy s+H<t.

    Retrieve:
        M_R estimated from older 48-hour paired history.

    Reset:
        M_Z estimated from recent 4-hour paired history.

    Repair:
        rank-1 constrained local residual correction of M_R.
    """
    local_end = anchor - HORIZON
    local_start = local_end - LOCAL_STEPS

    old_end = local_start
    old_start = old_end - OLDER_HISTORY_STEPS

    if old_start < 0:
        raise RuntimeError("Negative old-history index.")

    if local_end + HORIZON > anchor:
        raise RuntimeError("Causal pair constraint violated.")

    old_x, old_y = make_pair_block(
        normalized,
        old_start,
        old_end,
    )

    local_x, local_y = make_pair_block(
        normalized,
        local_start,
        local_end,
    )

    retrieve = module.ridge_operator(
        old_x,
        old_y,
        RIDGE,
    )

    reset = module.ridge_operator(
        local_x,
        local_y,
        RIDGE,
    )

    # Temporarily set imported module settings explicitly.
    module.REPAIR_RANK = REPAIR_RANK
    module.REPAIR_LAMBDA = REPAIR_LAMBDA
    module.REPAIR_ITERS = REPAIR_ITERS

    repair, repair_info = module.low_rank_repair(
        retrieve=retrieve,
        x_local=local_x,
        y_local=local_y,
    )

    x_current = normalized[anchor]
    y_future = normalized[anchor + HORIZON]

    loss_retrieve = module.action_loss(
        retrieve,
        x_current,
        y_future,
    )

    loss_repair = module.action_loss(
        repair,
        x_current,
        y_future,
    )

    loss_reset = module.action_loss(
        reset,
        x_current,
        y_future,
    )

    losses = {
        "retrieve": float(loss_retrieve),
        "repair": float(loss_repair),
        "reset": float(loss_reset),
    }

    ordered = np.sort(
        np.asarray(list(losses.values()), dtype=np.float64)
    )

    oracle_action = min(losses, key=losses.get)
    oracle_loss = float(losses[oracle_action])

    return {
        "anchor_index": int(anchor),
        "timestamp": str(timestamps[anchor]),
        "calendar_date": str(timestamps[anchor].date()),
        "loss_retrieve": float(loss_retrieve),
        "loss_repair": float(loss_repair),
        "loss_reset": float(loss_reset),
        "oracle_action": oracle_action,
        "oracle_loss": oracle_loss,
        "oracle_margin": float(ordered[1] - ordered[0]),
        "retrieve_regret": float(loss_retrieve - oracle_loss),
        "repair_regret": float(loss_repair - oracle_loss),
        "reset_regret": float(loss_reset - oracle_loss),
        "repair_advantage_vs_endpoints": float(
            min(loss_retrieve, loss_reset) - loss_repair
        ),
        "operator_disagreement_rz": float(
            np.linalg.norm(reset - retrieve, ord="fro")
        ),
        "repair_delta_norm": float(
            repair_info["repair_delta_norm"]
        ),
        "repair_objective": float(
            repair_info["repair_objective"]
        ),
        "repair_accepted_steps": float(
            repair_info["repair_accepted_steps"]
        ),
    }


def build_landscape(
    normalized: np.ndarray,
    timestamps: pd.DatetimeIndex,
    split_start: int,
    split_end: int,
    split_name: str,
    module,
) -> pd.DataFrame:
    first_anchor = max(
        split_start,
        OLDER_HISTORY_STEPS + LOCAL_STEPS + HORIZON,
    )

    last_anchor = split_end - HORIZON - 1

    anchors = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=np.int32,
    )

    if len(anchors) < 20:
        raise RuntimeError(
            f"Too few {split_name} anchors: {len(anchors)}"
        )

    rows: list[dict] = []

    print(
        f"\nBuilding {split_name} operator landscape: "
        f"{len(anchors)} anchors"
    )

    for count, anchor in enumerate(anchors, start=1):
        row = action_row(
            normalized=normalized,
            timestamps=timestamps,
            anchor=int(anchor),
            module=module,
        )

        row["split"] = split_name
        rows.append(row)

        if count % 50 == 0 or count == len(anchors):
            print(
                f"[OK] {split_name}: {count}/{len(anchors)}"
            )

    return pd.DataFrame(rows)


def day_block_bootstrap(
    frame: pd.DataFrame,
    column: str,
    seed: int,
) -> dict:
    """
    Resample calendar-day blocks, preserving within-day temporal dependence.
    """
    grouped = (
        frame.groupby("calendar_date", sort=True)[column]
        .mean()
        .to_numpy(dtype=np.float64)
    )

    if len(grouped) < 5:
        raise RuntimeError(
            "Too few daily blocks for block bootstrap."
        )

    rng = np.random.default_rng(seed)

    samples = np.empty(
        BLOCK_BOOTSTRAP_REPEATS,
        dtype=np.float64,
    )

    n_blocks = len(grouped)

    for repeat in range(BLOCK_BOOTSTRAP_REPEATS):
        index = rng.integers(
            0,
            n_blocks,
            size=n_blocks,
        )

        samples[repeat] = grouped[index].mean()

    low, high = np.quantile(
        samples,
        [0.025, 0.975],
    )

    return {
        "metric": column,
        "mean_anchor_level": float(
            frame[column].mean()
        ),
        "median_anchor_level": float(
            frame[column].median()
        ),
        "mean_day_level": float(grouped.mean()),
        "bootstrap_ci_95_lower": float(low),
        "bootstrap_ci_95_upper": float(high),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(n_blocks),
        "bootstrap_repeats": BLOCK_BOOTSTRAP_REPEATS,
    }


def action_summary(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    counts = (
        frame["oracle_action"]
        .value_counts()
        .reindex(ACTIONS, fill_value=0)
    )

    output = (
        counts.rename_axis("oracle_action")
        .reset_index(name="n_anchors")
    )

    output["fraction"] = (
        output["n_anchors"] / len(frame)
    )

    return output


def static_regret_summary(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for action in ACTIONS:
        regret = frame[f"{action}_regret"]

        rows.append(
            {
                "policy": f"always_{action}",
                "mean_triage_regret": float(regret.mean()),
                "median_triage_regret": float(regret.median()),
                "positive_regret_fraction": float(
                    np.mean(regret > 1e-12)
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        OLD_OPERATOR_SCRIPT,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory non-empty: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    module = load_old_module()

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    values = contract["values"].astype(np.float64)
    timestamps = pd.to_datetime(
        contract["timestamps"].astype(np.int64)
    )

    split = metadata["split_boundaries"]

    train_start = int(split["train_start"])
    train_end = int(split["train_end"])

    inner_cut = train_start + int(
        (train_end - train_start)
        * INNER_TRAIN_FRACTION
    )

    # Strict normalization from inner-fit values only.
    fit_values = values[train_start:inner_cut]

    mean = fit_values.mean(axis=0)
    std = np.maximum(
        fit_values.std(axis=0),
        EPS,
    )

    normalized = (values - mean) / std

    print("\n===== TRAFFIC-B OPERATOR R/P/Z INNER-TRAIN AUDIT =====")
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Scope: original train only")
    print(f"Inner fit: [{train_start}, {inner_cut})")
    print(f"Inner dev: [{inner_cut}, {train_end})")
    print(
        f"History={OLDER_HISTORY_STEPS} steps, "
        f"local={LOCAL_STEPS} steps, "
        f"horizon={HORIZON} steps"
    )
    print(
        f"Ridge={RIDGE}, repair_rank={REPAIR_RANK}, "
        f"repair_lambda={REPAIR_LAMBDA}"
    )
    print("Uncertainty: calendar-day block bootstrap")

    fit = build_landscape(
        normalized=normalized,
        timestamps=timestamps,
        split_start=train_start,
        split_end=inner_cut,
        split_name="inner_fit",
        module=module,
    )

    dev = build_landscape(
        normalized=normalized,
        timestamps=timestamps,
        split_start=inner_cut,
        split_end=train_end,
        split_name="inner_dev",
        module=module,
    )

    fit_summary = action_summary(fit)
    dev_summary = action_summary(dev)

    dev_static = static_regret_summary(dev)

    dev_bootstrap = pd.DataFrame(
        [
            day_block_bootstrap(
                dev,
                "repair_advantage_vs_endpoints",
                seed=SEED + 1,
            ),
            day_block_bootstrap(
                dev,
                "retrieve_regret",
                seed=SEED + 2,
            ),
            day_block_bootstrap(
                dev,
                "repair_regret",
                seed=SEED + 3,
            ),
            day_block_bootstrap(
                dev,
                "reset_regret",
                seed=SEED + 4,
            ),
        ]
    )

    by_action = (
        dev.groupby("oracle_action", dropna=False)
        .agg(
            n=("anchor_index", "size"),
            mean_retrieve_loss=("loss_retrieve", "mean"),
            mean_repair_loss=("loss_repair", "mean"),
            mean_reset_loss=("loss_reset", "mean"),
            mean_operator_disagreement=(
                "operator_disagreement_rz",
                "mean",
            ),
            mean_repair_delta_norm=(
                "repair_delta_norm",
                "mean",
            ),
            mean_oracle_margin=("oracle_margin", "mean"),
        )
        .reset_index()
    )

    fit.to_csv(
        OUT_DIR / "inner_fit_operator_landscape.csv",
        index=False,
    )

    dev.to_csv(
        OUT_DIR / "inner_dev_operator_landscape.csv",
        index=False,
    )

    fit_summary.to_csv(
        OUT_DIR / "inner_fit_oracle_summary.csv",
        index=False,
    )

    dev_summary.to_csv(
        OUT_DIR / "inner_dev_oracle_summary.csv",
        index=False,
    )

    dev_static.to_csv(
        OUT_DIR / "inner_dev_static_regret.csv",
        index=False,
    )

    dev_bootstrap.to_csv(
        OUT_DIR / "inner_dev_day_block_bootstrap.csv",
        index=False,
    )

    by_action.to_csv(
        OUT_DIR / "inner_dev_oracle_profile.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Traffic-B operator-space anchored R/P/Z exploratory "
            "audit using original train only."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "normalization": "inner-fit only",
        "inner_train_fraction": INNER_TRAIN_FRACTION,
        "horizon_steps": HORIZON,
        "older_history_steps": OLDER_HISTORY_STEPS,
        "local_steps": LOCAL_STEPS,
        "anchor_stride_steps": ANCHOR_STRIDE,
        "retrieve": (
            "Ridge transition operator from older causal paired history."
        ),
        "reset": (
            "Ridge transition operator from local causal paired history."
        ),
        "repair": (
            "Rank-1 locally fitted residual correction of retrieve "
            "operator with frozen ridge penalty."
        ),
        "same_prediction_interface": (
            "All actions map current normalized speed vector to "
            "the same H-step future speed target."
        ),
        "bootstrap": (
            "Calendar-day block bootstrap on inner-dev metrics."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC-B INNER-FIT ORACLE LANDSCAPE =====")
    print(fit_summary.to_string(index=False))

    print("\n===== TRAFFIC-B INNER-DEV ORACLE LANDSCAPE =====")
    print(dev_summary.to_string(index=False))

    print("\n===== TRAFFIC-B INNER-DEV STATIC REGRET =====")
    print(dev_static.round(6).to_string(index=False))

    print("\n===== TRAFFIC-B INNER-DEV ORACLE PROFILE =====")
    print(by_action.round(6).to_string(index=False))

    print("\n===== TRAFFIC-B DAY-BLOCK BOOTSTRAP =====")
    print(dev_bootstrap.round(6).to_string(index=False))

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- Repair is a viable action only if its oracle fraction is "
        "non-trivial in both inner-fit and inner-dev."
    )
    print(
        "- The repair advantage versus endpoints should have a "
        "day-block bootstrap CI above zero."
    )
    print(
        "- Even if Repair exists, Gate learning is prohibited until "
        "the action geometry is stable across both temporal regions."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
