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

OPERATOR_SCRIPT = (
    ROOT
    / "implementation"
    / "73_audit_metr_la_rpr_action_landscape_valonly.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_c2_residual_operator_rpr_innertrain_v2_inversefixed"
)

# ------------------------------------------------------------
# Frozen train-only residual-operator audit.
# No outer val. No test. No gate.
# ------------------------------------------------------------
SEED = 20261021

INNER_TRAIN_FRACTION = 0.80

STEPS_PER_DAY = 288
SLOTS_PER_WEEK = 7 * STEPS_PER_DAY
MIN_WEEKLY_BASELINE_OBSERVATIONS = 2

HORIZON = 3
OLDER_HISTORY_STEPS = 576
LOCAL_STEPS = 48
ANCHOR_STRIDE = 24

RIDGE = 10.0
REPAIR_RANK = 1
REPAIR_LAMBDA = 0.25
REPAIR_ITERS = 60

ACTIONS = ["retrieve", "repair", "reset"]

BLOCK_BOOTSTRAP_REPEATS = 5000
EPS = 1e-8


def load_operator_module():
    if not OPERATOR_SCRIPT.exists():
        raise FileNotFoundError(OPERATOR_SCRIPT)

    spec = importlib.util.spec_from_file_location(
        "traffic_raw_operator",
        OPERATOR_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import operator script.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.REPAIR_RANK = REPAIR_RANK
    module.REPAIR_LAMBDA = REPAIR_LAMBDA
    module.REPAIR_ITERS = REPAIR_ITERS

    return module


def causal_weekly_baseline(
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """
    At time t, baseline[t] is formed before observing values[t].

    It uses only earlier observations in the same
    weekday x five-minute slot. For early slots with no prior
    observations, it uses the earlier global mean.
    """
    n_steps, n_nodes = values.shape

    slot_sum = np.zeros(
        (SLOTS_PER_WEEK, n_nodes),
        dtype=np.float64,
    )

    slot_count = np.zeros(
        SLOTS_PER_WEEK,
        dtype=np.int32,
    )

    global_sum = np.zeros(
        n_nodes,
        dtype=np.float64,
    )

    global_count = 0

    baseline = np.empty_like(
        values,
        dtype=np.float64,
    )

    prior_slot_count = np.zeros(
        n_steps,
        dtype=np.int32,
    )

    for t, timestamp in enumerate(timestamps):
        slot = (
            int(timestamp.dayofweek) * STEPS_PER_DAY
            + int(timestamp.hour) * 12
            + int(timestamp.minute // 5)
        )

        prior_slot_count[t] = slot_count[slot]

        if slot_count[slot] > 0:
            baseline[t] = (
                slot_sum[slot] / slot_count[slot]
            )
        elif global_count > 0:
            baseline[t] = global_sum / global_count
        else:
            baseline[t] = values[t]

        slot_sum[slot] += values[t]
        slot_count[slot] += 1

        global_sum += values[t]
        global_count += 1

    return baseline, prior_slot_count


def make_pair_block(
    residual: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = residual[start:end]
    y = residual[
        start + HORIZON:end + HORIZON
    ]

    if len(x) != len(y):
        raise RuntimeError("Residual pair alignment failed.")

    return x, y


def action_row(
    residual_normalized: np.ndarray,
    raw_values: np.ndarray,
    baseline: np.ndarray,
    timestamps: pd.DatetimeIndex,
    anchor: int,
    module,
) -> dict:
    """
    All branch-fit targets are strictly prior to anchor.

    Residual prediction:
        r_{t+H} = M_a r_t.

    Original-scale reconstruction:
        xhat_{t+H} = baseline_{t+H} + M_a r_t.

    Future calendar baseline b_{t+H} is known at time t because
    its weekday/time-slot is deterministic and it is estimated
    online from previous same-slot observations only.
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
        residual_normalized,
        old_start,
        old_end,
    )

    local_x, local_y = make_pair_block(
        residual_normalized,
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

    repair, repair_info = module.low_rank_repair(
        retrieve=retrieve,
        x_local=local_x,
        y_local=local_y,
    )

    residual_current = residual_normalized[anchor]

    residual_prediction_retrieve = (
        retrieve @ residual_current
    )

    residual_prediction_repair = (
        repair @ residual_current
    )

    residual_prediction_reset = (
        reset @ residual_current
    )

    # Inverse transform normalized residual predictions:
    # r_tilde = (r - mean) / scale
    # r = r_tilde * scale + mean
    raw_residual_retrieve = (
        residual_prediction_retrieve
        * residual_scale_flat
        + residual_mean_flat
    )

    raw_residual_repair = (
        residual_prediction_repair
        * residual_scale_flat
        + residual_mean_flat
    )

    raw_residual_reset = (
        residual_prediction_reset
        * residual_scale_flat
        + residual_mean_flat
    )

    base_future = baseline[anchor + HORIZON]
    y_future = raw_values[anchor + HORIZON]

    prediction_retrieve = (
        base_future + raw_residual_retrieve
    )

    prediction_repair = (
        base_future + raw_residual_repair
    )

    prediction_reset = (
        base_future + raw_residual_reset
    )

    loss_retrieve = float(
        np.mean(
            np.square(prediction_retrieve - y_future)
        )
    )

    loss_repair = float(
        np.mean(
            np.square(prediction_repair - y_future)
        )
    )

    loss_reset = float(
        np.mean(
            np.square(prediction_reset - y_future)
        )
    )

    losses = {
        "retrieve": loss_retrieve,
        "repair": loss_repair,
        "reset": loss_reset,
    }

    ordered = np.sort(
        np.asarray(
            list(losses.values()),
            dtype=np.float64,
        )
    )

    oracle_action = min(losses, key=losses.get)
    oracle_loss = float(losses[oracle_action])

    return {
        "anchor_index": int(anchor),
        "timestamp": str(timestamps[anchor]),
        "calendar_date": str(
            timestamps[anchor].date()
        ),
        "loss_retrieve": loss_retrieve,
        "loss_repair": loss_repair,
        "loss_reset": loss_reset,
        "oracle_action": oracle_action,
        "oracle_loss": oracle_loss,
        "oracle_margin": float(ordered[1] - ordered[0]),
        "retrieve_regret": float(
            loss_retrieve - oracle_loss
        ),
        "repair_regret": float(
            loss_repair - oracle_loss
        ),
        "reset_regret": float(
            loss_reset - oracle_loss
        ),
        "repair_advantage_vs_endpoints": float(
            min(loss_retrieve, loss_reset)
            - loss_repair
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
    residual_normalized: np.ndarray,
    raw_values: np.ndarray,
    baseline: np.ndarray,
    prior_slot_count: np.ndarray,
    timestamps: pd.DatetimeIndex,
    split_start: int,
    split_end: int,
    split_name: str,
    module,
) -> pd.DataFrame:
    first_anchor = max(
        split_start,
        OLDER_HISTORY_STEPS
        + LOCAL_STEPS
        + HORIZON,
    )

    last_anchor = split_end - HORIZON - 1

    candidates = np.arange(
        first_anchor,
        last_anchor + 1,
        ANCHOR_STRIDE,
        dtype=np.int32,
    )

    anchors = candidates[
        prior_slot_count[candidates]
        >= MIN_WEEKLY_BASELINE_OBSERVATIONS
    ]

    if len(anchors) < 20:
        raise RuntimeError(
            f"Too few valid {split_name} anchors: {len(anchors)}"
        )

    rows = []

    print(
        f"\nBuilding {split_name} residual R/P/Z landscape: "
        f"{len(anchors)} valid anchors"
    )

    for count, anchor in enumerate(anchors, start=1):
        row = action_row(
            residual_normalized=residual_normalized,
            raw_values=raw_values,
            baseline=baseline,
            timestamps=timestamps,
            anchor=int(anchor),
            module=module,
        )

        row["split"] = split_name
        rows.append(row)

        if count % 50 == 0 or count == len(anchors):
            print(
                f"[OK] {split_name}: "
                f"{count}/{len(anchors)}"
            )

    return pd.DataFrame(rows)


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
                "mean_triage_regret": float(
                    regret.mean()
                ),
                "median_triage_regret": float(
                    regret.median()
                ),
                "positive_regret_fraction": float(
                    np.mean(regret > 1e-12)
                ),
            }
        )

    return pd.DataFrame(rows)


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
            "Too few day blocks for bootstrap."
        )

    rng = np.random.default_rng(seed)
    n_days = len(daily)

    boot = np.empty(
        BLOCK_BOOTSTRAP_REPEATS,
        dtype=np.float64,
    )

    for repeat in range(BLOCK_BOOTSTRAP_REPEATS):
        index = rng.integers(
            0,
            n_days,
            size=n_days,
        )

        boot[repeat] = daily[index].mean()

    lower, upper = np.quantile(
        boot,
        [0.025, 0.975],
    )

    return {
        "metric": metric,
        "mean_anchor_level": float(
            frame[metric].mean()
        ),
        "median_anchor_level": float(
            frame[metric].median()
        ),
        "mean_day_level": float(daily.mean()),
        "bootstrap_ci_95_lower": float(lower),
        "bootstrap_ci_95_upper": float(upper),
        "n_anchors": int(len(frame)),
        "n_day_blocks": int(n_days),
        "bootstrap_repeats": BLOCK_BOOTSTRAP_REPEATS,
    }


def main() -> None:
    global residual_scale_flat, residual_mean_flat

    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        OPERATOR_SCRIPT,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory non-empty: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    module = load_operator_module()

    contract = np.load(
        CONTRACT_PATH,
        allow_pickle=True,
    )

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    raw_values = contract["values"].astype(np.float64)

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

    baseline, prior_slot_count = causal_weekly_baseline(
        values=raw_values,
        timestamps=timestamps,
    )

    residual = raw_values - baseline

    # Normalize residuals using only the earlier inner-fit segment.
    residual_fit = residual[train_start:inner_cut]

    residual_mean_flat = residual_fit.mean(axis=0)

    residual_scale_flat = np.maximum(
        residual_fit.std(axis=0),
        EPS,
    )

    residual_normalized = (
        residual - residual_mean_flat
    ) / residual_scale_flat

    print(
        "\n===== TRAFFIC-C2 RESIDUAL-OPERATOR R/P/Z AUDIT ====="
    )
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print("Scope: original train only")
    print(
        f"Inner fit: [{train_start}, {inner_cut})"
    )
    print(
        f"Inner dev: [{inner_cut}, {train_end})"
    )
    print(
        "Prediction: xhat_(t+H)=baseline_(t+H)+M_a*r_t"
    )
    print(
        "Baseline: causal previous weekday/time-slot mean."
    )
    print(
        f"Minimum prior same-slot observations: "
        f"{MIN_WEEKLY_BASELINE_OBSERVATIONS}"
    )
    print(
        f"Operator history={OLDER_HISTORY_STEPS}, "
        f"local={LOCAL_STEPS}, "
        f"horizon={HORIZON}"
    )
    print(
        f"Ridge={RIDGE}, rank={REPAIR_RANK}, "
        f"repair_lambda={REPAIR_LAMBDA}"
    )

    fit = build_landscape(
        residual_normalized=residual_normalized,
        raw_values=raw_values,
        baseline=baseline,
        prior_slot_count=prior_slot_count,
        timestamps=timestamps,
        split_start=train_start,
        split_end=inner_cut,
        split_name="inner_fit",
        module=module,
    )

    dev = build_landscape(
        residual_normalized=residual_normalized,
        raw_values=raw_values,
        baseline=baseline,
        prior_slot_count=prior_slot_count,
        timestamps=timestamps,
        split_start=inner_cut,
        split_end=train_end,
        split_name="inner_dev",
        module=module,
    )

    fit_actions = action_summary(fit)
    dev_actions = action_summary(dev)

    dev_static = static_regret_summary(dev)

    dev_profile = (
        dev.groupby("oracle_action", dropna=False)
        .agg(
            n=("anchor_index", "size"),
            mean_retrieve_loss=("loss_retrieve", "mean"),
            mean_repair_loss=("loss_repair", "mean"),
            mean_reset_loss=("loss_reset", "mean"),
            mean_oracle_margin=("oracle_margin", "mean"),
            mean_operator_disagreement=(
                "operator_disagreement_rz",
                "mean",
            ),
            mean_repair_delta_norm=(
                "repair_delta_norm",
                "mean",
            ),
        )
        .reset_index()
    )

    dev_bootstrap = pd.DataFrame(
        [
            day_block_bootstrap(
                dev,
                "repair_advantage_vs_endpoints",
                SEED + 1,
            ),
            day_block_bootstrap(
                dev,
                "retrieve_regret",
                SEED + 2,
            ),
            day_block_bootstrap(
                dev,
                "repair_regret",
                SEED + 3,
            ),
            day_block_bootstrap(
                dev,
                "reset_regret",
                SEED + 4,
            ),
        ]
    )

    fit.to_csv(
        OUT_DIR / "inner_fit_residual_operator_landscape.csv",
        index=False,
    )

    dev.to_csv(
        OUT_DIR / "inner_dev_residual_operator_landscape.csv",
        index=False,
    )

    fit_actions.to_csv(
        OUT_DIR / "inner_fit_oracle_summary.csv",
        index=False,
    )

    dev_actions.to_csv(
        OUT_DIR / "inner_dev_oracle_summary.csv",
        index=False,
    )

    dev_static.to_csv(
        OUT_DIR / "inner_dev_static_regret.csv",
        index=False,
    )

    dev_profile.to_csv(
        OUT_DIR / "inner_dev_oracle_profile.csv",
        index=False,
    )

    dev_bootstrap.to_csv(
        OUT_DIR / "inner_dev_day_block_bootstrap.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Traffic-C2 causal seasonal-residual operator-space "
            "R/P/Z audit using original train only."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "inner_train_fraction": INNER_TRAIN_FRACTION,
        "baseline": (
            "Causal historical mean for the same weekday and "
            "five-minute time slot."
        ),
        "minimum_prior_same_slot_observations": (
            MIN_WEEKLY_BASELINE_OBSERVATIONS
        ),
        "prediction_equation": (
            "xhat_(t+H)=baseline_(t+H)+M_a*r_t"
        ),
        "residual_operator": (
            "M_a maps normalized residual r_t to normalized "
            "future residual r_(t+H)."
        ),
        "retrieve": (
            "Ridge residual transition from older causal history."
        ),
        "reset": (
            "Ridge residual transition from local causal history."
        ),
        "repair": (
            "Rank-1 constrained local residual correction of "
            "retrieve residual operator."
        ),
        "horizon_steps": HORIZON,
        "older_history_steps": OLDER_HISTORY_STEPS,
        "local_steps": LOCAL_STEPS,
        "anchor_stride_steps": ANCHOR_STRIDE,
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

    print("\n===== TRAFFIC-C2 INNER-FIT ORACLE LANDSCAPE =====")
    print(fit_actions.to_string(index=False))

    print("\n===== TRAFFIC-C2 INNER-DEV ORACLE LANDSCAPE =====")
    print(dev_actions.to_string(index=False))

    print("\n===== TRAFFIC-C2 INNER-DEV STATIC REGRET =====")
    print(dev_static.round(6).to_string(index=False))

    print("\n===== TRAFFIC-C2 INNER-DEV ORACLE PROFILE =====")
    print(dev_profile.round(6).to_string(index=False))

    print("\n===== TRAFFIC-C2 DAY-BLOCK BOOTSTRAP =====")
    print(dev_bootstrap.round(6).to_string(index=False))

    print("\n===== INTERPRETATION RULE =====")
    print(
        "- C2 improves the action formulation only if R/P/Z "
        "fractions are non-degenerate and qualitatively stable "
        "between inner-fit and inner-dev."
    )
    print(
        "- Repair is not required to beat endpoints globally; "
        "it must form a stable conditional oracle region with "
        "nontrivial margin."
    )
    print(
        "- If C2 remains unstable, do not add a Transformer. "
        "The next issue is the repair family, not encoder capacity."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
