from __future__ import annotations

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
    / "traffic_c1_causal_relation_transform_audit_v1"
)

# ------------------------------------------------------------
# Frozen train-only relation-object audit.
# No outer validation. No test. No gate fitting.
# ------------------------------------------------------------
SEED = 20261020

STEPS_PER_DAY = 288
SLOTS_PER_WEEK = 7 * STEPS_PER_DAY

# At least two earlier same-week-slot observations are required
# before an anchor can be used for seasonal-residual diagnostics.
MIN_WEEKLY_BASELINE_OBSERVATIONS = 2

OLDER_HISTORY_STEPS = 576      # 48h
LOCAL_STEPS = 48               # 4h

# For expensive lag-propagation diagnostics, retain all inner-dev
# anchors but subsample inner-fit deterministically every fourth anchor.
FIT_SUBSAMPLE_STRIDE = 4

# Dynamic relation graph configuration.
TOP_K_CORR = 8
MAX_ROAD_EDGES = 2500
LAG_STEPS = [1, 2, 3]          # 5, 10, 15 minutes

FAST_EMA_SPAN = 6             # ~30 min
SLOW_EMA_SPAN = 48            # ~4 h

EDGE_ENERGY_K = 50
EPS = 1e-8


def validate_landscape(
    frame: pd.DataFrame,
    label: str,
) -> None:
    required = {
        "anchor_index",
        "timestamp",
        "calendar_date",
        "oracle_action",
        "loss_retrieve",
        "loss_repair",
        "loss_reset",
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"{label} missing columns: {sorted(missing)}"
        )

    if not frame["anchor_index"].is_monotonic_increasing:
        raise RuntimeError(
            f"{label} is not time sorted."
        )


def topk_correlation_graph(
    values: np.ndarray,
    top_k: int,
) -> np.ndarray:
    correlation = np.corrcoef(values.T)

    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    adjacency = np.abs(correlation).astype(np.float64)
    np.fill_diagonal(adjacency, 0.0)

    n_nodes = adjacency.shape[0]

    top_k = min(top_k, n_nodes - 1)

    indices = np.argpartition(
        adjacency,
        kth=n_nodes - top_k,
        axis=1,
    )[:, -top_k:]

    sparse = np.zeros_like(adjacency)

    rows = np.arange(n_nodes)[:, None]
    sparse[rows, indices] = adjacency[rows, indices]

    sparse = np.maximum(sparse, sparse.T)
    np.fill_diagonal(sparse, 1.0)

    return sparse


def causal_weekly_baseline(
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For time t, baseline[t] uses only previous values observed at
    the same day-of-week and five-minute slot.

    The current observation is added only after baseline[t] is formed.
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

    baseline = np.empty_like(values, dtype=np.float64)
    prior_slot_count = np.empty(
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


def causal_ema(
    values: np.ndarray,
    span: int,
) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)

    output = np.empty_like(values, dtype=np.float64)
    state = np.zeros(values.shape[1], dtype=np.float64)

    for t in range(len(values)):
        state = (1.0 - alpha) * state + alpha * values[t]
        output[t] = state

    return output


def prepare_road_edges(
    static_adjacency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a fixed directed edge candidate set from static road topology.

    Since adjacency orientation can differ across preprocessing versions,
    both directions are retained wherever either direction is supported.
    """
    static = np.maximum(
        static_adjacency.astype(np.float64),
        0.0,
    )

    support = (
        (static > EPS)
        | (static.T > EPS)
    )

    np.fill_diagonal(support, False)

    source, target = np.where(support)

    weights = np.maximum(
        static[source, target],
        static[target, source],
    )

    order = np.argsort(weights)[::-1]

    order = order[:min(MAX_ROAD_EDGES, len(order))]

    source = source[order]
    target = target[order]
    weights = weights[order]

    if len(source) < 100:
        raise RuntimeError(
            "Too few road-supported candidate edges."
        )

    return source, target, weights


def road_lagged_innovation_graph(
    innovation: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Construct a road-constrained directed propagation graph.

    For edge source -> target, use maximum absolute lagged innovation
    correlation over 5, 10, and 15 minute lags.

    No future relative to the supplied window is used.
    """
    n_steps, n_nodes = innovation.shape

    score = np.zeros(len(source), dtype=np.float64)
    best_lag = np.zeros(len(source), dtype=np.int32)

    for lag in LAG_STEPS:
        if n_steps <= lag + 3:
            continue

        x = innovation[:-lag, source]
        y = innovation[lag:, target]

        x_centered = x - x.mean(axis=0, keepdims=True)
        y_centered = y - y.mean(axis=0, keepdims=True)

        numerator = np.sum(
            x_centered * y_centered,
            axis=0,
        )

        denominator = np.sqrt(
            np.sum(x_centered ** 2, axis=0)
            * np.sum(y_centered ** 2, axis=0)
        )

        corr = numerator / np.maximum(
            denominator,
            EPS,
        )

        better = np.abs(corr) > score

        score[better] = np.abs(corr[better])
        best_lag[better] = lag

    graph = np.zeros(
        (n_nodes, n_nodes),
        dtype=np.float64,
    )

    # graph[target, source] means source propagation into target.
    graph[target, source] = score

    np.fill_diagonal(graph, 1.0)

    summary = {
        "road_lag_mean_edge_weight": float(score.mean()),
        "road_lag_max_edge_weight": float(score.max()),
        "road_lag_mean_best_lag_steps": float(
            best_lag[best_lag > 0].mean()
        ) if np.any(best_lag > 0) else np.nan,
        "road_lag_nonzero_fraction": float(
            np.mean(score > EPS)
        ),
    }

    return graph, summary


def graph_metrics(
    old_graph: np.ndarray,
    local_graph: np.ndarray,
    road_support: np.ndarray,
    directed: bool,
) -> dict[str, float]:
    delta = local_graph - old_graph

    if directed:
        mask = ~np.eye(
            old_graph.shape[0],
            dtype=bool,
        )
    else:
        mask = np.triu(
            np.ones_like(old_graph, dtype=bool),
            k=1,
        )

    delta_values = delta[mask]
    local_values = local_graph[mask]

    squared = np.square(np.abs(delta_values))

    if len(squared) == 0:
        raise RuntimeError("No graph edges available.")

    top_k = min(EDGE_ENERGY_K, len(squared))

    top_energy = np.partition(
        squared,
        -top_k,
    )[-top_k:].sum()

    total_energy = max(
        float(squared.sum()),
        EPS,
    )

    local_mass = np.abs(local_graph)
    local_mass_no_diag = local_mass.copy()
    np.fill_diagonal(local_mass_no_diag, 0.0)

    road_mass = local_mass_no_diag[
        road_support
    ].sum()

    total_mass = max(
        float(local_mass_no_diag.sum()),
        EPS,
    )

    old_support = np.abs(old_graph) > EPS
    local_support = np.abs(local_graph) > EPS

    np.fill_diagonal(old_support, False)
    np.fill_diagonal(local_support, False)

    union = old_support | local_support
    intersection = old_support & local_support

    return {
        "graph_old_local_drift_fro": float(
            np.linalg.norm(delta, ord="fro")
        ),
        "graph_delta_abs_mean": float(
            np.abs(delta_values).mean()
        ),
        "graph_delta_top50_energy_fraction": float(
            top_energy / total_energy
        ),
        "graph_local_road_mass_fraction": float(
            road_mass / total_mass
        ),
        "graph_support_jaccard": float(
            intersection.sum()
            / max(union.sum(), 1)
        ),
        "graph_local_mean_weight": float(
            np.abs(local_values).mean()
        ),
    }


def action_margin(
    item: pd.Series,
) -> float:
    losses = np.sort(
        np.asarray(
            [
                item["loss_retrieve"],
                item["loss_repair"],
                item["loss_reset"],
            ],
            dtype=np.float64,
        )
    )

    return float(losses[1] - losses[0])


def main() -> None:
    for path in [
        CONTRACT_PATH,
        METADATA_PATH,
        FIT_PATH,
        DEV_PATH,
    ]:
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

    validate_landscape(fit, "inner_fit")
    validate_landscape(dev, "inner_dev")

    # Keep all dev anchors; deterministic every-fourth fit anchor.
    fit_audit = fit.iloc[
        np.arange(0, len(fit), FIT_SUBSAMPLE_STRIDE)
    ].copy()

    fit_audit["audit_split"] = "inner_fit_subsampled"
    dev["audit_split"] = "inner_dev"

    audit = pd.concat(
        [fit_audit, dev],
        ignore_index=True,
    ).sort_values("anchor_index").reset_index(drop=True)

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

    static_adjacency = contract[
        "static_adjacency"
    ].astype(np.float64)

    train_end = int(
        metadata["split_boundaries"]["train_end"]
    )

    if int(audit["anchor_index"].max()) >= train_end:
        raise RuntimeError(
            "Audit contains outer validation/test anchor."
        )

    print("\n===== TRAFFIC-C1 CAUSAL RELATION TRANSFORM AUDIT =====")
    print("Outer validation usage: none")
    print("Outer test usage: none")
    print(
        f"Audited anchors: {len(audit)} "
        f"(fit subsampled={len(fit_audit)}, "
        f"dev full={len(dev)})"
    )
    print(
        "Transforms: causal weekly baseline, residual, "
        "fast/slow EMA innovation, road-constrained lag graph."
    )

    baseline, prior_weekly_count = causal_weekly_baseline(
        values=values,
        timestamps=timestamps,
    )

    residual = values - baseline

    fast = causal_ema(
        values=residual,
        span=FAST_EMA_SPAN,
    )

    slow = causal_ema(
        values=residual,
        span=SLOW_EMA_SPAN,
    )

    innovation = fast - slow

    source, target, road_weight = prepare_road_edges(
        static_adjacency=static_adjacency
    )

    road_support = np.zeros_like(
        static_adjacency,
        dtype=bool,
    )

    road_support[target, source] = True
    np.fill_diagonal(road_support, False)

    print(
        f"Road candidate edges retained: {len(source)}"
    )
    print(
        f"Fast EMA span: {FAST_EMA_SPAN} steps; "
        f"slow EMA span: {SLOW_EMA_SPAN} steps."
    )

    rows: list[dict] = []

    for count, item in audit.iterrows():
        anchor = int(item["anchor_index"])

        old_end = anchor - LOCAL_STEPS
        old_start = old_end - OLDER_HISTORY_STEPS

        local_start = anchor - LOCAL_STEPS
        local_end = anchor

        if old_start < 0:
            continue

        if (
            prior_weekly_count[anchor]
            < MIN_WEEKLY_BASELINE_OBSERVATIONS
        ):
            continue

        raw_old = topk_correlation_graph(
            values[old_start:old_end],
            top_k=TOP_K_CORR,
        )

        raw_local = topk_correlation_graph(
            values[local_start:local_end],
            top_k=TOP_K_CORR,
        )

        resid_old = topk_correlation_graph(
            residual[old_start:old_end],
            top_k=TOP_K_CORR,
        )

        resid_local = topk_correlation_graph(
            residual[local_start:local_end],
            top_k=TOP_K_CORR,
        )

        prop_old, prop_old_summary = (
            road_lagged_innovation_graph(
                innovation=innovation[old_start:old_end],
                source=source,
                target=target,
            )
        )

        prop_local, prop_local_summary = (
            road_lagged_innovation_graph(
                innovation=innovation[local_start:local_end],
                source=source,
                target=target,
            )
        )

        row = {
            "anchor_index": anchor,
            "timestamp": str(timestamps[anchor]),
            "calendar_date": str(
                timestamps[anchor].date()
            ),
            "audit_split": str(item["audit_split"]),
            "oracle_action": str(item["oracle_action"]),
            "oracle_margin": action_margin(item),
            "loss_retrieve": float(item["loss_retrieve"]),
            "loss_repair": float(item["loss_repair"]),
            "loss_reset": float(item["loss_reset"]),
            "weekly_baseline_prior_count": int(
                prior_weekly_count[anchor]
            ),
            "current_raw_speed_mean": float(
                values[anchor - 1].mean()
            ),
            "current_residual_mean": float(
                residual[anchor - 1].mean()
            ),
            "current_residual_abs_mean": float(
                np.abs(residual[anchor - 1]).mean()
            ),
            "current_innovation_abs_mean": float(
                np.abs(innovation[anchor - 1]).mean()
            ),
            "current_innovation_std": float(
                innovation[anchor - 1].std()
            ),
        }

        for prefix, old_graph, local_graph, directed in [
            (
                "raw_corr",
                raw_old,
                raw_local,
                False,
            ),
            (
                "residual_corr",
                resid_old,
                resid_local,
                False,
            ),
            (
                "road_lag_innovation",
                prop_old,
                prop_local,
                True,
            ),
        ]:
            metrics = graph_metrics(
                old_graph=old_graph,
                local_graph=local_graph,
                road_support=road_support,
                directed=directed,
            )

            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value

        for prefix, summary in [
            ("road_lag_old", prop_old_summary),
            ("road_lag_local", prop_local_summary),
        ]:
            for key, value in summary.items():
                row[f"{prefix}_{key}"] = value

        rows.append(row)

        if (count + 1) % 25 == 0 or (
            count + 1 == len(audit)
        ):
            print(
                f"[OK] relation audit: "
                f"{count + 1}/{len(audit)}"
            )

    table = pd.DataFrame(rows)

    if table.empty:
        raise RuntimeError(
            "No valid C1 relation-audit anchors."
        )

    relation_metric_columns = [
        column
        for column in table.columns
        if (
            column.startswith("raw_corr_")
            or column.startswith("residual_corr_")
            or column.startswith("road_lag_")
            or column.startswith("current_")
        )
    ]

    profile = (
        table.groupby(
            ["audit_split", "oracle_action"],
            dropna=False,
        )[relation_metric_columns]
        .mean()
        .reset_index()
    )

    dev_table = table[
        table["audit_split"].eq("inner_dev")
    ].copy()

    dev_repair = dev_table[
        dev_table["oracle_action"].eq("repair")
    ]

    dev_nonrepair = dev_table[
        ~dev_table["oracle_action"].eq("repair")
    ]

    contrast_rows: list[dict] = []

    for metric in relation_metric_columns:
        repair_mean = float(dev_repair[metric].mean())
        other_mean = float(dev_nonrepair[metric].mean())

        pooled_std = np.sqrt(
            0.5 * (
                float(dev_repair[metric].var(ddof=1))
                + float(dev_nonrepair[metric].var(ddof=1))
            )
        )

        contrast_rows.append(
            {
                "metric": metric,
                "inner_dev_repair_mean": repair_mean,
                "inner_dev_nonrepair_mean": other_mean,
                "repair_minus_nonrepair": (
                    repair_mean - other_mean
                ),
                "cohen_d_repair_vs_nonrepair": (
                    (repair_mean - other_mean)
                    / max(pooled_std, EPS)
                ),
                "n_repair": int(len(dev_repair)),
                "n_nonrepair": int(len(dev_nonrepair)),
            }
        )

    contrast = pd.DataFrame(contrast_rows)

    top_contrasts = contrast.reindex(
        contrast["cohen_d_repair_vs_nonrepair"]
        .abs()
        .sort_values(ascending=False)
        .index
    )

    table.to_csv(
        OUT_DIR / "relation_transform_anchor_metrics.csv",
        index=False,
    )

    profile.to_csv(
        OUT_DIR / "relation_transform_oracle_profiles.csv",
        index=False,
    )

    contrast.to_csv(
        OUT_DIR / "inner_dev_repair_vs_nonrepair_contrasts.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Traffic-C1 causal relation-object audit; "
            "no gate fitting and no new predictor training."
        ),
        "outer_validation_usage": "none",
        "outer_test_usage": "none",
        "oracle_labels": (
            "Traffic-B retrospective operator-space oracle actions, "
            "used only for diagnosis."
        ),
        "causal_baseline": (
            "Previous same day-of-week and 5-minute time-slot "
            "average, updated online after each observation."
        ),
        "minimum_prior_weekly_observations": (
            MIN_WEEKLY_BASELINE_OBSERVATIONS
        ),
        "fast_ema_span_steps": FAST_EMA_SPAN,
        "slow_ema_span_steps": SLOW_EMA_SPAN,
        "road_edge_cap": MAX_ROAD_EDGES,
        "lag_steps": LAG_STEPS,
        "raw_relation": (
            "Top-k raw-speed correlation graph."
        ),
        "residual_relation": (
            "Top-k causal seasonal-residual correlation graph."
        ),
        "propagation_relation": (
            "Road-constrained lagged innovation graph."
        ),
        "purpose": (
            "Determine whether transformed relation objects reveal "
            "more localized and action-associated structural shifts "
            "before building a new shared predictor."
        ),
        "confirmatory_claim_allowed": False,
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== TRAFFIC-C1 ORACLE PROFILES =====")
    profile_columns = [
        "audit_split",
        "oracle_action",
        "raw_corr_graph_old_local_drift_fro",
        "residual_corr_graph_old_local_drift_fro",
        "road_lag_innovation_graph_old_local_drift_fro",
        "raw_corr_graph_delta_top50_energy_fraction",
        "residual_corr_graph_delta_top50_energy_fraction",
        "road_lag_innovation_graph_delta_top50_energy_fraction",
        "raw_corr_graph_local_road_mass_fraction",
        "residual_corr_graph_local_road_mass_fraction",
        "road_lag_innovation_graph_local_road_mass_fraction",
        "current_innovation_abs_mean",
    ]

    available_profile_columns = [
        column
        for column in profile_columns
        if column in profile.columns
    ]

    print(
        profile[
            available_profile_columns
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C1 INNER-DEV REPAIR CONTRASTS =====")
    print(
        top_contrasts.head(15)
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TRAFFIC-C1 SANITY =====")
    print(
        f"valid audited anchors={len(table)}, "
        f"inner-dev repair anchors={len(dev_repair)}, "
        f"inner-dev nonrepair anchors={len(dev_nonrepair)}"
    )
    print(
        "Interpretation: this audit cannot claim prediction gain. "
        "It only tests whether causal transforms expose a more "
        "localized and action-associated relation geometry."
    )

    print(f"\n[OK] Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
