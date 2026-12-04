from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "frozen_benchmark_v1"
    / "frozen_masked_repair_v2_benchmark.csv"
)

CALIBRATION_SCRIPT = (
    ROOT
    / "implementation"
    / "64_calibrate_masked_repair_v2_matched_drift.py"
)

OUT_DIR = (
    ROOT
    / "results"
    / "synthetic_rpr_partial_observability_v2"
    / "shared_backbone_rpr_v2_audit"
)

CACHE_PATH = OUT_DIR / "replayed_train_val_payload.npz"

# ------------------------------------------------------------
# Fixed V2-A protocol.
#
# This is a shared-branch semantics audit, not a final benchmark.
# Test rows are excluded from replay and evaluation.
# ------------------------------------------------------------
SEED = 20261001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_DIM = 64
BATCH_SIZE = 64
EPOCHS = 220
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4

# Repair is a paid intervention. This prevents the nested P branch
# from trivially subsuming Retrieve at zero innovation cost.
REPAIR_BUDGET_WEIGHT = 0.010

EXPECTED_ACTION = {
    "recurrent": "retrieve",
    "repairable": "repair",
    "novel": "reset",
}

ACTIONS = ["retrieve", "repair", "reset"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing module: {path}")

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {name}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay_episode(
    calibration_module,
    source_module,
    row: pd.Series,
) -> dict:
    """
    Exact replay of the frozen V2 world up through:
      old history -> transported memory -> local masked evidence -> eval.

    The old masked low-rank Repair is intentionally not replayed:
    V2-A defines a new shared-backbone R/P/Z branch family.
    """
    rng = np.random.default_rng(int(row["episode_seed"]))

    old_truth = source_module.stable_symmetric_operator(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transport = source_module.make_permutation(
        rng=rng,
        n_nodes=source_module.N_NODES,
    )

    transported_truth = transport @ old_truth @ transport.T
    regime = str(row["regime"])
    novel_mix = float(row["novel_mix"])

    if regime == "recurrent":
        current_truth = transported_truth

    elif regime == "repairable":
        current_truth, _ = source_module.current_operator(
            rng=rng,
            regime="repairable",
            transported_truth=transported_truth,
            delta_norm=calibration_module.DELTA_NORM,
            repair_rank=calibration_module.REPAIR_RANK,
        )

    elif regime == "novel":
        current_truth, _ = calibration_module.build_novel_truth(
            source_module=source_module,
            rng=rng,
            transported_truth=transported_truth,
            novel_mix=novel_mix,
        )

    else:
        raise ValueError(f"Unknown regime: {regime}")

    x_history, y_history = source_module.simulate_pairs(
        rng=rng,
        operator=old_truth,
        n_samples=source_module.N_HISTORY,
        noise_std=calibration_module.NOISE_STD,
    )

    old_estimate = source_module.ridge_operator(
        x=x_history,
        y=y_history,
        ridge=source_module.RIDGE,
    )

    retrieved = transport @ old_estimate @ transport.T

    x_local, y_local = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=calibration_module.N_LOCAL,
        noise_std=calibration_module.NOISE_STD,
    )

    observation_mask = source_module.make_output_observation_mask(
        rng=rng,
        n_nodes=source_module.N_NODES,
        n_samples=calibration_module.N_LOCAL,
        observation_probability=(
            calibration_module.OBSERVATION_PROBABILITY
        ),
    )

    reset, reset_diag = source_module.masked_rowwise_ridge_operator(
        x=x_local,
        y=y_local,
        observation_mask=observation_mask,
        ridge=source_module.RIDGE,
    )

    x_eval, y_eval = source_module.simulate_pairs(
        rng=rng,
        operator=current_truth,
        n_samples=source_module.N_EVAL,
        noise_std=calibration_module.NOISE_STD,
    )

    for name, array in {
        "retrieve": retrieved,
        "reset": reset,
        "x_eval": x_eval,
        "y_eval": y_eval,
    }.items():
        if not np.isfinite(array).all():
            raise RuntimeError(f"Non-finite replay payload: {name}")

    return {
        "retrieve": retrieved.astype(np.float32),
        "reset": reset.astype(np.float32),
        "x_eval": x_eval.astype(np.float32),
        "y_eval": y_eval.astype(np.float32),
        "mean_row_observations": float(
            reset_diag["mean_row_observations"]
        ),
    }


def build_or_load_payload():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists():
        cache = np.load(CACHE_PATH, allow_pickle=True)

        print(f"[OK] Loaded replay cache: {CACHE_PATH}")

        return {
            key: cache[key]
            for key in cache.files
        }

    benchmark = pd.read_csv(BENCHMARK_PATH)

    # The frozen test split is explicitly excluded before replay.
    frame = benchmark[
        benchmark["split"].isin(["train", "val"])
    ].copy()

    frame = frame.sort_values(
        ["split", "regime", "candidate_id"]
    ).reset_index(drop=True)

    calibration_module = load_module(
        CALIBRATION_SCRIPT,
        "masked_repair_v2_calibration",
    )

    diagnostic_module = calibration_module.load_diagnostic_module()
    source_module = diagnostic_module.load_source_module()

    replayed = []

    print(
        "\n===== REPLAY FROZEN SYNTHETIC TRAIN/VAL EPISODES ====="
    )
    print(
        "Frozen test rows are excluded before replay."
    )
    print(f"Replay episodes: {len(frame)}")

    for count, (_, row) in enumerate(frame.iterrows(), start=1):
        replayed.append(
            replay_episode(
                calibration_module=calibration_module,
                source_module=source_module,
                row=row,
            )
        )

        if count % 250 == 0 or count == len(frame):
            print(f"[OK] Replayed {count}/{len(frame)}")

    payload = {
        "retrieve": np.stack(
            [item["retrieve"] for item in replayed],
            axis=0,
        ),
        "reset": np.stack(
            [item["reset"] for item in replayed],
            axis=0,
        ),
        "x_eval": np.stack(
            [item["x_eval"] for item in replayed],
            axis=0,
        ),
        "y_eval": np.stack(
            [item["y_eval"] for item in replayed],
            axis=0,
        ),
        "mean_row_observations": np.asarray(
            [item["mean_row_observations"] for item in replayed],
            dtype=np.float32,
        ),
        "split": frame["split"].to_numpy(dtype=str),
        "regime": frame["regime"].to_numpy(dtype=str),
        "candidate_id": frame["candidate_id"].to_numpy(
            dtype=np.int64
        ),
        "episode_seed": frame["episode_seed"].astype(
            "uint64"
        ).to_numpy(),
    }

    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[OK] Saved replay cache: {CACHE_PATH}")

    return payload


class SharedRPR(nn.Module):
    """
    Shared backbone with three memory interventions.

      Z: no transported memory
      R: transported historical memory
      P: transported memory + budgeted learned innovation

    Encoder, fusion module, and decoder are fully shared.
    Only the injected memory differs.
    """

    def __init__(self, n_nodes: int) -> None:
        super().__init__()

        self.n_nodes = n_nodes
        matrix_dim = n_nodes * n_nodes

        self.evidence_encoder = nn.Sequential(
            nn.Linear(matrix_dim + 1, LATENT_DIM),
            nn.LayerNorm(LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.GELU(),
        )

        self.memory_encoder = nn.Sequential(
            nn.Linear(matrix_dim, LATENT_DIM),
            nn.LayerNorm(LATENT_DIM),
            nn.GELU(),
        )

        self.innovation_net = nn.Sequential(
            nn.Linear(2 * LATENT_DIM, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )

        self.alpha_net = nn.Sequential(
            nn.Linear(2 * LATENT_DIM, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.Sigmoid(),
        )

        self.shared_fusion = nn.Sequential(
            nn.Linear(2 * LATENT_DIM, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.GELU(),
        )

        self.shared_decoder = nn.Linear(
            LATENT_DIM,
            matrix_dim,
        )

    def decode_operator(
        self,
        evidence_state: torch.Tensor,
        memory_injection: torch.Tensor,
    ) -> torch.Tensor:
        hidden = evidence_state + self.shared_fusion(
            torch.cat(
                [evidence_state, memory_injection],
                dim=-1,
            )
        )

        raw = self.shared_decoder(hidden).view(
            -1,
            self.n_nodes,
            self.n_nodes,
        )

        # Same operator parameterization for all three actions.
        operator = 0.80 * torch.tanh(raw)
        operator = 0.5 * (
            operator + operator.transpose(1, 2)
        )

        diagonal = torch.diagonal(
            operator,
            dim1=1,
            dim2=2,
        )

        return operator - torch.diag_embed(diagonal)

    def forward(
        self,
        reset_operator: torch.Tensor,
        retrieve_operator: torch.Tensor,
        mean_row_observations: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = reset_operator.shape[0]

        local_scale = mean_row_observations.view(
            batch_size,
            1,
        )

        evidence_input = torch.cat(
            [
                reset_operator.flatten(start_dim=1),
                local_scale,
            ],
            dim=1,
        )

        evidence = self.evidence_encoder(evidence_input)
        memory = self.memory_encoder(
            retrieve_operator.flatten(start_dim=1)
        )

        innovation_input = torch.cat(
            [evidence, memory],
            dim=1,
        )

        raw_innovation = self.innovation_net(
            innovation_input
        )

        alpha = self.alpha_net(innovation_input)
        admitted_innovation = alpha * raw_innovation

        return {
            "reset": self.decode_operator(
                evidence,
                torch.zeros_like(memory),
            ),
            "retrieve": self.decode_operator(
                evidence,
                memory,
            ),
            "repair": self.decode_operator(
                evidence,
                memory + admitted_innovation,
            ),
            "alpha": alpha,
            "innovation": admitted_innovation,
            "innovation_budget": (
                admitted_innovation.pow(2).mean(dim=1)
            ),
        }


def predict_from_operator(
    operator: torch.Tensor,
    x_eval: torch.Tensor,
) -> torch.Tensor:
    """
    Operator shape: [batch, node_out, node_in]
    Evaluation inputs from simulate_pairs are cached as:
        [batch, node_in, evaluation_pair]

    Therefore:
        Y[b, i, t] = sum_j A[b, i, j] X[b, j, t].
    """
    if operator.ndim != 3 or x_eval.ndim != 3:
        raise RuntimeError(
            "Expected operator and x_eval to both be rank-3 tensors. "
            f"Got operator={tuple(operator.shape)}, "
            f"x_eval={tuple(x_eval.shape)}"
        )

    if operator.shape[0] != x_eval.shape[0]:
        raise RuntimeError(
            "Batch mismatch between operator and x_eval: "
            f"{tuple(operator.shape)} vs {tuple(x_eval.shape)}"
        )

    if operator.shape[2] != x_eval.shape[1]:
        raise RuntimeError(
            "Node-axis mismatch: expected x_eval shape "
            "[batch, node, time]. "
            f"Got operator={tuple(operator.shape)}, "
            f"x_eval={tuple(x_eval.shape)}"
        )

    return torch.einsum(
        "bij,bjt->bit",
        operator,
        x_eval,
    )


def branch_episode_mse(
    operator: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
) -> torch.Tensor:
    prediction = predict_from_operator(operator, x_eval)

    if prediction.shape != y_eval.shape:
        raise RuntimeError(
            "Prediction/target shape mismatch: "
            f"prediction={tuple(prediction.shape)}, "
            f"target={tuple(y_eval.shape)}"
        )

    return (
        (prediction - y_eval)
        .pow(2)
        .mean(dim=(1, 2))
    )


def train_model(payload: dict):
    train_mask = payload["split"] == "train"

    train_dataset = TensorDataset(
        torch.from_numpy(payload["reset"][train_mask]),
        torch.from_numpy(payload["retrieve"][train_mask]),
        torch.from_numpy(
            payload["mean_row_observations"][train_mask]
        ),
        torch.from_numpy(payload["x_eval"][train_mask]),
        torch.from_numpy(payload["y_eval"][train_mask]),
    )

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    n_nodes = int(payload["reset"].shape[1])
    model = SharedRPR(n_nodes=n_nodes).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print("\n===== TRAIN SHARED R/P/Z BACKBONE =====")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        running = {
            "total": 0.0,
            "reset": 0.0,
            "retrieve": 0.0,
            "repair": 0.0,
            "budget": 0.0,
            "n": 0,
        }

        for reset, retrieve, obs, x_eval, y_eval in loader:
            reset = reset.to(DEVICE)
            retrieve = retrieve.to(DEVICE)
            obs = obs.to(DEVICE)
            x_eval = x_eval.to(DEVICE)
            y_eval = y_eval.to(DEVICE)

            optimizer.zero_grad()

            output = model(
                reset_operator=reset,
                retrieve_operator=retrieve,
                mean_row_observations=obs,
            )

            loss_z = branch_episode_mse(
                output["reset"],
                x_eval,
                y_eval,
            ).mean()

            loss_r = branch_episode_mse(
                output["retrieve"],
                x_eval,
                y_eval,
            ).mean()

            loss_p = branch_episode_mse(
                output["repair"],
                x_eval,
                y_eval,
            ).mean()

            budget = output["innovation_budget"].mean()

            loss = (
                loss_z
                + loss_r
                + loss_p
                + REPAIR_BUDGET_WEIGHT * budget
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            batch_n = reset.shape[0]

            running["total"] += float(loss.item()) * batch_n
            running["reset"] += float(loss_z.item()) * batch_n
            running["retrieve"] += float(loss_r.item()) * batch_n
            running["repair"] += float(loss_p.item()) * batch_n
            running["budget"] += float(budget.item()) * batch_n
            running["n"] += batch_n

        if epoch % 25 == 0 or epoch == 1:
            n = max(running["n"], 1)

            print(
                f"epoch={epoch:03d} "
                f"total={running['total']/n:.6f} "
                f"Z={running['reset']/n:.6f} "
                f"R={running['retrieve']/n:.6f} "
                f"P={running['repair']/n:.6f} "
                f"budget={running['budget']/n:.6f}"
            )

    return model.eval()


@torch.no_grad()
def evaluate_split(
    model: SharedRPR,
    payload: dict,
    split_name: str,
) -> pd.DataFrame:
    mask = payload["split"] == split_name

    reset = torch.from_numpy(payload["reset"][mask]).to(
        DEVICE
    )
    retrieve = torch.from_numpy(
        payload["retrieve"][mask]
    ).to(DEVICE)
    obs = torch.from_numpy(
        payload["mean_row_observations"][mask]
    ).to(DEVICE)
    x_eval = torch.from_numpy(payload["x_eval"][mask]).to(
        DEVICE
    )
    y_eval = torch.from_numpy(payload["y_eval"][mask]).to(
        DEVICE
    )

    output = model(
        reset_operator=reset,
        retrieve_operator=retrieve,
        mean_row_observations=obs,
    )

    task_z = branch_episode_mse(
        output["reset"],
        x_eval,
        y_eval,
    ).cpu().numpy()

    task_r = branch_episode_mse(
        output["retrieve"],
        x_eval,
        y_eval,
    ).cpu().numpy()

    task_p = branch_episode_mse(
        output["repair"],
        x_eval,
        y_eval,
    ).cpu().numpy()

    budget = output["innovation_budget"].cpu().numpy()
    alpha_mean = output["alpha"].mean(dim=1).cpu().numpy()

    # Repair is a paid intervention.
    utility_z = task_z
    utility_r = task_r
    utility_p = task_p + REPAIR_BUDGET_WEIGHT * budget

    utility_stack = np.column_stack(
        [utility_r, utility_p, utility_z]
    )

    chosen_index = np.argmin(utility_stack, axis=1)
    oracle_action = np.asarray(ACTIONS, dtype=object)[
        chosen_index
    ]

    oracle_utility = utility_stack[
        np.arange(len(utility_stack)),
        chosen_index,
    ]

    frame = pd.DataFrame(
        {
            "candidate_id": payload["candidate_id"][mask],
            "episode_seed": payload["episode_seed"][mask],
            "split": split_name,
            "regime": payload["regime"][mask],
            "expected_action": [
                EXPECTED_ACTION[str(regime)]
                for regime in payload["regime"][mask]
            ],
            "loss_retrieve_task": task_r,
            "loss_repair_task": task_p,
            "loss_reset_task": task_z,
            "repair_budget": budget,
            "repair_alpha_mean": alpha_mean,
            "utility_retrieve": utility_r,
            "utility_repair": utility_p,
            "utility_reset": utility_z,
            "oracle_action": oracle_action,
            "oracle_utility": oracle_utility,
        }
    )

    frame["oracle_matches_expected"] = (
        frame["oracle_action"]
        == frame["expected_action"]
    ).astype(int)

    for action, utility_col in [
        ("retrieve", "utility_retrieve"),
        ("repair", "utility_repair"),
        ("reset", "utility_reset"),
    ]:
        frame[f"always_{action}_regret"] = (
            frame[utility_col] - frame["oracle_utility"]
        )

    return frame


def summarize(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    rows = []

    for regime, group in frame.groupby("regime", sort=True):
        row = {
            "split": split_name,
            "regime": regime,
            "n": int(len(group)),
            "expected_action": str(
                group["expected_action"].iloc[0]
            ),
            "expected_action_fraction": float(
                group["oracle_matches_expected"].mean()
            ),
            "mean_task_retrieve": float(
                group["loss_retrieve_task"].mean()
            ),
            "mean_task_repair": float(
                group["loss_repair_task"].mean()
            ),
            "mean_task_reset": float(
                group["loss_reset_task"].mean()
            ),
            "mean_utility_retrieve": float(
                group["utility_retrieve"].mean()
            ),
            "mean_utility_repair": float(
                group["utility_repair"].mean()
            ),
            "mean_utility_reset": float(
                group["utility_reset"].mean()
            ),
            "mean_repair_budget": float(
                group["repair_budget"].mean()
            ),
            "mean_repair_alpha": float(
                group["repair_alpha_mean"].mean()
            ),
        }

        for action in ACTIONS:
            row[f"oracle_{action}_fraction"] = float(
                np.mean(group["oracle_action"] == action)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def collapse_audit(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for regime, group in frame.groupby("regime", sort=True):
        task_gap_pr = (
            group["loss_repair_task"]
            - group["loss_retrieve_task"]
        )

        utility_gap_pr = (
            group["utility_repair"]
            - group["utility_retrieve"]
        )

        rows.append(
            {
                "regime": regime,
                "mean_task_gap_repair_minus_retrieve": float(
                    task_gap_pr.mean()
                ),
                "mean_abs_task_gap_repair_retrieve": float(
                    np.abs(task_gap_pr).mean()
                ),
                "mean_utility_gap_repair_minus_retrieve": float(
                    utility_gap_pr.mean()
                ),
                "repair_budget_q50": float(
                    group["repair_budget"].median()
                ),
                "repair_alpha_q50": float(
                    group["repair_alpha_mean"].median()
                ),
                "repair_auto_shrinks": bool(
                    group["repair_budget"].median() < 1e-4
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Missing frozen benchmark: {BENCHMARK_PATH}"
        )

    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = build_or_load_payload()

    print("\n===== SHARED-BACKBONE R/P/Z V2-A =====")
    print("Scope: frozen synthetic train/val episodes only.")
    print("Test split: excluded from replay, training, and evaluation.")
    print(f"Device: {DEVICE}")
    print(f"Train episodes: {int(np.sum(payload['split'] == 'train'))}")
    print(f"Val episodes: {int(np.sum(payload['split'] == 'val'))}")
    print(
        "Repair budget weight: "
        f"{REPAIR_BUDGET_WEIGHT:.6f}"
    )

    model = train_model(payload)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": SEED,
            "latent_dim": LATENT_DIM,
            "repair_budget_weight": REPAIR_BUDGET_WEIGHT,
            "protocol": "shared_backbone_rpr_v2_audit",
        },
        OUT_DIR / "shared_rpr_v2_audit_model.pt",
    )

    train_frame = evaluate_split(model, payload, "train")
    val_frame = evaluate_split(model, payload, "val")

    train_summary = summarize(train_frame, "train")
    val_summary = summarize(val_frame, "val")
    val_collapse = collapse_audit(val_frame)

    train_frame.to_csv(
        OUT_DIR / "train_shared_branch_losses.csv",
        index=False,
    )

    val_frame.to_csv(
        OUT_DIR / "val_shared_branch_losses.csv",
        index=False,
    )

    train_summary.to_csv(
        OUT_DIR / "train_regime_summary.csv",
        index=False,
    )

    val_summary.to_csv(
        OUT_DIR / "val_regime_summary.csv",
        index=False,
    )

    val_collapse.to_csv(
        OUT_DIR / "val_branch_collapse_audit.csv",
        index=False,
    )

    protocol = {
        "scope": (
            "Shared-backbone R/P/Z branch-semantics audit on the "
            "existing frozen synthetic benchmark train/val episodes."
        ),
        "test_usage": (
            "Excluded from replay, training, and evaluation."
        ),
        "episode_identity": [
            "episode_seed",
            "regime",
            "novel_mix",
            "candidate_id",
            "frozen split",
        ],
        "shared_modules": [
            "evidence_encoder",
            "memory_encoder",
            "shared_fusion",
            "shared_decoder",
        ],
        "interventions": {
            "reset": "zero memory injection",
            "retrieve": "transported historical memory injection",
            "repair": (
                "transported memory plus sigmoid-gated learned "
                "innovation injection"
            ),
        },
        "repair_utility": (
            "task MSE + repair_budget_weight * admitted innovation "
            "squared norm"
        ),
        "repair_budget_weight": REPAIR_BUDGET_WEIGHT,
        "interpretation_limit": (
            "This is not a final performance comparison against "
            "the old linear benchmark. It audits whether shared "
            "branch semantics can preserve a non-degenerate R/P/Z "
            "action landscape."
        ),
    }

    (
        OUT_DIR / "protocol.json"
    ).write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n===== VALIDATION REGIME SUMMARY =====")
    print(val_summary.to_string(index=False))

    print("\n===== VALIDATION BRANCH-COLLAPSE AUDIT =====")
    print(val_collapse.to_string(index=False))

    print("\n===== VALIDATION STATIC-UTILITY REGRET =====")
    static_rows = []

    for action in ACTIONS:
        static_rows.append(
            {
                "policy": f"always_{action}",
                "mean_regret": float(
                    val_frame[
                        f"always_{action}_regret"
                    ].mean()
                ),
                "median_regret": float(
                    val_frame[
                        f"always_{action}_regret"
                    ].median()
                ),
            }
        )

    print(
        pd.DataFrame(static_rows)
        .sort_values("mean_regret")
        .to_string(index=False)
    )

    print("\n===== REPORTING RULE =====")
    print(
        "- A valid result requires nontrivial R/P/Z oracle support "
        "on validation and non-collapsed Repair budget."
    )
    print(
        "- If Repair collapses to Retrieve, the budgeted nested "
        "intervention is insufficient; do not add a Gate."
    )
    print(
        "- If Reset/Retrieve/Repair have no expected-regime "
        "alignment, shared semantics must be revised before OOD "
        "or traffic transfer."
    )

    print(
        "\n[OK] Validation losses: "
        f"{OUT_DIR / 'val_shared_branch_losses.csv'}"
    )
    print(
        "[OK] Validation summary: "
        f"{OUT_DIR / 'val_regime_summary.csv'}"
    )
    print(
        "[OK] Collapse audit: "
        f"{OUT_DIR / 'val_branch_collapse_audit.csv'}"
    )


if __name__ == "__main__":
    main()
