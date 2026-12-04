from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"
MANIFEST_PATH = (
    ROOT
    / "metadata"
    / "chbmit_v2_forward_bridge_manifest.csv"
)

RESULT_ROOT = ROOT / "results" / "shared_retrieve_reset_v2_bridge"
CHECKPOINT_ROOT = ROOT / "checkpoints" / "shared_retrieve_reset_v2_bridge"

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

N_NODES = 18
N_FEATURES = 9
ACTIVITY_INDEX = 6


@dataclass
class RecordSpec:
    patient: str
    recording: str
    recording_index: int
    split: str
    cache_path: Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def parse_recording_index(recording: str) -> int:
    match = re.search(r"_(\d+)\.edf$", recording, flags=re.IGNORECASE)

    if not match:
        raise ValueError(f"Cannot parse recording index from {recording}")

    return int(match.group(1))


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)

    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(
            x[..., ACTIVITY_INDEX],
            a_min=0.0,
            a_max=None,
        )
    )

    return x


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "X": transform_features(z["X"]),
            "A": z["A"].astype(np.float32),
            "label": z["label"].astype(np.float32),
            "selected_for_training": z[
                "selected_for_training"
            ].astype(bool),
            "eval_include": z["eval_include"].astype(bool),
            "is_guard_bridge": z["is_guard_bridge"].astype(bool),
            "window_index": z["window_index"].astype(np.int32),
            "window_start_sec": z[
                "window_start_sec"
            ].astype(np.float32),
            "window_end_sec": z[
                "window_end_sec"
            ].astype(np.float32),
            "sequence_id": z["sequence_id"].astype(np.int32),
        }


def split_sequences(
    cache: dict[str, np.ndarray],
) -> list[dict[str, np.ndarray]]:
    parts = []

    for sequence_id in np.unique(cache["sequence_id"]):
        mask = cache["sequence_id"] == sequence_id
        parts.append({key: value[mask] for key, value in cache.items()})

    return parts


def build_specs(patient: str) -> list[RecordSpec]:
    manifest = pd.read_csv(MANIFEST_PATH)

    sub = manifest[
        (manifest["patient"] == patient)
        & manifest["forward_include"].astype(bool)
    ].copy()

    specs = []

    for recording, group in sub.groupby("recording", sort=False):
        split_values = group["split"].dropna().unique()

        if len(split_values) != 1:
            raise RuntimeError(
                f"Inconsistent split in {patient}/{recording}: "
                f"{split_values}"
            )

        path = cache_path(patient, recording)

        if not path.exists():
            raise FileNotFoundError(f"Missing cache: {path}")

        specs.append(
            RecordSpec(
                patient=patient,
                recording=recording,
                recording_index=parse_recording_index(recording),
                split=str(split_values[0]),
                cache_path=path,
            )
        )

    return sorted(specs, key=lambda item: item.recording_index)


def compute_train_normalizer(
    specs: list[RecordSpec],
) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros(N_FEATURES, dtype=np.float64)
    sumsq = np.zeros(N_FEATURES, dtype=np.float64)
    count = 0

    for spec in specs:
        if spec.split != "train":
            continue

        x = load_cache(spec.cache_path)["X"].astype(np.float64)

        sums += x.sum(axis=(0, 1))
        sumsq += np.square(x).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]

    mean = sums / count
    var = np.maximum(sumsq / count - np.square(mean), 1e-8)
    std = np.sqrt(var)

    return mean.astype(np.float32), std.astype(np.float32)


def normalize_x(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (
        (x - mean[None, None, :])
        / std[None, None, :]
    ).astype(np.float32)


def to_tensor(
    array: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    return torch.from_numpy(array).to(
        device=device,
        non_blocking=True,
    )


def row_normalize(a: torch.Tensor) -> torch.Tensor:
    degree = a.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return a / degree


class SharedGraphEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.linear1 = nn.Linear(N_FEATURES, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inputs:
            x: [T, N, F]
            a: [T, N, N]

        Output:
            node evidence [T, N, H].
        """
        a_norm = row_normalize(a)

        h = torch.bmm(a_norm, x)
        h = self.linear1(h)
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.dropout(h)

        h = torch.bmm(a_norm, h)
        h = self.linear2(h)
        h = self.norm2(h)
        h = F.gelu(h)
        h = self.dropout(h)

        return h


class SharedRetrieveResetModel(nn.Module):
    """
    Shared-parameter counterfactual memory model.

    Reset path:
        h_t^Z = GRUCell(z_t, 0)

    Retrieve path:
        h_t^R = GRUCell(z_t, h_{t-1}^R)

    The graph encoder, GRUCell, and prediction head are identical for both
    actions. Only the memory input differs.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.encoder = SharedGraphEncoder(
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.node_update = nn.GRUCell(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.hidden_dim = hidden_dim

    def readout(self, node_state: torch.Tensor) -> torch.Tensor:
        graph_state = node_state.mean(dim=0)
        return self.head(graph_state).squeeze(-1)

    def forward_sequence(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        detach_every: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return:
            reset_logits:    [T]
            retrieve_logits: [T]

        The caller is responsible for calling this separately for each
        stored sequence_id. Thus no state crosses an exclusion boundary.
        """
        evidence = self.encoder(x, a)

        n_nodes = evidence.shape[1]
        device = evidence.device
        dtype = evidence.dtype

        retrieve_state = torch.zeros(
            n_nodes,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )

        zero_memory = torch.zeros_like(retrieve_state)

        reset_logits = []
        retrieve_logits = []

        for t in range(evidence.shape[0]):
            reset_state = self.node_update(
                evidence[t],
                zero_memory,
            )

            retrieve_state = self.node_update(
                evidence[t],
                retrieve_state,
            )

            reset_logits.append(self.readout(reset_state))
            retrieve_logits.append(self.readout(retrieve_state))

            # Forward memory remains continuous. Only the autograd graph
            # is truncated to prevent sparse supervision from propagating
            # through thousands of recurrent windows.
            if (
                detach_every is not None
                and detach_every > 0
                and (t + 1) % detach_every == 0
            ):
                retrieve_state = retrieve_state.detach()

        return (
            torch.stack(reset_logits),
            torch.stack(retrieve_logits),
        )


def binary_metrics(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    result: dict[str, float] = {}

    if len(np.unique(y)) < 2:
        result["auroc"] = float("nan")
        result["auprc"] = float("nan")
    else:
        result["auroc"] = float(roc_auc_score(y, p))
        result["auprc"] = float(average_precision_score(y, p))

    result["brier"] = float(brier_score_loss(y, p))

    pred = p >= threshold

    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    result.update(
        {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
        }
    )

    return result


def select_threshold(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)

    if len(thresholds) == 0:
        return 0.5

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )

    return float(thresholds[int(np.nanargmax(f1))])


@torch.no_grad()
def predict_split(
    model: SharedRetrieveResetModel,
    specs: list[RecordSpec],
    split: str,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    rows = []

    for spec in specs:
        if spec.split != split:
            continue

        cache = load_cache(spec.cache_path)

        for seq in split_sequences(cache):
            x = normalize_x(seq["X"], mean, std)

            reset_logits, retrieve_logits = model.forward_sequence(
                to_tensor(x, device),
                to_tensor(seq["A"], device),
            )

            sequence_frame = pd.DataFrame(
                {
                    "patient": spec.patient,
                    "recording": spec.recording,
                    "recording_index": spec.recording_index,
                    "split": split,
                    "window_index": seq["window_index"],
                    "window_start_sec": seq["window_start_sec"],
                    "window_end_sec": seq["window_end_sec"],
                    "sequence_id": seq["sequence_id"],
                    "label": seq["label"].astype(int),
                    "eval_include": seq["eval_include"].astype(bool),
                    "is_guard_bridge": seq[
                        "is_guard_bridge"
                    ].astype(bool),
                    "p_reset": torch.sigmoid(
                        reset_logits
                    ).cpu().numpy(),
                    "p_retrieve": torch.sigmoid(
                        retrieve_logits
                    ).cpu().numpy(),
                }
            )

            # Guard windows update the hidden state but are excluded
            # from validation/test metrics and counterfactual losses.
            sequence_frame = sequence_frame[
                sequence_frame["eval_include"]
            ].drop(
                columns=["eval_include", "is_guard_bridge"]
            )

            rows.append(sequence_frame)

    if not rows:
        raise RuntimeError(f"No prediction rows for split={split}")

    return pd.concat(rows, ignore_index=True).sort_values(
        ["recording_index", "window_index"]
    ).reset_index(drop=True)


def train_patient(
    patient: str,
    seed: int,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    hidden_dim: int,
    dropout: float,
    pos_weight: float,
    tbptt_steps: int,
    device: torch.device,
) -> dict[str, float]:
    output_dir = (
        RESULT_ROOT
        / patient
        / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        CHECKPOINT_ROOT
        / patient
        / f"seed_{seed}.pt"
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    specs = build_specs(patient)
    mean, std = compute_train_normalizer(specs)

    np.savez(
        output_dir / "train_normalizer.npz",
        mean=mean,
        std=std,
    )

    model = SharedRetrieveResetModel(
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight,
            device=device,
        )
    )

    train_specs = [
        spec for spec in specs
        if spec.split == "train"
    ]

    best_score = -float("inf")
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
        total_count = 0

        shuffled = train_specs.copy()
        random.Random(seed + epoch).shuffle(shuffled)

        for spec in shuffled:
            cache = load_cache(spec.cache_path)

            for seq in split_sequences(cache):
                selected = seq["selected_for_training"]

                if not np.any(selected):
                    continue

                x = normalize_x(seq["X"], mean, std)

                x_t = to_tensor(x, device)
                a_t = to_tensor(seq["A"], device)
                y_t = to_tensor(seq["label"], device)

                selected_t = torch.from_numpy(selected).to(
                    device=device,
                    dtype=torch.bool,
                )

                optimizer.zero_grad(set_to_none=True)

                reset_logits, retrieve_logits = model.forward_sequence(
                    x_t,
                    a_t,
                    detach_every=tbptt_steps,
                )

                loss_reset = criterion(
                    reset_logits[selected_t],
                    y_t[selected_t],
                )

                loss_retrieve = criterion(
                    retrieve_logits[selected_t],
                    y_t[selected_t],
                )

                loss = 0.5 * (loss_reset + loss_retrieve)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

                n_selected = int(selected_t.sum().item())

                total_loss += float(loss.item()) * n_selected
                total_count += n_selected

        val_pred = predict_split(
            model,
            specs,
            "val",
            mean,
            std,
            device,
        )

        y_val = val_pred["label"].to_numpy()

        reset_val = binary_metrics(
            y_val,
            val_pred["p_reset"].to_numpy(),
            threshold=0.5,
        )

        retrieve_val = binary_metrics(
            y_val,
            val_pred["p_retrieve"].to_numpy(),
            threshold=0.5,
        )

        score = np.nanmean(
            [
                reset_val["auprc"],
                retrieve_val["auprc"],
            ]
        )

        train_loss = total_loss / max(total_count, 1)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_reset_auprc": reset_val["auprc"],
                "val_retrieve_auprc": retrieve_val["auprc"],
                "mean_val_auprc": score,
            }
        )

        print(
            f"[shared-RR/{patient}/seed={seed}] "
            f"epoch={epoch:03d} "
            f"loss={train_loss:.5f} "
            f"val_reset_AUPRC={reset_val['auprc']:.5f} "
            f"val_retrieve_AUPRC={retrieve_val['auprc']:.5f}"
        )

        if score > best_score + 1e-6:
            best_score = float(score)
            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "patient": patient,
                    "seed": seed,
                    "epoch": epoch,
                    "best_mean_val_auprc": best_score,
                    "mean": mean,
                    "std": std,
                    "hidden_dim": hidden_dim,
                    "dropout": dropout,
                },
                checkpoint_path,
            )
        else:
            wait += 1

        if wait >= patience:
            print(
                f"[EARLY STOP] shared-RR/{patient}: "
                f"epoch={epoch}, best={best_epoch}"
            )
            break

    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv",
        index=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    val_pred = predict_split(
        model,
        specs,
        "val",
        mean,
        std,
        device,
    )

    test_pred = predict_split(
        model,
        specs,
        "test",
        mean,
        std,
        device,
    )

    y_val = val_pred["label"].to_numpy()
    y_test = test_pred["label"].to_numpy()

    threshold_reset = select_threshold(
        y_val,
        val_pred["p_reset"].to_numpy(),
    )

    threshold_retrieve = select_threshold(
        y_val,
        val_pred["p_retrieve"].to_numpy(),
    )

    reset_test = binary_metrics(
        y_test,
        test_pred["p_reset"].to_numpy(),
        threshold_reset,
    )

    retrieve_test = binary_metrics(
        y_test,
        test_pred["p_retrieve"].to_numpy(),
        threshold_retrieve,
    )

    test_pred["loss_reset"] = -(
        test_pred["label"] * np.log(
            np.clip(test_pred["p_reset"], 1e-6, 1 - 1e-6)
        )
        + (1 - test_pred["label"]) * np.log(
            np.clip(1 - test_pred["p_reset"], 1e-6, 1 - 1e-6)
        )
    )

    test_pred["loss_retrieve"] = -(
        test_pred["label"] * np.log(
            np.clip(test_pred["p_retrieve"], 1e-6, 1 - 1e-6)
        )
        + (1 - test_pred["label"]) * np.log(
            np.clip(1 - test_pred["p_retrieve"], 1e-6, 1 - 1e-6)
        )
    )

    test_pred["oracle_action_rr"] = np.where(
        test_pred["loss_reset"] < test_pred["loss_retrieve"],
        "reset",
        "retrieve",
    )

    test_pred["oracle_loss_rr"] = np.minimum(
        test_pred["loss_reset"],
        test_pred["loss_retrieve"],
    )

    test_pred["reset_regret_rr"] = (
        test_pred["loss_reset"]
        - test_pred["oracle_loss_rr"]
    )

    test_pred["retrieve_regret_rr"] = (
        test_pred["loss_retrieve"]
        - test_pred["oracle_loss_rr"]
    )

    val_pred.to_csv(
        output_dir / "val_predictions.csv",
        index=False,
    )

    test_pred.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    summary = {
        "patient": patient,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_mean_val_auprc": best_score,
        "threshold_reset": threshold_reset,
        "threshold_retrieve": threshold_retrieve,
    }

    summary.update(
        {
            f"reset_test_{key}": value
            for key, value in reset_test.items()
        }
    )

    summary.update(
        {
            f"retrieve_test_{key}": value
            for key, value in retrieve_test.items()
        }
    )

    summary["test_reset_oracle_fraction"] = float(
        test_pred["oracle_action_rr"].eq("reset").mean()
    )

    summary["test_reset_oracle_fraction_positive"] = float(
        test_pred.loc[
            test_pred["label"] == 1,
            "oracle_action_rr",
        ]
        .eq("reset")
        .mean()
    )

    summary["mean_reset_regret_rr"] = float(
        test_pred["reset_regret_rr"].mean()
    )

    summary["mean_retrieve_regret_rr"] = float(
        test_pred["retrieve_regret_rr"].mean()
    )

    pd.DataFrame([summary]).to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    print(
        f"\n[TEST] shared-RR/{patient} "
        f"Reset AUPRC={summary['reset_test_auprc']:.5f} "
        f"Retrieve AUPRC={summary['retrieve_test_auprc']:.5f} "
        f"ResetOracle={summary['test_reset_oracle_fraction']:.4f}\n"
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument(
        "--tbptt-steps",
        type=int,
        default=60,
        help=(
            "Truncate the autograd graph every N forward windows while "
            "preserving continuous hidden-state values."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument(
        "--patients",
        nargs="+",
        default=PATIENTS,
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = (
        torch.device("cuda")
        if torch.cuda.is_available() and not args.cpu
        else torch.device("cpu")
    )

    torch.set_float32_matmul_precision("high")

    print("\n===== SHARED-BACKBONE RETRIEVE--RESET V2 BRIDGE CONTROL =====")
    print(f"Patients: {args.patients}")
    print(f"Device:   {device}")
    print(f"Seed:     {args.seed}")
    print(f"TBPTT:    {args.tbptt_steps} windows")
    print(
        "All action paths share encoder, node updater, and predictor. "
        "Only the memory input differs."
    )
    print(
        "V2 semantics: guard windows update memory but never enter "
        "training loss, validation metrics, or test metrics."
    )

    summaries = []

    for patient in args.patients:
        print("\n" + "=" * 88)
        print(f"TRAINING SHARED RETRIEVE--RESET V2 FOR {patient}")
        print("=" * 88)

        summaries.append(
            train_patient(
                patient=patient,
                seed=args.seed,
                epochs=args.epochs,
                patience=args.patience,
                lr=args.lr,
                weight_decay=args.weight_decay,
                hidden_dim=args.hidden_dim,
                dropout=args.dropout,
                pos_weight=args.pos_weight,
                tbptt_steps=args.tbptt_steps,
                device=device,
            )
        )

    out_dir = RESULT_ROOT / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(summaries)
    result.to_csv(
        out_dir / "patient_summary.csv",
        index=False,
    )

    aggregate = {
        "seed": args.seed,
        "n_patients": len(result),
    }

    for column in [
        "reset_test_auroc",
        "reset_test_auprc",
        "retrieve_test_auroc",
        "retrieve_test_auprc",
        "test_reset_oracle_fraction",
        "test_reset_oracle_fraction_positive",
        "mean_reset_regret_rr",
        "mean_retrieve_regret_rr",
    ]:
        aggregate[f"mean_{column}"] = float(result[column].mean())
        aggregate[f"std_{column}"] = float(
            result[column].std(ddof=0)
        )

    aggregate_df = pd.DataFrame([aggregate])

    aggregate_df.to_csv(
        out_dir / "aggregate_summary.csv",
        index=False,
    )

    print("\n===== FINAL SHARED RETRIEVE--RESET V2 RESULTS =====")
    print(
        result[
            [
                "patient",
                "best_epoch",
                "reset_test_auprc",
                "retrieve_test_auprc",
                "test_reset_oracle_fraction",
                "test_reset_oracle_fraction_positive",
                "mean_reset_regret_rr",
                "mean_retrieve_regret_rr",
            ]
        ].to_string(index=False)
    )

    print("\n===== AGGREGATE =====")
    print(aggregate_df.to_string(index=False))

    print(f"\n[OK] Saved shared-RR results under: {out_dir}")


if __name__ == "__main__":
    main()
