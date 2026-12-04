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
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v1"
MANIFEST_PATH = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"

RESULT_ROOT = ROOT / "results" / "memory_extremes_v1"
CHECKPOINT_ROOT = ROOT / "checkpoints" / "memory_extremes_v1"

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

N_NODES = 18
N_FEATURES = 9

# Current feature convention:
# 0--4: relative band powers
# 5: spectral entropy
# 6: Hjorth activity, strictly nonnegative and highly skewed
# 7: Hjorth mobility
# 8: Hjorth complexity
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

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def recording_index(recording: str) -> int:
    match = re.search(r"_(\d+)\.edf$", recording, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot parse index from {recording}")
    return int(match.group(1))


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def transform_features(x: np.ndarray) -> np.ndarray:
    """Apply deterministic non-learned transform before train-only z-scoring."""
    x = x.astype(np.float32, copy=True)
    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], a_min=0.0, a_max=None)
    )
    return x


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "X": transform_features(z["X"]),
            "A": z["A"].astype(np.float32),
            "label": z["label"].astype(np.float32),
            "selected_for_training": z["selected_for_training"].astype(bool),
            "window_index": z["window_index"].astype(np.int32),
            "window_start_sec": z["window_start_sec"].astype(np.float32),
            "window_end_sec": z["window_end_sec"].astype(np.float32),
            "sequence_id": z["sequence_id"].astype(np.int32),
        }


def split_cache_into_sequences(cache: dict[str, np.ndarray]) -> list[dict[str, np.ndarray]]:
    """Split a recording cache at explicitly stored sequence boundaries."""
    sequence_ids = cache["sequence_id"]
    parts: list[dict[str, np.ndarray]] = []

    for seq_id in np.unique(sequence_ids):
        mask = sequence_ids == seq_id
        if not np.any(mask):
            continue
        parts.append({key: value[mask] for key, value in cache.items()})

    return parts


def build_record_specs(patient: str) -> list[RecordSpec]:
    manifest = pd.read_csv(MANIFEST_PATH)

    sub = manifest[
        (manifest["patient"] == patient)
        & manifest["label_binary"].notna()
    ].copy()

    specs: list[RecordSpec] = []

    for recording, group in sub.groupby("recording", sort=False):
        split_values = group["split"].dropna().unique()

        if len(split_values) != 1:
            raise RuntimeError(
                f"{patient}/{recording} has inconsistent split labels: "
                f"{split_values}"
            )

        path = cache_path(patient, recording)

        if not path.exists():
            raise FileNotFoundError(f"Missing graph cache: {path}")

        specs.append(
            RecordSpec(
                patient=patient,
                recording=recording,
                recording_index=recording_index(recording),
                split=str(split_values[0]),
                cache_path=path,
            )
        )

    return sorted(specs, key=lambda item: item.recording_index)


def compute_train_normalizer(specs: list[RecordSpec]) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate node-feature normalization using all valid TRAIN windows only.

    This is unsupervised preprocessing and never accesses validation/test data.
    """
    sums = np.zeros(N_FEATURES, dtype=np.float64)
    sumsq = np.zeros(N_FEATURES, dtype=np.float64)
    count = 0

    for spec in specs:
        if spec.split != "train":
            continue

        cache = load_cache(spec.cache_path)
        x = cache["X"].astype(np.float64)

        sums += x.sum(axis=(0, 1))
        sumsq += np.square(x).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]

    if count <= 0:
        raise RuntimeError("No train windows available for normalization.")

    mean = sums / count
    var = np.maximum(sumsq / count - np.square(mean), 1e-8)
    std = np.sqrt(var)

    return mean.astype(np.float32), std.astype(np.float32)


def row_normalize_adjacency(a: torch.Tensor) -> torch.Tensor:
    degree = a.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return a / degree


class GraphEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        x: [T, N, F]
        a: [T, N, N]
        returns graph representation: [T, H]
        """
        a_norm = row_normalize_adjacency(a)

        h = torch.bmm(a_norm, x)
        h = self.lin1(h)
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.dropout(h)

        h = torch.bmm(a_norm, h)
        h = self.lin2(h)
        h = self.norm2(h)
        h = F.gelu(h)
        h = self.dropout(h)

        return h.mean(dim=1)


class FreshOnlyModel(nn.Module):
    """Always Forget: each graph window is scored independently."""

    def __init__(self, hidden_dim: int = 64, dropout: float = 0.20) -> None:
        super().__init__()

        self.encoder = GraphEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        graph_state = self.encoder(x, a)
        return self.head(graph_state).squeeze(-1)


class AlwaysRememberModel(nn.Module):
    """Always Remember: graph states are propagated through a GRU."""

    def __init__(self, hidden_dim: int = 64, dropout: float = 0.20) -> None:
        super().__init__()

        self.encoder = GraphEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.memory = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        graph_state = self.encoder(x, a)
        memory_state, _ = self.memory(graph_state.unsqueeze(0))
        return self.head(memory_state.squeeze(0)).squeeze(-1)


def make_model(
    model_name: str,
    hidden_dim: int,
    dropout: float,
) -> nn.Module:
    if model_name == "fresh":
        return FreshOnlyModel(hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "remember":
        return AlwaysRememberModel(hidden_dim=hidden_dim, dropout=dropout)

    raise ValueError(f"Unknown model: {model_name}")


def to_tensor(
    array: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    return torch.from_numpy(array).to(device=device, non_blocking=True)


def normalize_x(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return ((x - mean[None, None, :]) / std[None, None, :]).astype(np.float32)


def binary_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    result: dict[str, float] = {}

    if len(np.unique(y_true)) < 2:
        result["auroc"] = float("nan")
        result["auprc"] = float("nan")
    else:
        result["auroc"] = float(roc_auc_score(y_true, probability))
        result["auprc"] = float(average_precision_score(y_true, probability))

    result["brier"] = float(brier_score_loss(y_true, probability))

    pred = probability >= threshold
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    result["precision"] = float(precision)
    result["recall"] = float(recall)
    result["f1"] = float(f1)
    result["tp"] = float(tp)
    result["fp"] = float(fp)
    result["fn"] = float(fn)

    return result


def choose_threshold(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> float:
    """Choose threshold exclusively on validation data by maximum F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)

    if len(thresholds) == 0:
        return 0.5

    f1_values = (
        2.0 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )

    best_idx = int(np.nanargmax(f1_values))
    return float(thresholds[best_idx])


@torch.no_grad()
def predict_split(
    model: nn.Module,
    specs: list[RecordSpec],
    split: str,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    rows: list[pd.DataFrame] = []

    for spec in specs:
        if spec.split != split:
            continue

        cache = load_cache(spec.cache_path)

        for seq in split_cache_into_sequences(cache):
            x = normalize_x(seq["X"], mean, std)

            logits = model(
                to_tensor(x, device),
                to_tensor(seq["A"], device),
            )

            prob = torch.sigmoid(logits).cpu().numpy()

            rows.append(
                pd.DataFrame(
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
                        "probability": prob.astype(np.float32),
                    }
                )
            )

    if not rows:
        raise RuntimeError(f"No prediction rows for split={split}")

    return pd.concat(rows, ignore_index=True).sort_values(
        ["recording_index", "window_index"]
    ).reset_index(drop=True)


def train_one_patient(
    patient: str,
    model_name: str,
    seed: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    hidden_dim: int,
    dropout: float,
    pos_weight: float,
    device: torch.device,
) -> dict[str, float]:
    patient_dir = RESULT_ROOT / model_name / patient / f"seed_{seed}"
    patient_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        CHECKPOINT_ROOT
        / model_name
        / patient
        / f"seed_{seed}.pt"
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    specs = build_record_specs(patient)
    mean, std = compute_train_normalizer(specs)

    np.savez(
        patient_dir / "train_normalizer.npz",
        mean=mean,
        std=std,
    )

    model = make_model(
        model_name=model_name,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device),
    )

    best_val_auprc = -float("inf")
    best_epoch = 0
    wait = 0
    history: list[dict[str, float]] = []

    train_specs = [spec for spec in specs if spec.split == "train"]

    for epoch in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
        total_supervised = 0

        shuffled = train_specs.copy()
        random.Random(seed + epoch).shuffle(shuffled)

        for spec in shuffled:
            cache = load_cache(spec.cache_path)

            for seq in split_cache_into_sequences(cache):
                selection = seq["selected_for_training"]

                if not np.any(selection):
                    continue

                x = normalize_x(seq["X"], mean, std)

                x_t = to_tensor(x, device)
                a_t = to_tensor(seq["A"], device)
                y_t = to_tensor(seq["label"], device)
                selected_t = torch.from_numpy(selection).to(
                    device=device,
                    dtype=torch.bool,
                )

                optimizer.zero_grad(set_to_none=True)

                logits = model(x_t, a_t)
                loss = criterion(logits[selected_t], y_t[selected_t])

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

                n_selected = int(selected_t.sum().item())
                total_loss += float(loss.item()) * n_selected
                total_supervised += n_selected

        val_pred = predict_split(
            model=model,
            specs=specs,
            split="val",
            mean=mean,
            std=std,
            device=device,
        )

        val_metrics_at_half = binary_metrics(
            y_true=val_pred["label"].to_numpy(),
            probability=val_pred["probability"].to_numpy(),
            threshold=0.5,
        )

        current_auprc = val_metrics_at_half["auprc"]
        train_loss = total_loss / max(total_supervised, 1)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auroc": val_metrics_at_half["auroc"],
            "val_auprc": current_auprc,
            "val_brier": val_metrics_at_half["brier"],
        }
        history.append(row)

        print(
            f"[{model_name}/{patient}/seed={seed}] "
            f"epoch={epoch:03d} "
            f"loss={train_loss:.5f} "
            f"val_AUPRC={current_auprc:.5f} "
            f"val_AUROC={val_metrics_at_half['auroc']:.5f}"
        )

        if current_auprc > best_val_auprc + 1e-6:
            best_val_auprc = current_auprc
            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "patient": patient,
                    "seed": seed,
                    "epoch": epoch,
                    "best_val_auprc": best_val_auprc,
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
                f"[EARLY STOP] {model_name}/{patient} "
                f"at epoch={epoch}; best epoch={best_epoch}"
            )
            break

    pd.DataFrame(history).to_csv(
        patient_dir / "training_history.csv",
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
        model=model,
        specs=specs,
        split="val",
        mean=mean,
        std=std,
        device=device,
    )

    threshold = choose_threshold(
        y_true=val_pred["label"].to_numpy(),
        probability=val_pred["probability"].to_numpy(),
    )

    test_pred = predict_split(
        model=model,
        specs=specs,
        split="test",
        mean=mean,
        std=std,
        device=device,
    )

    val_metrics = binary_metrics(
        y_true=val_pred["label"].to_numpy(),
        probability=val_pred["probability"].to_numpy(),
        threshold=threshold,
    )

    test_metrics = binary_metrics(
        y_true=test_pred["label"].to_numpy(),
        probability=test_pred["probability"].to_numpy(),
        threshold=threshold,
    )

    val_pred["threshold"] = threshold
    test_pred["threshold"] = threshold

    val_pred.to_csv(patient_dir / "val_predictions.csv", index=False)
    test_pred.to_csv(patient_dir / "test_predictions.csv", index=False)

    summary = {
        "model": model_name,
        "patient": patient,
        "seed": seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_auprc": best_val_auprc,
        "threshold_from_val": threshold,
    }

    summary.update({f"val_{key}": value for key, value in val_metrics.items()})
    summary.update({f"test_{key}": value for key, value in test_metrics.items()})

    pd.DataFrame([summary]).to_csv(
        patient_dir / "summary.csv",
        index=False,
    )

    print(
        f"\n[TEST] {model_name}/{patient} "
        f"AUPRC={summary['test_auprc']:.5f} "
        f"AUROC={summary['test_auroc']:.5f} "
        f"F1={summary['test_f1']:.5f} "
        f"threshold={threshold:.5f}\n"
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["fresh", "remember"],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=20260622,
    )
    parser.add_argument(
        "--patients",
        nargs="+",
        default=PATIENTS,
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available.",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    torch.set_float32_matmul_precision("high")

    print("\n===== MEMORY EXTREME BASELINE TRAINING =====")
    print(f"Model:    {args.model}")
    print(f"Patients: {args.patients}")
    print(f"Device:   {device}")
    print(f"Seed:     {args.seed}")
    print(f"Epochs:   {args.epochs}")
    print(
        "Protocol: patient-specific chronological training; "
        "loss only on sampled train windows; "
        "full validation/test evaluation."
    )

    summaries = []

    for patient in args.patients:
        print("\n" + "=" * 88)
        print(f"TRAINING {args.model.upper()} FOR {patient}")
        print("=" * 88)

        summary = train_one_patient(
            patient=patient,
            model_name=args.model,
            seed=args.seed,
            epochs=args.epochs,
            patience=args.patience,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            pos_weight=args.pos_weight,
            device=device,
        )

        summaries.append(summary)

    output_dir = RESULT_ROOT / args.model / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(summaries)
    result.to_csv(output_dir / "patient_summary.csv", index=False)

    metric_columns = [
        "test_auroc",
        "test_auprc",
        "test_brier",
        "test_precision",
        "test_recall",
        "test_f1",
    ]

    aggregate = {
        "model": args.model,
        "seed": args.seed,
        "n_patients": len(result),
    }

    for column in metric_columns:
        aggregate[f"mean_{column}"] = float(result[column].mean())
        aggregate[f"std_{column}"] = float(result[column].std(ddof=0))

    aggregate_df = pd.DataFrame([aggregate])
    aggregate_df.to_csv(output_dir / "aggregate_summary.csv", index=False)

    print("\n===== FINAL PATIENT RESULTS =====")
    print(
        result[
            [
                "patient",
                "best_epoch",
                "threshold_from_val",
                "test_auroc",
                "test_auprc",
                "test_brier",
                "test_precision",
                "test_recall",
                "test_f1",
            ]
        ].to_string(index=False)
    )

    print("\n===== AGGREGATE =====")
    print(aggregate_df.to_string(index=False))

    print(f"\n[OK] Saved results under: {output_dir}")


if __name__ == "__main__":
    main()
