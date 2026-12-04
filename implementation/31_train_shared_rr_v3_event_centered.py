from __future__ import annotations

# Must be set before importing torch for deterministic CUDA GEMM behavior.
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from tqdm import tqdm

from lib.shared_rr_model import SharedRetrieveResetModel


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

FORWARD_MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

CHUNK_MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v3_event_centered_chunks.csv"
)

CHUNK_CONFIG_PATH = (
    ROOT / "metadata" / "chbmit_v3_event_centered_config.json"
)

RESULT_ROOT = (
    ROOT / "results" / "shared_rr_v3_event_centered"
)

CHECKPOINT_ROOT = (
    ROOT / "checkpoints" / "shared_rr_v3_event_centered"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

N_FEATURES = 9
ACTIVITY_INDEX = 6
EPS = 1e-8


@dataclass
class LoadedRecording:
    patient: str
    recording: str
    split: str
    x: np.ndarray
    a: np.ndarray
    label: np.ndarray
    eval_include: np.ndarray
    is_guard_bridge: np.ndarray
    window_index: np.ndarray
    window_start_sec: np.ndarray
    window_end_sec: np.ndarray
    sequence_id: np.ndarray


@dataclass
class TrainingChunk:
    chunk_id: str
    chunk_type: str
    recording: str
    x: np.ndarray
    a: np.ndarray
    target_mask: np.ndarray
    target_label: np.ndarray


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(True)


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)

    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], 0.0, None)
    )

    return x


def cache_path(patient: str, recording: str) -> Path:
    return CACHE_ROOT / patient / f"{Path(recording).stem}.npz"


def load_recording(
    patient: str,
    recording: str,
    split: str,
) -> LoadedRecording:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(f"Missing v2 cache: {path}")

    with np.load(path, allow_pickle=False) as z:
        x = transform_features(z["X"])
        a = z["A"].astype(np.float32)
        label = z["label"].astype(np.int8)
        eval_include = z["eval_include"].astype(bool)
        is_guard_bridge = z["is_guard_bridge"].astype(bool)
        window_index = z["window_index"].astype(np.int32)
        window_start_sec = z["window_start_sec"].astype(np.float32)
        window_end_sec = z["window_end_sec"].astype(np.float32)
        sequence_id = z["sequence_id"].astype(np.int32)

    if not np.isfinite(x).all() or not np.isfinite(a).all():
        raise RuntimeError(f"Non-finite cache values: {path}")

    if np.any(label[eval_include] < 0):
        raise RuntimeError(f"Invalid eval label in cache: {path}")

    if np.any(eval_include & is_guard_bridge):
        raise RuntimeError(f"Guard leaked into eval: {path}")

    return LoadedRecording(
        patient=patient,
        recording=recording,
        split=split,
        x=x,
        a=a,
        label=label,
        eval_include=eval_include,
        is_guard_bridge=is_guard_bridge,
        window_index=window_index,
        window_start_sec=window_start_sec,
        window_end_sec=window_end_sec,
        sequence_id=sequence_id,
    )


def compute_train_normalizer(
    train_recordings: list[LoadedRecording],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalization is fitted only on forward-visible training recordings.
    Guard windows are allowed because they are observed historical evidence,
    not labels. No validation/test data enters this calculation.
    """
    feature_sum = np.zeros(N_FEATURES, dtype=np.float64)
    feature_sq_sum = np.zeros(N_FEATURES, dtype=np.float64)
    count = 0

    for record in train_recordings:
        values = record.x.reshape(-1, N_FEATURES).astype(np.float64)

        feature_sum += values.sum(axis=0)
        feature_sq_sum += np.square(values).sum(axis=0)
        count += len(values)

    if count <= 0:
        raise RuntimeError("No training feature values for normalizer.")

    mean = feature_sum / count
    variance = feature_sq_sum / count - np.square(mean)
    std = np.sqrt(np.clip(variance, 1e-6, None))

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


def build_training_chunks(
    patient: str,
    chunks: pd.DataFrame,
    recordings: dict[str, LoadedRecording],
    mean: np.ndarray,
    std: np.ndarray,
) -> list[TrainingChunk]:
    patient_chunks = chunks[chunks["patient"] == patient].copy()

    output: list[TrainingChunk] = []

    for _, row in patient_chunks.iterrows():
        recording_name = str(row["recording"])

        if recording_name not in recordings:
            raise RuntimeError(
                f"Chunk recording not loaded: {recording_name}"
            )

        record = recordings[recording_name]

        start_idx = int(row["context_start_window_index"])
        target_start_idx = int(row["target_start_window_index"])
        target_end_idx = int(row["target_end_window_index"])

        lookup = {
            int(window): position
            for position, window in enumerate(record.window_index)
        }

        required = [
            start_idx,
            target_start_idx,
            target_end_idx,
        ]

        missing = [index for index in required if index not in lookup]

        if missing:
            raise RuntimeError(
                f"Chunk windows missing from cache "
                f"{patient}/{recording_name}: {missing}"
            )

        start_pos = lookup[start_idx]
        target_start_pos = lookup[target_start_idx]
        target_end_pos = lookup[target_end_idx]

        if not (
            start_pos <= target_start_pos <= target_end_pos
        ):
            raise RuntimeError(
                f"Invalid chunk position ordering: "
                f"{row['chunk_id']}"
            )

        positions = np.arange(
            start_pos,
            target_end_pos + 1,
            dtype=np.int32,
        )

        expected_windows = np.arange(
            start_idx,
            target_end_idx + 1,
            dtype=np.int32,
        )

        actual_windows = record.window_index[positions]

        if not np.array_equal(actual_windows, expected_windows):
            raise RuntimeError(
                f"Chunk is not contiguous in cache: "
                f"{row['chunk_id']}"
            )

        target_mask = (
            (record.window_index[positions] >= target_start_idx)
            & (record.window_index[positions] <= target_end_idx)
        )

        target_label = record.label[positions][target_mask]

        if np.any(target_label < 0):
            raise RuntimeError(
                f"Guard/non-eval label inside target: "
                f"{row['chunk_id']}"
            )

        chunk_type = str(row["chunk_type"])

        if chunk_type == "positive_event":
            if not np.all(target_label == 1):
                raise RuntimeError(
                    f"Positive chunk target is not all positive: "
                    f"{row['chunk_id']}"
                )

        elif chunk_type == "stable_negative":
            if not np.all(target_label == 0):
                raise RuntimeError(
                    f"Negative chunk target is not all negative: "
                    f"{row['chunk_id']}"
                )

        else:
            raise RuntimeError(
                f"Unknown chunk type: {chunk_type}"
            )

        output.append(
            TrainingChunk(
                chunk_id=str(row["chunk_id"]),
                chunk_type=chunk_type,
                recording=recording_name,
                x=normalize_x(record.x[positions], mean, std),
                a=record.a[positions].astype(np.float32),
                target_mask=target_mask.astype(bool),
                target_label=target_label.astype(np.float32),
            )
        )

    if not output:
        raise RuntimeError(f"No training chunks for {patient}")

    return output


def forward_chunk(
    model: SharedRetrieveResetModel,
    chunk: TrainingChunk,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_t = torch.from_numpy(chunk.x).unsqueeze(0).to(
        device=device,
        non_blocking=True,
    )

    a_t = torch.from_numpy(chunk.a).unsqueeze(0).to(
        device=device,
        non_blocking=True,
    )

    # shared_rr_model expects [T, N, F], not [B, T, N, F].
    x_t = x_t.squeeze(0)
    a_t = a_t.squeeze(0)

    (
        _evidence,
        _reset_states,
        _retrieve_states,
        reset_logits,
        retrieve_logits,
    ) = model.forward_sequence_with_states(x_t, a_t)

    target_mask = torch.from_numpy(chunk.target_mask).to(
        device=device,
        non_blocking=True,
    )

    target_y = torch.from_numpy(chunk.target_label).to(
        device=device,
        non_blocking=True,
    )

    return (
        reset_logits[target_mask],
        retrieve_logits[target_mask],
        target_y,
    )


def train_one_epoch(
    model: SharedRetrieveResetModel,
    chunks: list[TrainingChunk],
    optimizer: torch.optim.Optimizer,
    pos_weight: float,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    model.train()

    order = rng.permutation(len(chunks))

    losses = []
    reset_losses = []
    retrieve_losses = []

    weight = torch.tensor(
        [pos_weight],
        dtype=torch.float32,
        device=device,
    )

    for chunk_index in order:
        chunk = chunks[int(chunk_index)]

        optimizer.zero_grad(set_to_none=True)

        reset_logits, retrieve_logits, y = forward_chunk(
            model=model,
            chunk=chunk,
            device=device,
        )

        reset_loss = F.binary_cross_entropy_with_logits(
            reset_logits,
            y,
            pos_weight=weight,
        )

        retrieve_loss = F.binary_cross_entropy_with_logits(
            retrieve_logits,
            y,
            pos_weight=weight,
        )

        loss = 0.5 * (reset_loss + retrieve_loss)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        losses.append(float(loss.detach().cpu()))
        reset_losses.append(float(reset_loss.detach().cpu()))
        retrieve_losses.append(float(retrieve_loss.detach().cpu()))

    return {
        "train_loss": float(np.mean(losses)),
        "train_reset_loss": float(np.mean(reset_losses)),
        "train_retrieve_loss": float(np.mean(retrieve_losses)),
    }


@torch.no_grad()
def predict_recording(
    model: SharedRetrieveResetModel,
    record: LoadedRecording,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()

    x = normalize_x(record.x, mean, std)

    rows = []

    for sequence_id in np.unique(record.sequence_id):
        indices = np.flatnonzero(
            record.sequence_id == sequence_id
        )

        x_t = torch.from_numpy(x[indices]).to(
            device=device,
            non_blocking=True,
        )

        a_t = torch.from_numpy(record.a[indices]).to(
            device=device,
            non_blocking=True,
        )

        (
            _evidence,
            _reset_states,
            _retrieve_states,
            reset_logits,
            retrieve_logits,
        ) = model.forward_sequence_with_states(x_t, a_t)

        frame = pd.DataFrame(
            {
                "patient": record.patient,
                "recording": record.recording,
                "split": record.split,
                "window_index": record.window_index[indices],
                "window_start_sec": record.window_start_sec[
                    indices
                ],
                "window_end_sec": record.window_end_sec[
                    indices
                ],
                "sequence_id": record.sequence_id[indices],
                "label": record.label[indices],
                "eval_include": record.eval_include[indices],
                "is_guard_bridge": record.is_guard_bridge[
                    indices
                ],
                "p_reset": torch.sigmoid(reset_logits)
                .detach()
                .cpu()
                .numpy(),
                "p_retrieve": torch.sigmoid(retrieve_logits)
                .detach()
                .cpu()
                .numpy(),
            }
        )

        rows.append(frame)

    prediction = pd.concat(rows, ignore_index=True)

    prediction = prediction[
        prediction["eval_include"]
    ].copy()

    if np.any(prediction["label"] < 0):
        raise RuntimeError(
            f"Invalid label leaked into evaluation: "
            f"{record.patient}/{record.recording}"
        )

    return prediction.drop(
        columns=["eval_include", "is_guard_bridge"]
    ).sort_values(
        "window_index"
    ).reset_index(drop=True)


def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, p))


def safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, p))


def binary_nll(
    y: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)

    return -(
        y * np.log(p)
        + (1.0 - y) * np.log(1.0 - p)
    )


def summarize_predictions(
    prediction: pd.DataFrame,
) -> dict[str, float]:
    y = prediction["label"].to_numpy(dtype=np.int8)

    p_reset = prediction["p_reset"].to_numpy(dtype=np.float64)
    p_retrieve = prediction["p_retrieve"].to_numpy(dtype=np.float64)

    loss_reset = binary_nll(y.astype(np.float64), p_reset)
    loss_retrieve = binary_nll(y.astype(np.float64), p_retrieve)

    reset_oracle = loss_reset < loss_retrieve

    oracle_loss = np.minimum(loss_reset, loss_retrieve)

    return {
        "n_windows": int(len(prediction)),
        "n_positive": int(y.sum()),
        "reset_auroc": safe_auroc(y, p_reset),
        "retrieve_auroc": safe_auroc(y, p_retrieve),
        "reset_auprc": safe_auprc(y, p_reset),
        "retrieve_auprc": safe_auprc(y, p_retrieve),
        "reset_brier": float(brier_score_loss(y, p_reset)),
        "retrieve_brier": float(brier_score_loss(y, p_retrieve)),
        "reset_oracle_fraction": float(reset_oracle.mean()),
        "reset_oracle_fraction_positive": float(
            reset_oracle[y == 1].mean()
        ),
        "reset_oracle_fraction_negative": float(
            reset_oracle[y == 0].mean()
        ),
        "mean_reset_regret_rr": float(
            (loss_reset - oracle_loss).mean()
        ),
        "mean_retrieve_regret_rr": float(
            (loss_retrieve - oracle_loss).mean()
        ),
    }


def collect_split_predictions(
    model: SharedRetrieveResetModel,
    records: list[LoadedRecording],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    all_frames = []

    for record in records:
        all_frames.append(
            predict_recording(
                model=model,
                record=record,
                mean=mean,
                std=std,
                device=device,
            )
        )

    return pd.concat(all_frames, ignore_index=True)


def patient_recordings_from_manifest(
    forward_manifest: pd.DataFrame,
    patient: str,
) -> pd.DataFrame:
    frame = forward_manifest[
        (forward_manifest["patient"] == patient)
        & forward_manifest["forward_include"].astype(bool)
    ][
        [
            "recording",
            "recording_index",
            "split",
        ]
    ].drop_duplicates()

    return frame.sort_values(
        ["recording_index", "recording"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--patients",
        nargs="+",
        default=PATIENTS,
    )

    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)

    parser.add_argument(
        "--pos-weight",
        type=float,
        default=6.0,
        help=(
            "Chunk targets have a 6:1 negative/positive ratio. "
            "Default 6.0 gives equal total BCE class weight."
        ),
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Compute validation ranking metrics every N epochs.",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")

    if args.eval_every <= 0:
        raise ValueError("--eval-every must be positive.")

    if not FORWARD_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing forward manifest: {FORWARD_MANIFEST_PATH}"
        )

    if not CHUNK_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing chunk manifest: {CHUNK_MANIFEST_PATH}"
        )

    set_deterministic_seed(args.seed)

    device = (
        torch.device("cuda")
        if torch.cuda.is_available() and not args.cpu
        else torch.device("cpu")
    )

    forward_manifest = pd.read_csv(FORWARD_MANIFEST_PATH)
    chunk_manifest = pd.read_csv(CHUNK_MANIFEST_PATH)

    if CHUNK_CONFIG_PATH.exists():
        config = json.loads(
            CHUNK_CONFIG_PATH.read_text(encoding="utf-8")
        )
    else:
        config = {}

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n===== SHARED RETRIEVE--RESET V3 EVENT-CENTERED =====")
    print(f"Seed:            {args.seed}")
    print(f"Epochs:          {args.epochs}")
    print(f"Learning rate:   {args.lr}")
    print(f"Positive weight: {args.pos_weight}")
    print(f"Device:          {device}")
    print("Training:        chunk context/guard forward-only, target-only BCE")
    print("Checkpoint:      final fixed epoch; no early stopping")
    print("Determinism:     torch deterministic algorithms enabled")

    aggregate_rows = []

    for patient_offset, patient in enumerate(args.patients):
        patient_seed = int(args.seed + patient_offset * 1000)

        set_deterministic_seed(patient_seed)

        records_info = patient_recordings_from_manifest(
            forward_manifest=forward_manifest,
            patient=patient,
        )

        train_records = [
            load_recording(
                patient=patient,
                recording=str(row["recording"]),
                split=str(row["split"]),
            )
            for _, row in records_info.iterrows()
            if str(row["split"]) == "train"
        ]

        val_records = [
            load_recording(
                patient=patient,
                recording=str(row["recording"]),
                split=str(row["split"]),
            )
            for _, row in records_info.iterrows()
            if str(row["split"]) == "val"
        ]

        test_records = [
            load_recording(
                patient=patient,
                recording=str(row["recording"]),
                split=str(row["split"]),
            )
            for _, row in records_info.iterrows()
            if str(row["split"]) == "test"
        ]

        if not train_records or not val_records or not test_records:
            raise RuntimeError(
                f"Incomplete train/val/test recordings for {patient}"
            )

        mean, std = compute_train_normalizer(train_records)

        loaded_train = {
            record.recording: record
            for record in train_records
        }

        chunks = build_training_chunks(
            patient=patient,
            chunks=chunk_manifest,
            recordings=loaded_train,
            mean=mean,
            std=std,
        )

        n_positive_chunks = sum(
            chunk.chunk_type == "positive_event"
            for chunk in chunks
        )

        n_negative_chunks = sum(
            chunk.chunk_type == "stable_negative"
            for chunk in chunks
        )

        print(
            f"\n===== TRAINING V3 FOR {patient} ====="
        )
        print(
            f"chunks: positive={n_positive_chunks}, "
            f"negative={n_negative_chunks}, total={len(chunks)}"
        )

        model = SharedRetrieveResetModel(
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=1e-4,
        )

        patient_rng = np.random.default_rng(patient_seed)

        history_rows = []

        for epoch in range(1, args.epochs + 1):
            train_summary = train_one_epoch(
                model=model,
                chunks=chunks,
                optimizer=optimizer,
                pos_weight=args.pos_weight,
                device=device,
                rng=patient_rng,
            )

            row: dict[str, float | int] = {
                "epoch": epoch,
                **train_summary,
            }

            if epoch % args.eval_every == 0:
                val_prediction = collect_split_predictions(
                    model=model,
                    records=val_records,
                    mean=mean,
                    std=std,
                    device=device,
                )

                val_summary = summarize_predictions(val_prediction)

                row.update(
                    {
                        f"val_{key}": value
                        for key, value in val_summary.items()
                    }
                )

                print(
                    f"[v3/{patient}/seed={args.seed}] "
                    f"epoch={epoch:03d} "
                    f"loss={train_summary['train_loss']:.5f} "
                    f"val_reset_AUPRC={val_summary['reset_auprc']:.5f} "
                    f"val_retrieve_AUPRC="
                    f"{val_summary['retrieve_auprc']:.5f}"
                )

            history_rows.append(row)

        patient_result_dir = (
            RESULT_ROOT / patient / f"seed_{args.seed}"
        )

        patient_result_dir.mkdir(parents=True, exist_ok=True)

        history = pd.DataFrame(history_rows)
        history.to_csv(
            patient_result_dir / "training_history.csv",
            index=False,
        )

        checkpoint_dir = CHECKPOINT_ROOT / patient
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = (
            checkpoint_dir / f"seed_{args.seed}.pt"
        )

        torch.save(
            {
                "experiment": "shared_rr_v3_event_centered",
                "seed": args.seed,
                "patient_seed": patient_seed,
                "epoch": args.epochs,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "lr": args.lr,
                "pos_weight": args.pos_weight,
                "mean": mean,
                "std": std,
                "model_state_dict": model.state_dict(),
                "chunk_config": config,
            },
            checkpoint_path,
        )

        val_prediction = collect_split_predictions(
            model=model,
            records=val_records,
            mean=mean,
            std=std,
            device=device,
        )

        test_prediction = collect_split_predictions(
            model=model,
            records=test_records,
            mean=mean,
            std=std,
            device=device,
        )

        val_prediction.to_csv(
            patient_result_dir / "val_predictions.csv",
            index=False,
        )

        test_prediction.to_csv(
            patient_result_dir / "test_predictions.csv",
            index=False,
        )

        val_summary = summarize_predictions(val_prediction)
        test_summary = summarize_predictions(test_prediction)

        pd.DataFrame(
            [
                {"split": "val", **val_summary},
                {"split": "test", **test_summary},
            ]
        ).to_csv(
            patient_result_dir / "metrics.csv",
            index=False,
        )

        print(
            f"[TEST] v3/{patient} "
            f"Reset AUPRC={test_summary['reset_auprc']:.5f} "
            f"Retrieve AUPRC="
            f"{test_summary['retrieve_auprc']:.5f} "
            f"ResetOracle="
            f"{test_summary['reset_oracle_fraction']:.5f}"
        )

        aggregate_rows.append(
            {
                "patient": patient,
                "seed": args.seed,
                "epochs": args.epochs,
                "n_positive_chunks": n_positive_chunks,
                "n_negative_chunks": n_negative_chunks,
                **{
                    f"val_{key}": value
                    for key, value in val_summary.items()
                },
                **{
                    f"test_{key}": value
                    for key, value in test_summary.items()
                },
            }
        )

    aggregate = pd.DataFrame(aggregate_rows)

    aggregate_dir = RESULT_ROOT / f"seed_{args.seed}"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    aggregate.to_csv(
        aggregate_dir / "aggregate_metrics.csv",
        index=False,
    )

    print("\n===== FINAL V3 EVENT-CENTERED RESULTS =====")
    print(
        aggregate[
            [
                "patient",
                "test_reset_auprc",
                "test_retrieve_auprc",
                "test_reset_oracle_fraction",
                "test_reset_oracle_fraction_positive",
                "test_mean_reset_regret_rr",
                "test_mean_retrieve_regret_rr",
            ]
        ].to_string(index=False)
    )

    print(f"\n[OK] Results: {RESULT_ROOT / f'seed_{args.seed}'}")
    print(f"[OK] Checkpoints: {CHECKPOINT_ROOT}")


if __name__ == "__main__":
    main()
