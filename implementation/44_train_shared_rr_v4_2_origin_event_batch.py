from __future__ import annotations

import os

# Must be set before torch import for deterministic CUDA GEMM.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from lib.shared_rr_model import SharedRetrieveResetModel


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

FORWARD_MANIFEST_PATH = (
    ROOT / "metadata" / "chbmit_v2_forward_bridge_manifest.csv"
)

V4_CHUNK_PATH = (
    ROOT / "metadata" / "chbmit_v4_pooled_event_matched_chunks.csv"
)

V4_CONFIG_PATH = (
    ROOT / "metadata" / "chbmit_v4_pooled_event_matched_config.json"
)

RESULT_ROOT = (
    ROOT / "results" / "shared_rr_v4_2_origin_event_batch"
)

CHECKPOINT_ROOT = (
    ROOT / "checkpoints" / "shared_rr_v4_2_origin_event_batch"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

N_FEATURES = 9
ACTIVITY_INDEX = 6
EPS = 1e-8


@dataclass
class Recording:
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
    patient: str
    recording: str
    role: str
    negative_source: str
    event_band: str
    origin_event_key: tuple[str, str, int]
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

    # Hjorth activity is highly skewed; preserve prior v1/v2 convention.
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
) -> Recording:
    path = cache_path(patient, recording)

    if not path.exists():
        raise FileNotFoundError(f"Missing cache: {path}")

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

    if not np.isfinite(x).all():
        raise RuntimeError(f"Non-finite X in {path}")

    if not np.isfinite(a).all():
        raise RuntimeError(f"Non-finite A in {path}")

    if np.any(label[eval_include] < 0):
        raise RuntimeError(
            f"Invalid label leaked into evaluation: {path}"
        )

    if np.any(eval_include & is_guard_bridge):
        raise RuntimeError(
            f"Guard leaked into evaluation: {path}"
        )

    return Recording(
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


def compute_patient_normalizer(
    train_records: list[Recording],
) -> tuple[np.ndarray, np.ndarray]:
    feature_sum = np.zeros(N_FEATURES, dtype=np.float64)
    feature_sq_sum = np.zeros(N_FEATURES, dtype=np.float64)
    count = 0

    for record in train_records:
        values = record.x.reshape(-1, N_FEATURES).astype(np.float64)

        feature_sum += values.sum(axis=0)
        feature_sq_sum += np.square(values).sum(axis=0)
        count += len(values)

    if count <= 0:
        raise RuntimeError("No training values for patient normalizer.")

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


def split_indices_by_sequence(
    sequence_id: np.ndarray,
) -> list[np.ndarray]:
    return [
        np.flatnonzero(sequence_id == sid)
        for sid in np.unique(sequence_id)
    ]


def build_training_chunks(
    chunks: pd.DataFrame,
    recordings: dict[tuple[str, str], Recording],
    normalizers: dict[str, tuple[np.ndarray, np.ndarray]],
) -> list[TrainingChunk]:
    output: list[TrainingChunk] = []

    for _, row in chunks.iterrows():
        patient = str(row["patient"])
        recording_name = str(row["recording"])

        key = (patient, recording_name)

        if key not in recordings:
            raise RuntimeError(
                f"Chunk recording not loaded: {key}"
            )

        record = recordings[key]
        mean, std = normalizers[patient]

        lookup = {
            int(win): pos
            for pos, win in enumerate(record.window_index)
        }

        context_start = int(row["context_start_window_index"])
        target_start = int(row["target_start_window_index"])
        target_end = int(row["target_end_window_index"])

        needed = [context_start, target_start, target_end]
        missing = [value for value in needed if value not in lookup]

        if missing:
            raise RuntimeError(
                f"Missing chunk windows in {patient}/{recording_name}: "
                f"{missing}"
            )

        start_pos = lookup[context_start]
        target_start_pos = lookup[target_start]
        target_end_pos = lookup[target_end]

        if not (
            start_pos <= target_start_pos <= target_end_pos
        ):
            raise RuntimeError(
                f"Invalid chunk ordering: {row['chunk_id']}"
            )

        positions = np.arange(
            start_pos,
            target_end_pos + 1,
            dtype=np.int32,
        )

        expected = np.arange(
            context_start,
            target_end + 1,
            dtype=np.int32,
        )

        actual = record.window_index[positions]

        if not np.array_equal(actual, expected):
            raise RuntimeError(
                f"Chunk discontinuity: {row['chunk_id']}"
            )

        target_mask = (
            (record.window_index[positions] >= target_start)
            & (record.window_index[positions] <= target_end)
        )

        target_label = record.label[positions][target_mask]

        if np.any(target_label < 0):
            raise RuntimeError(
                f"Non-evaluable label inside supervised target: "
                f"{row['chunk_id']}"
            )

        role = str(row["role"])

        if role == "positive":
            if not np.all(target_label == 1):
                raise RuntimeError(
                    f"Positive target corruption: {row['chunk_id']}"
                )
        elif role == "negative":
            if not np.all(target_label == 0):
                raise RuntimeError(
                    f"Negative target corruption: {row['chunk_id']}"
                )
        else:
            raise RuntimeError(
                f"Unknown role: {role}"
            )

        output.append(
            TrainingChunk(
                chunk_id=str(row["chunk_id"]),
                patient=patient,
                recording=recording_name,
                role=role,
                negative_source=str(row["negative_source"]),
                event_band=str(row["event_band"]),
                origin_event_key=(
                    str(row["origin_event_patient"]),
                    str(row["origin_event_recording"]),
                    int(row["origin_event_seizure_index"]),
                ),
                x=normalize_x(record.x[positions], mean, std),
                a=record.a[positions].astype(np.float32),
                target_mask=target_mask.astype(bool),
                target_label=target_label.astype(np.float32),
            )
        )

    return output


def forward_chunk(
    model: SharedRetrieveResetModel,
    chunk: TrainingChunk,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_t = torch.from_numpy(chunk.x).to(
        device=device,
        non_blocking=True,
    )

    a_t = torch.from_numpy(chunk.a).to(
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

    target_mask = torch.from_numpy(chunk.target_mask).to(
        device=device,
        non_blocking=True,
    )

    y = torch.from_numpy(chunk.target_label).to(
        device=device,
        non_blocking=True,
    )

    return (
        reset_logits[target_mask],
        retrieve_logits[target_mask],
        y,
    )


def group_chunks_by_origin_event(
    chunks: list[TrainingChunk],
) -> list[tuple[tuple[str, str, int], list[TrainingChunk]]]:
    groups: dict[
        tuple[str, str, int],
        list[TrainingChunk],
    ] = {}

    for chunk in chunks:
        groups.setdefault(
            chunk.origin_event_key,
            [],
        ).append(chunk)

    output = []

    for key in sorted(groups):
        group = groups[key]

        positive = [
            chunk for chunk in group
            if chunk.role == "positive"
        ]

        negative = [
            chunk for chunk in group
            if chunk.role == "negative"
        ]

        if len(positive) != 1 or len(negative) != 3:
            raise RuntimeError(
                "Each origin event must contain exactly one positive "
                f"and three negatives. key={key}, "
                f"positive={len(positive)}, negative={len(negative)}"
            )

        if any(
            len(chunk.target_label) != 15
            for chunk in group
        ):
            raise RuntimeError(
                f"Unexpected target length in origin event {key}"
            )

        output.append((key, group))

    return output


def train_one_epoch(
    model: SharedRetrieveResetModel,
    chunks: list[TrainingChunk],
    optimizer: torch.optim.Optimizer,
    pos_weight: float,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    One optimizer update per origin seizure event.

    Each update jointly contains:
        one 0--30 s positive pre-onset target chunk
        three matched negative target chunks

    The BCE objective is unchanged relative to averaging the four
    equal-length chunk losses; only gradient-update granularity changes.
    """
    model.train()

    positive_weight = torch.tensor(
        [pos_weight],
        dtype=torch.float32,
        device=device,
    )

    event_batches = group_chunks_by_origin_event(chunks)

    order = rng.permutation(len(event_batches))

    total_losses = []
    reset_losses = []
    retrieve_losses = []

    for item in order:
        _event_key, event_chunks = event_batches[int(item)]

        optimizer.zero_grad(set_to_none=True)

        reset_parts = []
        retrieve_parts = []
        label_parts = []

        for chunk in event_chunks:
            reset_logits, retrieve_logits, y = forward_chunk(
                model=model,
                chunk=chunk,
                device=device,
            )

            reset_parts.append(reset_logits)
            retrieve_parts.append(retrieve_logits)
            label_parts.append(y)

        reset_logits_all = torch.cat(reset_parts, dim=0)
        retrieve_logits_all = torch.cat(retrieve_parts, dim=0)
        y_all = torch.cat(label_parts, dim=0)

        reset_loss = F.binary_cross_entropy_with_logits(
            reset_logits_all,
            y_all,
            pos_weight=positive_weight,
        )

        retrieve_loss = F.binary_cross_entropy_with_logits(
            retrieve_logits_all,
            y_all,
            pos_weight=positive_weight,
        )

        total_loss = 0.5 * (
            reset_loss + retrieve_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        total_losses.append(float(total_loss.detach().cpu()))
        reset_losses.append(float(reset_loss.detach().cpu()))
        retrieve_losses.append(
            float(retrieve_loss.detach().cpu())
        )

    return {
        "train_loss": float(np.mean(total_losses)),
        "train_reset_loss": float(np.mean(reset_losses)),
        "train_retrieve_loss": float(
            np.mean(retrieve_losses)
        ),
        "n_optimizer_updates": float(len(event_batches)),
        "n_chunk_forwards": float(len(chunks)),
    }


@torch.no_grad()
def predict_recording(
    model: SharedRetrieveResetModel,
    record: Recording,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()

    x = normalize_x(record.x, mean, std)

    frames = []

    for indices in split_indices_by_sequence(
        record.sequence_id
    ):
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

        frames.append(
            pd.DataFrame(
                {
                    "patient": record.patient,
                    "recording": record.recording,
                    "split": record.split,
                    "window_index": record.window_index[
                        indices
                    ],
                    "window_start_sec": record.window_start_sec[
                        indices
                    ],
                    "window_end_sec": record.window_end_sec[
                        indices
                    ],
                    "sequence_id": record.sequence_id[
                        indices
                    ],
                    "label": record.label[indices],
                    "eval_include": record.eval_include[
                        indices
                    ],
                    "is_guard_bridge": record.is_guard_bridge[
                        indices
                    ],
                    "p_reset": torch.sigmoid(reset_logits)
                    .cpu()
                    .numpy(),
                    "p_retrieve": torch.sigmoid(
                        retrieve_logits
                    )
                    .cpu()
                    .numpy(),
                }
            )
        )

    prediction = pd.concat(
        frames,
        ignore_index=True,
    )

    prediction = prediction[
        prediction["eval_include"]
    ].copy()

    if np.any(prediction["label"] < 0):
        raise RuntimeError(
            "Invalid label in evaluation predictions."
        )

    return prediction.drop(
        columns=["eval_include", "is_guard_bridge"]
    ).sort_values(
        ["recording", "window_index"]
    ).reset_index(drop=True)


def binary_nll(
    y: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)

    return -(
        y * np.log(p)
        + (1.0 - y) * np.log(1.0 - p)
    )


def safe_auroc(
    y: np.ndarray,
    p: np.ndarray,
) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(roc_auc_score(y, p))


def safe_auprc(
    y: np.ndarray,
    p: np.ndarray,
) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")

    return float(average_precision_score(y, p))


def summarize_prediction(
    prediction: pd.DataFrame,
) -> dict[str, float]:
    y = prediction["label"].to_numpy(dtype=np.int8)

    p_reset = prediction["p_reset"].to_numpy(
        dtype=np.float64
    )

    p_retrieve = prediction["p_retrieve"].to_numpy(
        dtype=np.float64
    )

    reset_loss = binary_nll(
        y.astype(np.float64),
        p_reset,
    )

    retrieve_loss = binary_nll(
        y.astype(np.float64),
        p_retrieve,
    )

    oracle_reset = reset_loss < retrieve_loss
    oracle_loss = np.minimum(reset_loss, retrieve_loss)

    return {
        "n_windows": int(len(prediction)),
        "n_positive": int(y.sum()),
        "reset_auroc": safe_auroc(y, p_reset),
        "retrieve_auroc": safe_auroc(y, p_retrieve),
        "reset_auprc": safe_auprc(y, p_reset),
        "retrieve_auprc": safe_auprc(y, p_retrieve),
        "reset_brier": float(brier_score_loss(y, p_reset)),
        "retrieve_brier": float(
            brier_score_loss(y, p_retrieve)
        ),
        "reset_oracle_fraction": float(
            oracle_reset.mean()
        ),
        "reset_oracle_fraction_positive": float(
            oracle_reset[y == 1].mean()
        ),
        "reset_oracle_fraction_negative": float(
            oracle_reset[y == 0].mean()
        ),
        "mean_reset_regret_rr": float(
            (reset_loss - oracle_loss).mean()
        ),
        "mean_retrieve_regret_rr": float(
            (retrieve_loss - oracle_loss).mean()
        ),
    }


def evaluate_records(
    model: SharedRetrieveResetModel,
    records_by_patient: dict[str, list[Recording]],
    normalizers: dict[str, tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_predictions = []
    rows = []

    for patient, records in records_by_patient.items():
        mean, std = normalizers[patient]

        patient_frames = [
            predict_recording(
                model=model,
                record=record,
                mean=mean,
                std=std,
                device=device,
            )
            for record in records
        ]

        patient_prediction = pd.concat(
            patient_frames,
            ignore_index=True,
        )

        all_predictions.append(patient_prediction)

        rows.append(
            {
                "patient": patient,
                **summarize_prediction(patient_prediction),
            }
        )

    per_patient = pd.DataFrame(rows)
    all_prediction = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    return all_prediction, per_patient


def select_macro_validation_score(
    per_patient: pd.DataFrame,
) -> float:
    """
    Equal-weight each patient, then equal-weight Reset/Retrieve branches.

    This prevents long recordings or one patient with many negatives from
    dominating validation checkpoint selection.
    """
    branch_average = 0.5 * (
        per_patient["reset_auprc"]
        + per_patient["retrieve_auprc"]
    )

    return float(branch_average.mean())


def recording_table(
    forward_manifest: pd.DataFrame,
    patient: str,
) -> pd.DataFrame:
    output = forward_manifest[
        (forward_manifest["patient"] == patient)
        & forward_manifest["forward_include"].astype(bool)
    ][
        ["recording", "recording_index", "split"]
    ].drop_duplicates()

    return output.sort_values(
        ["recording_index", "recording"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--patients",
        nargs="+",
        default=PATIENTS,
    )

    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)

    parser.add_argument(
        "--pos-weight",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help=(
            "Explicitly evaluate the held-out test split after "
            "validation selection. Disabled by default."
        ),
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

    for path in [
        FORWARD_MANIFEST_PATH,
        V4_CHUNK_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")

    set_deterministic_seed(args.seed)

    device = (
        torch.device("cuda")
        if torch.cuda.is_available() and not args.cpu
        else torch.device("cpu")
    )

    forward_manifest = pd.read_csv(FORWARD_MANIFEST_PATH)
    chunks_df = pd.read_csv(V4_CHUNK_PATH)

    chunks_df = chunks_df[
        chunks_df["patient"].isin(args.patients)
    ].copy()

    expected_patients = sorted(args.patients)
    observed_patients = sorted(chunks_df["patient"].unique())

    if observed_patients != expected_patients:
        raise RuntimeError(
            "v4 chunk manifest does not contain exactly the requested "
            f"patients. expected={expected_patients}, "
            f"observed={observed_patients}"
        )

    expected_positive = len(args.patients)
    # Do not assume all patients have identical event counts in partial smoke tests.

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

    print(
        "\n===== SHARED R--R V4.2: "
        "ORIGIN-EVENT MIXED-BATCH TRAINING ====="
    )
    print(f"Seed:              {args.seed}")
    print(f"Patients:          {args.patients}")
    print(f"Epochs:            {args.epochs}")
    print(f"Learning rate:     {args.lr}")
    print(f"Positive weight:   {args.pos_weight}")
    print(f"Device:            {device}")
    print("Training:          pooled across patients")
    print("Update unit:       one complete origin event batch")
    print("Normalization:     patient-specific, train-only")
    print("Supervision:       target-only BCE")
    print("Checkpoint select: global macro validation AUPRC")
    print("Training horizon:  fixed; no early stopping")
    print("Epoch artifacts:   checkpoint + patient-level val metrics")
    print(
        "Test use:          "
        + (
            "enabled explicitly after validation selection"
            if args.evaluate_test
            else "disabled; test split is untouched"
        )
    )
    print("Determinism:       enabled")

    all_records: dict[tuple[str, str], Recording] = {}
    train_records_by_patient: dict[str, list[Recording]] = {}
    val_records_by_patient: dict[str, list[Recording]] = {}
    test_records_by_patient: dict[str, list[Recording]] = {}

    for patient in args.patients:
        table = recording_table(forward_manifest, patient)

        train_records: list[Recording] = []
        val_records: list[Recording] = []
        test_records: list[Recording] = []

        for _, item in table.iterrows():
            if (
                str(item["split"]) == "test"
                and not args.evaluate_test
            ):
                continue

            record = load_recording(
                patient=patient,
                recording=str(item["recording"]),
                split=str(item["split"]),
            )

            all_records[(patient, record.recording)] = record

            if record.split == "train":
                train_records.append(record)
            elif record.split == "val":
                val_records.append(record)
            elif record.split == "test":
                test_records.append(record)
            else:
                raise RuntimeError(
                    f"Unknown split: {record.split}"
                )

        splits_complete = bool(train_records) and bool(val_records)

        if args.evaluate_test:
            splits_complete = splits_complete and bool(test_records)

        if not splits_complete:
            raise RuntimeError(
                f"Incomplete required splits for {patient}; "
                f"evaluate_test={args.evaluate_test}"
            )

        train_records_by_patient[patient] = train_records
        val_records_by_patient[patient] = val_records
        test_records_by_patient[patient] = test_records

    normalizers = {
        patient: compute_patient_normalizer(train_records)
        for patient, train_records in train_records_by_patient.items()
    }

    training_chunks = build_training_chunks(
        chunks=chunks_df,
        recordings=all_records,
        normalizers=normalizers,
    )

    n_positive_chunks = sum(
        chunk.role == "positive"
        for chunk in training_chunks
    )

    n_negative_chunks = sum(
        chunk.role == "negative"
        for chunk in training_chunks
    )

    n_hard_negative_chunks = sum(
        chunk.negative_source == "event_matched"
        for chunk in training_chunks
    )

    n_fallback_chunks = sum(
        chunk.negative_source == "stable_fallback"
        for chunk in training_chunks
    )

    event_batches = group_chunks_by_origin_event(
        training_chunks
    )

    print(
        "Chunks: "
        f"positive={n_positive_chunks}, "
        f"negative={n_negative_chunks}, "
        f"hard={n_hard_negative_chunks}, "
        f"fallback={n_fallback_chunks}, "
        f"total={len(training_chunks)}"
    )

    print(
        "Origin-event batches: "
        f"{len(event_batches)} "
        "(each: 1 positive + 3 negative chunks)"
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

    rng = np.random.default_rng(args.seed)

    run_dir = RESULT_ROOT / f"seed_{args.seed}"

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            "Refusing to overwrite a non-empty run directory: "
            f"{run_dir}"
        )

    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_dir = CHECKPOINT_ROOT / f"seed_{args.seed}"

    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(
            "Refusing to overwrite a non-empty checkpoint directory: "
            f"{checkpoint_dir}"
        )

    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    epoch_checkpoint_dir = checkpoint_dir / "epochs"
    epoch_checkpoint_dir.mkdir(parents=True, exist_ok=False)

    best_epoch = -1
    best_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_val_patient_metrics: pd.DataFrame | None = None

    history_rows = []

    for epoch in range(1, args.epochs + 1):
        train_summary = train_one_epoch(
            model=model,
            chunks=training_chunks,
            optimizer=optimizer,
            pos_weight=args.pos_weight,
            device=device,
            rng=rng,
        )

        row: dict[str, float | int] = {
            "epoch": epoch,
            **train_summary,
        }

        if epoch % args.eval_every == 0:
            _, val_patient_metrics = evaluate_records(
                model=model,
                records_by_patient=val_records_by_patient,
                normalizers=normalizers,
                device=device,
            )

            macro_score = select_macro_validation_score(
                val_patient_metrics
            )

            patient_branch_average = 0.5 * (
                val_patient_metrics["reset_auprc"]
                + val_patient_metrics["retrieve_auprc"]
            )

            row["val_macro_branch_auprc"] = macro_score
            row["val_median_branch_auprc"] = float(
                patient_branch_average.median()
            )
            row["val_min_branch_auprc"] = float(
                patient_branch_average.min()
            )
            row["val_max_branch_auprc"] = float(
                patient_branch_average.max()
            )
            row["val_macro_reset_auprc"] = float(
                val_patient_metrics["reset_auprc"].mean()
            )
            row["val_macro_retrieve_auprc"] = float(
                val_patient_metrics["retrieve_auprc"].mean()
            )

            val_patient_metrics.assign(
                epoch=epoch,
                patient_branch_auprc=patient_branch_average,
            ).to_csv(
                run_dir / f"val_patient_metrics_epoch_{epoch:03d}.csv",
                index=False,
            )

            print(
                f"[v4/seed={args.seed}] "
                f"epoch={epoch:03d} "
                f"loss={train_summary['train_loss']:.5f} "
                f"val_macro_reset_AUPRC="
                f"{row['val_macro_reset_auprc']:.5f} "
                f"val_macro_retrieve_AUPRC="
                f"{row['val_macro_retrieve_auprc']:.5f} "
                f"selection={macro_score:.5f}"
            )

            is_best = macro_score > best_score

            if is_best:
                best_epoch = epoch
                best_score = macro_score
                best_state = copy.deepcopy(
                    model.state_dict()
                )
                best_val_patient_metrics = (
                    val_patient_metrics.copy()
                )

            row["is_best_macro_checkpoint"] = bool(is_best)

            torch.save(
                {
                    "experiment": "shared_rr_v4_2_origin_event_batch",
                    "seed": args.seed,
                    "epoch": epoch,
                    "is_best_macro_checkpoint": bool(is_best),
                    "validation_macro_score": float(macro_score),
                    "validation_median_score": float(
                        row["val_median_branch_auprc"]
                    ),
                    "validation_min_score": float(
                        row["val_min_branch_auprc"]
                    ),
                    "validation_max_score": float(
                        row["val_max_branch_auprc"]
                    ),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "lr": args.lr,
                    "pos_weight": args.pos_weight,
                    "model_state_dict": copy.deepcopy(
                        model.state_dict()
                    ),
                },
                epoch_checkpoint_dir / f"epoch_{epoch:03d}.pt",
            )

        history_rows.append(row)

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected.")

    model.load_state_dict(best_state)

    history = pd.DataFrame(history_rows)
    history.to_csv(
        run_dir / "training_history.csv",
        index=False,
    )

    checkpoint_path = checkpoint_dir / "best_global_val.pt"

    torch.save(
        {
            "experiment": "shared_rr_v4_2_origin_event_batch",
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_macro_validation_score": best_score,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "lr": args.lr,
            "pos_weight": args.pos_weight,
            "model_state_dict": model.state_dict(),
            "patient_normalizers": {
                patient: {
                    "mean": mean,
                    "std": std,
                }
                for patient, (mean, std) in normalizers.items()
            },
            "v4_config": (
                json.loads(
                    V4_CONFIG_PATH.read_text(
                        encoding="utf-8"
                    )
                )
                if V4_CONFIG_PATH.exists()
                else {}
            ),
        },
        checkpoint_path,
    )

    val_prediction, val_patient_metrics = evaluate_records(
        model=model,
        records_by_patient=val_records_by_patient,
        normalizers=normalizers,
        device=device,
    )

    test_prediction = None
    test_patient_metrics = None

    val_prediction.to_csv(
        run_dir / "val_predictions.csv",
        index=False,
    )

    val_patient_metrics.to_csv(
        run_dir / "val_patient_metrics.csv",
        index=False,
    )

    if args.evaluate_test:
        test_prediction, test_patient_metrics = evaluate_records(
            model=model,
            records_by_patient=test_records_by_patient,
            normalizers=normalizers,
            device=device,
        )

        test_prediction.to_csv(
            run_dir / "test_predictions.csv",
            index=False,
        )

        test_patient_metrics.to_csv(
            run_dir / "test_patient_metrics.csv",
            index=False,
        )

    global_val = summarize_prediction(val_prediction)

    global_summary_rows = [
        {
            "split": "val",
            "best_epoch": best_epoch,
            "best_macro_validation_score": best_score,
            **global_val,
        }
    ]

    global_test = None

    if test_prediction is not None:
        global_test = summarize_prediction(test_prediction)

        global_summary_rows.append(
            {
                "split": "test",
                "best_epoch": best_epoch,
                "best_macro_validation_score": best_score,
                **global_test,
            }
        )

    global_summary = pd.DataFrame(global_summary_rows)

    global_summary.to_csv(
        run_dir / "global_metrics.csv",
        index=False,
    )

    if best_val_patient_metrics is not None:
        best_val_patient_metrics.to_csv(
            run_dir / "selected_epoch_val_patient_metrics.csv",
            index=False,
        )

    print("\n===== FINAL V4 POOLED RESULTS =====")
    print(f"Selected global epoch: {best_epoch}")
    print(
        f"Selected macro val score: {best_score:.6f}"
    )

    if test_patient_metrics is not None and global_test is not None:
        print("\n===== TEST PER-PATIENT METRICS =====")
        print(
            test_patient_metrics[
                [
                    "patient",
                    "n_positive",
                    "reset_auprc",
                    "retrieve_auprc",
                    "reset_oracle_fraction",
                    "reset_oracle_fraction_positive",
                    "mean_reset_regret_rr",
                    "mean_retrieve_regret_rr",
                ]
            ].to_string(index=False)
        )

        print("\n===== TEST GLOBAL METRICS =====")
        print(
            pd.DataFrame([global_test])[
                [
                    "n_windows",
                    "n_positive",
                    "reset_auroc",
                    "retrieve_auroc",
                    "reset_auprc",
                    "retrieve_auprc",
                    "reset_oracle_fraction",
                    "reset_oracle_fraction_positive",
                    "mean_reset_regret_rr",
                    "mean_retrieve_regret_rr",
                ]
            ].to_string(index=False)
        )
    else:
        print(
            "\n===== TEST =====\n"
            "Disabled. No test cache was loaded or evaluated."
        )

    print(f"\n[OK] Results: {run_dir}")
    print(f"[OK] Best checkpoint: {checkpoint_path}")
    print(f"[OK] Epoch checkpoints: {epoch_checkpoint_dir}")


if __name__ == "__main__":
    main()
