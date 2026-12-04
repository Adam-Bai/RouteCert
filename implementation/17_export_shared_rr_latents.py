from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from lib.shared_rr_model import SharedRetrieveResetModel


ROOT = Path(__file__).resolve().parents[1]

CACHE_ROOT = ROOT / "processed" / "core18_graph_v1"
MODEL_ROOT = ROOT / "checkpoints" / "shared_retrieve_reset_v1"
RESULT_ROOT = ROOT / "results" / "shared_retrieve_reset_v1"

OUT_ROOT = ROOT / "processed" / "core18_shared_rr_latents_v1"
SCHEMA_PATH = ROOT / "config" / "chbmit_core18_schema.json"
MANIFEST_PATH = ROOT / "metadata" / "chbmit_main_window_sampling_manifest.csv"

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]

N_FEATURES = 9
ACTIVITY_INDEX = 6
PROBE_DIM = 8


def parse_recording_index(recording: str) -> int:
    match = re.search(r"_(\d+)\.edf$", recording, flags=re.IGNORECASE)

    if not match:
        raise ValueError(f"Cannot parse recording index: {recording}")

    return int(match.group(1))


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)

    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], a_min=0.0, a_max=None)
    )

    return x


def load_graph_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {
            "X": transform_features(z["X"]),
            "A": z["A"].astype(np.float32),
            "label": z["label"].astype(np.int8),
            "selected_for_training": z[
                "selected_for_training"
            ].astype(bool),
            "window_index": z["window_index"].astype(np.int32),
            "window_start_sec": z[
                "window_start_sec"
            ].astype(np.float32),
            "window_end_sec": z[
                "window_end_sec"
            ].astype(np.float32),
            "sequence_id": z["sequence_id"].astype(np.int32),
        }


def normalize_x(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (
        (x - mean[None, None, :])
        / std[None, None, :]
    ).astype(np.float32)


def split_sequence_indices(sequence_id: np.ndarray) -> list[np.ndarray]:
    return [
        np.flatnonzero(sequence_id == sid)
        for sid in np.unique(sequence_id)
    ]


def build_recording_table(patient: str) -> pd.DataFrame:
    manifest = pd.read_csv(MANIFEST_PATH)

    frame = manifest[
        (manifest["patient"] == patient)
        & manifest["label_binary"].notna()
    ].copy()

    records = (
        frame.groupby(
            ["recording", "split", "path"],
            as_index=False,
        )
        .agg(
            recording_index=("recording_index", "first"),
            n_windows=("window_index", "size"),
        )
        .sort_values("recording_index")
        .reset_index(drop=True)
    )

    return records


def task_projection_from_head(
    model: SharedRetrieveResetModel,
    probe_dim: int,
) -> np.ndarray:
    """
    Obtain task-sensitive orthonormal directions from the first prediction-head
    layer. The right singular vectors identify hidden-state directions that
    are used by the learned risk head.
    """
    weight = model.head[0].weight.detach().cpu().numpy()

    _, _, vt = np.linalg.svd(weight, full_matrices=False)

    if probe_dim > vt.shape[0]:
        raise ValueError(
            f"probe_dim={probe_dim} exceeds available task directions "
            f"{vt.shape[0]}"
        )

    return vt[:probe_dim].T.astype(np.float32)


@torch.no_grad()
def export_one_recording(
    model: SharedRetrieveResetModel,
    graph_cache_path: Path,
    out_path: Path,
    mean: np.ndarray,
    std: np.ndarray,
    projection: np.ndarray,
    patient: str,
    recording: str,
    split: str,
    device: torch.device,
    overwrite: bool,
) -> dict[str, object]:
    if out_path.exists() and not overwrite:
        return {
            "patient": patient,
            "recording": recording,
            "split": split,
            "status": "skipped_existing",
            "n_windows": None,
            "n_sequences": None,
            "path": str(out_path),
            "error": "",
        }

    cache = load_graph_cache(graph_cache_path)
    x = normalize_x(cache["X"], mean, std)

    n_windows, n_nodes, _ = x.shape

    evidence_probe = np.empty(
        (n_windows, n_nodes, projection.shape[1]),
        dtype=np.float32,
    )

    retrieve_probe = np.empty_like(evidence_probe)
    reset_probe = np.empty_like(evidence_probe)

    p_reset = np.empty(n_windows, dtype=np.float32)
    p_retrieve = np.empty(n_windows, dtype=np.float32)

    for indices in split_sequence_indices(cache["sequence_id"]):
        x_t = torch.from_numpy(x[indices]).to(
            device=device,
            non_blocking=True,
        )

        a_t = torch.from_numpy(cache["A"][indices]).to(
            device=device,
            non_blocking=True,
        )

        (
            evidence,
            reset_state,
            retrieve_state,
            reset_logits,
            retrieve_logits,
        ) = model.forward_sequence_with_states(x_t, a_t)

        evidence_np = evidence.cpu().numpy()
        reset_np = reset_state.cpu().numpy()
        retrieve_np = retrieve_state.cpu().numpy()

        evidence_probe[indices] = np.einsum(
            "tnh,hk->tnk",
            evidence_np,
            projection,
            optimize=True,
        ).astype(np.float32)

        reset_probe[indices] = np.einsum(
            "tnh,hk->tnk",
            reset_np,
            projection,
            optimize=True,
        ).astype(np.float32)

        retrieve_probe[indices] = np.einsum(
            "tnh,hk->tnk",
            retrieve_np,
            projection,
            optimize=True,
        ).astype(np.float32)

        p_reset[indices] = torch.sigmoid(
            reset_logits
        ).cpu().numpy().astype(np.float32)

        p_retrieve[indices] = torch.sigmoid(
            retrieve_logits
        ).cpu().numpy().astype(np.float32)

    if not np.isfinite(evidence_probe).all():
        raise RuntimeError(f"Non-finite evidence probe: {recording}")

    if not np.isfinite(retrieve_probe).all():
        raise RuntimeError(f"Non-finite retrieve state: {recording}")

    metadata = {
        "patient": patient,
        "recording": recording,
        "split": split,
        "seed": int(SEED),
        "probe_dim": int(projection.shape[1]),
        "probe_source": (
            "top right-singular directions of shared prediction-head "
            "first-layer weight"
        ),
        "n_windows": int(n_windows),
        "n_sequences": int(cache["sequence_id"].max() + 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")

    np.savez_compressed(
        tmp_path,
        Z_task=evidence_probe,
        H_reset_task=reset_probe,
        H_retrieve_task=retrieve_probe,
        p_reset=p_reset,
        p_retrieve=p_retrieve,
        label=cache["label"],
        selected_for_training=cache["selected_for_training"],
        window_index=cache["window_index"],
        window_start_sec=cache["window_start_sec"],
        window_end_sec=cache["window_end_sec"],
        sequence_id=cache["sequence_id"],
        metadata_json=np.asarray(json.dumps(metadata), dtype="U"),
    )

    tmp_path.replace(out_path)

    return {
        "patient": patient,
        "recording": recording,
        "split": split,
        "status": "completed",
        "n_windows": int(n_windows),
        "n_sequences": int(cache["sequence_id"].max() + 1),
        "path": str(out_path),
        "error": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--probe-dim", type=int, default=PROBE_DIM)
    parser.add_argument(
        "--patients",
        nargs="+",
        default=PATIENTS,
    )
    parser.add_argument(
        "--limit-recordings",
        type=int,
        default=None,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()

    global SEED
    SEED = args.seed

    device = (
        torch.device("cuda")
        if torch.cuda.is_available() and not args.cpu
        else torch.device("cpu")
    )

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    print("\n===== SHARED R--R LATENT EXPORT =====")
    print(f"Seed:       {args.seed}")
    print(f"Probe dim:  {args.probe_dim}")
    print(f"Device:     {device}")
    print(f"Patients:   {args.patients}")

    index_rows = []

    for patient in args.patients:
        checkpoint_path = (
            MODEL_ROOT
            / patient
            / f"seed_{args.seed}.pt"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        hidden_dim = int(checkpoint["hidden_dim"])
        dropout = float(checkpoint["dropout"])

        model = SharedRetrieveResetModel(
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        mean = checkpoint["mean"].astype(np.float32)
        std = checkpoint["std"].astype(np.float32)

        projection = task_projection_from_head(
            model,
            args.probe_dim,
        )

        patient_out = (
            OUT_ROOT
            / f"seed_{args.seed}"
            / patient
        )

        np.save(
            patient_out / "task_projection.npy",
            projection,
        ) if patient_out.mkdir(
            parents=True,
            exist_ok=True,
        ) is None else None

        records = build_recording_table(patient)

        if args.limit_recordings is not None:
            records = records.head(args.limit_recordings)

        print(
            f"\n[{patient}] records={len(records)} "
            f"hidden={hidden_dim} probe={args.probe_dim}"
        )

        for _, row in tqdm(
            records.iterrows(),
            total=len(records),
            desc=f"Exporting {patient}",
        ):
            recording = str(row["recording"])

            graph_cache_path = (
                CACHE_ROOT
                / patient
                / f"{Path(recording).stem}.npz"
            )

            out_path = (
                patient_out
                / f"{Path(recording).stem}.npz"
            )

            result = export_one_recording(
                model=model,
                graph_cache_path=graph_cache_path,
                out_path=out_path,
                mean=mean,
                std=std,
                projection=projection,
                patient=patient,
                recording=recording,
                split=str(row["split"]),
                device=device,
                overwrite=args.overwrite,
            )

            index_rows.append(result)

            if result["status"] == "failed":
                print(
                    f"\n[FAILED] {patient}/{recording}: "
                    f"{result['error']}"
                )

    index = pd.DataFrame(index_rows)

    out_index = (
        OUT_ROOT
        / f"seed_{args.seed}"
        / "latent_export_index.csv"
    )

    out_index.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out_index, index=False)

    completed = int((index["status"] == "completed").sum())
    skipped = int((index["status"] == "skipped_existing").sum())
    failed = int((index["status"] == "failed").sum())

    print("\n===== EXPORT SUMMARY =====")
    print(f"Completed: {completed}")
    print(f"Skipped:   {skipped}")
    print(f"Failed:    {failed}")
    print(f"Index:     {out_index}")

    if failed:
        raise SystemExit(1)

    print("\n[OK] Shared node evidence and latent memory states exported.")


if __name__ == "__main__":
    main()
