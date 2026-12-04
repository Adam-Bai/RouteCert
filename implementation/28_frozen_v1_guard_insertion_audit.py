from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from lib.shared_rr_model import SharedRetrieveResetModel


ROOT = Path(__file__).resolve().parents[1]

V1_CACHE_ROOT = ROOT / "processed" / "core18_graph_v1"
V2_CACHE_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

V2_MANIFEST = (
    ROOT
    / "metadata"
    / "chbmit_v2_forward_bridge_manifest.csv"
)

CHECKPOINT_ROOT = ROOT / "checkpoints" / "shared_retrieve_reset_v1"

OUT_DIR = ROOT / "results" / "frozen_v1_guard_insertion_audit_v1"

ACTIVITY_INDEX = 6
EPS = 1e-8


def transform_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=True)
    x[..., ACTIVITY_INDEX] = np.log1p(
        np.clip(x[..., ACTIVITY_INDEX], 0.0, None)
    )
    return x


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        output = {
            "X": transform_features(z["X"]),
            "A": z["A"].astype(np.float32),
            "label": z["label"].astype(np.int8),
            "window_index": z["window_index"].astype(np.int32),
            "window_start_sec": z[
                "window_start_sec"
            ].astype(np.float32),
            "window_end_sec": z[
                "window_end_sec"
            ].astype(np.float32),
            "sequence_id": z["sequence_id"].astype(np.int32),
        }

        if "eval_include" in z.files:
            output["eval_include"] = z[
                "eval_include"
            ].astype(bool)
        else:
            output["eval_include"] = output["label"] >= 0

        if "is_guard_bridge" in z.files:
            output["is_guard_bridge"] = z[
                "is_guard_bridge"
            ].astype(bool)
        else:
            output["is_guard_bridge"] = np.zeros(
                len(output["label"]),
                dtype=bool,
            )

    return output


def split_sequence_indices(sequence_id: np.ndarray) -> list[np.ndarray]:
    return [
        np.flatnonzero(sequence_id == sid)
        for sid in np.unique(sequence_id)
    ]


@torch.no_grad()
def predict_recording(
    model: SharedRetrieveResetModel,
    cache: dict[str, np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    patient: str,
    recording: str,
    cache_version: str,
    device: torch.device,
) -> pd.DataFrame:
    x = (
        (cache["X"] - mean[None, None, :])
        / std[None, None, :]
    ).astype(np.float32)

    rows = []

    model.eval()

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
            _evidence,
            _reset_states,
            _retrieve_states,
            reset_logits,
            retrieve_logits,
        ) = model.forward_sequence_with_states(x_t, a_t)

        frame = pd.DataFrame(
            {
                "patient": patient,
                "recording": recording,
                "cache_version": cache_version,
                "window_index": cache["window_index"][indices],
                "window_start_sec": cache["window_start_sec"][indices],
                "window_end_sec": cache["window_end_sec"][indices],
                "sequence_id": cache["sequence_id"][indices],
                "label": cache["label"][indices],
                "eval_include": cache["eval_include"][indices],
                "is_guard_bridge": cache[
                    "is_guard_bridge"
                ][indices],
                "p_reset": torch.sigmoid(
                    reset_logits
                ).cpu().numpy(),
                "p_retrieve": torch.sigmoid(
                    retrieve_logits
                ).cpu().numpy(),
            }
        )

        rows.append(frame)

    frame = pd.concat(rows, ignore_index=True)

    # Guard remains part of forward state evolution but never enters metrics.
    frame = frame[frame["eval_include"]].copy()

    if np.any(frame["label"] < 0):
        raise RuntimeError("Invalid label leaked into evaluation.")

    return frame.sort_values("window_index").reset_index(drop=True)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    result: dict[str, float] = {}

    if len(np.unique(y)) < 2:
        result["auroc"] = float("nan")
        result["auprc"] = float("nan")
    else:
        result["auroc"] = float(roc_auc_score(y, p))
        result["auprc"] = float(average_precision_score(y, p))

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", default="chb08")
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument(
        "--checkpoint-root",
        default=str(CHECKPOINT_ROOT),
        help=(
            "Directory containing patient/seed checkpoint folders. "
            "Use an isolated reproduction root when auditing."
        ),
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = (
        torch.device("cuda")
        if torch.cuda.is_available() and not args.cpu
        else torch.device("cpu")
    )

    checkpoint_root = Path(args.checkpoint_root)

    checkpoint_path = (
        checkpoint_root
        / args.patient
        / f"seed_{args.seed}.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    manifest = pd.read_csv(V2_MANIFEST)

    records = (
        manifest[
            (manifest["patient"] == args.patient)
            & manifest["eval_include"].astype(bool)
        ][["recording", "split", "recording_index"]]
        .drop_duplicates()
        .sort_values("recording_index")
        .reset_index(drop=True)
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = SharedRetrieveResetModel(
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = checkpoint["mean"].astype(np.float32)
    std = checkpoint["std"].astype(np.float32)

    print("\n===== FROZEN V1 GUARD-INSERTION AUDIT =====")
    print(f"Patient: {args.patient}")
    print(f"Seed: {args.seed}")
    print(f"Device: {device}")
    print(f"Checkpoint root: {checkpoint_root}")
    print("Weights: frozen v1 shared Retrieve--Reset checkpoint")
    print("Only intervention: v1 trajectory versus v2 guard-bridge trajectory")

    all_predictions = []

    for _, item in records.iterrows():
        recording = str(item["recording"])
        stem = Path(recording).stem

        v1_path = V1_CACHE_ROOT / args.patient / f"{stem}.npz"
        v2_path = V2_CACHE_ROOT / args.patient / f"{stem}.npz"

        if not v1_path.exists() or not v2_path.exists():
            raise FileNotFoundError(
                f"Missing cache pair for {recording}"
            )

        v1_pred = predict_recording(
            model=model,
            cache=load_cache(v1_path),
            mean=mean,
            std=std,
            patient=args.patient,
            recording=recording,
            cache_version="v1_no_guard",
            device=device,
        )

        v2_pred = predict_recording(
            model=model,
            cache=load_cache(v2_path),
            mean=mean,
            std=std,
            patient=args.patient,
            recording=recording,
            cache_version="v2_guard_bridge",
            device=device,
        )

        keys = ["patient", "recording", "window_index", "label"]

        compare = v1_pred.merge(
            v2_pred,
            on=keys,
            how="inner",
            validate="one_to_one",
            suffixes=("_v1", "_v2"),
        )

        if len(compare) != len(v1_pred):
            raise RuntimeError(
                f"Alignment failure in {recording}"
            )

        compare["delta_p_reset_v2_minus_v1"] = (
            compare["p_reset_v2"] - compare["p_reset_v1"]
        )

        compare["delta_p_retrieve_v2_minus_v1"] = (
            compare["p_retrieve_v2"] - compare["p_retrieve_v1"]
        )

        all_predictions.append(compare)

    result = pd.concat(all_predictions, ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        OUT_DIR
        / f"{args.patient}_seed_{args.seed}_window_comparison.csv",
        index=False,
    )

    rows = []

    for split_name, split_frame in [
        (
            "test",
            result[
                result["recording"].isin(
                    records.loc[
                        records["split"] == "test",
                        "recording",
                    ]
                )
            ],
        ),
        (
            "val",
            result[
                result["recording"].isin(
                    records.loc[
                        records["split"] == "val",
                        "recording",
                    ]
                )
            ],
        ),
    ]:
        y = split_frame["label"].to_numpy(dtype=np.int8)

        for branch in ["reset", "retrieve"]:
            p_v1 = split_frame[
                f"p_{branch}_v1"
            ].to_numpy(dtype=np.float64)

            p_v2 = split_frame[
                f"p_{branch}_v2"
            ].to_numpy(dtype=np.float64)

            metric_v1 = metrics(y, p_v1)
            metric_v2 = metrics(y, p_v2)

            rows.append(
                {
                    "split": split_name,
                    "branch": branch,
                    "n_windows": len(split_frame),
                    "n_positive": int(y.sum()),
                    "auroc_v1_trajectory": metric_v1["auroc"],
                    "auprc_v1_trajectory": metric_v1["auprc"],
                    "auroc_v2_bridge_trajectory": metric_v2["auroc"],
                    "auprc_v2_bridge_trajectory": metric_v2["auprc"],
                    "mean_abs_probability_shift": float(
                        np.mean(np.abs(p_v2 - p_v1))
                    ),
                    "mean_probability_shift": float(
                        np.mean(p_v2 - p_v1)
                    ),
                    "positive_mean_abs_shift": float(
                        np.mean(
                            np.abs(
                                p_v2[y == 1]
                                - p_v1[y == 1]
                            )
                        )
                    ),
                }
            )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT_DIR
        / f"{args.patient}_seed_{args.seed}_summary.csv",
        index=False,
    )

    per_recording_rows = []

    for recording, group in result.groupby("recording"):
        y = group["label"].to_numpy(dtype=np.int8)

        for branch in ["reset", "retrieve"]:
            p_v1 = group[f"p_{branch}_v1"].to_numpy()
            p_v2 = group[f"p_{branch}_v2"].to_numpy()

            per_recording_rows.append(
                {
                    "recording": recording,
                    "branch": branch,
                    "n_windows": len(group),
                    "n_positive": int(y.sum()),
                    "auprc_v1_trajectory": metrics(y, p_v1)["auprc"],
                    "auprc_v2_bridge_trajectory": metrics(y, p_v2)["auprc"],
                    "mean_abs_probability_shift": float(
                        np.mean(np.abs(p_v2 - p_v1))
                    ),
                    "positive_mean_abs_shift": float(
                        np.mean(
                            np.abs(
                                p_v2[y == 1]
                                - p_v1[y == 1]
                            )
                        )
                    )
                    if int(y.sum()) > 0
                    else float("nan"),
                }
            )

    per_recording = pd.DataFrame(per_recording_rows)

    per_recording.to_csv(
        OUT_DIR
        / f"{args.patient}_seed_{args.seed}_recording_summary.csv",
        index=False,
    )

    print("\n===== TEST: FROZEN WEIGHTS, TRAJECTORY-ONLY INTERVENTION =====")
    print(
        summary[
            summary["split"] == "test"
        ].to_string(index=False)
    )

    print("\n===== EVENT RECORDINGS: RETRIEVE BRANCH =====")
    print(
        per_recording[
            (per_recording["branch"] == "retrieve")
            & (per_recording["n_positive"] > 0)
        ]
        .sort_values("recording")
        .to_string(index=False)
    )

    print(f"\n[OK] Saved outputs under: {OUT_DIR}")


if __name__ == "__main__":
    main()
