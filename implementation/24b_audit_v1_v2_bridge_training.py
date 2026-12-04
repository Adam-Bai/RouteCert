from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

V1_ROOT = ROOT / "processed" / "core18_graph_v1"
V2_ROOT = ROOT / "processed" / "core18_graph_v2_bridge"

V2_RESULT_ROOT = (
    ROOT
    / "results"
    / "shared_retrieve_reset_v2_bridge"
    / "seed_20260622"
)

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]


def main() -> None:
    cache_rows = []
    mismatch_rows = []

    for patient in PATIENTS:
        v1_files = sorted((V1_ROOT / patient).glob("*.npz"))

        for v1_path in v1_files:
            v2_path = V2_ROOT / patient / v1_path.name

            if not v2_path.exists():
                mismatch_rows.append(
                    {
                        "patient": patient,
                        "recording": v1_path.stem,
                        "issue": "missing_v2_file",
                    }
                )
                continue

            with np.load(v1_path, allow_pickle=False) as a, np.load(
                v2_path,
                allow_pickle=False,
            ) as b:
                eval_mask = b["eval_include"].astype(bool)

                v2_indices = b["window_index"][eval_mask]
                v1_indices = a["window_index"]

                same_indices = np.array_equal(v1_indices, v2_indices)

                # v2 eval-visible rows should reproduce v1 arrays exactly.
                same_x = (
                    same_indices
                    and np.array_equal(a["X"], b["X"][eval_mask])
                )
                same_a = (
                    same_indices
                    and np.array_equal(a["A"], b["A"][eval_mask])
                )
                same_label = (
                    same_indices
                    and np.array_equal(a["label"], b["label"][eval_mask])
                )
                same_selected = (
                    same_indices
                    and np.array_equal(
                        a["selected_for_training"],
                        b["selected_for_training"][eval_mask],
                    )
                )

                guard = b["is_guard_bridge"].astype(bool)

                cache_rows.append(
                    {
                        "patient": patient,
                        "recording": v1_path.stem,
                        "v1_windows": len(a["label"]),
                        "v2_forward_windows": len(b["label"]),
                        "v2_eval_windows": int(eval_mask.sum()),
                        "v2_guard_windows": int(guard.sum()),
                        "v2_positive": int((b["label"] == 1).sum()),
                        "v2_negative": int((b["label"] == 0).sum()),
                        "v2_guard_label_minus1": int(
                            (b["label"] == -1).sum()
                        ),
                        "v2_train_selected": int(
                            b["selected_for_training"].sum()
                        ),
                        "same_indices": same_indices,
                        "same_X": same_x,
                        "same_A": same_a,
                        "same_label": same_label,
                        "same_selected": same_selected,
                    }
                )

    cache_df = pd.DataFrame(cache_rows)

    print("\n===== V1 / V2 EVAL-VISIBLE CACHE IDENTITY AUDIT =====")
    print("recordings checked:", len(cache_df))
    print("v1 windows:", int(cache_df["v1_windows"].sum()))
    print("v2 forward windows:", int(cache_df["v2_forward_windows"].sum()))
    print("v2 eval windows:", int(cache_df["v2_eval_windows"].sum()))
    print("v2 guard windows:", int(cache_df["v2_guard_windows"].sum()))
    print("v2 positives:", int(cache_df["v2_positive"].sum()))
    print("v2 selected train:", int(cache_df["v2_train_selected"].sum()))

    for column in [
        "same_indices",
        "same_X",
        "same_A",
        "same_label",
        "same_selected",
    ]:
        print(f"{column}: {bool(cache_df[column].all())}")

    bad = cache_df[
        ~(
            cache_df["same_indices"]
            & cache_df["same_X"]
            & cache_df["same_A"]
            & cache_df["same_label"]
            & cache_df["same_selected"]
        )
    ]

    if len(bad) > 0:
        print("\n===== CACHE MISMATCHES =====")
        print(bad.to_string(index=False))
    else:
        print("\n[OK] Every v2 eval-visible window exactly matches v1.")

    print("\n===== V2 TRAINING HISTORY AUDIT =====")

    history_rows = []

    for patient in PATIENTS:
        path = (
            ROOT
            / "results"
            / "shared_retrieve_reset_v2_bridge"
            / patient
            / "seed_20260622"
            / "training_history.csv"
        )

        if not path.exists():
            print(f"[WARN] Missing history: {path}")
            continue

        history = pd.read_csv(path)

        best_row = history.loc[
            history["mean_val_auprc"].idxmax()
        ]

        history_rows.append(
            {
                "patient": patient,
                "epochs_ran": len(history),
                "best_epoch": int(best_row["epoch"]),
                "best_train_loss": float(best_row["train_loss"]),
                "best_val_reset_auprc": float(
                    best_row["val_reset_auprc"]
                ),
                "best_val_retrieve_auprc": float(
                    best_row["val_retrieve_auprc"]
                ),
                "best_mean_val_auprc": float(
                    best_row["mean_val_auprc"]
                ),
                "final_train_loss": float(
                    history.iloc[-1]["train_loss"]
                ),
                "final_val_reset_auprc": float(
                    history.iloc[-1]["val_reset_auprc"]
                ),
                "final_val_retrieve_auprc": float(
                    history.iloc[-1]["val_retrieve_auprc"]
                ),
            }
        )

        print(f"\n--- {patient} ---")
        print(history.to_string(index=False))

    if history_rows:
        history_df = pd.DataFrame(history_rows)

        print("\n===== BEST V2 VALIDATION STATES =====")
        print(history_df.to_string(index=False))

    if len(mismatch_rows) > 0:
        print("\n===== FILE MISMATCHES =====")
        print(pd.DataFrame(mismatch_rows).to_string(index=False))

    if len(cache_df) != 162:
        raise RuntimeError(
            f"Expected 162 recordings, found {len(cache_df)}"
        )

    if not cache_df[
        [
            "same_indices",
            "same_X",
            "same_A",
            "same_label",
            "same_selected",
        ]
    ].all().all():
        raise RuntimeError(
            "V1/V2 cache identity audit failed."
        )

    assert int(cache_df["v2_guard_windows"].sum()) == 465
    assert int(cache_df["v2_train_selected"].sum()) == 3120

    print("\n[OK] Audit completed successfully.")


if __name__ == "__main__":
    main()
