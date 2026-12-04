from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "processed" / "core18_graph_v1"
OUT_PATH = ROOT / "metadata" / "core18_graph_cache_validation.csv"

EXPECTED_NODES = 18
EXPECTED_FEATURES = 9


def validate_one(path: Path) -> dict:
    row = {
        "cache_path": str(path),
        "patient": path.parent.name,
        "recording": path.stem + ".edf",
        "ok": False,
        "n_windows": None,
        "n_positive": None,
        "n_sequences": None,
        "x_shape": None,
        "a_shape": None,
        "finite_X": False,
        "finite_A": False,
        "finite_A_coh": False,
        "finite_A_plv": False,
        "A_symmetric": False,
        "A_diag_one": False,
        "label_valid": False,
        "error": "",
    }

    try:
        with np.load(path, allow_pickle=False) as z:
            required = {
                "X",
                "A",
                "A_coh",
                "A_plv",
                "label",
                "selected_for_training",
                "window_index",
                "window_start_sec",
                "window_end_sec",
                "sequence_id",
                "metadata_json",
            }

            missing = required - set(z.files)
            if missing:
                raise RuntimeError(f"Missing fields: {sorted(missing)}")

            X = z["X"]
            A = z["A"]
            A_coh = z["A_coh"]
            A_plv = z["A_plv"]
            label = z["label"]
            sequence_id = z["sequence_id"]
            meta = json.loads(str(z["metadata_json"]))

        n_windows = X.shape[0]

        if X.ndim != 3 or X.shape[1:] != (
            EXPECTED_NODES,
            EXPECTED_FEATURES,
        ):
            raise RuntimeError(f"Unexpected X shape: {X.shape}")

        if A.shape != (n_windows, EXPECTED_NODES, EXPECTED_NODES):
            raise RuntimeError(f"Unexpected A shape: {A.shape}")

        if A_coh.shape != A.shape or A_plv.shape != A.shape:
            raise RuntimeError(
                f"Connectivity shapes mismatch: "
                f"A={A.shape}, coh={A_coh.shape}, plv={A_plv.shape}"
            )

        if len(label) != n_windows or len(sequence_id) != n_windows:
            raise RuntimeError(
                "label or sequence_id length does not match n_windows"
            )

        finite_X = bool(np.isfinite(X).all())
        finite_A = bool(np.isfinite(A).all())
        finite_A_coh = bool(np.isfinite(A_coh).all())
        finite_A_plv = bool(np.isfinite(A_plv).all())

        a_symmetric = bool(
            np.allclose(A, np.swapaxes(A, -1, -2), atol=1e-6)
        )

        diag = np.diagonal(A, axis1=-2, axis2=-1)
        a_diag_one = bool(np.allclose(diag, 1.0, atol=1e-6))

        label_valid = bool(np.isin(label, [0, 1]).all())

        if not finite_X:
            raise RuntimeError("Non-finite X values")
        if not finite_A:
            raise RuntimeError("Non-finite fused adjacency values")
        if not finite_A_coh:
            raise RuntimeError("Non-finite coherence adjacency values")
        if not finite_A_plv:
            raise RuntimeError("Non-finite PLV adjacency values")
        if not a_symmetric:
            raise RuntimeError("Fused adjacency is not symmetric")
        if not a_diag_one:
            raise RuntimeError("Fused adjacency diagonal is not one")
        if not label_valid:
            raise RuntimeError("Invalid labels")

        row.update(
            {
                "ok": True,
                "n_windows": n_windows,
                "n_positive": int(label.sum()),
                "n_sequences": int(sequence_id.max() + 1),
                "x_shape": str(X.shape),
                "a_shape": str(A.shape),
                "finite_X": finite_X,
                "finite_A": finite_A,
                "finite_A_coh": finite_A_coh,
                "finite_A_plv": finite_A_plv,
                "A_symmetric": a_symmetric,
                "A_diag_one": a_diag_one,
                "label_valid": label_valid,
                "metadata_patient": meta.get("patient"),
                "metadata_recording": meta.get("recording"),
            }
        )

    except Exception as exc:
        row["error"] = repr(exc)

    return row


def main() -> None:
    paths = sorted(CACHE_ROOT.glob("*/*.npz"))

    if not paths:
        raise RuntimeError(f"No cache files found under {CACHE_ROOT}")

    rows = []

    for path in tqdm(paths, desc="Validating graph caches"):
        rows.append(validate_one(path))

    df = pd.DataFrame(rows).sort_values(
        ["patient", "recording"]
    ).reset_index(drop=True)

    df.to_csv(OUT_PATH, index=False)

    total = len(df)
    passed = int(df["ok"].sum())
    failed = total - passed

    print("\n===== CORE18 GRAPH CACHE QA =====")
    print(f"Cache files: {total}")
    print(f"Passed:      {passed}")
    print(f"Failed:      {failed}")

    if passed:
        ok_df = df[df["ok"]]
        print("\n===== AGGREGATE STATS =====")
        print(f"Total cached windows: {int(ok_df['n_windows'].sum())}")
        print(f"Total positive windows: {int(ok_df['n_positive'].sum())}")
        print(
            f"Total contiguous sequences: "
            f"{int(ok_df['n_sequences'].sum())}"
        )

        print("\n===== PATIENT SUMMARY =====")
        summary = (
            ok_df.groupby("patient")
            .agg(
                recordings=("recording", "count"),
                windows=("n_windows", "sum"),
                positives=("n_positive", "sum"),
                sequences=("n_sequences", "sum"),
            )
            .reset_index()
        )
        print(summary.to_string(index=False))

    if failed:
        print("\n===== FAILED FILES =====")
        print(
            df.loc[
                ~df["ok"],
                ["patient", "recording", "error"],
            ].to_string(index=False)
        )
        raise SystemExit(1)

    print(f"\n[OK] QA report saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
