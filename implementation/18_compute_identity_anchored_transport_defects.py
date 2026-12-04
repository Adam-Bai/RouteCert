from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

LATENT_ROOT = ROOT / "processed" / "core18_shared_rr_latents_v1"
GRAPH_ROOT = ROOT / "processed" / "core18_graph_v1"
SCHEMA_PATH = ROOT / "config" / "core18_identity_anchored_transport.json"

OUT_ROOT = ROOT / "processed" / "core18_transport_defects_v1"

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]
EPS = 1e-8


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def build_support_tensors(
    schema: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    support = np.asarray(
        schema["local_support_matrix"],
        dtype=bool,
    )

    cost = np.asarray(
        schema["local_transport_cost"],
        dtype=np.float32,
    )

    # Unsupported entries are masked before softmax.
    cost[~support] = 0.0

    n_nodes = support.shape[0]

    return (
        torch.from_numpy(support).to(device=device),
        torch.from_numpy(cost).to(device=device),
        torch.eye(n_nodes, device=device, dtype=torch.float32),
    )


def normalized_laplacian(
    adjacency: torch.Tensor,
    identity: torch.Tensor,
) -> torch.Tensor:
    """
    Symmetric normalized Laplacian for diffusion.

    Cached graphs contain diagonal self-loops. We remove them here because:
    1. diffusion should describe inter-node relational propagation;
    2. identity preservation is already explicitly represented in P_t.
    """
    adjacency = 0.5 * (
        adjacency + adjacency.transpose(-1, -2)
    )

    adjacency = adjacency * (1.0 - identity)

    degree = adjacency.sum(dim=-1).clamp_min(EPS)
    inv_sqrt_degree = degree.rsqrt()

    normalized_adjacency = (
        inv_sqrt_degree.unsqueeze(-1)
        * adjacency
        * inv_sqrt_degree.unsqueeze(-2)
    )

    return identity.unsqueeze(0) - normalized_adjacency


def compute_recording_defects(
    z_task: np.ndarray,
    adjacency: np.ndarray,
    sequence_id: np.ndarray,
    window_index: np.ndarray,
    support: torch.Tensor,
    local_cost: torch.Tensor,
    identity: torch.Tensor,
    tau: float,
    lambda_cost: float,
    kappa_identity: float,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """
    Compute transport and defect quantities for all valid consecutive pairs.

    Transport:
        P_t[i,j] ∝ exp(
            cosine(Z_t[i], Z_{t-1}[j]) / tau
            - lambda * C[i,j]
            + kappa * 1[i=j]
        )

    Task defect:
        || (L_t P_t - P_t L_{t-1}) Z_{t-1} ||_F
        ------------------------------------------------
                    || Z_{t-1} ||_F + eps
    """
    n_windows, n_nodes, _ = z_task.shape

    if adjacency.shape[:2] != (n_windows, n_nodes):
        raise RuntimeError(
            "Latent and graph-cache dimensions do not match."
        )

    outputs = {
        "valid_transition": np.zeros(n_windows, dtype=bool),
        "task_defect": np.full(n_windows, np.nan, dtype=np.float32),
        "operator_defect": np.full(n_windows, np.nan, dtype=np.float32),
        "innovation_residual": np.full(
            n_windows,
            np.nan,
            dtype=np.float32,
        ),
        "graph_drift": np.full(n_windows, np.nan, dtype=np.float32),
        "transport_self_mass": np.full(
            n_windows,
            np.nan,
            dtype=np.float32,
        ),
        "transport_neighbor_mass": np.full(
            n_windows,
            np.nan,
            dtype=np.float32,
        ),
        "transport_entropy": np.full(
            n_windows,
            np.nan,
            dtype=np.float32,
        ),
    }

    # A transition is valid only within one stored contiguous sequence.
    valid_pair = (
        (sequence_id[1:] == sequence_id[:-1])
        & (window_index[1:] == window_index[:-1] + 1)
    )

    target_indices = np.flatnonzero(valid_pair) + 1

    if len(target_indices) == 0:
        return outputs

    outputs["valid_transition"][target_indices] = True

    z_prev = torch.from_numpy(
        z_task[target_indices - 1].astype(np.float32)
    ).to(device=device, non_blocking=True)

    z_curr = torch.from_numpy(
        z_task[target_indices].astype(np.float32)
    ).to(device=device, non_blocking=True)

    a_prev = torch.from_numpy(
        adjacency[target_indices - 1].astype(np.float32)
    ).to(device=device, non_blocking=True)

    a_curr = torch.from_numpy(
        adjacency[target_indices].astype(np.float32)
    ).to(device=device, non_blocking=True)

    l_prev = normalized_laplacian(a_prev, identity)
    l_curr = normalized_laplacian(a_curr, identity)

    # Cosine similarity between current node evidence and prior node evidence.
    z_prev_unit = torch.nn.functional.normalize(
        z_prev,
        dim=-1,
        eps=EPS,
    )

    z_curr_unit = torch.nn.functional.normalize(
        z_curr,
        dim=-1,
        eps=EPS,
    )

    similarity = torch.bmm(
        z_curr_unit,
        z_prev_unit.transpose(1, 2),
    )

    score = similarity / tau
    score = score - lambda_cost * local_cost.unsqueeze(0)
    score = score + kappa_identity * identity.unsqueeze(0)

    score = score.masked_fill(
        ~support.unsqueeze(0),
        -1e9,
    )

    transport = torch.softmax(score, dim=-1)

    operator = torch.bmm(l_curr, transport) - torch.bmm(
        transport,
        l_prev,
    )

    transported_previous_task = torch.bmm(
        transport,
        z_prev,
    )

    defect_task_matrix = torch.bmm(
        operator,
        z_prev,
    )

    # A direct post-transport residual; later this becomes the input to UID.
    innovation_matrix = torch.bmm(l_curr, z_curr) - torch.bmm(
        transport,
        torch.bmm(l_prev, z_prev),
    )

    graph_drift_matrix = torch.bmm(
        l_curr - l_prev,
        z_prev,
    )

    z_scale = torch.linalg.vector_norm(
        z_prev,
        dim=(1, 2),
    ).clamp_min(EPS)

    task_defect = torch.linalg.vector_norm(
        defect_task_matrix,
        dim=(1, 2),
    ) / z_scale

    innovation_residual = torch.linalg.vector_norm(
        innovation_matrix,
        dim=(1, 2),
    ) / z_scale

    graph_drift = torch.linalg.vector_norm(
        graph_drift_matrix,
        dim=(1, 2),
    ) / z_scale

    operator_defect = torch.linalg.matrix_norm(
        operator,
        ord="fro",
        dim=(1, 2),
    ) / np.sqrt(float(n_nodes))

    self_mass = torch.diagonal(
        transport,
        dim1=1,
        dim2=2,
    ).mean(dim=1)

    neighbor_mass = 1.0 - self_mass

    entropy = -(
        transport
        * torch.log(transport.clamp_min(EPS))
    ).sum(dim=-1).mean(dim=-1)

    outputs["task_defect"][target_indices] = (
        task_defect.detach().cpu().numpy().astype(np.float32)
    )

    outputs["operator_defect"][target_indices] = (
        operator_defect.detach().cpu().numpy().astype(np.float32)
    )

    outputs["innovation_residual"][target_indices] = (
        innovation_residual.detach().cpu().numpy().astype(np.float32)
    )

    outputs["graph_drift"][target_indices] = (
        graph_drift.detach().cpu().numpy().astype(np.float32)
    )

    outputs["transport_self_mass"][target_indices] = (
        self_mass.detach().cpu().numpy().astype(np.float32)
    )

    outputs["transport_neighbor_mass"][target_indices] = (
        neighbor_mass.detach().cpu().numpy().astype(np.float32)
    )

    outputs["transport_entropy"][target_indices] = (
        entropy.detach().cpu().numpy().astype(np.float32)
    )

    return outputs


def process_one(
    latent_path: Path,
    patient: str,
    out_path: Path,
    support: torch.Tensor,
    local_cost: torch.Tensor,
    identity: torch.Tensor,
    tau: float,
    lambda_cost: float,
    kappa_identity: float,
    device: torch.device,
    overwrite: bool,
) -> dict[str, object]:
    recording_stem = latent_path.stem
    graph_path = GRAPH_ROOT / patient / f"{recording_stem}.npz"

    if not graph_path.exists():
        raise FileNotFoundError(f"Missing graph cache: {graph_path}")

    if out_path.exists() and not overwrite:
        return {
            "patient": patient,
            "recording": recording_stem,
            "status": "skipped_existing",
            "n_windows": np.nan,
            "n_transitions": np.nan,
            "mean_task_defect": np.nan,
            "mean_self_mass": np.nan,
            "path": str(out_path),
            "error": "",
        }

    latent = load_npz(latent_path)
    graph = load_npz(graph_path)

    z_task = latent["Z_task"].astype(np.float32)
    adjacency = graph["A"].astype(np.float32)

    for key in [
        "window_index",
        "window_start_sec",
        "window_end_sec",
        "sequence_id",
    ]:
        if not np.array_equal(latent[key], graph[key]):
            raise RuntimeError(
                f"Latent/cache mismatch in {patient}/{recording_stem}: {key}"
            )

    result = compute_recording_defects(
        z_task=z_task,
        adjacency=adjacency,
        sequence_id=latent["sequence_id"],
        window_index=latent["window_index"],
        support=support,
        local_cost=local_cost,
        identity=identity,
        tau=tau,
        lambda_cost=lambda_cost,
        kappa_identity=kappa_identity,
        device=device,
    )

    valid = result["valid_transition"]

    metadata = {
        "patient": patient,
        "recording": recording_stem,
        "seed": int(SEED),
        "transport_definition": (
            "identity-anchored local softmax transport over "
            "task-projected node evidence"
        ),
        "tau": float(tau),
        "lambda_cost": float(lambda_cost),
        "kappa_identity": float(kappa_identity),
        "laplacian": (
            "symmetric normalized diffusion Laplacian with "
            "cached self-loops removed"
        ),
        "task_defect": (
            "|| (L_t P_t - P_t L_{t-1}) Z_{t-1} ||_F "
            "/ (||Z_{t-1}||_F + eps)"
        ),
        "n_windows": int(len(valid)),
        "n_valid_transitions": int(valid.sum()),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = out_path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary_path,
        task_defect=result["task_defect"],
        operator_defect=result["operator_defect"],
        innovation_residual=result["innovation_residual"],
        graph_drift=result["graph_drift"],
        transport_self_mass=result["transport_self_mass"],
        transport_neighbor_mass=result[
            "transport_neighbor_mass"
        ],
        transport_entropy=result["transport_entropy"],
        valid_transition=result["valid_transition"],
        label=latent["label"].astype(np.int8),
        p_reset=latent["p_reset"].astype(np.float32),
        p_retrieve=latent["p_retrieve"].astype(np.float32),
        window_index=latent["window_index"].astype(np.int32),
        window_start_sec=latent["window_start_sec"].astype(np.float32),
        window_end_sec=latent["window_end_sec"].astype(np.float32),
        sequence_id=latent["sequence_id"].astype(np.int32),
        metadata_json=np.asarray(json.dumps(metadata), dtype="U"),
    )

    temporary_path.replace(out_path)

    return {
        "patient": patient,
        "recording": recording_stem,
        "status": "completed",
        "n_windows": int(len(valid)),
        "n_transitions": int(valid.sum()),
        "mean_task_defect": float(
            np.nanmean(result["task_defect"])
        ),
        "mean_self_mass": float(
            np.nanmean(result["transport_self_mass"])
        ),
        "path": str(out_path),
        "error": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--lambda-cost", type=float, default=1.0)
    parser.add_argument("--kappa-identity", type=float, default=3.0)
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

    schema = json.loads(
        SCHEMA_PATH.read_text(encoding="utf-8")
    )

    support, local_cost, identity = build_support_tensors(
        schema,
        device,
    )

    print("\n===== IDENTITY-ANCHORED TRANSPORT DEFECT EXTRACTION =====")
    print(f"Seed:            {args.seed}")
    print(f"Device:          {device}")
    print(f"tau:             {args.tau}")
    print(f"lambda_cost:     {args.lambda_cost}")
    print(f"kappa_identity:  {args.kappa_identity}")

    index_rows = []

    for patient in args.patients:
        latent_dir = (
            LATENT_ROOT
            / f"seed_{args.seed}"
            / patient
        )

        if not latent_dir.exists():
            raise FileNotFoundError(
                f"Missing latent directory: {latent_dir}"
            )

        latent_paths = sorted(
            latent_dir.glob("*.npz")
        )

        if args.limit_recordings is not None:
            latent_paths = latent_paths[:args.limit_recordings]

        print(
            f"\n[{patient}] recordings={len(latent_paths)}"
        )

        for latent_path in tqdm(
            latent_paths,
            desc=f"Defects {patient}",
        ):
            out_path = (
                OUT_ROOT
                / f"seed_{args.seed}"
                / patient
                / latent_path.name
            )

            try:
                row = process_one(
                    latent_path=latent_path,
                    patient=patient,
                    out_path=out_path,
                    support=support,
                    local_cost=local_cost,
                    identity=identity,
                    tau=args.tau,
                    lambda_cost=args.lambda_cost,
                    kappa_identity=args.kappa_identity,
                    device=device,
                    overwrite=args.overwrite,
                )
            except Exception as error:
                row = {
                    "patient": patient,
                    "recording": latent_path.stem,
                    "status": "failed",
                    "n_windows": np.nan,
                    "n_transitions": np.nan,
                    "mean_task_defect": np.nan,
                    "mean_self_mass": np.nan,
                    "path": "",
                    "error": repr(error),
                }

            index_rows.append(row)

            if row["status"] == "failed":
                print(
                    f"\n[FAILED] {patient}/{latent_path.name}: "
                    f"{row['error']}"
                )

    index = pd.DataFrame(index_rows)

    index_path = (
        OUT_ROOT
        / f"seed_{args.seed}"
        / "transport_defect_index.csv"
    )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(index_path, index=False)

    completed = int((index["status"] == "completed").sum())
    skipped = int((index["status"] == "skipped_existing").sum())
    failed = int((index["status"] == "failed").sum())

    print("\n===== DEFECT EXPORT SUMMARY =====")
    print(f"Completed: {completed}")
    print(f"Skipped:   {skipped}")
    print(f"Failed:    {failed}")
    print(f"Index:     {index_path}")

    if completed > 0:
        complete = index[index["status"] == "completed"]

        print("\n===== BASIC TRANSPORT QA =====")
        print(
            "Mean task defect: "
            f"{complete['mean_task_defect'].mean():.6f}"
        )
        print(
            "Mean identity mass: "
            f"{complete['mean_self_mass'].mean():.6f}"
        )

    if failed:
        raise SystemExit(1)

    print("\n[OK] Identity-anchored transport defects exported.")


if __name__ == "__main__":
    main()
