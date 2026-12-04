from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_ROOT = ROOT / "results" / "eeg_mechanism_aligned_contract_v1"
ADAPTER_ROOT = ROOT / "results" / "eeg_convex_routecert_adapter_v1"
DEFAULT_OUT = ROOT / "results" / "eeg_grounded_semireal_routecert_v1"

COMMON_SEEDS = (20260718, 20260719, 20260720, 20260721, 20260722)
SEVERITIES = (0.25, 0.50, 1.00)
EPS = 1e-12
NUMERIC_TOLERANCE = 1e-8

# Intentionally excludes every future-loss or label column in the source CSV.
SAFE_METADATA_COLUMNS = (
    "tensor_index",
    "analysis_scope",
    "patient",
    "recording",
    "run_number",
    "sequence_id",
    "anchor_cache_index",
    "window_index",
    "horizon_windows",
    "relative_recording_position",
    "development_role",
    "operator_type",
    "state_type",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an EEG-grounded semi-real mechanism benchmark using only the "
            "frozen development/validation tensor contract and convex adapter. "
            "No test, lockbox, label, or future-performance column is read."
        )
    )
    parser.add_argument("--contract-root", type=Path, default=CONTRACT_ROOT)
    parser.add_argument("--adapter-root", type=Path, default=ADAPTER_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--anchors-per-recording-role", type=int, default=None)
    parser.add_argument("--region-nodes", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def refuse_test_path(path: Path, label: str) -> None:
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    if (
        any(part in {"test", "testing", "lockbox"} for part in parts)
        or name.startswith("test_")
        or "test_predictions" in name
        or "lockbox" in name
    ):
        raise RuntimeError(f"Refusing {label} test/lockbox path: {path}")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def configure_logging(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("eeg_grounded_semireal_routecert")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    file_handler = logging.FileHandler(out_dir / "audit.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan")
    xr = pd.Series(x[valid]).rank(method="average").to_numpy(dtype=np.float64)
    yr = pd.Series(y[valid]).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(xr) <= EPS or np.std(yr) <= EPS:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def permutation_matrix(permutation: np.ndarray) -> np.ndarray:
    return np.eye(len(permutation), dtype=np.float64)[permutation]


def objective_value(
    state: np.ndarray,
    observation: np.ndarray,
    reference: np.ndarray,
    l_current: np.ndarray,
    transported_old_diffusion: np.ndarray,
    lam: float,
    nu: float,
) -> float:
    observation_term = 0.5 * np.square(state - observation).sum()
    memory_term = 0.5 * lam * np.square(state - reference).sum()
    compatibility = l_current @ state - transported_old_diffusion
    compatibility_term = 0.5 * nu * np.square(compatibility).sum()
    return float(observation_term + memory_term + compatibility_term)


def solve_posterior(
    *,
    m_prev: np.ndarray,
    observation: np.ndarray,
    l_prev: np.ndarray,
    l_current: np.ndarray,
    transport: np.ndarray,
    lam: float,
    nu: float,
) -> dict[str, Any]:
    nodes = l_current.shape[0]
    reference = transport @ m_prev
    transported_old_diffusion = transport @ (l_prev @ m_prev)
    defect = l_current @ transport - transport @ l_prev
    omega = defect @ m_prev
    b = reference - observation
    z = nu * l_current.T @ omega
    gradient = b + z
    hessian = (1.0 + lam) * np.eye(nodes) + nu * l_current.T @ l_current
    rhs = (
        observation
        + lam * reference
        + nu * l_current.T @ transported_old_diffusion
    )
    star = np.linalg.solve(hessian, rhs)
    eigenvalues = np.linalg.eigvalsh(0.5 * (hessian + hessian.T))
    m_exact = float(eigenvalues.min())
    big_m = float(eigenvalues.max())
    gradient_norm = float(np.linalg.norm(gradient))
    displacement = float(np.linalg.norm(star - reference))
    lower_bound = gradient_norm / big_m
    upper_bound = gradient_norm / m_exact
    stationarity = float(np.linalg.norm(hessian @ star - rhs))
    reference_objective = objective_value(
        reference,
        observation,
        reference,
        l_current,
        transported_old_diffusion,
        lam,
        nu,
    )
    star_objective = objective_value(
        star,
        observation,
        reference,
        l_current,
        transported_old_diffusion,
        lam,
        nu,
    )
    return {
        "reference": reference,
        "star": star,
        "defect": defect,
        "omega": omega,
        "b": b,
        "z": z,
        "gradient": gradient,
        "hessian": hessian,
        "operator_defect_fro": float(np.linalg.norm(defect)),
        "omega_fro": float(np.linalg.norm(omega)),
        "b_fro": float(np.linalg.norm(b)),
        "z_fro": float(np.linalg.norm(z)),
        "gradient_fro": gradient_norm,
        "posterior_displacement": displacement,
        "posterior_lower_bound": lower_bound,
        "posterior_upper_bound": upper_bound,
        "curvature_min": m_exact,
        "curvature_max": big_m,
        "stationarity_error": stationarity,
        "fixed_retrieve_posterior_excess": max(
            0.0, reference_objective - star_objective
        ),
        "reference_objective": reference_objective,
        "star_objective": star_objective,
    }


def top_region(delta: np.ndarray, region_nodes: int) -> np.ndarray:
    score = np.linalg.norm(delta, axis=1) + np.linalg.norm(delta, axis=0)
    count = min(max(2, region_nodes), len(score))
    return np.argsort(score, kind="stable")[-count:]


def local_operator_delta(
    l_prev: np.ndarray, l_natural_current: np.ndarray, region_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    raw_delta = l_natural_current - l_prev
    region = top_region(raw_delta, region_nodes)
    mask = np.zeros_like(raw_delta, dtype=bool)
    mask[np.ix_(region, region)] = True
    delta = np.where(mask, raw_delta, 0.0)
    if np.linalg.norm(delta) <= EPS:
        # Deterministic fallback using a real operator difference on incident edges.
        incident = np.zeros_like(raw_delta, dtype=bool)
        incident[region, :] = True
        incident[:, region] = True
        delta = np.where(incident, raw_delta, 0.0)
    return delta, region


def localized_state_delta(
    m_prev: np.ndarray, u_natural_current: np.ndarray, region: np.ndarray
) -> np.ndarray:
    delta = np.zeros_like(m_prev)
    delta[region] = u_natural_current[region] - m_prev[region]
    return delta


def select_backgrounds(
    metadata: pd.DataFrame, anchors_per_recording_role: int
) -> pd.DataFrame:
    unique = metadata.drop_duplicates(
        ["patient", "recording", "anchor_cache_index"], keep="first"
    ).copy()
    unique = unique.sort_values(
        ["patient", "recording", "development_role", "anchor_cache_index"]
    )
    selected_parts = []
    for _, group in unique.groupby(
        ["patient", "recording", "development_role"], sort=True
    ):
        if len(group) <= anchors_per_recording_role:
            selected_parts.append(group)
            continue
        positions = np.linspace(
            0, len(group) - 1, anchors_per_recording_role, dtype=np.int64
        )
        selected_parts.append(group.iloc[np.unique(positions)])
    return pd.concat(selected_parts, ignore_index=True).sort_values(
        ["patient", "recording", "anchor_cache_index"]
    ).reset_index(drop=True)


def donor_index(
    backgrounds: pd.DataFrame, source_index: int, rng: np.random.Generator
) -> int:
    source_patient = str(backgrounds.at[source_index, "patient"])
    candidates = np.flatnonzero(
        backgrounds["patient"].astype(str).ne(source_patient).to_numpy()
    )
    if len(candidates) == 0:
        candidates = np.flatnonzero(np.arange(len(backgrounds)) != source_index)
    if len(candidates) == 0:
        raise RuntimeError("At least two distinct backgrounds are required")
    return int(rng.choice(candidates))


def result_row(
    *,
    source: pd.Series,
    seed: int,
    regime: str,
    variant: str,
    severity: float,
    region_size: int,
    donor: pd.Series | None,
    l_prev: np.ndarray,
    l_current: np.ndarray,
    transport: np.ndarray,
    result: dict[str, Any],
) -> dict[str, Any]:
    b_norm = result["b_fro"]
    z_norm = result["z_fro"]
    cancellation_cosine = float("nan")
    if b_norm > EPS and z_norm > EPS:
        cancellation_cosine = float(
            np.sum(result["b"] * result["z"]) / (b_norm * z_norm)
        )
    bound_pass = bool(
        result["posterior_lower_bound"]
        <= result["posterior_displacement"] + NUMERIC_TOLERANCE
        and result["posterior_displacement"]
        <= result["posterior_upper_bound"] + NUMERIC_TOLERANCE
    )
    return {
        "patient": str(source["patient"]),
        "recording": str(source["recording"]),
        "development_role": str(source["development_role"]),
        "source_tensor_index": int(source["tensor_index"]),
        "anchor_cache_index": int(source["anchor_cache_index"]),
        "seed": int(seed),
        "regime": regime,
        "variant": variant,
        "severity": float(severity),
        "region_nodes": int(region_size),
        "donor_patient": None if donor is None else str(donor["patient"]),
        "donor_recording": None if donor is None else str(donor["recording"]),
        "donor_tensor_index": None if donor is None else int(donor["tensor_index"]),
        "raw_operator_drift_fro": float(np.linalg.norm(l_current - l_prev)),
        "transport_fro": float(np.linalg.norm(transport)),
        "operator_defect_fro": result["operator_defect_fro"],
        "omega_fro": result["omega_fro"],
        "b_fro": b_norm,
        "z_fro": z_norm,
        "gradient_fro": result["gradient_fro"],
        "cancellation_cosine": cancellation_cosine,
        "posterior_displacement": result["posterior_displacement"],
        "posterior_lower_bound": result["posterior_lower_bound"],
        "posterior_upper_bound": result["posterior_upper_bound"],
        "curvature_min": result["curvature_min"],
        "curvature_max": result["curvature_max"],
        "stationarity_error": result["stationarity_error"],
        "fixed_retrieve_posterior_excess": result[
            "fixed_retrieve_posterior_excess"
        ],
        "reference_objective": result["reference_objective"],
        "star_objective": result["star_objective"],
        "bound_pass": bound_pass,
    }


def loglog_slopes(frame: pd.DataFrame, value_column: str) -> pd.DataFrame:
    rows = []
    group_columns = [
        "patient",
        "recording",
        "source_tensor_index",
        "seed",
        "regime",
        "variant",
    ]
    for key, group in frame.groupby(group_columns, sort=True):
        selected = group.loc[
            group["severity"].gt(0.0) & group[value_column].gt(EPS)
        ].sort_values("severity")
        if len(selected) < 2:
            continue
        slope = float(
            np.polyfit(
                np.log(selected["severity"].to_numpy(dtype=np.float64)),
                np.log(selected[value_column].to_numpy(dtype=np.float64)),
                1,
            )[0]
        )
        row = dict(zip(group_columns, key))
        row.update({"quantity": value_column, "loglog_slope": slope})
        rows.append(row)
    return pd.DataFrame(rows)


def monotonic_fraction(frame: pd.DataFrame, value_column: str) -> float:
    indicators = []
    group_columns = [
        "patient",
        "recording",
        "source_tensor_index",
        "seed",
        "regime",
        "variant",
    ]
    for _, group in frame.groupby(group_columns, sort=True):
        values = group.sort_values("severity")[value_column].to_numpy(dtype=np.float64)
        if len(values) >= 2:
            indicators.append(bool(np.all(np.diff(values) >= -NUMERIC_TOLERANCE)))
    return float(np.mean(indicators)) if indicators else float("nan")


def main() -> None:
    args = parse_args()
    args.contract_root = resolve(args.contract_root)
    args.adapter_root = resolve(args.adapter_root)
    args.out_dir = resolve(args.out_dir)
    for path, label in (
        (args.contract_root, "contract"),
        (args.adapter_root, "adapter"),
        (args.out_dir, "output"),
    ):
        refuse_test_path(path, label)

    contract_path = args.contract_root / "validation_mechanism_contract.csv"
    tensor_path = args.contract_root / "mechanism_anchor_tensors.npz"
    contract_status = args.contract_root / "FROZEN_STATUS.md"
    constants_path = args.adapter_root / "calibration_constants.json"
    adapter_status = args.adapter_root / "FROZEN_STATUS.md"
    for path in (
        contract_path,
        tensor_path,
        contract_status,
        constants_path,
        adapter_status,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    temporary = args.out_dir.with_name(args.out_dir.name + ".tmp")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty: {args.out_dir}; use --overwrite")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(temporary)

    constants = read_json(constants_path)
    lam = float(constants["lambda"])
    nu = float(constants["nu"])
    if str(constants.get("Pi")) != "identity_18":
        raise RuntimeError("This frozen benchmark expects Pi=identity_18")

    # usecols is a hard no-future-performance read boundary.
    available_columns = pd.read_csv(contract_path, nrows=0).columns.tolist()
    missing_columns = sorted(set(SAFE_METADATA_COLUMNS) - set(available_columns))
    if missing_columns:
        raise KeyError(f"Contract metadata missing columns: {missing_columns}")
    metadata = pd.read_csv(contract_path, usecols=list(SAFE_METADATA_COLUMNS))
    metadata = metadata.sort_values("tensor_index").reset_index(drop=True)
    if not metadata["analysis_scope"].eq("development_validation_only").all():
        raise RuntimeError("Source contract is outside development/validation scope")
    if metadata["tensor_index"].duplicated().any():
        raise RuntimeError("tensor_index is not unique")

    with np.load(tensor_path, allow_pickle=False) as archive:
        required_tensors = {
            "M_prev",
            "U_current_reset",
            "L_prev",
            "L_current",
        }
        missing_tensors = sorted(required_tensors - set(archive.files))
        if missing_tensors:
            raise KeyError(f"Tensor archive missing: {missing_tensors}")
        tensors = {
            key: np.asarray(archive[key], dtype=np.float64)
            for key in required_tensors
        }
    if any(len(array) != len(metadata) for array in tensors.values()):
        raise RuntimeError("Tensor archive and metadata do not align")
    if not np.array_equal(
        metadata["tensor_index"].to_numpy(dtype=np.int64),
        np.arange(len(metadata), dtype=np.int64),
    ):
        raise RuntimeError("Expected tensor_index to be contiguous and row-aligned")

    anchors_per_role = args.anchors_per_recording_role
    if anchors_per_role is None:
        anchors_per_role = 2 if args.mode == "smoke" else 12
    seeds = COMMON_SEEDS[:2] if args.mode == "smoke" else COMMON_SEEDS
    backgrounds = select_backgrounds(metadata, anchors_per_role)
    if backgrounds.empty:
        raise RuntimeError("No source backgrounds were selected")
    backgrounds.to_csv(temporary / "background_manifest.csv", index=False)

    logger.info(
        "Start EEG grounded benchmark: mode=%s backgrounds=%d seeds=%d lambda=%g nu=%g",
        args.mode,
        len(backgrounds),
        len(seeds),
        lam,
        nu,
    )
    logger.info(
        "Hard data boundary: read only metadata columns=%s; no labels/future losses",
        list(SAFE_METADATA_COLUMNS),
    )

    rows: list[dict[str, Any]] = []
    audit_tensors: dict[str, list[np.ndarray]] = {
        "L_prev": [],
        "L_current": [],
        "P": [],
        "M_prev": [],
        "U_current": [],
        "omega": [],
        "z": [],
        "M_star": [],
    }
    audit_tensor_limit = 32

    for seed_number, seed in enumerate(seeds, start=1):
        rng = np.random.default_rng(seed)
        for source_position, source in backgrounds.iterrows():
            tensor_index = int(source["tensor_index"])
            m_prev = tensors["M_prev"][tensor_index]
            u_natural = tensors["U_current_reset"][tensor_index]
            l_prev = tensors["L_prev"][tensor_index]
            l_natural = tensors["L_current"][tensor_index]
            nodes = l_prev.shape[0]
            identity = np.eye(nodes, dtype=np.float64)

            # E1 on real EEG tensors: a legal coordinate transport must not alarm.
            permutation = rng.permutation(nodes)
            q = permutation_matrix(permutation)
            l_transport = q @ l_prev @ q.T
            u_transport = q @ m_prev
            pure = solve_posterior(
                m_prev=m_prev,
                observation=u_transport,
                l_prev=l_prev,
                l_current=l_transport,
                transport=q,
                lam=lam,
                nu=nu,
            )
            rows.append(
                result_row(
                    source=source,
                    seed=seed,
                    regime="pure_transport",
                    variant="exact_legal_transport",
                    severity=1.0,
                    region_size=nodes,
                    donor=None,
                    l_prev=l_prev,
                    l_current=l_transport,
                    transport=q,
                    result=pure,
                )
            )

            local_delta, region = local_operator_delta(
                l_prev, l_natural, args.region_nodes
            )
            local_state = localized_state_delta(m_prev, u_natural, region)
            donor_position = donor_index(backgrounds, source_position, rng)
            donor = backgrounds.iloc[donor_position]
            donor_tensor_index = int(donor["tensor_index"])
            broad_delta = tensors["L_current"][donor_tensor_index] - l_prev
            broad_state = tensors["U_current_reset"][donor_tensor_index] - m_prev

            for severity in SEVERITIES:
                for regime, operator_delta, state_delta, region_size, donor_row in (
                    (
                        "local_repair",
                        local_delta,
                        local_state,
                        len(region),
                        None,
                    ),
                    (
                        "broad_reset",
                        broad_delta,
                        broad_state,
                        nodes,
                        donor,
                    ),
                ):
                    l_current = l_prev + severity * operator_delta

                    # Structural isolation: b=0, so the chain is Omega -> z -> M*.
                    structural = solve_posterior(
                        m_prev=m_prev,
                        observation=m_prev,
                        l_prev=l_prev,
                        l_current=l_current,
                        transport=identity,
                        lam=lam,
                        nu=nu,
                    )
                    rows.append(
                        result_row(
                            source=source,
                            seed=seed,
                            regime=regime,
                            variant="structural_only",
                            severity=severity,
                            region_size=region_size,
                            donor=donor_row,
                            l_prev=l_prev,
                            l_current=l_current,
                            transport=identity,
                            result=structural,
                        )
                    )

                    # Coupled state/operator intervention from real EEG tensors.
                    observation = m_prev + severity * state_delta
                    coupled = solve_posterior(
                        m_prev=m_prev,
                        observation=observation,
                        l_prev=l_prev,
                        l_current=l_current,
                        transport=identity,
                        lam=lam,
                        nu=nu,
                    )
                    rows.append(
                        result_row(
                            source=source,
                            seed=seed,
                            regime=regime,
                            variant="coupled_real_state",
                            severity=severity,
                            region_size=region_size,
                            donor=donor_row,
                            l_prev=l_prev,
                            l_current=l_current,
                            transport=identity,
                            result=coupled,
                        )
                    )

                    # Theory V4 necessity boundary: b=-z despite nonzero Omega.
                    cancellation_observation = m_prev + structural["z"]
                    cancellation = solve_posterior(
                        m_prev=m_prev,
                        observation=cancellation_observation,
                        l_prev=l_prev,
                        l_current=l_current,
                        transport=identity,
                        lam=lam,
                        nu=nu,
                    )
                    rows.append(
                        result_row(
                            source=source,
                            seed=seed,
                            regime=regime,
                            variant="exact_cancellation",
                            severity=severity,
                            region_size=region_size,
                            donor=donor_row,
                            l_prev=l_prev,
                            l_current=l_current,
                            transport=identity,
                            result=cancellation,
                        )
                    )

                    if len(audit_tensors["L_prev"]) < audit_tensor_limit:
                        for name, value in (
                            ("L_prev", l_prev),
                            ("L_current", l_current),
                            ("P", identity),
                            ("M_prev", m_prev),
                            ("U_current", observation),
                            ("omega", coupled["omega"]),
                            ("z", coupled["z"]),
                            ("M_star", coupled["star"]),
                        ):
                            audit_tensors[name].append(
                                np.asarray(value, dtype=np.float32)
                            )
        logger.info("Completed seed %d/%d: %d", seed_number, len(seeds), seed)

    results = pd.DataFrame(rows)
    results.insert(0, "replicate_id", np.arange(len(results), dtype=np.int64))
    results.to_csv(temporary / "replicate_level_results.csv", index=False)
    np.savez_compressed(
        temporary / "audit_tensor_sample.npz",
        **{name: np.stack(values) for name, values in audit_tensors.items()},
    )

    bound_violations = int((~results["bound_pass"]).sum())
    stationarity_max = float(results["stationarity_error"].max())
    pure = results.loc[results["regime"].eq("pure_transport")]
    cancellation = results.loc[results["variant"].eq("exact_cancellation")]
    structural = results.loc[results["variant"].eq("structural_only")]

    slopes = pd.concat(
        [
            loglog_slopes(structural, quantity)
            for quantity in (
                "omega_fro",
                "z_fro",
                "posterior_displacement",
                "fixed_retrieve_posterior_excess",
            )
        ],
        ignore_index=True,
    )
    slopes.to_csv(temporary / "severity_scaling_slopes.csv", index=False)

    chain_rows = []
    for regime, group in structural.groupby("regime", sort=True):
        chain_rows.append(
            {
                "regime": regime,
                "rows": int(len(group)),
                "omega_to_z_spearman": safe_spearman(
                    group["omega_fro"].to_numpy(), group["z_fro"].to_numpy()
                ),
                "z_to_displacement_spearman": safe_spearman(
                    group["z_fro"].to_numpy(),
                    group["posterior_displacement"].to_numpy(),
                ),
                "displacement_to_excess_spearman": safe_spearman(
                    group["posterior_displacement"].to_numpy(),
                    group["fixed_retrieve_posterior_excess"].to_numpy(),
                ),
                "omega_monotonic_fraction": monotonic_fraction(group, "omega_fro"),
                "z_monotonic_fraction": monotonic_fraction(group, "z_fro"),
                "displacement_monotonic_fraction": monotonic_fraction(
                    group, "posterior_displacement"
                ),
                "excess_monotonic_fraction": monotonic_fraction(
                    group, "fixed_retrieve_posterior_excess"
                ),
            }
        )
    chain = pd.DataFrame(chain_rows)
    chain.to_csv(temporary / "mechanism_chain_alignment.csv", index=False)

    aggregation_columns = [
        "raw_operator_drift_fro",
        "operator_defect_fro",
        "omega_fro",
        "b_fro",
        "z_fro",
        "gradient_fro",
        "posterior_displacement",
        "fixed_retrieve_posterior_excess",
    ]
    regime_summary = (
        results.groupby(["regime", "variant", "severity"], sort=True)[
            aggregation_columns
        ]
        .agg(["count", "mean", "median", "max"])
    )
    regime_summary.columns = ["_".join(column) for column in regime_summary.columns]
    regime_summary = regime_summary.reset_index()
    regime_summary.to_csv(temporary / "regime_summary.csv", index=False)

    figure_source = results[
        [
            "regime",
            "variant",
            "severity",
            "seed",
            "operator_defect_fro",
            "omega_fro",
            "z_fro",
            "posterior_displacement",
            "fixed_retrieve_posterior_excess",
        ]
    ].copy()
    figure_source.to_csv(temporary / "figure_source.csv", index=False)

    pure_max = {
        column: float(pure[column].max())
        for column in (
            "operator_defect_fro",
            "omega_fro",
            "z_fro",
            "posterior_displacement",
            "fixed_retrieve_posterior_excess",
        )
    }
    cancellation_max = {
        column: float(cancellation[column].max())
        for column in (
            "gradient_fro",
            "posterior_displacement",
            "fixed_retrieve_posterior_excess",
        )
    }
    cancellation_omega_median = float(cancellation["omega_fro"].median())

    checks = {
        "zero_posterior_bound_violations": bound_violations == 0,
        "stationarity_within_tolerance": stationarity_max <= 1e-7,
        "pure_transport_defect_zero": pure_max["operator_defect_fro"]
        <= NUMERIC_TOLERANCE,
        "pure_transport_evidence_zero": pure_max["omega_fro"]
        <= NUMERIC_TOLERANCE,
        "pure_transport_posterior_unchanged": pure_max["posterior_displacement"]
        <= NUMERIC_TOLERANCE,
        "cancellation_has_nonzero_evidence": cancellation_omega_median > 1e-6,
        "cancellation_posterior_unchanged": cancellation_max[
            "posterior_displacement"
        ]
        <= NUMERIC_TOLERANCE,
    }
    passed = bool(all(checks.values()))

    summary = {
        "created_utc": utc_now(),
        "scope": (
            "EEG-grounded semi-real mechanism validation using development/validation "
            "tensors only; no test, lockbox, label, or future-performance column read"
        ),
        "evidence_class": (
            "theorem-aligned mechanism validation; not natural clinical future-risk evidence"
        ),
        "mode": args.mode,
        "backgrounds": int(len(backgrounds)),
        "seeds": list(seeds),
        "rows": int(len(results)),
        "lambda": lam,
        "nu": nu,
        "Pi": "identity_18",
        "severities": list(SEVERITIES),
        "region_nodes": int(args.region_nodes),
        "posterior_bound_violations": bound_violations,
        "stationarity_max_error": stationarity_max,
        "pure_transport_maxima": pure_max,
        "cancellation_maxima": cancellation_max,
        "cancellation_omega_median": cancellation_omega_median,
        "checks": checks,
        "passed": passed,
        "mechanism_chain": chain_rows,
        "limitations": [
            "The fixed-Retrieve excess is posterior-objective excess, not clinical loss.",
            "The broad donor intervention mixes frozen states/operators across patients with the shared Core18 identity.",
            "This benchmark validates the controlled causal chain and cannot replace a natural fresh lockbox.",
        ],
    }
    write_json(temporary / "summary.json", summary)
    write_json(
        temporary / "config.json",
        {
            "mode": args.mode,
            "common_seeds": list(seeds),
            "severities": list(SEVERITIES),
            "anchors_per_recording_role": anchors_per_role,
            "region_nodes": args.region_nodes,
            "numeric_tolerance": NUMERIC_TOLERANCE,
            "safe_metadata_columns_read": list(SAFE_METADATA_COLUMNS),
            "lambda": lam,
            "nu": nu,
            "Pi": "identity_18",
            "selection_rule": (
                "No parameter, regime, episode, or severity was selected using labels "
                "or future loss; no outcome-based episode filtering is performed."
            ),
        },
    )
    write_json(
        temporary / "seed_manifest.json",
        {
            "seeds": list(seeds),
            "per_seed_backgrounds": int(len(backgrounds)),
            "random_uses": [
                "legal node permutation",
                "cross-patient donor selection",
            ],
        },
    )

    # Do not hash the whole contract CSV: it contains excluded future-performance
    # columns. Hash only the safe metadata projection that was actually loaded.
    safe_metadata_bytes = metadata.to_csv(index=False).encode("utf-8")
    source_manifest = [
        {
            "label": "contract_safe_metadata_projection",
            "path": str(contract_path),
            "sha256": sha256_bytes(safe_metadata_bytes),
            "hash_scope": "loaded SAFE_METADATA_COLUMNS only",
        }
    ]
    for label, path in (
        ("contract_tensors", tensor_path),
        ("contract_status", contract_status),
        ("adapter_constants", constants_path),
        ("adapter_status", adapter_status),
    ):
        source_manifest.append(
            {
                "label": label,
                "path": str(path),
                "sha256": sha256_file(path),
                "hash_scope": "entire file",
            }
        )
    pd.DataFrame(source_manifest).to_csv(temporary / "source_sha256.csv", index=False)

    status_lines = [
        "# EEG-grounded semi-real ROUTECERT benchmark v1",
        "",
        f"Frozen at: {summary['created_utc']}",
        "",
        "Data boundary: development/validation tensor assets only. The script reads no ",
        "test, lockbox, label, or future-performance column.",
        "",
        f"Decision: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"- Frozen lambda: {lam}",
        f"- Frozen nu: {nu}",
        "- Frozen Pi: identity",
        f"- Backgrounds: {len(backgrounds)}",
        f"- Common seeds: {len(seeds)}",
        f"- Replicate rows: {len(results)}",
        f"- Posterior-bound violations: {bound_violations}",
        f"- Maximum stationarity error: {stationarity_max:.12g}",
        f"- Pure-transport maximum defect: {pure_max['operator_defect_fro']:.12g}",
        f"- Cancellation median evidence norm: {cancellation_omega_median:.12g}",
        f"- Cancellation maximum displacement: {cancellation_max['posterior_displacement']:.12g}",
        "",
        "Interpretation: this is a real-EEG-grounded, controlled mechanism experiment. ",
        "It validates exact transport, structural projection, posterior bounds, and ",
        "cancellation. Its fixed-Retrieve endpoint is posterior-objective excess, not ",
        "natural clinical future loss, and it is not a substitute for a fresh lockbox.",
    ]
    (temporary / "FROZEN_STATUS.md").write_text(
        "\n".join(status_lines) + "\n", encoding="utf-8"
    )
    write_json(
        temporary / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    )

    output_manifest = []
    for path in sorted(temporary.iterdir()):
        if path.is_file() and path.name != "output_sha256.csv":
            output_manifest.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(output_manifest).to_csv(
        temporary / "output_sha256.csv", index=False
    )
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"Output: {args.out_dir}")


if __name__ == "__main__":
    main()
