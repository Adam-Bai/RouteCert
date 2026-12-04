"""Recovered exploratory quadratic PRIOS replay with a portable CLI."""
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import sys
import platform
import numpy as np

parser = argparse.ArgumentParser(description="Replay the exploratory quadratic PRIOS analysis.")
parser.add_argument("--features", type=Path, required=True, help="Authorized frozen PRIOS feature directory")
FEATURES = parser.parse_args().features.resolve()
EXPECTED_PROTOCOL = (
    "c367e93747c68748acb0a9cf93d2b746eff"
    "26ae7744d2128fcda636cb5c42917"
)

protocol_bytes = (FEATURES / "PROTOCOL.json").read_bytes()
if hashlib.sha256(protocol_bytes).hexdigest() != EXPECTED_PROTOCOL:
    raise SystemExit(
        "Protocol SHA256 differs; no feature or outcome analysis performed"
    )

protocol = json.loads(protocol_bytes)
plan = protocol["prediction_plan"]

assert plan["state_regularization_lambda"] == 0.125
assert plan["compatibility_nu"] == 0.5
assert plan["source_training_fraction_per_stimulus_group"] == 0.70
assert plan["primary_budget_fraction"] == 0.20
assert plan["minimum_accepted_source_pulses"] == 3
assert plan["minimum_accepted_target_pulses"] == 2

STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
OUT = FEATURES / f"analysis_v1_{STAMP}"
OUT.mkdir(parents=True, exist_ok=False)

M, NU, RIDGE = 1.125, 0.5, 0.125
SOLVER_TOL = 1e-10
BUDGET = 0.20

SCORES = [
    "joint_bound", "raw_graph_drift", "early_change",
    "baseline_noise", "omega_norm", "z_norm", "gradient_norm",
]


def write_json(name, value):
    (OUT / name).write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def write_csv(name, rows):
    with (OUT / name).open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = list(rows[0]) if rows else ["status"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()


implementation = {
    "protocol_sha256": EXPECTED_PROTOCOL,
    "environment": {
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
    },
    "stimulus_matching": (
        "recorded parameter strings only; "
        "no current-unit or drug-causal inference"
    ),
    "native_objective": (
        "F(x)=0.5||x-u||^2+0.125/2||x||^2"
        "+0.5/2||L*x-L_old*mu_old||_Pi^2"
    ),
    "Pi": "diagonal mask of non-stimulated recording channels",
    "readout": "nonnegative clipping, then restriction to response mask",
    "uniform_curvature_lower_bound": M,
    "why_curvature": (
        "H=1.125 I+0.5 L^T Pi L >= 1.125 I globally"
    ),
    "history": (
        "source-training conditional mean "
        "at each ordered stimulus group"
    ),
    "old_operator": (
        "mean source-training prestimulus operator within that group"
    ),
    "source_split": (
        "first max(2,floor(0.7*n)), capped at n-1; "
        "order by run/onset/ID"
    ),
    "source_predictor": (
        "per-node centered affine ridge "
        "with mean-square slope penalty 0.125"
    ),
    "normalization": (
        "median positive finite late RMS "
        "over source-training entries only"
    ),
    "primary_reporting_unit": (
        "microvolt-equivalent MAE; normalization undone for reporting"
    ),
    "certificate_loss": (
        "MAE of normalized late RMS, "
        "with matching physical-equivalent reporting"
    ),
    "numerical_method": (
        "outward-rounded float64 interval bounds "
        "for gradient and solver residual; "
        "assumes IEEE-754 operations and finite declared inputs; "
        "sqrt brackets checked with exact integers"
    ),
    "finite_solver_bound": (
        "(upper_norm_gradient_at_history"
        "+prescribed_solver_tolerance)/(1.125*sqrt(k))"
    ),
    "solver_gradient_residual_tolerance": SOLVER_TOL,
    "selection_rule": (
        "uses prescribed tolerance, "
        "not realized updated-state error or residual"
    ),
    "loss_displacement_audit": (
        "minimum of direct loss interval "
        "and output-MAE displacement upper bound"
    ),
    "primary_comparison": (
        "joint-bound vs raw graph drift at identical "
        "ceil(0.20*N) updates per patient"
    ),
    "secondary_operating_policy": (
        "refresh every source-q95 width refusal; variable budget"
    ),
    "tie_break": "ascending SHA256 pulse ID; never outcome-based",
    "confidence_interval": (
        "descriptive patient bootstrap; "
        "5000 replicates; seed 20261026"
    ),
    "offline_quality_control": (
        "Cohort uses existing artifact/seizure annotations; "
        "prospective QC is not validated."
    ),
    "not_claimed": [
        "P is identity, not naturally uncertain or rectangular transport.",
        "The posterior is a newly specified quadratic response adapter, not an E/NE network.",
        "No predictive coverage for physiological outcomes, clinical efficacy or drug-causal effect.",
        "No wall-clock speedup: all updates are computed offline for evaluation.",
        "Fixed-budget reused rows need not all pass the width ceiling.",
        "A bound-audit failure will not be hidden by changing admission after outcomes.",
    ],
}

write_json("ANALYSIS_IMPLEMENTATION.json", implementation)
write_json("STATUS.json", {
    "status": "RUNNING",
    "implementation_saved_before_feature_read": True,
})

reports = json.loads(
    (FEATURES / "run_extraction_reports.json").read_text()
)
eligibility = json.loads(
    (FEATURES / "group_eligibility.json").read_text()
)

eligible = {
    r["group_id"] for r in eligibility
    if r["eligible_for_prespecified_source_target_analysis"]
}

by_subject = defaultdict(list)
input_manifest = []

print(
    "Checking derived-feature hashes; "
    "raw EEG will not be reopened.",
    flush=True,
)

for r in reports:
    if r.get("feature_file") and r["accepted"] > 0:
        path = (FEATURES / r["feature_file"]).resolve()

        if (
            path.parent != FEATURES.resolve()
            or path.suffix != ".npz"
        ):
            raise ValueError(
                "Feature path escapes the expected directory"
            )

        print("  checking", path.name, flush=True)

        input_manifest.append({
            "file": path.name,
            "sha256": sha256(path),
        })
        by_subject[r["subject"]].append((r, path))

write_json("FEATURE_SHA256.json", input_manifest)

# 区间上界不使用 BLAS 求和。
if np.finfo(np.float64).nmant != 52:
    raise SystemExit("IEEE binary64 is required")

smallest = np.nextafter(np.float64(0), np.float64(1))
if not (
    smallest > 0
    and smallest * np.float64(1) == smallest
):
    raise SystemExit(
        "Subnormal handling failed; interval audit refused"
    )


def down(x):
    return np.nextafter(
        np.asarray(x, dtype=np.float64), -np.inf
    )


def up(x):
    return np.nextafter(
        np.asarray(x, dtype=np.float64), np.inf
    )


def add_iv(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def sub_iv(a, b):
    return down(a[0] - b[1]), up(a[1] - b[0])


def scale_iv(c, a):
    assert c >= 0
    return down(c * a[0]), up(c * a[1])


def mv_iv(a, x):
    low = down(np.where(
        a >= 0,
        a * x[0][None, :],
        a * x[1][None, :],
    ))
    high = up(np.where(
        a >= 0,
        a * x[1][None, :],
        a * x[0][None, :],
    ))

    lo = np.zeros(a.shape[0])
    hi = np.zeros(a.shape[0])

    for j in range(a.shape[1]):
        lo = down(lo + low[:, j])
        hi = up(hi + high[:, j])

    return lo, hi


def sqrt_checked(s, upper):
    s = float(s)
    if not np.isfinite(s) or s < 0:
        raise FloatingPointError(
            "Invalid square-root argument"
        )

    r = math.sqrt(s)
    sn, sd = s.as_integer_ratio()

    while True:
        rn, rd = r.as_integer_ratio()
        left = rn * rn * sd
        right = sn * rd * rd

        if (
            (upper and left >= right)
            or (not upper and left <= right)
        ):
            return r

        r = float(np.nextafter(
            r, np.inf if upper else -np.inf
        ))


def norm_upper(a):
    v = np.maximum(
        np.abs(a[0]), np.abs(a[1])
    )
    total = np.float64(0.0)

    for term in up(v * v):
        total = up(total + term)

    return sqrt_checked(total, True)


def positive_div_upper(a, b):
    if (
        not np.isfinite(a)
        or not np.isfinite(b)
        or b <= 0
    ):
        raise FloatingPointError(
            "Invalid positive division"
        )
    return float(up(a / b))


def grad_iv(x, u, L, reference_iv, mask):
    b = sub_iv(
        scale_iv(M, (x, x)),
        (u, u),
    )
    omega = sub_iv(
        mv_iv(L, (x, x)),
        reference_iv,
    )
    projected = (
        np.where(mask, omega[0], 0.0),
        np.where(mask, omega[1], 0.0),
    )
    z = scale_iv(
        NU, mv_iv(L.T, projected)
    )
    return add_iv(b, z), b, z


def mae_iv(pred, y):
    d = sub_iv((pred, pred), (y, y))

    lo_abs = np.where(
        d[0] >= 0,
        d[0],
        np.where(d[1] <= 0, -d[1], 0.0),
    )
    hi_abs = np.maximum(
        np.abs(d[0]), np.abs(d[1])
    )

    lo = np.float64(0.0)
    hi = np.float64(0.0)

    for a, b in zip(lo_abs, hi_abs):
        lo = down(lo + a)
        hi = up(hi + b)

    return (
        max(0.0, float(down(lo / len(y)))),
        float(up(hi / len(y))),
    )


def loss_displacement_upper(p, q, y):
    if np.array_equal(p, q):
        return 0.0

    a, b = mae_iv(p, y), mae_iv(q, y)

    direct = float(up(max(
        abs(float(down(a[0] - b[1]))),
        abs(float(up(a[1] - b[0]))),
    )))

    return min(direct, mae_iv(p, q)[1])


def order_top(score, ids, k):
    score = np.asarray(score)

    if not np.isfinite(score).all():
        raise FloatingPointError(
            "Nonfinite selection score"
        )

    order = np.lexsort((
        np.asarray(ids, dtype=str),
        -score,
    ))
    chosen = np.zeros(len(score), dtype=bool)
    chosen[order[:k]] = True
    return chosen


def load_blocks(items, source):
    blocks = []
    canonical_channels = None

    ordered = sorted(
        items,
        key=lambda v: (
            v[0].get("run", ""), v[1].name
        ),
    )

    for report, path in ordered:
        if (
            report["task"] == "SPESclin"
        ) != source:
            continue

        with np.load(
            path, allow_pickle=False
        ) as z:
            names = z["channel_names"].astype(str)

            if canonical_channels is None:
                canonical_channels = names
            elif not np.array_equal(
                names, canonical_channels
            ):
                raise ValueError(
                    "Channel coordinate mismatch"
                )

            block = {
                key: z[key]
                for key in [
                    "early_v", "baseline_rms_v", "L",
                    "response_mask", "group_id",
                    "pulse_id", "onset_seconds",
                ]
            }

            # 这里不解码目标条件的 late_v。
            if source:
                block["late_v"] = z["late_v"]

            block["run"] = str(z["run"].item())
            block["path"] = path
            blocks.append(block)

    if not blocks:
        raise ValueError(
            "Missing source or target feature blocks"
        )

    keys = [
        "early_v", "baseline_rms_v", "L",
        "response_mask", "group_id", "pulse_id",
        "onset_seconds",
    ]
    if source:
        keys.append("late_v")

    data = {
        key: np.concatenate(
            [b[key] for b in blocks], axis=0
        )
        for key in keys
    }
    data["run"] = np.concatenate([
        np.repeat(
            b["run"], len(b["group_id"])
        )
        for b in blocks
    ])
    data["origin"] = [
        (b["path"], i)
        for b in blocks
        for i in range(len(b["group_id"]))
    ]
    data["channels"] = canonical_channels
    return data


def native_update(
    old, old_L, L, e, noise,
    mask, alpha, beta,
):
    if mask.sum() < 1:
        raise ValueError("Empty task mask")

    u = (
        alpha * np.nan_to_num(e, nan=0.0)
        + beta
    )
    u[~mask] = 0.0

    reference = old_L @ old
    H = (
        M * np.eye(len(old))
        + NU * L.T @ (mask[:, None] * L)
    )
    rhs = (
        u + NU * L.T @ (mask * reference)
    )
    star = np.linalg.solve(H, rhs)

    if not np.isfinite(star).all():
        raise FloatingPointError(
            "Nonfinite state"
        )

    omega = L @ old - reference
    z = NU * L.T @ (mask * omega)
    b = M * old - u
    g = b + z

    reference_iv = mv_iv(
        old_L, (old, old)
    )
    gbox, bbox, zbox = grad_iv(
        old, u, L, reference_iv, mask
    )
    rbox, _, _ = grad_iv(
        star, u, L, reference_iv, mask
    )

    residual_upper = norm_upper(rbox)

    if residual_upper > SOLVER_TOL:
        raise FloatingPointError(
            "Prespecified solver residual contract not met"
        )

    sqrt_k_lower = sqrt_checked(
        float(mask.sum()), False
    )

    # 决策使用固定容限，不使用实际更新后的误差或残差排序。
    numerator = float(up(
        norm_upper(gbox) + SOLVER_TOL
    ))
    joint = positive_div_upper(
        positive_div_upper(numerator, M),
        sqrt_k_lower,
    )

    sep_numerator = float(up(
        float(up(
            norm_upper(bbox) + norm_upper(zbox)
        ))
        + SOLVER_TOL
    ))
    separated = positive_div_upper(
        positive_div_upper(sep_numerator, M),
        sqrt_k_lower,
    )

    scores = {
        "joint_bound": joint,
        "raw_graph_drift": float(
            np.linalg.norm(L - old_L)
        ),
        "early_change": float(
            np.linalg.norm(u - old)
        ),
        "baseline_noise": float(
            np.mean(noise[mask])
        ),
        "omega_norm": float(
            np.linalg.norm(omega)
        ),
        "z_norm": float(
            np.linalg.norm(z)
        ),
        "gradient_norm": float(
            np.linalg.norm(g)
        ),
    }

    if not all(
        np.isfinite(v)
        for v in [
            joint, separated, residual_upper,
            *scores.values(),
        ]
    ):
        raise FloatingPointError(
            "Nonfinite audit quantity"
        )

    return {
        "old": np.maximum(old[mask], 0.0),
        "new": np.maximum(star[mask], 0.0),
        "early_only": np.maximum(u[mask], 0.0),
        "no_graph": np.maximum(u[mask] / M, 0.0),
        "scores": scores,
        "joint": joint,
        "separated": separated,
        "residual_upper": residual_upper,
        "mask": mask,
    }


patient_rows = []
comparison_rows = []
errors = []
all_bound_verified = True

for subject, items in sorted(by_subject.items()):
    print(
        f"\n{subject}: fitting SPESclin-only predictor",
        flush=True,
    )

    try:
        src = load_blocks(items, True)
        tgt = load_blocks(items, False)

        if not np.array_equal(
            src["channels"], tgt["channels"]
        ):
            raise ValueError(
                "Source/target channel mismatch"
            )

        if (
            len(set(src["pulse_id"]))
            != len(src["pulse_id"])
            or len(set(tgt["pulse_id"]))
            != len(tgt["pulse_id"])
        ):
            raise ValueError(
                "Duplicate pulse IDs; "
                "no implicit double counting"
            )

        train = []
        calibrate = []
        histories = {}

        for gid in sorted(set(src["group_id"])):
            ii = np.flatnonzero(
                src["group_id"] == gid
            )

            if len(ii) < 3:
                continue

            ii = np.array(sorted(
                ii,
                key=lambda i: (
                    src["run"][i],
                    float(src["onset_seconds"][i]),
                    src["pulse_id"][i],
                ),
            ))

            ntrain = min(
                len(ii) - 1,
                max(
                    2,
                    int(np.floor(0.70 * len(ii))),
                ),
            )
            a, c = ii[:ntrain], ii[ntrain:]

            mask = src["response_mask"][
                ii[0]
            ].astype(bool)

            if not np.all(
                src["response_mask"][ii] == mask
            ):
                raise ValueError(
                    "Task mask varies inside "
                    "a stimulus group"
                )

            train.extend(a.tolist())
            calibrate.extend(c.tolist())
            histories[gid] = (a, mask)

        train = np.array(train, dtype=int)
        calibrate = np.array(
            calibrate, dtype=int
        )

        if len(train) < 2 or len(calibrate) < 1:
            raise ValueError(
                "Insufficient source-only fit/calibration"
            )

        vals = src["late_v"][train]
        positive = vals[
            np.isfinite(vals) & (vals > 0)
        ]

        if not len(positive):
            raise ValueError(
                "No positive finite "
                "source-training scale"
            )

        scale = float(np.median(positive))

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Invalid source-only scale"
            )

        E = src["early_v"] / scale
        Y = src["late_v"] / scale
        n = E.shape[1]

        alpha = np.zeros(n)
        beta = np.zeros(n)

        for j in range(n):
            ok = train[
                np.isfinite(E[train, j])
                & np.isfinite(Y[train, j])
            ]

            if not len(ok):
                continue

            x, y = E[ok, j], Y[ok, j]
            mx = float(x.mean())
            my = float(y.mean())

            if len(ok) >= 2:
                alpha[j] = float(
                    np.mean((x - mx) * (y - my))
                    / (
                        np.mean((x - mx) ** 2)
                        + RIDGE
                    )
                )

            beta[j] = my - alpha[j] * mx

        cache = {}

        for gid, (a, mask) in histories.items():
            old = np.zeros(n)
            old[mask] = np.mean(
                Y[a][:, mask], axis=0
            )
            cache[gid] = (
                old,
                src["L"][a].mean(axis=0),
                mask,
            )

        calibration_bounds = []

        for i in calibrate:
            old, old_L, mask = cache[
                src["group_id"][i]
            ]
            result = native_update(
                old, old_L, src["L"][i],
                E[i],
                src["baseline_rms_v"][i] / scale,
                mask, alpha, beta,
            )
            calibration_bounds.append(
                result["joint"]
            )

        ceiling = float(np.quantile(
            calibration_bounds, 0.95
        ))

        if not np.isfinite(ceiling):
            raise ValueError(
                "Invalid source-calibration ceiling"
            )

        target_indices = [
            i
            for i, gid in enumerate(tgt["group_id"])
            if gid in eligible and gid in cache
        ]

        if not target_indices:
            raise ValueError(
                "No prespecified eligible target groups"
            )

        predictions = []
        ids = []
        gids = []

        for k, i in enumerate(target_indices):
            gid = tgt["group_id"][i]
            old, old_L, mask = cache[gid]

            if not np.array_equal(
                mask, tgt["response_mask"][i]
            ):
                raise ValueError(
                    "Source/target task mask mismatch"
                )

            result = native_update(
                old, old_L, tgt["L"][i],
                tgt["early_v"][i] / scale,
                tgt["baseline_rms_v"][i] / scale,
                mask, alpha, beta,
            )
            predictions.append(result)
            ids.append(str(tgt["pulse_id"][i]))
            gids.append(str(gid))

            if (k + 1) % 50 == 0:
                print(
                    f"  computed {k+1}/"
                    f"{len(target_indices)} "
                    "states and bounds",
                    flush=True,
                )

        N = len(predictions)
        K = int(math.ceil(BUDGET * N))

        scores = {
            key: np.array([
                p["scores"][key]
                for p in predictions
            ])
            for key in SCORES
        }

        selected = {
            key: order_top(value, ids, K)
            for key, value in scores.items()
        }

        admitted = (
            scores["joint_bound"] <= ceiling
        )
        refresh = ~admitted
        K_operating = int(refresh.sum())

        raw_operating = order_top(
            scores["raw_graph_drift"],
            ids, K_operating,
        )

        # 先保存选择，再解码目标条件的后期响应来计算损失。
        write_json(
            f"{subject}_DECISIONS_BEFORE_TARGET_LOSS.json",
            {
                "subject": subject,
                "source_scale_v": scale,
                "source_ceiling_normalized": ceiling,
                "source_training_pulses": int(
                    len(train)
                ),
                "source_calibration_pulses": int(
                    len(calibrate)
                ),
                "pulse_ids": ids,
                "fixed_budget_updates": K,
                "fixed_budget_selections": {
                    key: list(np.array(ids)[v])
                    for key, v in selected.items()
                },
                "ceiling_refusals_to_refresh": list(
                    np.array(ids)[refresh]
                ),
                "raw_drift_same_operating_budget": list(
                    np.array(ids)[raw_operating]
                ),
                "target_late_response_values_decoded_for_loss": False,
            },
        )

        print(
            f"{subject}: decisions frozen; "
            "now evaluating held-out SPESprop responses",
            flush=True,
        )

        late_cache = {}
        losses = {
            key: []
            for key in [
                "old", "new", "early_only", "no_graph"
            ]
        }
        delta = []
        interval_verified = []
        sep_verified = []
        trial_rows = []

        for j, i in enumerate(target_indices):
            path, local_i = tgt["origin"][i]

            if path not in late_cache:
                with np.load(
                    path, allow_pickle=False
                ) as z:
                    late_cache[path] = z["late_v"]

            p = predictions[j]
            y = (
                late_cache[path][
                    local_i, p["mask"]
                ]
                / scale
            )

            if not np.isfinite(y).all():
                raise ValueError(
                    "Nonfinite held-out response"
                )

            for method in losses:
                losses[method].append(float(
                    np.mean(
                        np.abs(p[method] - y)
                    )
                ))

            displacement = abs(
                losses["new"][-1]
                - losses["old"][-1]
            )
            upper_delta = loss_displacement_upper(
                p["new"], p["old"], y
            )

            verified = (
                upper_delta <= p["joint"]
            )
            verified_sep = (
                upper_delta <= p["separated"]
            )

            interval_verified.append(verified)
            sep_verified.append(verified_sep)
            delta.append(displacement)

            trial_rows.append({
                "subject": subject,
                "pulse_id": ids[j],
                "group_id": gids[j],
                "old_MAE_normalized": losses["old"][-1],
                "full_update_MAE_normalized": losses["new"][-1],
                "loss_displacement_normalized": displacement,
                "loss_displacement_interval_upper": upper_delta,
                "joint_bound_normalized": p["joint"],
                "separated_bound_normalized": p["separated"],
                "solver_residual_norm_upper": p["residual_upper"],
                "joint_interval_check_pass": bool(verified),
                "separated_interval_check_pass": bool(verified_sep),
                "admitted_by_source_ceiling": bool(admitted[j]),
                **{
                    key: float(scores[key][j])
                    for key in SCORES
                    if key != "joint_bound"
                },
            })

        write_csv(
            f"{subject}_trial_audit.csv",
            trial_rows,
        )

        losses = {
            key: np.array(value)
            for key, value in losses.items()
        }
        factor = scale * 1e6

        fixed = {
            key: np.where(
                chosen,
                losses["new"],
                losses["old"],
            )
            for key, chosen in selected.items()
        }

        random_loss = (
            (1 - K / N) * losses["old"]
            + (K / N) * losses["new"]
        )

        policies = {
            **fixed,
            "random_expectation": random_loss,
            "always_reuse": losses["old"],
            "always_update": losses["new"],
            "source_early_only": losses["early_only"],
            "no_graph_current": losses["no_graph"],
            "ceiling_policy": np.where(
                refresh,
                losses["new"],
                losses["old"],
            ),
            "raw_same_ceiling_budget": np.where(
                raw_operating,
                losses["new"],
                losses["old"],
            ),
        }

        subject_comparisons = []

        for method, value in policies.items():
            subject_comparisons.append({
                "subject": subject,
                "method": method,
                "MAE_uV_equivalent": float(
                    value.mean() * factor
                ),
                "MAE_normalized": float(
                    value.mean()
                ),
                "n_pulses": N,
            })

        d = np.array(delta)
        positive_delta = d > 0
        ratio = (
            scores["joint_bound"][positive_delta]
            / d[positive_delta]
        )

        verified_all = bool(
            all(interval_verified)
            and all(sep_verified)
        )
        all_bound_verified = (
            all_bound_verified and verified_all
        )

        difference = float(
            (
                fixed["joint_bound"]
                - fixed["raw_graph_drift"]
            ).mean()
            * factor
        )

        row = {
            "subject": subject,
            "eligible_groups_evaluated": len(set(gids)),
            "target_pulses": N,
            "fixed_budget_updates": K,
            "source_scale_uV": scale * 1e6,
            "joint_policy_MAE_uV": float(
                fixed["joint_bound"].mean()
                * factor
            ),
            "raw_drift_policy_MAE_uV": float(
                fixed["raw_graph_drift"].mean()
                * factor
            ),
            "primary_joint_minus_raw_MAE_uV": difference,
            "complete_gradient_policy_MAE_uV": float(
                fixed["gradient_norm"].mean()
                * factor
            ),
            "joint_and_gradient_same_fixed_budget_selection": bool(
                np.array_equal(
                    selected["joint_bound"],
                    selected["gradient_norm"],
                )
            ),
            "source_ceiling_normalized": ceiling,
            "certified_by_width_ceiling": int(
                admitted.sum()
            ),
            "refused_by_width_ceiling": K_operating,
            "fixed_budget_reused_but_width_refused": int(
                (
                    ~selected["joint_bound"]
                    & refresh
                ).sum()
            ),
            "joint_bound_interval_checks_passed": int(
                sum(interval_verified)
            ),
            "separated_bound_interval_checks_passed": int(
                sum(sep_verified)
            ),
            "observed_point_joint_bound_exceedances": int(
                (
                    d > scores["joint_bound"]
                ).sum()
            ),
            "median_joint_width_uV_equivalent": float(
                np.median(scores["joint_bound"])
                * factor
            ),
            "median_positive_row_joint_bound_over_displacement": (
                float(np.median(ratio))
                if len(ratio) else None
            ),
            "zero_float_displacement_rows": int(
                (d == 0).sum()
            ),
            "ceiling_policy_minus_same_budget_raw_MAE_uV": float(
                (
                    policies["ceiling_policy"]
                    - policies["raw_same_ceiling_budget"]
                ).mean()
                * factor
            ),
            "all_interval_checks_passed": verified_all,
        }

        patient_rows.append(row)
        comparison_rows.extend(
            subject_comparisons
        )

        write_csv(
            "patient_results.csv",
            patient_rows,
        )
        write_csv(
            "all_method_comparisons.csv",
            comparison_rows,
        )

        print(
            json.dumps(
                row, ensure_ascii=False,
                allow_nan=False,
            ),
            flush=True,
        )

    except Exception as exc:
        error = {
            "subject": subject,
            "error": (
                f"{type(exc).__name__}: {exc}"
            ),
        }
        errors.append(error)

        print(
            json.dumps(
                error, ensure_ascii=False
            ),
            flush=True,
        )
        write_json("errors.json", errors)

effects = np.array([
    r["primary_joint_minus_raw_MAE_uV"]
    for r in patient_rows
])

bootstrap = None

if len(effects) >= 3:
    rng = np.random.default_rng(20261026)
    samples = effects[
        rng.integers(
            0, len(effects),
            size=(5000, len(effects)),
        )
    ].mean(axis=1)

    bootstrap = [
        float(v)
        for v in np.quantile(
            samples, [0.025, 0.975]
        )
    ]

macro = []

for method in sorted({
    r["method"] for r in comparison_rows
}):
    values = [
        r["MAE_uV_equivalent"]
        for r in comparison_rows
        if r["method"] == method
    ]
    macro.append({
        "method": method,
        "patient_macro_MAE_uV_equivalent": float(
            np.mean(values)
        ),
        "n_patients": len(values),
    })

write_csv(
    "patient_macro_methods.csv",
    macro,
)

complete = (
    not errors
    and len(patient_rows) == len(by_subject)
    and len(patient_rows) > 0
)

status = (
    "ANALYSIS_INCOMPLETE_WITH_ERRORS"
    if not complete
    else "NUMERICAL_BOUND_AUDIT_UNRESOLVED"
    if not all_bound_verified
    else "EXPLORATORY_EVALUATION_COMPLETE"
)

summary = {
    "status": status,
    "output_directory": str(OUT),
    "patients_planned": len(by_subject),
    "patients_evaluated": len(patient_rows),
    "errors": errors,
    "total_evaluated_target_pulses": sum(
        r["target_pulses"] for r in patient_rows
    ),
    "primary": {
        "contrast": (
            "joint-bound minus raw-drift same-20%-budget "
            "patient-macro MAE; negative favors joint"
        ),
        "mean_difference_uV_equivalent": (
            float(effects.mean())
            if len(effects) else None
        ),
        "descriptive_patient_bootstrap_95_interval": bootstrap,
        "patients_favoring_joint": int(
            (effects < 0).sum()
        ),
        "patients_favoring_raw": int(
            (effects > 0).sum()
        ),
        "ties": int((effects == 0).sum()),
        "leave_one_patient_out_mean_effects": (
            [
                float(
                    np.delete(effects, i).mean()
                )
                for i in range(len(effects))
            ]
            if len(effects) > 1 else []
        ),
    },
    "all_evaluated_numerical_bound_checks_passed": (
        bool(all_bound_verified)
        if patient_rows else None
    ),
    "joint_gradient_identical_selection_patients": sum(
        r[
            "joint_and_gradient_same_fixed_budget_selection"
        ]
        for r in patient_rows
    ),
    "interpretation": (
        "New exploratory real physiological response experiment, "
        "not original submission evidence."
    ),
    "bound_scope": (
        "Declared quadratic adapter, identity transport, "
        "fixed response-mask geometry, finite solver."
    ),
    "nonclaims": (
        "No clinical efficacy, uncertain transport, "
        "nonlinear posterior, physiological predictive coverage "
        "or wall-clock speedup."
    ),
}

write_json("SUMMARY.json", summary)
write_json("STATUS.json", {
    "status": status,
})

print(
    "\nSUMMARY\n"
    + json.dumps(
        summary, ensure_ascii=False,
        indent=2, allow_nan=False,
    )
)
print(
    "\nPATIENT-MACRO METHODS\n"
    + json.dumps(
        macro, ensure_ascii=False,
        indent=2,
    )
)
print("\nOUTPUT:", OUT)
