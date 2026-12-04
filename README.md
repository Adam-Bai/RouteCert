# RouteCert

[![Lean verification](https://github.com/Adam-Bai/RouteCert/actions/workflows/lean.yml/badge.svg?branch=main)](https://github.com/Adam-Bai/RouteCert/actions/workflows/lean.yml) [![Python verification](https://github.com/Adam-Bai/RouteCert/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/Adam-Bai/RouteCert/actions/workflows/python.yml)

**Can Confidence Outlive Its Evidence? RouteCert for Evolving Graphs**

**AAAI 2027 (AAAI-27)** | Learning theory, evolving graphs, reliability certification, and machine-checked mathematics

Ke Du\*, Boyang Bai\*, Yuzhe Hou, Jiaxing Yan, Weigiang Ni, Di Wu (corresponding), Youyi Song (corresponding)

\* Equal contribution. Author order follows the accepted manuscript. Publication metadata and a persistent paper link will be added when available.

## 1. Research motivation

Dynamic graph models routinely reuse historical hidden states, messages, or retrieved memories after the relational mechanism has changed. Confidence alone cannot tell us whether that evidence still supports the current computation.

**Can a model remain confident after the evidence supporting that confidence has become incompatible with the current mechanism?** RouteCert investigates this question by auditing the relational consequences of the historical state actually reused by inference.

RouteCert is not another forecasting architecture or a generic graph-drift score. It is a mechanism-relative, certify-or-refuse framework that asks whether historical evidence is still compatible with the current task, and bounds the change in a declared downstream loss when the discrepancy is reconciled.

## 2. Mathematical framework

Let $L_-$ and $L_+$ be the previous and current relational operators, $P$ a semantically justified transport between entity spaces, and $\mu_-$ the reused historical state.

$$
D(P)=L_+P-PL_-
$$

$$
\Omega(P)=D(P)\mu_-,\qquad z(P)=\nu L_+^*\Pi\Omega(P).
$$

The complete forcing is $g(P)=b(P)+z(P)$, where $b(P)$ is the base-objective gradient at the transported reference. The framework separates structural discrepancy, state realization, task visibility, and posterior response.

```text
Admit --> Transport --> Compare --> Project --> Calibrate
              P           D, Omega       z          g, certificate
                                                       |
                                            Certified or Refused
```

Under the declared pathwise response conditions,

$$
\frac{\|g(P)\|}{M(P)}\leq\|\mu^*(P)-\bar\mu(P)\|\leq\frac{\|g(P)\|}{m(P)}.
$$

With independently valid transport and response budgets, the uniform loss-displacement certificate takes the form

$$
C_{h,\delta}=\frac{L_\ell L_{r,h}}{m}\min_{j\in\mathcal B}A_j.
$$

Missing contracts, unverified endpoints, or excessive width lead to refusal rather than an unsupported reliability claim.

### Main theoretical contributions

- Canonical first-order task quotient and identification of task-visible route forcing.
- Matched-system impossibility results: task-blind drift and defect summaries cannot identify posterior or loss displacement.
- Correspondence ambiguity and two-point minimax lower bounds.
- Pathwise posterior-response bounds and cancellation-aware certification.
- Exact support-function transport radius and a certified Hilbert--Schmidt envelope under channel-separable geometry.
- Rectangular message-passing transport, multistep cocycle, and fail-closed uncertainty accounting.

## 3. Lean 4 formalization

The repository includes a dedicated [Lean project](formalization/) for mathematical verification of selected RouteCert results, supporting lemmas, and rebuttal-related consequences. The project uses **Lean 4.19.0** and **mathlib v4.19.0**.

| Module | Theorem declarations | Mathematical scope |
|---|---:|---|
| [Routes](formalization/RouteCert/Routes.lean) | 10 | Typed defects, covariance, multistep cocycle, task-action equivalence |
| [Certificate](formalization/RouteCert/Certificate.lean) | 11 | Posterior bounds, branch budgets, decision soundness, solver residuals |
| [Matched](formalization/RouteCert/Matched.lean) | 6 | Explicit matched constructions and minimax loss separation |
| [Response](formalization/RouteCert/Response.lean) | 1 | Pathwise response from scalar derivative interfaces |
| [Radius](formalization/RouteCert/Radius.lean) | 7 | Exact radii, support duality and coordinate HS bounds |
| [FiniteProbability](formalization/RouteCert/FiniteProbability.lean) | 11 | Finite-observation two-point bounds and probability accounting |
| [Consequences](formalization/RouteCert/Consequences.lean) | 8 | Propagation, perturbation, budget monotonicity and zero-failure inversion |
| [Adapters](formalization/RouteCert/Adapters.lean) | 9 | Quadratic and quartic curvature, explicit counterexamples |
| **Total** | **63** | **Eight modules** |

The archived [verification log](formalization/verification.log) records a successful build and an axiom-dependency audit of 12 selected theorems. The audited dependencies are the standard `propext`, `Classical.choice`, and `Quot.sound`; no `sorryAx` is reported in those results.

```bash
cd formalization
elan toolchain install leanprover/lean4:v4.19.0
lake exe cache get
bash verify.sh
```

The root module [RouteCert.lean](formalization/RouteCert.lean) imports the proof modules and runs the selected axiom audit. The [proof notes](formalization/PROOF_NOTES.txt) map manuscript and supplementary statements to their mathematical derivations and formal counterparts. They also preserve earlier development status; use the successful verification log for the later recorded build result.

**Scope:** this is a substantial partial formalization, not an end-to-end mechanization of every theorem, external analytic lemma, numerical rounding bound, Python implementation, or empirical claim. General-space total variation arguments, full DKW/beta-mixing coupling, IFT and spectral projection results, and some norm-instance connections remain outside the complete mechanized chain. A fresh build is the appropriate independent verification.

## 4. Experimental evidence and reviewer-response investigations

The repository preserves original experiment implementations, negative results, frozen outputs, and claim-specific reproduction commands. Historical script names are retained to support research provenance.

| Evidence | Main result / purpose |
|---|---|
| Controlled theory suites (E1--E9) | Transport, perturbation, posterior response, task quotient, and multistep evolution |
| E10 reviewer falsification | Matched task-null/task-visible systems; 4,200 controlled records |
| E11 robust transport | 24,000 records; 80 nominal-point violations versus zero observed robust-set violations |
| METR-LA operational audit | 480 validation episodes; zero observed bound violations in the exposed mechanism |
| PEMS-BAY rectangular audit | 5,841 records across artificial sensor-retention interventions |
| Certified-radius audit | 96 controlled systems; closed-form HS envelope and numerical upper-bound checks |
| Reviewer closure | Width, curvature, refusal, refresh-policy and finite-sample contract diagnostics |
| PEMS-BAY natural lockbox | Future-error feature complementarity; not a full certificate or confirmed selective-risk improvement |
| EEG, finance, TGB | Boundary and negative evidence, not universal utility claims |

In the controlled E10-A matched-system experiment, raw drift, defect norm, and realized-defect norm have task-pair accuracy 0.5, whereas the task-visible forcing and complete gradient reach 1.0. These are controlled mechanism results, not natural benchmark accuracy claims.

For METR-LA, the reported **92.2% median episode-wise relative width reduction** compares joint and separated widths on the same episodes. It is not the ratio of their separately computed medians. The retrospective q95 threshold in the reviewer-closure diagnostics is descriptive rather than preregistered.

See [CLAIM_TO_COMMAND.md](CLAIM_TO_COMMAND.md), [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md), the [reviewer-closure implementation](implementation/216_run_routecert_reviewer_closure_v1.py), and [formalization proof notes](formalization/PROOF_NOTES.txt). The notes also reference later rebuttal materials that are not all present at their original paths in this checkout.

## 5. Reproduce the research

### Setup

```bash
git clone https://github.com/Adam-Bai/RouteCert.git
cd RouteCert
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-routecert.txt
```

### Syntax and smoke tests

The [GitHub Actions verification workflows](https://github.com/Adam-Bai/RouteCert/actions) run on pushes and pull requests to `main`, and can be dispatched manually. Lean CI builds the pinned proof project and checks the selected axiom dependencies with `verify.sh`. Python CI checks research entry points, compiles Python sources, and runs the three controlled suites with eight replicates each; it requires every resulting `summary.json` to report `passed: true`, not merely a successful process exit. CI archives the generated controlled-suite outputs and Lean log. These checks do not rerun the full protected natural-data experiments or certify the Python implementation in Lean.

```bash
python reproduce.py verify
python reproduce.py list
python reproduce.py smoke
```

`verify` checks the declared experiment entry points and Python syntax; archived file hashes are not enforced against the evolving repository. `smoke` runs compact controlled theorem, necessity, and robust-transport suites. Neither command substitutes for a full natural-data replication or Lean verification.

### Research entry points

```bash
python reproduce.py theorem-suite -- --help
python reproduce.py necessity-falsification -- --help
python reproduce.py robust-transport -- --help
python reproduce.py operational-audit -- --help
python reproduce.py rectangular-transport -- --help
python reproduce.py certified-radius -- --help
python reproduce.py reviewer-closure -- --help
python reproduce.py pems-bay-risk-replay -- --help
```

Follow [QUICKSTART.md](QUICKSTART.md) for concrete experiment commands and [DATASETS.md](DATASETS.md) for required upstream data, split protocols, and licenses. Some experiments require independently acquired data and regenerated artifacts.

## 6. Repository organization

```text
RouteCert/
|-- reproduce.py           # Stable claim-oriented entry point
|-- experiments/           # 23 packaged experiment entry points
|-- implementation/        # 237 files preserving research provenance
|-- evidence/              # 159 files of compact evidence and frozen outputs
|-- formalization/         # Lean sources, pinned dependencies, and build logs
|-- contracts/              # Finite-sample contract template
|-- environment/           # Recorded software and hardware environment
|-- CLAIM_TO_COMMAND.md    # Claim-to-evidence mapping
|-- EVIDENCE_INDEX.md      # Frozen evidence inventory
|-- FILE_MANIFEST.json     # Historical package inventory
`-- DATASETS.md            # Acquisition and redistribution boundaries
```

Counts for the experiment package refer to the original 441-entry manifest; the later Lean project is separate from that original inventory. The manifest preserves historical package records and is not a live checksum requirement for the current repository.

## 7. Scientific scope and reproducibility boundaries

- RouteCert certifies a contract-conditional loss displacement, not prediction correctness, absolute future loss, or action utility.
- Zero observed violations are not a distribution-free population guarantee.
- METR-LA certificate diagnostics concern exposed development/validation mechanisms. PEMS-BAY rectangular transport is a controlled intervention on real graph data, not observed natural sensor birth/death.
- Natural PEMS-BAY evidence concerns frozen risk-feature complementarity, not full end-to-end certification or a guaranteed forecasting improvement.
- Missing finite-sample mixing contracts remain explicit refusals. Protected outcomes must not be reopened to tune a threshold or endpoint.
- Raw third-party traffic, EEG, finance, and TGB data are not redistributed.

## 8. Citation

Please cite the accepted paper when referring to the method. The following is provisional bibliographic metadata, to be updated once the proceedings record is available.

```bibtex
@inproceedings{du2027routecert,
  title     = {Can Confidence Outlive Its Evidence? {RouteCert} for Evolving Graphs},
  author    = {Du, Ke and Bai, Boyang and Hou, Yuzhe and Yan, Jiaxing
               and Ni, Weigiang and Wu, Di and Song, Youyi},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted; Ke Du and Boyang Bai contributed equally}
}
```

## 9. Publication status

Accepted at AAAI 2027. The final proceedings link and definitive citation will be added when published.

## 10. License and data use

**Public repository visibility is not an open-source license.** The inherited [review-only license](LICENSE_REVIEW_ONLY.txt) remains in place until a public release license is agreed by the relevant rights holders. No additional reuse or redistribution permission is granted by this README. Third-party assets remain subject to their upstream terms.

