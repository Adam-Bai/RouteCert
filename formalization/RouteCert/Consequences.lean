import RouteCert.Certificate
import RouteCert.Radius
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace RouteCert
open scoped BigOperators

/-- The metric step of the graph-layer recurrence (main Eq. 14 / S32).
The preactivation equality supplies a graph-transport defect and a
propagated state error. Soft transport retains an activation residual. -/
theorem layer_transport_response {E F : Type*}
    [NormedAddCommGroup E] [NormedAddCommGroup F]
    (act : E → E) (oldAct : F → F) (P : F → E)
    (x : E) (y : F) (propagated route : E) {κ A B : ℝ}
    (hκ : 0 ≤ κ) (hlip : ‖act x - act (P y)‖ ≤ κ * ‖x - P y‖)
    (hsplit : x - P y = propagated + route)
    (hA : ‖propagated‖ ≤ A) (hB : ‖route‖ ≤ B) :
    ‖act x - P (oldAct y)‖ ≤ κ * A + κ * B + ‖act (P y) - P (oldAct y)‖ := by
  have he : act x - P (oldAct y) =
      (act x - act (P y)) + (act (P y) - P (oldAct y)) := by abel
  rw [he]
  have hpre : ‖x - P y‖ ≤ A + B := by
    rw [hsplit]
    exact (norm_add_le _ _).trans (add_le_add hA hB)
  calc
    _ ≤ ‖act x - act (P y)‖ + ‖act (P y) - P (oldAct y)‖ := norm_add_le _ _
    _ ≤ κ * (A + B) + ‖act (P y) - P (oldAct y)‖ :=
      add_le_add_right (hlip.trans (mul_le_mul_of_nonneg_left hpre hκ)) _
    _ = _ := by ring

/-- Algebraic telescoping for S61; no error-product terms are omitted. -/
theorem operator_defect_expansion {R : Type*} [Ring R]
    (Lp Lm P Ep Em Et : R) :
    ((Lp + Ep) * (P + Et) - (P + Et) * (Lm + Em)) - (Lp * P - P * Lm) =
      Lp * Et + Ep * P + Ep * Et - P * Em - Et * Lm - Et * Em := by
  noncomm_ring

/-- A positive, separated empirical gap yields an admissible population gap
as soon as the pair of eigenvalue error endpoints have been justified. -/
theorem population_gap_from_endpoints {lam1 lam2 e₁ e₂ ε : ℝ}
    (h₁ : |e₁ - lam1| ≤ ε) (h₂ : |e₂ - lam2| ≤ ε)
    (he : 4 * ε < e₁ - e₂) :
    e₁ - e₂ - 2 * ε ≤ lam1 - lam2 ∧ 2 * ε < lam1 - lam2 := by
  have hu := (abs_le.mp h₁).2
  have hl := (abs_le.mp h₂).1
  constructor <;> linarith

theorem calibration_quantile_transfer {F empirical α ε : ℝ}
    (hCDF : |empirical - F| ≤ ε) (hQ : 1 - α + ε ≤ empirical) :
    1 - α ≤ F := by
  linarith only [(abs_le.mp hCDF).2, hQ]

/-- For two valid branches widening the budget cannot narrow the bound. -/
theorem widened_branches_mono {s j s' j' : ℝ} (hs : s ≤ s') (hj : j ≤ j') :
    min s j ≤ min s' j' := le_min ((min_le_left _ _).trans hs) ((min_le_right _ _).trans hj)

theorem removed_branch_cannot_narrow (s j : ℝ) :
    min s j ≤ s ∧ min s j ≤ j := ⟨min_le_left _ _, min_le_right _ _⟩

theorem no_branch_refuses (ceiling : ℝ) :
    decide true none none ceiling = .refuseContract := by
  simp [decide, branchMinimum]

/-- For the independent zero-failure probability, the proposed endpoint
solves the exact inversion equation. -/
theorem zero_failure_endpoint {α : ℝ} (hα : 0 < α) {n : ℕ} (hn : n ≠ 0) :
    (1 - (1 - α ^ (1 / (n : ℝ)))) ^ n = α := by
  rw [show 1 - (1 - α ^ (1 / (n : ℝ))) = α ^ (1 / (n : ℝ)) by ring,
    ← Real.rpow_natCast, ← Real.rpow_mul hα.le]
  rw [one_div, inv_mul_cancel₀ (by exact_mod_cast hn : (n : ℝ) ≠ 0), Real.rpow_one]

end RouteCert
