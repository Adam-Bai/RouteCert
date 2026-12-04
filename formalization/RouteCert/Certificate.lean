import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-! Deterministic response and certificate composition, including the
    fixed-reference finite-solver extension used in the rebuttal.
    The analytic construction of the segment-average operator is separate. -/

noncomputable section
namespace RouteCert
open scoped InnerProductSpace

variable {E Y : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup Y]

theorem coercivity_to_norm (d g : E) {m : ℝ}
    (h : m * ‖d‖ ^ 2 ≤ ⟪d, g⟫_ℝ) : m * ‖d‖ ≤ ‖g‖ := by
  by_cases hd : ‖d‖ = 0
  · simp [hd, norm_nonneg]
  · have hd' : 0 < ‖d‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hd)
    have hu := h.trans (real_inner_le_norm d g)
    apply le_of_mul_le_mul_right _ hd'
    nlinarith only [hu]

/-- Main Thm. 6 / S8, from the matrix-vector identity for the averaged Hessian,
    its coercivity and its norm bound. -/
theorem posterior_displacement (ref opt g : E) (H : E →ₗ[ℝ] E)
    {m M : ℝ} (hm : 0 < m) (hM : 0 < M)
    (heq : g = H (ref - opt))
    (hlo : ∀ d : E, m * ‖d‖ ^ 2 ≤ ⟪d, H d⟫_ℝ)
    (hhi : ∀ d : E, ‖H d‖ ≤ M * ‖d‖) :
    ‖g‖ / M ≤ ‖opt - ref‖ ∧ ‖opt - ref‖ ≤ ‖g‖ / m := by
  rw [norm_sub_rev opt ref]
  refine ⟨(div_le_iff₀ hM).2 ?_, (le_div_iff₀ hm).2 ?_⟩
  · simpa [heq, mul_comm] using hhi (ref - opt)
  · simpa [heq, mul_comm] using coercivity_to_norm (ref - opt) (H (ref - opt)) (hlo _)

theorem cancellation_implies_no_displacement (ref opt b z : E)
    {m : ℝ} (hm : 0 < m) (h : ‖opt - ref‖ ≤ ‖b + z‖ / m) (hc : b = -z) :
    opt = ref := by
  rw [hc, neg_add_cancel, norm_zero, zero_div, norm_le_zero_iff] at h
  exact sub_eq_zero.mp h

def lossDisplacement (r : E → Y) (loss : Y → ℝ) (ref opt : E) : ℝ :=
  |loss (r opt) - loss (r ref)|

theorem loss_displacement_bound (r : E → Y) (loss : Y → ℝ)
    (ref opt g : E) {m Lr Ll B : ℝ}
    (hm : 0 < m) (hLr : 0 ≤ Lr) (hLl : 0 ≤ Ll)
    (hposterior : ‖opt - ref‖ ≤ ‖g‖ / m) (hg : ‖g‖ ≤ B)
    (hr : ‖r opt - r ref‖ ≤ Lr * ‖opt - ref‖)
    (hloss : lossDisplacement r loss ref opt ≤ Ll * ‖r opt - r ref‖) :
    lossDisplacement r loss ref opt ≤ (Ll * Lr / m) * B := by
  calc
    _ ≤ Ll * ‖r opt - r ref‖ := hloss
    _ ≤ Ll * (Lr * ‖opt - ref‖) := mul_le_mul_of_nonneg_left hr hLl
    _ ≤ Ll * (Lr * (B / m)) := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left
        (hposterior.trans (div_le_div_of_nonneg_right hg hm.le)) hLr) hLl
    _ = _ := by ring

theorem separated_gradient_budget (b z z₀ zhat : E) {B ε ρ : ℝ}
    (hb : ‖b‖ ≤ B) (he : ‖zhat - z₀‖ ≤ ε) (hu : ‖z - z₀‖ ≤ ρ) :
    ‖b + z‖ ≤ B + ‖zhat‖ + ε + ρ := by
  have h₁ := norm_add_le zhat (z₀ - zhat)
  rw [show zhat + (z₀ - zhat) = z₀ by abel, norm_sub_rev z₀ zhat] at h₁
  have h₂ := norm_add_le z₀ (z - z₀)
  rw [show z₀ + (z - z₀) = z by abel] at h₂
  linarith [norm_add_le b z]

theorem joint_gradient_budget (g g₀ ghat : E) {ε ρ : ℝ}
    (he : ‖ghat - g₀‖ ≤ ε) (hu : ‖g - g₀‖ ≤ ρ) :
    ‖g‖ ≤ ‖ghat‖ + ε + ρ := by
  simpa using separated_gradient_budget (0 : E) g g₀ ghat
    (B := 0) (by simp) he hu

def branchMinimum : Option ℝ → Option ℝ → Option ℝ
  | none, u => u
  | some x, none => some x
  | some x, some y => some (min x y)

theorem branch_minimum_valid (a b : Option ℝ) {d c : ℝ}
    (ha : ∀ x, a = some x → d ≤ x) (hb : ∀ x, b = some x → d ≤ x)
    (hc : branchMinimum a b = some c) : d ≤ c := by
  cases a with
  | none => exact hb c hc
  | some x =>
    cases b with
    | none => exact ha c hc
    | some y =>
      have he : min x y = c := Option.some.inj hc
      rw [← he]
      exact le_min (ha x rfl) (hb y rfl)

inductive Decision where
  | refuseContract
  | refuseWidth
  | certify (bound : ℝ)

noncomputable def decide (contract : Bool) (a b : Option ℝ) (ceiling : ℝ) :
    Decision := by
  classical
  exact if contract then
    match branchMinimum a b with
    | none => .refuseContract
    | some c => if c ≤ ceiling then .certify c else .refuseWidth
  else .refuseContract

theorem decide_sound (contract : Bool) (a b : Option ℝ) {ceiling d c : ℝ}
    (ha : ∀ x, a = some x → d ≤ x) (hb : ∀ x, b = some x → d ≤ x)
    (h : decide contract a b ceiling = .certify c) : d ≤ c ∧ c ≤ ceiling := by
  classical
  cases contract with
  | false => simp [decide] at h
  | true =>
    cases hc : branchMinimum a b with
    | none => simp [decide, hc] at h
    | some x =>
      by_cases hw : x ≤ ceiling
      · have e : x = c := by simpa [decide, hc, hw] using h
        subst c
        exact ⟨branch_minimum_valid a b ha hb hc, hw⟩
      · simp [decide, hc, hw] at h

theorem deterministic_certificate (r : E → Y) (loss : Y → ℝ)
    (ref opt b z z₀ zhat g₀ ghat : E) {m Lr Ll B εz ρz εg ρg : ℝ}
    (hm : 0 < m) (hLr : 0 ≤ Lr) (hLl : 0 ≤ Ll)
    (hposterior : ‖opt - ref‖ ≤ ‖b + z‖ / m)
    (hr : ‖r opt - r ref‖ ≤ Lr * ‖opt - ref‖)
    (hloss : lossDisplacement r loss ref opt ≤ Ll * ‖r opt - r ref‖)
    (hb : ‖b‖ ≤ B) (hez : ‖zhat - z₀‖ ≤ εz) (hρz : ‖z - z₀‖ ≤ ρz)
    (heg : ‖ghat - g₀‖ ≤ εg) (hρg : ‖(b + z) - g₀‖ ≤ ρg) :
    lossDisplacement r loss ref opt ≤ min
      ((Ll * Lr / m) * (B + ‖zhat‖ + εz + ρz))
      ((Ll * Lr / m) * (‖ghat‖ + εg + ρg)) := by
  exact le_min
    (loss_displacement_bound r loss ref opt (b + z) hm hLr hLl hposterior
      (separated_gradient_budget b z z₀ zhat hb hez hρz) hr hloss)
    (loss_displacement_bound r loss ref opt (b + z) hm hLr hLl hposterior
      (joint_gradient_budget (b + z) g₀ ghat heg hρg) hr hloss)

/-- Global gradient coercivity gives a distance-to-stationarity bound, for
    both the actual cached reference and an approximate update. -/
theorem distance_from_residual (G : E → E) (x opt : E)
    {m : ℝ} (hm : 0 < m) (hopt : G opt = 0)
    (hmono : ∀ u v, m * ‖u - v‖ ^ 2 ≤ ⟪u - v, G u - G v⟫_ℝ) :
    ‖x - opt‖ ≤ ‖G x‖ / m := by
  have h := hmono x opt
  rw [hopt, sub_zero] at h
  rw [le_div_iff₀ hm, mul_comm]
  exact coercivity_to_norm (x - opt) (G x) h

/-- Rebuttal extension: one common nominal reference; solver residual is
    charged separately from the reference gradient. -/
theorem fixed_reference_finite_solver (G : E → E) (ref opt approx : E)
    {m A τ : ℝ} (hm : 0 < m) (hopt : G opt = 0)
    (hmono : ∀ u v, m * ‖u - v‖ ^ 2 ≤ ⟪u - v, G u - G v⟫_ℝ)
    (hA : ‖G ref‖ ≤ A) (hτ : ‖G approx‖ ≤ τ) :
    ‖approx - ref‖ ≤ (A + τ) / m := by
  have h := norm_add_le (approx - opt) (opt - ref)
  rw [sub_add_sub_cancel] at h
  calc
    _ ≤ ‖approx - opt‖ + ‖opt - ref‖ := h
    _ = ‖approx - opt‖ + ‖ref - opt‖ := by rw [norm_sub_rev opt ref]
    _ ≤ τ / m + A / m := add_le_add
      ((distance_from_residual G approx opt hm hopt hmono).trans
        (div_le_div_of_nonneg_right hτ hm.le))
      ((distance_from_residual G ref opt hm hopt hmono).trans
        (div_le_div_of_nonneg_right hA hm.le))
    _ = _ := by ring

end RouteCert
