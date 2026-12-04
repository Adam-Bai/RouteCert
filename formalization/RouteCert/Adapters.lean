import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic

/-! Curvature and counterexamples. Coordinate level statements do not assert
clinical outcomes or that an arbitrary deployed model has this objective. -/

noncomputable section
namespace RouteCert
open scoped BigOperators

def quadratic (m g ref c x : ℝ) : ℝ :=
  c + g * (x - ref) + m / 2 * (x - ref)^2

theorem quadratic_first_derivative (m g ref c x : ℝ) :
    HasDerivAt (quadratic m g ref c) (g + m * (x - ref)) x := by
  have h := (hasDerivAt_id x).sub_const ref
  have h' := ((hasDerivAt_const x c).add (h.const_mul g)).add
    ((h.pow 2).const_mul (m / 2))
  convert h' using 1 <;> simp [quadratic, id] <;> ring

theorem quadratic_hessian_at_every_state (m g ref x : ℝ) :
    HasDerivAt (fun t => g + m * (t - ref)) m x := by
  convert (hasDerivAt_const x g).add (((hasDerivAt_id x).sub_const ref).const_mul m)
    using 1 <;> simp [id]

theorem quadratic_unique_min (m g ref c : ℝ) (hm : 0 < m) :
    ∀ x, quadratic m g ref c (ref - g / m) ≤ quadratic m g ref c x ∧
      (quadratic m g ref c (ref - g / m) = quadratic m g ref c x ↔ x = ref - g / m) := by
  intro x
  have eq : quadratic m g ref c x - quadratic m g ref c (ref - g / m) =
      m / 2 * (x - (ref - g / m)) ^ 2 := by
    unfold quadratic
    field_simp [hm.ne']
    ring
  have hn := mul_nonneg (by positivity : 0 ≤ m / 2) (sq_nonneg (x - (ref - g / m)))
  constructor
  · linarith only [eq, hn]
  · constructor
    · intro he
      rw [he, sub_self, eq_comm, mul_eq_zero] at eq
      rcases eq with hz | hz
      · exact (ne_of_gt (by positivity : 0 < m / 2) hz).elim
      · have hsub : x - (ref - g / m) = 0 := pow_eq_zero hz
        exact sub_eq_zero.mp hsub
    · intro he
      rw [he]

/-- State dependence remains in the quartic term; PSD contributions may be
    dropped for a global lower bound. Used for PRIOS m = 9/8. -/
theorem quartic_adapter_hessian_lower {I : Type*} [Fintype I]
    (x v : I → ℝ) {γ ν gram : ℝ} (hγ : 0 ≤ γ) (hν : 0 ≤ ν) (hgram : 0 ≤ gram) :
    (9 / 8 : ℝ) * (∑ i, v i ^ 2) ≤
      (9 / 8 : ℝ) * (∑ i, v i ^ 2) +
        3 * γ * (∑ i, x i ^ 2 * v i ^ 2) + ν * gram := by
  have hsum : 0 ≤ ∑ i, x i ^ 2 * v i ^ 2 := Finset.sum_nonneg fun i _ => by positivity
  have h₁ : 0 ≤ 3 * γ * (∑ i, x i ^ 2 * v i ^ 2) := by positivity
  have h₂ : 0 ≤ ν * gram := by positivity
  linarith

theorem cubic_monotone_product (x y : ℝ) : 0 ≤ (x - y) * (x^3 - y^3) := by
  have eq : (x - y) * (x^3 - y^3) =
      (x - y)^2 * ((x + y)^2 / 2 + x^2 / 2 + y^2 / 2) := by ring
  rw [eq]
  positivity

/-- Global secant coercivity for the actual coordinate form of the
    quadratic-plus-quartic PRIOS gradient, with a PSD linear Gram part. -/
theorem quartic_adapter_gradient_coercive {I : Type*} [Fintype I]
    (x y : I → ℝ) {γ ν gram : ℝ} (hγ : 0 ≤ γ) (hν : 0 ≤ ν) (hgram : 0 ≤ gram) :
    (9 / 8 : ℝ) * (∑ i, (x i - y i)^2) ≤
      (∑ i, (x i - y i) * ((9 / 8 : ℝ) * (x i - y i) +
        γ * (x i^3 - y i^3))) + ν * gram := by
  have h : ∀ i : I, (9 / 8 : ℝ) * (x i - y i)^2 ≤
      (x i - y i) * ((9 / 8 : ℝ) * (x i - y i) + γ * (x i^3 - y i^3)) := by
    intro i
    have hnon := mul_nonneg hγ (cubic_monotone_product (x i) (y i))
    nlinarith only [hnon]
  rw [Finset.mul_sum]
  exact (Finset.sum_le_sum fun i _ => h i).trans (le_add_of_nonneg_right (mul_nonneg hν hgram))

/-- S40: the structural radius vanishes on the interval but the least joint
    radius is K. The true displacement at transport 1 is exactly one. -/
theorem structural_radius_is_not_joint {K : ℝ} (hK : 0 < K) :
    (∀ p : ℝ, |p| ≤ 1 → |(0 : ℝ) - 0| ≤ 0) ∧
    (∀ p : ℝ, |p| ≤ 1 → |K * p - K * 0| ≤ K) ∧
    |K * 1 - K * 0| = K ∧
    |(0 : ℝ) - 1| = 1 ∧
    (0 : ℝ) / K < |(0 : ℝ) - 1| := by
  refine ⟨by simp, ?_, ?_, by norm_num, by norm_num⟩
  · intro p hp
    rw [mul_zero, sub_zero, abs_mul, abs_of_pos hK]
    simpa using mul_le_mul_of_nonneg_left hp hK.le
  · simp [abs_of_pos hK]

theorem loss_change_does_not_identify_signed_gain :
    |(1 : ℝ) - 0| = |(0 : ℝ) - 1| ∧
      (0 : ℝ) - 1 < 0 ∧ 0 < (1 : ℝ) - 0 := by norm_num

theorem small_displacement_does_not_bound_absolute_loss (B : ℝ) :
    ∃ refLoss optLoss : ℝ, |optLoss - refLoss| = 0 ∧ B < optLoss := by
  exact ⟨B + 1, B + 1, by simp, by linarith⟩

end RouteCert
