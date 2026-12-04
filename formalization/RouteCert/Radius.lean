import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.NormedSpace.OperatorNorm.Basic
import Mathlib.Tactic

/-! Exact support radius and a coordinate Hilbert–Schmidt envelope. -/

noncomputable section
namespace RouteCert
open Set
open scoped BigOperators InnerProductSpace

section Support

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

def upperRadius (S : Set E) (J : E → F) (r : ℝ) : Prop :=
  ∀ x ∈ S, ‖J x‖ ≤ r

noncomputable def exactRadius (S : Set E) (J : E → F) : ℝ :=
  sSup ((fun x => ‖J x‖) '' S)

theorem exact_radius_least (S : Set E) (J : E → F) {r : ℝ}
    (hne : S.Nonempty) (hb : BddAbove ((fun x => ‖J x‖) '' S)) :
    upperRadius S J r ↔ exactRadius S J ≤ r := by
  constructor
  · intro h
    apply csSup_le (hne.image _)
    rintro _ ⟨x, hx, rfl⟩
    exact h x hx
  · intro h x hx
    exact (le_csSup hb ⟨x, hx, rfl⟩).trans h

theorem exact_radius_mono {S T : Set E} (J : E → F) (hST : S ⊆ T)
    (hne : S.Nonempty) (hb : BddAbove ((fun x => ‖J x‖) '' T)) :
    exactRadius S J ≤ exactRadius T J := by
  apply csSup_le (hne.image _)
  rintro _ ⟨x, hx, rfl⟩
  exact le_csSup hb ⟨x, hST hx, rfl⟩

theorem norm_le_iff_dual (y : F) {r : ℝ} (hr : 0 ≤ r) :
    ‖y‖ ≤ r ↔ ∀ v : F, ‖v‖ ≤ 1 → ⟪y, v⟫_ℝ ≤ r := by
  constructor
  · intro h v hv
    calc
      _ ≤ ‖y‖ * ‖v‖ := real_inner_le_norm y v
      _ ≤ ‖y‖ * 1 := mul_le_mul_of_nonneg_left hv (norm_nonneg _)
      _ ≤ r := by simpa using h
  · intro h
    by_cases hy : y = 0
    · simpa [hy] using hr
    have hp : 0 < ‖y‖ := norm_pos_iff.mpr hy
    have hv : ‖‖y‖⁻¹ • y‖ ≤ 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hp.le),
        inv_mul_cancel₀ hp.ne']
    have h' := h (‖y‖⁻¹ • y) hv
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq] at h'
    have he : ‖y‖⁻¹ * ‖y‖ ^ 2 = ‖y‖ := by
      rw [pow_two, ← mul_assoc, inv_mul_cancel₀ hp.ne', one_mul]
    linarith

/-- Dual-support characterization (main Eq. 8/S11), as equivalence of
    all nonnegative upper endpoints. No extremum attainment is needed. -/
theorem support_upper_iff (S : Set E) (J : E → F) (Jstar : F → E) {r : ℝ}
    (hr : 0 ≤ r) (hadj : ∀ x v, ⟪J x, v⟫_ℝ = ⟪x, Jstar v⟫_ℝ) :
    upperRadius S J r ↔ ∀ v : F, ‖v‖ ≤ 1 → ∀ x ∈ S, ⟪x, Jstar v⟫_ℝ ≤ r := by
  constructor
  · intro h v hv x hx
    rw [← hadj]
    exact (norm_le_iff_dual (J x) hr).1 (h x hx) v hv
  · intro h x hx
    apply (norm_le_iff_dual (J x) hr).2
    intro v hv
    rw [hadj]
    exact h v hv x hx

/-- Exact radius for the centered Hilbert norm ball, including radius zero. -/
theorem norm_ball_exact (J : E →L[ℝ] F) (ε : ℝ) (hε : 0 ≤ ε) :
    exactRadius {x | ‖x‖ ≤ ε} J = ε * ‖J‖ := by
  let S : Set E := {x | ‖x‖ ≤ ε}
  have hn : S.Nonempty := ⟨0, by simpa [S] using hε⟩
  have hu : upperRadius S J (ε * ‖J‖) := by
    intro x hx
    calc
      _ ≤ ‖J‖ * ‖x‖ := J.le_opNorm x
      _ ≤ ε * ‖J‖ := by
        rw [mul_comm ε]
        exact mul_le_mul_of_nonneg_left hx (norm_nonneg _)
  have hb : BddAbove ((fun x => ‖J x‖) '' S) := by
    use ε * ‖J‖
    rintro _ ⟨x, hx, rfl⟩
    exact hu x hx
  apply le_antisymm ((exact_radius_least S J hn hb).mp hu)
  by_cases hz : ε = 0
  · rw [hz, zero_mul]
    exact (norm_nonneg (J 0)).trans (le_csSup hb ⟨0, by simpa [S] using hε, rfl⟩)
  · have hp : 0 < ε := lt_of_le_of_ne hε (fun h => hz h.symm)
    have hnonneg : 0 ≤ exactRadius S J := (norm_nonneg (J 0)).trans
      (le_csSup hb ⟨0, by simpa [S] using hε, rfl⟩)
    have hbound : ‖J‖ ≤ exactRadius S J / ε := by
      apply ContinuousLinearMap.opNorm_le_bound J (div_nonneg hnonneg hε)
      intro x
      by_cases hx : x = 0
      · simp [hx]
      have hx' := norm_pos_iff.mpr hx
      have hxS : (ε / ‖x‖) • x ∈ S := by
        change ‖(ε / ‖x‖) • x‖ ≤ ε
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hε hx'.le)]
        rw [div_mul_cancel₀ _ hx'.ne']
      have hh : ‖J ((ε / ‖x‖) • x)‖ ≤ exactRadius S J :=
        le_csSup hb ⟨_, hxS, rfl⟩
      rw [map_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hε hx'.le)] at hh
      have h₁ : ε * ‖J x‖ ≤ exactRadius S J * ‖x‖ := by
        rw [div_mul_eq_mul_div] at hh
        exact (div_le_iff₀ hx').1 hh
      rw [div_mul_eq_mul_div, le_div_iff₀ hp]
      simpa [mul_comm] using h₁
    simpa [mul_comm] using (le_div_iff₀ hp).1 hbound

end Support

section Coordinate

variable {I J : Type*} [Fintype I] [Fintype J]

def sqSum (x : I → ℝ) : ℝ := ∑ i, x i ^ 2

def dot (x y : I → ℝ) : ℝ := ∑ i, x i * y i

def tensorDifference (x q : I → ℝ) (a b : J → ℝ) (i : I) (j : J) : ℝ :=
  x i * a j - q i * b j

theorem coordinate_hs_expansion (x q : I → ℝ) (a b : J → ℝ) :
    (∑ i, ∑ j, tensorDifference x q a b i j ^ 2) =
      sqSum x * sqSum a + sqSum q * sqSum b - 2 * dot x q * dot a b := by
  classical
  unfold sqSum dot
  calc
    _ = ∑ i, ∑ j, (x i ^ 2 * a j ^ 2 + q i ^ 2 * b j ^ 2 -
        2 * (x i * q i) * (a j * b j)) := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      unfold tensorDifference
      ring
    _ = ∑ i, (x i ^ 2 * (∑ j, a j ^ 2) + q i ^ 2 * (∑ j, b j ^ 2) -
        (2 * (x i * q i)) * ∑ j, a j * b j) := by
      apply Finset.sum_congr rfl
      intro i _
      simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.mul_sum]
    _ = _ := by
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
      rw [← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]

theorem hs_cauchy_schwarz (A : J → I → ℝ) (x : I → ℝ) :
    (∑ j, dot (A j) x ^ 2) ≤ (∑ j, sqSum (A j)) * sqSum x := by
  rw [Finset.sum_mul]
  apply Finset.sum_le_sum
  intro j _
  unfold dot sqSum
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A j) x

end Coordinate

end RouteCert
