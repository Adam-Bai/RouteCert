import Mathlib.MeasureTheory.Measure.MeasureSpace
import Mathlib.Tactic

/-! Finite two-point reduction, event accounting and zero-failure inversion.
The dependent-stream coupling/DKW inequality itself is not assumed as an axiom. -/

namespace RouteCert
open scoped BigOperators ENNReal
open Set MeasureTheory

theorem matched_two_point_absolute_error (x a b : ℝ) :
    |a - b| / 2 ≤ max |x - a| |x - b| := by
  have h := abs_add_le (a - x) (x - b)
  rw [sub_add_sub_cancel, abs_sub_comm a x] at h
  linarith only [h, le_max_left |x - a| |x - b|, le_max_right |x - a| |x - b|]

theorem midpoint_attains (a b : ℝ) :
    max |(a + b) / 2 - a| |(a + b) / 2 - b| = |a - b| / 2 := by
  have h₁ : (a + b) / 2 - a = (b - a) / 2 := by ring
  have h₂ : (a + b) / 2 - b = (a - b) / 2 := by ring
  rw [h₁, h₂, abs_div, abs_div, abs_sub_comm b a, abs_of_pos (by norm_num : (0 : ℝ) < 2),
    max_self]

theorem finite_two_point_risk {X : Type*} [Fintype X] (q₀ q₁ e₀ e₁ : X → ℝ)
    {d : ℝ} (hq₀ : ∀ x, 0 ≤ q₀ x) (hq₁ : ∀ x, 0 ≤ q₁ x)
    (he₀ : ∀ x, 0 ≤ e₀ x) (he₁ : ∀ x, 0 ≤ e₁ x)
    (hd : ∀ x, d ≤ e₀ x + e₁ x) :
    (∑ x, min (q₀ x) (q₁ x)) * d / 2 ≤
      max (∑ x, q₀ x * e₀ x) (∑ x, q₁ x * e₁ x) := by
  have h : (∑ x, min (q₀ x) (q₁ x) * d) ≤
      ∑ x, (q₀ x * e₀ x + q₁ x * e₁ x) := by
    apply Finset.sum_le_sum
    intro x _
    calc
      _ ≤ min (q₀ x) (q₁ x) * (e₀ x + e₁ x) :=
        mul_le_mul_of_nonneg_left (hd x) (le_min (hq₀ x) (hq₁ x))
      _ = min (q₀ x) (q₁ x) * e₀ x + min (q₀ x) (q₁ x) * e₁ x := by ring
      _ ≤ _ := add_le_add
        (mul_le_mul_of_nonneg_right (min_le_left _ _) (he₀ x))
        (mul_le_mul_of_nonneg_right (min_le_right _ _) (he₁ x))
  rw [← Finset.sum_mul, Finset.sum_add_distrib] at h
  linarith only [h, le_max_left (∑ x, q₀ x * e₀ x) (∑ x, q₁ x * e₁ x),
    le_max_right (∑ x, q₀ x * e₀ x) (∑ x, q₁ x * e₁ x)]

theorem finite_overlap_eq_one_sub_tv {X : Type*} [Fintype X] (q₀ q₁ : X → ℝ)
    (h₀ : ∑ x, q₀ x = 1) (h₁ : ∑ x, q₁ x = 1) :
    (∑ x, min (q₀ x) (q₁ x)) = 1 - (∑ x, |q₀ x - q₁ x|) / 2 := by
  have h : ∑ x, (2 * min (q₀ x) (q₁ x) + |q₀ x - q₁ x|) =
      ∑ x, (q₀ x + q₁ x) := by
    apply Finset.sum_congr rfl
    intro x _
    rcases le_total (q₀ x) (q₁ x) with hx | hx
    · rw [min_eq_left hx, abs_of_nonpos (sub_nonpos.mpr hx)]
      ring
    · rw [min_eq_right hx, abs_of_nonneg (sub_nonneg.mpr hx)]
      ring
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib, h₀, h₁] at h
  linarith

theorem correspondence_minimax_finite {X E : Type*} [Fintype X] [PseudoMetricSpace E]
    (q₀ q₁ : X → ℝ) (estimate : X → E) (x₀ x₁ : E)
    (hq₀ : ∀ x, 0 ≤ q₀ x) (hq₁ : ∀ x, 0 ≤ q₁ x)
    (h₀ : ∑ x, q₀ x = 1) (h₁ : ∑ x, q₁ x = 1)
    {M zGap : ℝ} (hM : 0 < M) (hz : zGap ≤ M * dist x₀ x₁) :
    (1 - (∑ x, |q₀ x - q₁ x|) / 2) * zGap / (2 * M) ≤
      max (∑ x, q₀ x * dist (estimate x) x₀) (∑ x, q₁ x * dist (estimate x) x₁) := by
  rw [← finite_overlap_eq_one_sub_tv q₀ q₁ h₀ h₁]
  have ho : 0 ≤ ∑ x, min (q₀ x) (q₁ x) :=
    Finset.sum_nonneg fun x _ => le_min (hq₀ x) (hq₁ x)
  have hsep : zGap / M ≤ dist x₀ x₁ :=
    (div_le_iff₀ hM).mpr (by simpa [mul_comm] using hz)
  calc
    _ = (∑ x, min (q₀ x) (q₁ x)) * (zGap / M) / 2 := by ring
    _ ≤ (∑ x, min (q₀ x) (q₁ x)) * dist x₀ x₁ / 2 :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hsep ho) (by norm_num)
    _ ≤ _ := finite_two_point_risk q₀ q₁ _ _ hq₀ hq₁
      (fun _ => dist_nonneg) (fun _ => dist_nonneg) (fun x => by
        linarith only [dist_triangle x₀ (estimate x) x₁, dist_comm x₀ (estimate x)])

theorem marginal_certified_violation {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (good certified : Set Ω) (loss bound : Ω → ℝ) {δ : ℝ≥0∞}
    (hgood : μ goodᶜ ≤ δ)
    (hsound : ∀ ω ∈ good ∩ certified, loss ω ≤ bound ω) :
    μ ({ω | bound ω < loss ω} ∩ certified) ≤ δ := by
  apply (measure_mono (s := {ω | bound ω < loss ω} ∩ certified) (t := goodᶜ) ?_).trans hgood
  rintro ω ⟨hv, hc⟩ hg
  exact (not_lt_of_ge (hsound ω ⟨hg, hc⟩)) hv

theorem finite_joint_event_budget {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {n : ℕ} (bad : Fin n → Set Ω) (δ : Fin n → ℝ≥0∞)
    (h : ∀ i, μ (bad i) ≤ δ i) :
    μ (⋃ i, bad i) ≤ ∑ i, δ i := by
  exact (measure_iUnion_fintype_le μ bad).trans
    (Finset.sum_le_sum fun i _ => h i)

theorem combine_calibration_and_transport {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) (viol calBad transportBad : Set Ω)
    {α dkw inside gap miss : ℝ≥0∞}
    (hcover : viol ⊆ calBad ∪ transportBad)
    (hcal : μ calBad ≤ α + dkw + inside + gap)
    (htransport : μ transportBad ≤ miss) :
    μ viol ≤ α + dkw + inside + gap + miss := by
  exact (measure_mono hcover).trans
    ((measure_union_le calBad transportBad).trans (add_le_add hcal htransport))

theorem conditional_from_positive_admission {joint admission δ c : ℝ}
    (hj : 0 ≤ joint) (h : joint ≤ δ) (hc : 0 < c) (ha : c ≤ admission) :
    joint / admission ≤ δ / c := by
  have ha' := hc.trans_le ha
  apply (div_le_iff₀ ha').2
  have h₁ : δ = (δ / c) * c := by field_simp
  calc
    joint ≤ δ := h
    _ = (δ / c) * c := h₁
    _ ≤ (δ / c) * admission :=
      mul_le_mul_of_nonneg_left ha (div_nonneg (hj.trans h) hc.le)

theorem zero_failure_inversion {p q : ℝ} {n : ℕ} (hn : n ≠ 0)
    (hp : p ≤ 1) (hq : 0 ≤ q) :
    q ^ n ≤ (1 - p) ^ n ↔ p ≤ 1 - q := by
  constructor
  · intro h
    by_contra! hh
    have hlt : 1 - p < q := by linarith
    exact (not_lt_of_ge h) (pow_lt_pow_left₀ hlt (sub_nonneg.mpr hp) hn)
  · intro h
    exact pow_le_pow_left₀ hq (by linarith) _

theorem perfectly_dependent_not_iid :
    (1 - (1 / 2 : ℝ)) ≠ (1 - (1 / 2 : ℝ)) ^ 2 := by norm_num

end RouteCert
