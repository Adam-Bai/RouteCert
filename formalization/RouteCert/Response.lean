import RouteCert.Certificate
import RouteCert.Radius
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-! Pathwise Hessian transfer via one-dimensional scalar projections.
Here the path parameter goes from the stationary minimizer (0) to the
carried reference (1). This does not replace a derivative bound by merely
checking the Hessian at one point. -/

namespace RouteCert
open Set
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem posterior_from_path_derivatives (d g : E)
    (G : ℝ → E) (Hv : ℝ → E) {m M : ℝ}
    (hm : 0 < m) (hM : 0 < M) (h0 : G 0 = 0) (h1 : G 1 = g)
    (hcont : ∀ v : E, ContinuousOn (fun t => ⟪G t, v⟫_ℝ) (Icc 0 1))
    (hder : ∀ (v : E) (t : ℝ), t ∈ Ioo 0 1 →
      HasDerivAt (fun t' => ⟪G t', v⟫_ℝ) ⟪Hv t, v⟫_ℝ t)
    (hlo : ∀ t ∈ Ioo (0 : ℝ) 1, m * ‖d‖ ^ 2 ≤ ⟪d, Hv t⟫_ℝ)
    (hhi : ∀ t ∈ Ioo (0 : ℝ) 1, ‖Hv t‖ ≤ M * ‖d‖) :
    ‖g‖ / M ≤ ‖d‖ ∧ ‖d‖ ≤ ‖g‖ / m := by
  have hmvt (v : E) : ∃ t ∈ Ioo (0 : ℝ) 1, ⟪Hv t, v⟫_ℝ = ⟪g, v⟫_ℝ := by
    obtain ⟨t, ht, he⟩ := exists_hasDerivAt_eq_slope
      (fun t => ⟪G t, v⟫_ℝ) (fun t => ⟪Hv t, v⟫_ℝ)
      (show (0 : ℝ) < 1 by norm_num) (hcont v) (hder v)
    exact ⟨t, ht, by simpa [h0, h1] using he⟩
  constructor
  · rw [div_le_iff₀ hM, mul_comm ‖d‖]
    apply (norm_le_iff_dual g (mul_nonneg hM.le (norm_nonneg _))).2
    intro v hv
    obtain ⟨t, ht, he⟩ := hmvt v
    rw [← he]
    calc
      _ ≤ ‖Hv t‖ * ‖v‖ := real_inner_le_norm _ _
      _ ≤ ‖Hv t‖ * 1 := mul_le_mul_of_nonneg_left hv (norm_nonneg _)
      _ ≤ M * ‖d‖ := by simpa using hhi t ht
  · rw [le_div_iff₀ hm, mul_comm ‖d‖]
    obtain ⟨t, ht, he⟩ := hmvt d
    apply coercivity_to_norm d g
    calc
      _ ≤ ⟪d, Hv t⟫_ℝ := hlo t ht
      _ = ⟪d, g⟫_ℝ := by
        rw [real_inner_comm (Hv t) d, real_inner_comm g d, he]

end RouteCert
