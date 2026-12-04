import RouteCert.Adapters
import RouteCert.FiniteProbability

/-! Explicit two-dimensional matched systems (main Thm. 3/Cor. 4,
supplement S6/S7). Euclidean norms are represented by exact squares. -/

noncomputable section
namespace RouteCert

abbrev Pair := ℝ × ℝ

def pairSq (x : Pair) : ℝ := x.1 ^ 2 + x.2 ^ 2
def oldOperator (x : Pair) : Pair := (0, x.1)
def transport₀ (r : ℝ) (x : Pair) : Pair := (-r * x.2, 0)
def transport₁ (r : ℝ) (x : Pair) : Pair := (0, -r * x.2)
def defect₀ (r : ℝ) (x : Pair) : Pair := (r * (x.1 - x.2), 0)
def defect₁ (r : ℝ) (x : Pair) : Pair := (0, r * (x.1 - x.2))
def taskAction (s₀ s₁ : ℝ) (x : Pair) : Pair := (s₀ * x.1, s₁ * x.2)
def e₀ : Pair := (1, 0)
def e₁ : Pair := (0, 1)

theorem matched_defect_realization (r : ℝ) (x : Pair) :
    defect₀ r x = transport₀ r x - transport₀ r (oldOperator x) ∧
    defect₁ r x = transport₁ r x - transport₁ r (oldOperator x) := by
  constructor
  · apply Prod.ext
    · change r * (x.1 - x.2) = -r * x.2 - -r * x.1
      ring
    · change (0 : ℝ) = 0 - 0
      ring
  · apply Prod.ext
    · change (0 : ℝ) = 0 - 0
      ring
    · change r * (x.1 - x.2) = -r * x.2 - -r * x.1
      ring

theorem matched_summaries (r : ℝ) :
    transport₀ r e₀ = (0, 0) ∧ transport₁ r e₀ = (0, 0) ∧
    pairSq (defect₀ r e₀) = r^2 ∧ pairSq (defect₁ r e₀) = r^2 ∧
    pairSq (defect₀ r e₀) + pairSq (defect₀ r e₁) = 2*r^2 ∧
    pairSq (defect₁ r e₀) + pairSq (defect₁ r e₁) = 2*r^2 := by
  simp [transport₀, transport₁, defect₀, defect₁, pairSq, e₀, e₁] <;> ring

theorem matched_operator_norm_sq (r : ℝ) :
    (∀ x, pairSq (defect₀ r x) ≤ (2*r^2) * pairSq x) ∧
    (∀ x, pairSq (defect₁ r x) ≤ (2*r^2) * pairSq x) ∧
    pairSq (defect₀ r (1, -1)) = (2*r^2) * pairSq (1, -1) ∧
    pairSq (defect₁ r (1, -1)) = (2*r^2) * pairSq (1, -1) := by
  have h (x : Pair) : (r * (x.1-x.2))^2 ≤ (2*r^2)*pairSq x := by
    have hnon := mul_nonneg (sq_nonneg r) (sq_nonneg (x.1+x.2))
    unfold pairSq
    nlinarith only [hnon]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x; simpa [pairSq, defect₀] using h x
  · intro x; simpa [pairSq, defect₁] using h x
  · simp [pairSq, defect₀] <;> ring
  · simp [pairSq, defect₁] <;> ring

theorem matched_forcing (r s₀ s₁ : ℝ) :
    taskAction s₀ s₁ (defect₀ r e₀) = (r * s₀, 0) ∧
    taskAction s₀ s₁ (defect₁ r e₀) = (0, r * s₁) := by
  simp [taskAction, defect₀, defect₁, e₀, mul_comm]

def pairObjective (m : ℝ) (g x : Pair) : ℝ :=
  quadratic m g.1 0 0 x.1 + quadratic m g.2 0 0 x.2

theorem matched_solution (m : ℝ) (g : Pair) (hm : 0 < m) :
    ∀ x, pairObjective m g (-g.1/m, -g.2/m) ≤ pairObjective m g x := by
  intro x
  simpa [pairObjective, neg_div, zero_sub] using add_le_add
    ((quadratic_unique_min m g.1 0 0 hm x.1).1)
    ((quadratic_unique_min m g.2 0 0 hm x.2).1)

theorem common_loss_separation_and_lower_bound
    (r m σ₀ σ₁ estimate : ℝ) (hr : 0 ≤ r) (hm : 0 < m)
    (h₀ : 0 ≤ σ₀) (hs : σ₀ ≤ σ₁) :
    let loss : Pair → ℝ := fun x => |x.1 + x.2|
    let l₀ := loss (-(r*σ₀)/m, 0)
    let l₁ := loss (0, -(r*σ₁)/m)
    l₁ - l₀ = r * (σ₁ - σ₀) / m ∧
      r * (σ₁ - σ₀) / (2*m) ≤ max |estimate-l₀| |estimate-l₁| := by
  dsimp
  simp only [add_zero, zero_add, abs_div, abs_neg, abs_of_nonneg (mul_nonneg hr h₀),
    abs_of_nonneg (mul_nonneg hr (h₀.trans hs)), abs_of_pos hm]
  have hgap : r * σ₁ / m - r * σ₀ / m = r * (σ₁ - σ₀) / m := by ring
  refine ⟨hgap, ?_⟩
  have hnon : 0 ≤ r * (σ₁ - σ₀) / m := div_nonneg (mul_nonneg hr (sub_nonneg.mpr hs)) hm.le
  have h := matched_two_point_absolute_error estimate (r * σ₁ / m) (r * σ₀ / m)
  rw [hgap, abs_of_nonneg hnon, max_comm] at h
  calc
    _ = (r * (σ₁ - σ₀) / m) / 2 := by ring
    _ ≤ _ := h

end RouteCert
