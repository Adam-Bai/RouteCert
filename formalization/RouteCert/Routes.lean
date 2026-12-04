import Mathlib.Algebra.Module.Submodule.Ker
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-! Typed route defects and task identification (main Def. 1, Thm. 2, Prop. 10;
    supplement S1, S3 and S35). -/

noncomputable section
namespace RouteCert

open Matrix
open scoped InnerProductSpace

variable {i j k : Type*} [Fintype i] [Fintype j] [Fintype k]

def defect (L₁ : Matrix j j ℝ) (P : Matrix j i ℝ)
    (L₀ : Matrix i i ℝ) : Matrix j i ℝ := L₁ * P - P * L₀

def realized (L₁ : Matrix j j ℝ) (P : Matrix j i ℝ)
    (L₀ : Matrix i i ℝ) (X : Matrix i k ℝ) : Matrix j k ℝ :=
  defect L₁ P L₀ * X

def forcing (ν : ℝ) (L PiTask : Matrix j j ℝ)
    (Ω : Matrix j k ℝ) : Matrix j k ℝ := ν • (L.transpose * PiTask * Ω)

theorem two_routes (L₁ : Matrix j j ℝ) (P : Matrix j i ℝ)
    (L₀ : Matrix i i ℝ) (X : Matrix i k ℝ) :
    realized L₁ P L₀ X = L₁ * (P * X) - P * (L₀ * X) := by
  simp [realized, defect, Matrix.sub_mul, Matrix.mul_assoc]

theorem legal_no_alarm (ν : ℝ) (L₁ PiTask : Matrix j j ℝ) (P : Matrix j i ℝ)
    (L₀ : Matrix i i ℝ) (X : Matrix i k ℝ)
    (h : L₁ * P = P * L₀) :
    defect L₁ P L₀ = 0 ∧ realized L₁ P L₀ X = 0 ∧
    forcing ν L₁ PiTask (realized L₁ P L₀ X) = 0 := by
  simp [defect, realized, forcing, h]

theorem task_null (ν : ℝ) (L PiTask : Matrix j j ℝ) (Ω : Matrix j k ℝ)
    (h : PiTask * Ω = 0) : forcing ν L PiTask Ω = 0 := by
  simp [forcing, Matrix.mul_assoc, h]

theorem unrestricted_transport_degenerate (L₁ : Matrix j j ℝ) (L₀ : Matrix i i ℝ) :
    defect L₁ (0 : Matrix j i ℝ) L₀ = 0 := by simp [defect]

theorem defect_two_steps (L₂ : Matrix k k ℝ) (Q : Matrix k j ℝ)
    (L₁ : Matrix j j ℝ) (P : Matrix j i ℝ) (L₀ : Matrix i i ℝ) :
    defect L₂ (Q * P) L₀ = defect L₂ Q L₁ * P + Q * defect L₁ P L₀ := by
  simp only [defect, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]
  abel

/-- Algebraic covariance, with the external coordinate-change compatibility
    equations made explicit. This includes orthogonal changes of basis. -/
theorem defect_covariance
    (L₁ L₁' U : Matrix j j ℝ) (L₀ L₀' V : Matrix i i ℝ)
    (P P' : Matrix j i ℝ)
    (h₁ : L₁' * U = U * L₁) (h₀ : L₀' * V = V * L₀)
    (hP : P' * V = U * P) :
    defect L₁' P' L₀' * V = U * defect L₁ P L₀ := by
  simp only [defect, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]
  rw [hP, ← Matrix.mul_assoc L₁' U P, h₁]
  rw [h₀, ← Matrix.mul_assoc P' V L₀, hP]
  simp only [Matrix.mul_assoc]

section MultiStep

variable (I : ℕ → Type*) [∀ n, Fintype (I n)] [∀ n, DecidableEq (I n)]

def pathTransport (P : ∀ n, Matrix (I (n + 1)) (I n) ℝ) :
    (n : ℕ) → Matrix (I n) (I 0) ℝ
  | 0 => 1
  | n + 1 => P n * pathTransport P n

/-- The nonhomogeneous recurrence is the typed form of the telescoping sum:
    left-propagate all earlier terms, then add the last local defect. -/
def accumulated (L : ∀ n, Matrix (I n) (I n) ℝ)
    (P : ∀ n, Matrix (I (n + 1)) (I n) ℝ) : (n : ℕ) → Matrix (I n) (I 0) ℝ
  | 0 => 0
  | n + 1 => defect (L (n + 1)) (P n) (L n) * pathTransport I P n +
      P n * accumulated L P n

theorem multistep_cocycle (L : ∀ n, Matrix (I n) (I n) ℝ)
    (P : ∀ n, Matrix (I (n + 1)) (I n) ℝ) (n : ℕ) :
    defect (L n) (pathTransport I P n) (L 0) = accumulated I L P n := by
  induction n with
  | zero => simp [pathTransport, accumulated, defect]
  | succ n ih =>
    simp only [pathTransport, accumulated]
    rw [defect_two_steps, ih]

end MultiStep

section Inner

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Equality of all first-order actions is equivalent to equality of their
    representers. Nonzero ν rules out a vacuous identification. -/
theorem same_first_order_action (T : E →ₗ[ℝ] E) {ν : ℝ} (hν : ν ≠ 0)
    (x y : E) :
    (∀ v : E, ν * ⟪T x, v⟫_ℝ = ν * ⟪T y, v⟫_ℝ) ↔ T x = T y := by
  constructor
  · intro h
    have hz : ⟪T x - T y, T x - T y⟫_ℝ = 0 := by
      rw [inner_sub_left, mul_left_cancel₀ hν (h (T x - T y)), sub_self]
    rw [real_inner_self_eq_norm_sq] at hz
    exact sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero hz))
  · intro h v
    rw [h]

theorem unique_representer (x y : E) (h : ∀ v : E, ⟪x, v⟫_ℝ = ⟪y, v⟫_ℝ) :
    x = y := by
  simpa using (same_first_order_action (LinearMap.id : E →ₗ[ℝ] E)
    (ν := 1) one_ne_zero x y).mp (by simpa using h)

theorem task_quotient_kernel (T : E →ₗ[ℝ] E) (x y : E) :
    T x = T y ↔ x - y ∈ LinearMap.ker T := by
  rw [LinearMap.mem_ker, map_sub, sub_eq_zero]

end Inner

end RouteCert
