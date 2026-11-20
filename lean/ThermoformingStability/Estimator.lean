import ThermoformingStability.Basic

/-!
# The estimation bound `ē_J` (the paper, Sec. V, after Assumption 2)

The Jacobian estimate is updated by Broyden's secant step (8.3) on windows with motion
(`‖Δq̃‖ ≥ δ_q`) and then leaks toward the temperature-dependent prior (8.4),
`Ĵ ← J₀(t) + (1 - ℓ) (Ĵ - J₀(t - Δt))`. With the increments `Δy = J Δq̃ + d N Δt + r` of (2)
over a window of `N` periods, the residual that enters the secant step is `ν = (d - d̂) N Δt + r`,
so `ν̄` must bound this quantity, drift error included. Then

  `‖Ĵ - J‖ ≤ ε₀ + ℓ⁻¹ (L₀ Δt + γ ν̄ / δ_q)`

when the estimate is initialized at the prior, `‖J₀ - J‖ ≤ ε₀`, and the mismatch `J₀ - J` changes
by at most `L₀ Δt` per period.

In `secant_step`, `secant_step_le` and `estimator_bound_of_updates`, the variable `Δt` is the window
duration `N Δt` of the paper; in `estimator_bound`, `L0dt` stands for `L₀ Δt` with the control
period `Δt`.
-/

open scoped RealInnerProductSpace

namespace ThermoformingStability

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The secant step does not amplify the error: `‖x - γ ⟪q, x⟫ / ‖q‖² q‖ ≤ ‖x‖` for
`γ ∈ [0, 2]`. -/
lemma secant_contraction {q x : E} {γ : ℝ} (hγ : 0 ≤ γ) (hγ2 : γ ≤ 2) (hq : q ≠ 0) :
    ‖x - (γ * ⟪q, x⟫ / ‖q‖ ^ 2) • q‖ ≤ ‖x‖ := by
  have hQ : 0 < ‖q‖ ^ 2 := pow_pos (norm_pos_iff.2 hq) 2
  have hcomm : ⟪x, q⟫ = ⟪q, x⟫ := real_inner_comm q x
  rw [← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _), norm_sub_sq_real, norm_smul,
    real_inner_smul_right, Real.norm_eq_abs, mul_pow, sq_abs, hcomm]
  set c := γ * ⟪q, x⟫ / ‖q‖ ^ 2 with hc
  have hcQ : c * ‖q‖ ^ 2 = γ * ⟪q, x⟫ := div_mul_cancel₀ _ hQ.ne'
  have hcs : 0 ≤ c * ⟪q, x⟫ := by
    have : c * ⟪q, x⟫ = γ * ⟪q, x⟫ ^ 2 / ‖q‖ ^ 2 := by rw [hc]; ring
    rw [this]
    exact div_nonneg (mul_nonneg hγ (sq_nonneg _)) hQ.le
  have h1 : c ^ 2 * ‖q‖ ^ 2 = c * (γ * ⟪q, x⟫) := by rw [sq, mul_assoc, hcQ]
  have h2 : c * ⟪q, x⟫ * (γ - 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hcs (by linarith)
  linarith

/-- **One secant step** (8.3): `‖Ĵ⁺ - J‖ ≤ ‖Ĵ - J‖ + γ ‖(d - d̂) N Δt + r‖ / ‖Δq̃‖`. -/
theorem secant_step {J Jh Jplus : E →L[ℝ] F} {q : E} {Δy d dhat r : F} {γ Δt : ℝ}
    (hγ : 0 ≤ γ) (hγ2 : γ ≤ 2) (hq : q ≠ 0)
    (hinc : Δy = J q + Δt • d + r)
    (hupd : ∀ x, Jplus x = Jh x + (γ * ⟪q, x⟫ / ‖q‖ ^ 2) • (Δy - Jh q - Δt • dhat)) :
    ‖Jplus - J‖ ≤ ‖Jh - J‖ + γ * ‖Δt • (d - dhat) + r‖ / ‖q‖ := by
  have hqn : 0 < ‖q‖ := norm_pos_iff.2 hq
  refine ContinuousLinearMap.opNorm_le_bound _
    (add_nonneg (norm_nonneg _) (div_nonneg (mul_nonneg hγ (norm_nonneg _)) hqn.le)) fun x => ?_
  set c := γ * ⟪q, x⟫ / ‖q‖ ^ 2 with hc
  set ν := Δt • (d - dhat) + r with hν
  have hid : (Jplus - J) x = (Jh - J) (x - c • q) + c • ν := by
    rw [sub_apply, hupd, ← hc, hinc, hν]
    simp only [sub_apply, map_sub, map_smul]
    module
  rw [hid]
  have h1 : ‖(Jh - J) (x - c • q)‖ ≤ ‖Jh - J‖ * ‖x‖ :=
    ((Jh - J).le_opNorm _).trans
      (mul_le_mul_of_nonneg_left (secant_contraction hγ hγ2 hq) (norm_nonneg _))
  have hcx : |c| ≤ γ * ‖x‖ / ‖q‖ := by
    rw [hc, abs_div, abs_mul, abs_of_nonneg hγ, abs_of_pos (pow_pos hqn 2),
      div_le_div_iff₀ (pow_pos hqn 2) hqn]
    have := abs_real_inner_le_norm q x
    have := mul_le_mul_of_nonneg_left this hγ
    nlinarith [norm_nonneg q, norm_nonneg x]
  have h2 : ‖c • ν‖ ≤ γ * ‖ν‖ / ‖q‖ * ‖x‖ := by
    rw [norm_smul, Real.norm_eq_abs]
    calc |c| * ‖ν‖ ≤ γ * ‖x‖ / ‖q‖ * ‖ν‖ := mul_le_mul_of_nonneg_right hcx (norm_nonneg _)
      _ = γ * ‖ν‖ / ‖q‖ * ‖x‖ := by ring
  calc ‖(Jh - J) (x - c • q) + c • ν‖ ≤ ‖(Jh - J) (x - c • q)‖ + ‖c • ν‖ := norm_add_le _ _
    _ ≤ ‖Jh - J‖ * ‖x‖ + γ * ‖ν‖ / ‖q‖ * ‖x‖ := add_le_add h1 h2
    _ = (‖Jh - J‖ + γ * ‖ν‖ / ‖q‖) * ‖x‖ := by ring

/-- On windows with `‖Δq̃‖ ≥ δ_q` and `‖(d - d̂) N Δt + r‖ ≤ ν̄`, the secant step adds at most
`γ ν̄ / δ_q` to the error. -/
lemma secant_step_le {J Jh Jplus : E →L[ℝ] F} {q : E} {Δy d dhat r : F} {γ Δt νbar δq : ℝ}
    (hγ : 0 ≤ γ) (hγ2 : γ ≤ 2) (hδ : 0 < δq) (hq : δq ≤ ‖q‖)
    (hν : ‖Δt • (d - dhat) + r‖ ≤ νbar)
    (hinc : Δy = J q + Δt • d + r)
    (hupd : ∀ x, Jplus x = Jh x + (γ * ⟪q, x⟫ / ‖q‖ ^ 2) • (Δy - Jh q - Δt • dhat)) :
    ‖Jplus - J‖ ≤ ‖Jh - J‖ + γ * νbar / δq := by
  have hqn : 0 < ‖q‖ := lt_of_lt_of_le hδ hq
  have h := secant_step hγ hγ2 (norm_pos_iff.1 hqn) hinc hupd
  have : γ * ‖Δt • (d - dhat) + r‖ / ‖q‖ ≤ γ * νbar / δq := by
    rw [div_le_div_iff₀ hqn hδ]
    have h1 := mul_le_mul_of_nonneg_left hν hγ
    have h2 := mul_le_mul_of_nonneg_left hq (mul_nonneg hγ ((norm_nonneg _).trans hν))
    nlinarith [norm_nonneg (Δt • (d - dhat) + r)]
  linarith

/-- **The bound `ē_J`** on the estimation error of (8), initialized at the prior. Here
`g = γ ν̄ / δ_q` bounds what one secant step adds (`secant_step_le`; windows without motion add
nothing), and `L0dt = L₀ Δt` bounds the change of the prior mismatch per period. -/
theorem estimator_bound {J J0 Jh Jplus : ℕ → (E →L[ℝ] F)} {ε₀ L0dt ℓ g : ℝ}
    (hℓ : 0 < ℓ) (hℓ1 : ℓ ≤ 1) (hg : 0 ≤ g) (hL : 0 ≤ L0dt)
    (hinit : Jh 0 = J0 0) (hM : ∀ k, ‖J0 k - J k‖ ≤ ε₀)
    (hMdot : ∀ k, ‖(J0 (k + 1) - J (k + 1)) - (J0 k - J k)‖ ≤ L0dt)
    (hupd : ∀ k, ‖Jplus k - J k‖ ≤ ‖Jh k - J k‖ + g)
    (hleak : ∀ k, Jh (k + 1) = J0 (k + 1) + (1 - ℓ) • (Jplus k - J0 k)) :
    ∀ k, ‖Jh k - J k‖ ≤ ε₀ + (L0dt + g) / ℓ := by
  have hD : ℓ * ((L0dt + g) / ℓ) = L0dt + g := mul_div_cancel₀ _ hℓ.ne'
  generalize hDdef : (L0dt + g) / ℓ = D at hD ⊢
  have hD0 : 0 ≤ D := by
    by_contra h
    rw [not_le] at h
    nlinarith
  intro k
  induction k with
  | zero =>
    rw [hinit]
    linarith [hM 0]
  | succ k ih =>
    have hid : Jh (k + 1) - J (k + 1) = ((J0 (k + 1) - J (k + 1)) - (J0 k - J k))
        + ℓ • (J0 k - J k) + (1 - ℓ) • (Jplus k - J k) := by
      rw [hleak]
      module
    rw [hid]
    have hn : ‖((J0 (k + 1) - J (k + 1)) - (J0 k - J k)) + ℓ • (J0 k - J k)
        + (1 - ℓ) • (Jplus k - J k)‖ ≤ L0dt + ℓ * ε₀ + (1 - ℓ) * (ε₀ + D + g) := by
      refine (norm_add₃_le).trans ?_
      rw [norm_smul, norm_smul, Real.norm_of_nonneg hℓ.le,
        Real.norm_of_nonneg (show (0 : ℝ) ≤ 1 - ℓ by linarith)]
      have h1 := mul_le_mul_of_nonneg_left (hM k) hℓ.le
      have h2 := mul_le_mul_of_nonneg_left ((hupd k).trans (by linarith [ih]) :
        ‖Jplus k - J k‖ ≤ ε₀ + D + g) (by linarith : (0 : ℝ) ≤ 1 - ℓ)
      linarith [hMdot k]
    have := mul_nonneg hℓ.le hg
    linarith

/-- **The bound `ē_J` for the updates (8)**, composed with the secant step: at each period the
estimate is either left unchanged (no window with enough motion) or updated by a secant step on a
window with `‖Δq̃‖ ≥ δ_q` and `‖(d - d̂) N Δt + r‖ ≤ ν̄` (8.3), and then leaks toward the
prior (8.4). -/
theorem estimator_bound_of_updates {J J0 Jh Jplus : ℕ → (E →L[ℝ] F)} {ε₀ L0dt ℓ γ νbar δq : ℝ}
    (hℓ : 0 < ℓ) (hℓ1 : ℓ ≤ 1) (hγ : 0 ≤ γ) (hγ2 : γ ≤ 2) (hν : 0 ≤ νbar) (hδ : 0 < δq)
    (hL : 0 ≤ L0dt) (hinit : Jh 0 = J0 0) (hM : ∀ k, ‖J0 k - J k‖ ≤ ε₀)
    (hMdot : ∀ k, ‖(J0 (k + 1) - J (k + 1)) - (J0 k - J k)‖ ≤ L0dt)
    (hstep : ∀ k, Jplus k = Jh k ∨ ∃ (q : E) (Δy d dhat r : F) (Δt : ℝ), δq ≤ ‖q‖ ∧
      ‖Δt • (d - dhat) + r‖ ≤ νbar ∧ Δy = J k q + Δt • d + r ∧
      ∀ x, Jplus k x = Jh k x + (γ * ⟪q, x⟫ / ‖q‖ ^ 2) • (Δy - Jh k q - Δt • dhat))
    (hleak : ∀ k, Jh (k + 1) = J0 (k + 1) + (1 - ℓ) • (Jplus k - J0 k)) :
    ∀ k, ‖Jh k - J k‖ ≤ ε₀ + (L0dt + γ * νbar / δq) / ℓ := by
  have hg : 0 ≤ γ * νbar / δq := div_nonneg (mul_nonneg hγ hν) hδ.le
  refine estimator_bound hℓ hℓ1 hg hL hinit hM hMdot (fun k => ?_) hleak
  rcases hstep k with h | ⟨q, Δy, d, dhat, r, Δt, hq, hνk, hinc, hupd⟩
  · rw [h]
    linarith
  · exact secant_step_le hγ hγ2 hδ hq hνk hinc hupd

end ThermoformingStability
