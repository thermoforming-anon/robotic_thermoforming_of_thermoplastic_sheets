import ThermoformingStability.Comparison

/-!
# Theorem 1(iii): shape (the paper, Sec. V)

`E` is the input space (`ℝ¹²`, scaled twists) and `F` the feature space (`ℝ^{3K}`). Conventions:

* `σ_min(J_s) ≥ σ₀` is stated as `σ₀ ‖x‖ ≤ ‖J_s x‖` for all `x`. For a matrix with full column
  rank this is the smallest singular value; for a wide matrix (`3K < 12`) no `σ₀ > 0` satisfies
  it, so the full-column-rank requirement of Assumption 2(ii) is part of the hypothesis.
* Pseudoinverses are never formed. With the metric `H = Kᵀ K + μ² I` of (13) (`metric K μ`),
  `x = K_μ^† v` is the normal equation `H x = Kᵀ v`, and `x = K^† v` is the case `μ = 0`.
* `η = J_s^† e_s` enters as `e_s = J_s η + e_⊥` with `J_sᵀ e_⊥ = 0`.

The proof follows the paper: `ū` splits into `λ (x₁ + x₂ + x₃)` with `x₁ = Ĵ_{s,μ}^† Ĵ_s η`
(eigenvalues at least `1 - μ²/(σ̂₀² + μ²)`, `dls_first`), `x₂ = Ĵ_{s,μ}^† (J_s - Ĵ_s) η` (norm at
most `ē_J/σ̂₀`, `dls_norm`) and `x₃ = Ĵ_{s,μ}^† e_⊥` (norm at most `ē_J ‖e_⊥‖/σ̂₀²`, `dls_perp`).

The formula `η̇ = -ū - J_s^† d_s - J_s^† J̇_s η + (J_sᵀ J_s)⁻¹ J̇_sᵀ e_⊥` is derived (`eta_dot`)
from the plant (2) with a fixed target and `ũ⋆ = ū`. Taken as hypotheses (not derived here): the
regularity of the signals, i.e. `η` is continuous and has a right derivative, and `J_s` has the
right derivative `J̇_s`.
-/

open Set
open scoped RealInnerProductSpace InnerProduct

namespace ThermoformingStability

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- `c n² ≤ M n` with `n, M ≥ 0` gives `c n ≤ M`. -/
lemma cancel_norm {c M n : ℝ} (hn : 0 ≤ n) (hM : 0 ≤ M) (h : c * n ^ 2 ≤ M * n) : c * n ≤ M := by
  rcases hn.eq_or_lt with h0 | hpos
  · rw [← h0, mul_zero]
    exact hM
  · exact le_of_mul_le_mul_right (by linarith) hpos

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] in
/-- Weyl's inequality in the form used: `σ_min(Ĵ_s) ≥ σ₀ - ē_J`. -/
lemma perturbed_lower {J Jh : E →L[ℝ] F} {σ₀ eJ : ℝ} (hJ : ∀ x, σ₀ * ‖x‖ ≤ ‖J x‖)
    (hE : ‖Jh - J‖ ≤ eJ) (x : E) : (σ₀ - eJ) * ‖x‖ ≤ ‖Jh x‖ := by
  have h1 : ‖(Jh - J) x‖ ≤ eJ * ‖x‖ :=
    ((Jh - J).le_opNorm x).trans (mul_le_mul_of_nonneg_right hE (norm_nonneg x))
  have h2 : ‖J x‖ ≤ ‖Jh x‖ + ‖(Jh - J) x‖ := by
    have : J x = Jh x - (Jh - J) x := by simp
    rw [this]
    exact norm_sub_le _ _
  linarith [hJ x]

/-! ### The metric `H = Kᵀ K + μ² I` of (13) -/

/-- The metric `H = Kᵀ K + μ² I`. -/
noncomputable def metric (K : E →L[ℝ] F) (μ : ℝ) : E →L[ℝ] E :=
  (K†).comp K + (μ ^ 2) • ContinuousLinearMap.id ℝ E

lemma metric_apply (K : E →L[ℝ] F) (μ : ℝ) (x : E) : metric K μ x = (K†) (K x) + μ ^ 2 • x := by
  simp [metric]

lemma inner_metric (K : E →L[ℝ] F) (μ : ℝ) (x y : E) :
    ⟪metric K μ x, y⟫ = ⟪K x, K y⟫ + μ ^ 2 * ⟪x, y⟫ := by
  simp [metric_apply, inner_add_left, ContinuousLinearMap.adjoint_inner_left, real_inner_smul_left]

/-- With `σ ‖x‖ ≤ ‖K x‖`, the metric is coercive: `(σ² + μ²) ‖x‖² ≤ ⟪H x, x⟫`. -/
lemma metric_coercive {K : E →L[ℝ] F} {σ : ℝ} (μ : ℝ) (hσ : 0 ≤ σ) (hK : ∀ x, σ * ‖x‖ ≤ ‖K x‖)
    (x : E) : (σ ^ 2 + μ ^ 2) * ‖x‖ ^ 2 ≤ ⟪metric K μ x, x⟫ := by
  rw [inner_metric, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]
  have := pow_le_pow_left₀ (mul_nonneg hσ (norm_nonneg x)) (hK x) 2
  linarith

/-- A coercive metric on a finite-dimensional space is invertible. -/
lemma metric_bijective {K : E →L[ℝ] F} {σ : ℝ} (μ : ℝ) (hσ : 0 < σ)
    (hK : ∀ x, σ * ‖x‖ ≤ ‖K x‖) : Function.Bijective (metric K μ) := by
  have hinj : Function.Injective (metric K μ : E →ₗ[ℝ] E) := by
    refine (injective_iff_map_eq_zero _).2 fun z hz => ?_
    have h1 := metric_coercive μ hσ.le hK z
    rw [show metric K μ z = 0 from hz, inner_zero_left] at h1
    have h2 : ‖z‖ ^ 2 = 0 :=
      le_antisymm (by nlinarith [pow_pos hσ 2, sq_nonneg μ, sq_nonneg ‖z‖]) (sq_nonneg _)
    exact norm_eq_zero.1 ((pow_eq_zero_iff two_ne_zero).1 h2)
  exact ⟨hinj, LinearMap.surjective_of_injective hinj⟩

/-! ### The three facts of the proof of Theorem 1(iii) -/

/-- `Ĵ_{s,μ}^† Ĵ_s` has eigenvalues of at least `1 - μ²/(σ̂₀² + μ²)`: if `H x = Ĵᵀ Ĵ η`, then
`⟪η, x⟫ ≥ (1 - μ²/(σ̂₀² + μ²)) ‖η‖²`. -/
lemma dls_first {K : E →L[ℝ] F} {σ μ : ℝ} (hσ : 0 < σ) (hK : ∀ x, σ * ‖x‖ ≤ ‖K x‖) {η x : E}
    (hx : metric K μ x = (K†) (K η)) : (1 - μ ^ 2 / (σ ^ 2 + μ ^ 2)) * ‖η‖ ^ 2 ≤ ⟪η, x⟫ := by
  have hD : 0 < σ ^ 2 + μ ^ 2 := add_pos_of_pos_of_nonneg (pow_pos hσ 2) (sq_nonneg μ)
  have hH := metric_bijective μ hσ hK
  obtain ⟨y, hy⟩ := hH.2 η
  -- `x = η - μ² H⁻¹ η`
  have hxy : x = η - μ ^ 2 • y := hH.1 (by rw [hx, map_sub, map_smul, hy, metric_apply]; module)
  -- `⟪η, H⁻¹ η⟫ ≤ ‖η‖² / (σ² + μ²)`
  have h1 := metric_coercive μ hσ.le hK y
  rw [hy] at h1
  have h2 := real_inner_le_norm η y
  have h3 : (σ ^ 2 + μ ^ 2) * ‖y‖ ≤ ‖η‖ :=
    cancel_norm (norm_nonneg y) (norm_nonneg η) (by linarith)
  have h4 : ⟪η, y⟫ ≤ ‖η‖ ^ 2 / (σ ^ 2 + μ ^ 2) := by
    rw [le_div_iff₀ hD]
    nlinarith [mul_le_mul_of_nonneg_right h2 hD.le, mul_le_mul_of_nonneg_left h3 (norm_nonneg η)]
  rw [hxy, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg μ)
  have e : μ ^ 2 * (‖η‖ ^ 2 / (σ ^ 2 + μ ^ 2)) = μ ^ 2 / (σ ^ 2 + μ ^ 2) * ‖η‖ ^ 2 := by ring
  linarith

/-- `‖K_μ^† v‖ ≤ ‖v‖ / σ`: if `H x = Kᵀ v`, then `σ ‖x‖ ≤ ‖v‖` (also for `μ = 0`, i.e. `K^†`). -/
lemma dls_norm {K : E →L[ℝ] F} {σ μ : ℝ} (hK : ∀ x, σ * ‖x‖ ≤ ‖K x‖) {x : E} {v : F}
    (h : metric K μ x = (K†) v) : σ * ‖x‖ ≤ ‖v‖ := by
  have hi := inner_metric K μ x x
  rw [h, ContinuousLinearMap.adjoint_inner_left, real_inner_self_eq_norm_sq,
    real_inner_self_eq_norm_sq] at hi
  have h1 : 1 * ‖K x‖ ^ 2 ≤ ‖v‖ * ‖K x‖ := by
    nlinarith [real_inner_le_norm v (K x), mul_nonneg (sq_nonneg μ) (sq_nonneg ‖x‖)]
  linarith [hK x, cancel_norm (norm_nonneg _) (norm_nonneg _) h1]

/-- `‖Ĵ_{s,μ}^† e_⊥‖ ≤ ē_J ‖e_⊥‖ / σ̂₀²` when `J_sᵀ e_⊥ = 0`: if `H x = Ĵᵀ w` and `Jᵀ w = 0`,
then `σ̂₀² ‖x‖ ≤ ē_J ‖w‖`. -/
lemma dls_perp {J Jh : E →L[ℝ] F} {σ μ eJ : ℝ} (hσ : 0 ≤ σ) (hJh : ∀ x, σ * ‖x‖ ≤ ‖Jh x‖)
    (hE : ‖Jh - J‖ ≤ eJ) {x : E} {w : F} (hperp : (J†) w = 0) (h : metric Jh μ x = (Jh†) w) :
    σ ^ 2 * ‖x‖ ≤ eJ * ‖w‖ := by
  have h1 := metric_coercive μ hσ hJh x
  rw [h, ContinuousLinearMap.adjoint_inner_left] at h1
  have h0 : ⟪w, J x⟫ = 0 := by
    rw [← ContinuousLinearMap.adjoint_inner_left, hperp, inner_zero_left]
  have h2 : ⟪w, Jh x⟫ = ⟪w, (Jh - J) x⟫ := by rw [sub_apply, inner_sub_right, h0, sub_zero]
  have h3 : ⟪w, (Jh - J) x⟫ ≤ ‖w‖ * (eJ * ‖x‖) :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left
      (((Jh - J).le_opNorm x).trans (mul_le_mul_of_nonneg_right hE (norm_nonneg x))) (norm_nonneg w))
  exact cancel_norm (norm_nonneg x) (mul_nonneg ((norm_nonneg _).trans hE) (norm_nonneg w))
    (by nlinarith [mul_nonneg (sq_nonneg μ) (sq_nonneg ‖x‖)])

/-- `‖(J_sᵀ J_s)⁻¹ J̇_sᵀ w‖ ≤ L_J ‖w‖ / σ²`: if `Jᵀ J c = J̇ᵀ w`, then `σ² ‖c‖ ≤ L_J ‖w‖`. -/
lemma pinv_dot {J Jd : E →L[ℝ] F} {σ L : ℝ} (hσ : 0 ≤ σ) (hJ : ∀ x, σ * ‖x‖ ≤ ‖J x‖)
    (hJd : ‖Jd‖ ≤ L) {c : E} {w : F} (h : (J†) (J c) = (Jd†) w) : σ ^ 2 * ‖c‖ ≤ L * ‖w‖ := by
  have h1 := metric_coercive 0 hσ hJ c
  rw [metric_apply, h] at h1
  simp only [zero_pow two_ne_zero, zero_smul, add_zero, ContinuousLinearMap.adjoint_inner_left] at h1
  have h2 : ⟪w, Jd c⟫ ≤ ‖w‖ * (L * ‖c‖) :=
    (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left
      ((Jd.le_opNorm c).trans (mul_le_mul_of_nonneg_right hJd (norm_nonneg c))) (norm_nonneg w))
  exact cancel_norm (norm_nonneg c) (mul_nonneg ((norm_nonneg _).trans hJd) (norm_nonneg w))
    (by linarith)

/-! ### Theorem 1(iii) -/

/-- **The differential inequality of Theorem 1(iii)**, at a fixed time:
`⟪η, η̇⟫ ≤ -c_s ‖η‖² + (‖Ĵ_{s,μ}^† d̂_s - J_s^† d_s‖ + (λ₀ ē_J + L_J) ‖e_⊥‖ / σ̂₀²) ‖η‖`,
with `σ̂₀ = σ₀ - ē_J`, and `β`, `c_s` as in (15). The hypothesis `_had` only records that
`ad = J_s^† d_s`; the bound uses `ad` through `rd` alone. -/
theorem shape_pointwise {J Jh Jd : E →L[ℝ] F} {η u ηdot ud ad b c : E} {e eperp dh d : F}
    {σ₀ eJ L μ lam lam0 ξmin rd : ℝ}
    (heJ : 0 ≤ eJ) (hσ : eJ < σ₀) (hlam0 : 0 < lam0) (hξ : 0 < ξmin)
    (hlam : lam0 * ξmin ≤ lam) (hlam' : lam ≤ lam0)
    (hβ : μ ^ 2 / ((σ₀ - eJ) ^ 2 + μ ^ 2) + eJ / (σ₀ - eJ) < 1)
    -- Assumption 2(ii)
    (hJ : ∀ x, σ₀ * ‖x‖ ≤ ‖J x‖) (hE : ‖Jh - J‖ ≤ eJ) (hJd : ‖Jd‖ ≤ L)
    -- `η = J_s^† e_s`
    (he : e = J η + eperp) (hperp : (J†) eperp = 0)
    -- the nominal command (10), `u = Ĵ_{s,μ}^† (λ e_s - d̂_s)`
    (hu : (Jh†) (Jh u) + μ ^ 2 • u = (Jh†) (lam • e - dh))
    -- the drift residual `Ĵ_{s,μ}^† d̂_s - J_s^† d_s = ud - ad`
    (hud : (Jh†) (Jh ud) + μ ^ 2 • ud = (Jh†) dh) (_had : (J†) (J ad) = (J†) d)
    (hrd : ‖ud - ad‖ ≤ rd)
    -- the derivative of `η` along the plant
    (hb : (J†) (J b) = (J†) (Jd η)) (hc : (J†) (J c) = (Jd†) eperp)
    (hηdot : ηdot = -u - ad - b + c) :
    ⟪η, ηdot⟫ ≤ -(lam0 * ξmin * (1 - (μ ^ 2 / ((σ₀ - eJ) ^ 2 + μ ^ 2) + eJ / (σ₀ - eJ)))
        - L / σ₀) * ‖η‖ ^ 2
      + (rd + (lam0 * eJ + L) * ‖eperp‖ / (σ₀ - eJ) ^ 2) * ‖η‖ := by
  set s := σ₀ - eJ with hs_def
  have hs : 0 < s := by linarith
  have hσ0 : 0 < σ₀ := by linarith
  have hs2 : 0 < s ^ 2 := pow_pos hs 2
  have hlampos : 0 ≤ lam := le_trans (mul_pos hlam0 hξ).le hlam
  have hn := norm_nonneg η
  have hJh : ∀ x, s * ‖x‖ ≤ ‖Jh x‖ := perturbed_lower hJ hE
  have hJ' : ∀ x, s * ‖x‖ ≤ ‖J x‖ := fun x =>
    le_trans (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg x)) (hJ x)
  -- split the nominal command: `u + ud = λ (x₁ + x₂ + x₃)`
  have hH := metric_bijective μ hs hJh
  obtain ⟨x₁, hx₁⟩ := hH.2 ((Jh†) (Jh η))
  obtain ⟨x₂, hx₂⟩ := hH.2 ((Jh†) ((J - Jh) η))
  obtain ⟨x₃, hx₃⟩ := hH.2 ((Jh†) eperp)
  have hsplit : u + ud = lam • (x₁ + x₂ + x₃) := hH.1 (by
    rw [map_add, metric_apply, metric_apply, hu, hud, map_smul, map_add, map_add, hx₁, hx₂, hx₃,
      he]
    simp only [map_sub, map_add, map_smul, sub_apply]
    module)
  have hη : ⟪η, ηdot⟫ =
      -lam * (⟪η, x₁⟫ + ⟪η, x₂⟫ + ⟪η, x₃⟫) + ⟪η, ud - ad⟫ - ⟪η, b⟫ + ⟪η, c⟫ := by
    have : ηdot = -(lam • (x₁ + x₂ + x₃)) + (ud - ad) - b + c := by
      rw [← hsplit, hηdot]
      abel
    rw [this]
    simp only [inner_add_right, inner_sub_right, inner_neg_right, real_inner_smul_right]
    ring
  -- the three facts, and the bounds on the remaining terms
  have h₁ := dls_first hs hJh hx₁
  have h₂ : ‖x₂‖ ≤ eJ / s * ‖η‖ := by
    have := (dls_norm hJh hx₂).trans (((J - Jh).le_opNorm η).trans
      (mul_le_mul_of_nonneg_right ((norm_sub_rev J Jh).le.trans hE) hn))
    rw [div_mul_eq_mul_div, le_div_iff₀ hs]
    linarith
  have h₃ : ‖x₃‖ ≤ eJ * ‖eperp‖ / s ^ 2 := by
    rw [le_div_iff₀ hs2]
    linarith [dls_perp hs.le hJh hE hperp hx₃]
  have hbn : ‖b‖ ≤ L / σ₀ * ‖η‖ := by
    have := (dls_norm (μ := 0) hJ (by rw [metric_apply]; simpa using hb)).trans
      ((Jd.le_opNorm η).trans (mul_le_mul_of_nonneg_right hJd hn))
    rw [div_mul_eq_mul_div, le_div_iff₀ hσ0]
    linarith
  have hcn : ‖c‖ ≤ L * ‖eperp‖ / s ^ 2 := by
    rw [le_div_iff₀ hs2]
    linarith [pinv_dot hs.le hJ' hJd hc]
  -- inner products against `η`
  have i₂ := (abs_le.1 (abs_real_inner_le_norm η x₂)).1
  have i₃ := (abs_le.1 (abs_real_inner_le_norm η x₃)).1
  have ib := (abs_le.1 (abs_real_inner_le_norm η b)).1
  have i₄ := (real_inner_le_norm η (ud - ad)).trans (mul_le_mul_of_nonneg_left hrd hn)
  have ic := (real_inner_le_norm η c).trans (mul_le_mul_of_nonneg_left hcn hn)
  have a₁ := mul_le_mul_of_nonneg_left h₁ hlampos
  have a₂ := mul_le_mul_of_nonneg_left
    ((neg_le_neg (mul_le_mul_of_nonneg_left h₂ hn)).trans i₂) hlampos
  have a₃ := mul_le_mul_of_nonneg_left
    ((neg_le_neg (mul_le_mul_of_nonneg_left h₃ hn)).trans i₃) hlampos
  have ab := mul_le_mul_of_nonneg_left hbn hn
  -- `λ ≥ λ₀ ξ_min` with `1 - β ≥ 0`, and `λ ≤ λ₀`
  have l₁ : 0 ≤ (lam - lam0 * ξmin) * (1 - (μ ^ 2 / (s ^ 2 + μ ^ 2) + eJ / s)) * ‖η‖ ^ 2 :=
    mul_nonneg (mul_nonneg (by linarith) (by linarith)) (sq_nonneg _)
  have l₂ : 0 ≤ (lam0 - lam) * (‖η‖ * (eJ * ‖eperp‖ / s ^ 2)) :=
    mul_nonneg (by linarith) (mul_nonneg hn (div_nonneg (mul_nonneg heJ (norm_nonneg _)) hs2.le))
  have e₃ : (lam0 * eJ + L) * ‖eperp‖ / s ^ 2 * ‖η‖ =
      lam0 * (‖η‖ * (eJ * ‖eperp‖ / s ^ 2)) + ‖η‖ * (L * ‖eperp‖ / s ^ 2) := by ring
  rw [hη]
  linarith

/-- **The derivative of `η = J_s^† e_s` along the plant (2)**, with a fixed target and `ũ⋆ = ū`.
`η` is defined at all times by the normal equation (`e_s = J_s η + e_⊥`, `J_sᵀ e_⊥ = 0`), and
`ė_s = -(J_s ū + d_s)`. Differentiating `⟪J_s x, e_⊥⟫ = 0` gives
`η̇ = -ū - J_s^† d_s - J_s^† J̇_s η + (J_sᵀ J_s)⁻¹ J̇_sᵀ e_⊥`, the last three terms being `ad`, `b`, `c`. -/
theorem eta_dot {J : ℝ → (E →L[ℝ] F)} {η : ℝ → E} {e eperp : ℝ → F} {t σ₀ : ℝ}
    {Jd : E →L[ℝ] F} {ηdot u ad b c : E} {d : F}
    (hσ : 0 < σ₀) (hJ : ∀ x, σ₀ * ‖x‖ ≤ ‖J t x‖)
    (he : ∀ s, e s = J s (η s) + eperp s) (hperp : ∀ s, ((J s)†) (eperp s) = 0)
    (hJd : HasDerivWithinAt J Jd (Ici t) t) (hηd : HasDerivWithinAt η ηdot (Ici t) t)
    (hplant : HasDerivWithinAt e (-(J t u) - d) (Ici t) t)
    (had : ((J t)†) (J t ad) = ((J t)†) d) (hb : ((J t)†) (J t b) = ((J t)†) (Jd (η t)))
    (hc : ((J t)†) (J t c) = (Jd†) (eperp t)) :
    ηdot = -u - ad - b + c := by
  set w := -(J t u) - d - (Jd (η t) + J t ηdot) with hw
  -- for every `x`, `s ↦ ⟪J s x, e_⊥ s⟫` vanishes identically, so its derivative at `t` is zero
  have key : ∀ x, ⟪Jd x, eperp t⟫ + ⟪J t x, w⟫ = 0 := by
    intro x
    have hperp' : HasDerivWithinAt eperp w (Ici t) t := by
      have h1 : eperp = fun s => e s - J s (η s) := funext fun s => by rw [he s]; abel
      rw [h1]
      exact hplant.sub (hJd.clm_apply hηd)
    have hJx : HasDerivWithinAt (fun s => J s x) (Jd x) (Ici t) t := by
      simpa using hJd.clm_apply (hasDerivWithinAt_const t (Ici t) x)
    have h2 := HasDerivWithinAt.inner ℝ hJx hperp'
    have h0 : HasDerivWithinAt (fun s => ⟪J s x, eperp s⟫) 0 (Ici t) t := by
      have h3 : (fun s => ⟪J s x, eperp s⟫) = fun _ => (0 : ℝ) := funext fun s => by
        rw [← ContinuousLinearMap.adjoint_inner_right, hperp s, inner_zero_right]
      rw [h3]
      exact hasDerivWithinAt_const _ _ _
    have := (uniqueDiffWithinAt_Ici t).eq_deriv _ h2 h0
    linarith
  -- in operator form: `J̇ᵀ e_⊥ + Jᵀ w = 0`
  have hvec : (Jd†) (eperp t) + ((J t)†) w = 0 := by
    refine ext_inner_left ℝ fun v => ?_
    rw [inner_zero_right, inner_add_right, ContinuousLinearMap.adjoint_inner_right,
      ContinuousLinearMap.adjoint_inner_right]
    exact key v
  -- hence `Jᵀ J (η̇ + ū + ad + b - c) = 0`, and `Jᵀ J` is injective
  have h0 : metric (J t) 0 (ηdot + u + ad + b - c) = metric (J t) 0 0 := by
    have : metric (J t) 0 (ηdot + u + ad + b - c) = -((Jd†) (eperp t) + ((J t)†) w) := by
      rw [metric_apply, hw]
      simp only [zero_pow two_ne_zero, zero_smul, add_zero, map_add, map_sub, map_neg]
      rw [had, hb, hc]
      abel
    rw [this, hvec, neg_zero, map_zero]
  have hz := (metric_bijective 0 hσ hJ).1 h0
  calc ηdot = (ηdot + u + ad + b - c) - u - ad - b + c := by abel
    _ = -u - ad - b + c := by rw [hz]; abel

/-- **Theorem 1(iii)**: on an interval where `ũ⋆ = ū`, with `β < 1` and `c_s > 0` as in (15) and
`r̄_η ≥ sup (‖Ĵ_{s,μ}^† d̂_s - J_s^† d_s‖ + (λ₀ ē_J + L_J) ‖e_⊥‖ / σ̂₀²)`, the bound (14) holds for
`v = ‖η‖`, `a = c_s`, `b = r̄_η / c_s`. The derivative of `η` is derived from the plant (2) by
`eta_dot`; the assumptions are required on the interval only. -/
theorem shape_theorem {J Jh Jd : ℝ → (E →L[ℝ] F)} {η ηdot u ud ad b c : ℝ → E}
    {e eperp dh d : ℝ → F} {lam : ℝ → ℝ} {σ₀ eJ L μ lam0 ξmin β cs rbar t₀ T : ℝ}
    (heJ : 0 ≤ eJ) (hσ : eJ < σ₀) (hlam0 : 0 < lam0) (hξ : 0 < ξmin)
    (hβdef : β = μ ^ 2 / ((σ₀ - eJ) ^ 2 + μ ^ 2) + eJ / (σ₀ - eJ)) (hβ : β < 1)
    (hcsdef : cs = lam0 * ξmin * (1 - β) - L / σ₀) (hcs : 0 < cs)
    -- the gain schedule (9) and Assumption 2(ii), on the interval
    (hlam : ∀ t ∈ Ico t₀ T, lam0 * ξmin ≤ lam t ∧ lam t ≤ lam0)
    (hJ : ∀ t ∈ Ico t₀ T, ∀ x, σ₀ * ‖x‖ ≤ ‖J t x‖) (hE : ∀ t ∈ Ico t₀ T, ‖Jh t - J t‖ ≤ eJ)
    (hJd : ∀ t ∈ Ico t₀ T, ‖Jd t‖ ≤ L) (hJder : ∀ t ∈ Ico t₀ T, HasDerivWithinAt J (Jd t) (Ici t) t)
    -- `η = J_s^† e_s`, defined at all times by the normal equation
    (he : ∀ t, e t = J t (η t) + eperp t) (hperp : ∀ t, ((J t)†) (eperp t) = 0)
    -- the plant (2) with a fixed target and `ũ⋆ = ū`: `ė_s = -(J_s ū + d_s)`
    (hplant : ∀ t ∈ Ico t₀ T, HasDerivWithinAt e (-(J t (u t)) - d t) (Ici t) t)
    -- the nominal law (10) and the terms of `r̄_η` and of `η̇`
    (hu : ∀ t ∈ Ico t₀ T, ((Jh t)†) (Jh t (u t)) + μ ^ 2 • u t = ((Jh t)†) (lam t • e t - dh t))
    (hud : ∀ t ∈ Ico t₀ T, ((Jh t)†) (Jh t (ud t)) + μ ^ 2 • ud t = ((Jh t)†) (dh t))
    (had : ∀ t ∈ Ico t₀ T, ((J t)†) (J t (ad t)) = ((J t)†) (d t))
    (hb : ∀ t ∈ Ico t₀ T, ((J t)†) (J t (b t)) = ((J t)†) (Jd t (η t)))
    (hc : ∀ t ∈ Ico t₀ T, ((J t)†) (J t (c t)) = ((Jd t)†) (eperp t))
    (hrbar : ∀ t ∈ Ico t₀ T, ‖ud t - ad t‖ + (lam0 * eJ + L) * ‖eperp t‖ / (σ₀ - eJ) ^ 2 ≤ rbar)
    (hηc : ContinuousOn η (Icc t₀ T))
    (hη : ∀ t ∈ Ico t₀ T, HasDerivWithinAt η (ηdot t) (Ici t) t) :
    ∀ t ∈ Icc t₀ T,
      ‖η t‖ ≤ rbar / cs + Real.exp (-cs * (t - t₀)) * max (‖η t₀‖ - rbar / cs) 0 := by
  rcases le_or_gt T t₀ with hT | hT
  · -- an interval with one point: the bound reads `‖η t₀‖ ≤ b + max (‖η t₀‖ - b) 0`
    intro t ht
    have : t = t₀ := le_antisymm (ht.2.trans hT) ht.1
    subst this
    rw [sub_self, mul_zero, Real.exp_zero, one_mul]
    linarith [le_max_left (‖η t‖ - rbar / cs) 0]
  have h₀ : t₀ ∈ Ico t₀ T := ⟨le_rfl, hT⟩
  have hr : 0 ≤ rbar := by
    have h1 : 0 ≤ lam0 * eJ + L :=
      add_nonneg (mul_nonneg hlam0.le heJ) ((norm_nonneg _).trans (hJd t₀ h₀))
    have h2 : 0 ≤ (lam0 * eJ + L) * ‖eperp t₀‖ / (σ₀ - eJ) ^ 2 :=
      div_nonneg (mul_nonneg h1 (norm_nonneg _)) (sq_nonneg _)
    linarith [hrbar t₀ h₀, norm_nonneg (ud t₀ - ad t₀)]
  refine norm_comparison hcs (div_nonneg hr hcs.le) hηc fun t ht _ => ⟨hη t ht, ?_⟩
  have hηdot := eta_dot (by linarith) (hJ t ht) he hperp (hJder t ht) (hη t ht) (hplant t ht)
    (had t ht) (hb t ht) (hc t ht)
  have hp := shape_pointwise heJ hσ hlam0 hξ (hlam t ht).1 (hlam t ht).2 (hβdef ▸ hβ) (hJ t ht)
    (hE t ht) (hJd t ht) (he t) (hperp t) (hu t ht) (hud t ht) (had t ht) le_rfl (hb t ht) (hc t ht)
    hηdot
  rw [← hβdef, ← hcsdef] at hp
  have h1 := mul_le_mul_of_nonneg_right (hrbar t ht) (norm_nonneg (η t))
  have h2 : -cs * ‖η t‖ * (‖η t‖ - rbar / cs) = -cs * ‖η t‖ ^ 2 + ‖η t‖ * (cs * (rbar / cs)) := by
    ring
  rw [h2, mul_div_cancel₀ _ hcs.ne']
  linarith

end ThermoformingStability
