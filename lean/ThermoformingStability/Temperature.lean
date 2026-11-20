import ThermoformingStability.Comparison

/-!
# Theorem 1(ii): temperature (the paper, Sec. V)

Assumption 1: after a transient, the mean temperature error is `ē = ē_ss(ζ, t) + Δ` with
`|Δ| ≤ Δ̄`; the map `ē_ss(·, t)` is differentiable with slope at most `-m_e < 0` and vanishes at
some `ζ⋆(t) ∈ (0, 1)`; and `|∂_t ē_ss| ≤ L_⋆ ρ_⋆`. By (7), the heat-input authority `ζ` (called
the gate in the Lean names) follows `ζ̇ = k̄_I ē`, projected onto `[0, 1]`: the projection can only
stop `ζ` when it is saturated and `ē` pushes it out.

With `z = ē_ss(ζ(t), t)`, the proof is the paper's: the projection is active only where `ē` and `z`
have opposite signs, hence only where `|z| ≤ Δ̄`; elsewhere `z ż ≤ -a |z| (|z| - b)`, which is
(14) for `|z|` (`norm_comparison` on `ℝ`).

Taken as hypotheses (not derived here): the chain rule for `z(t)`, i.e. its right derivative is
`∂_ζ ē_ss · ζ̇ + ∂_t ē_ss`, and the continuity of `z`.
-/

open Set
open scoped RealInnerProductSpace

namespace ThermoformingStability

/-- Since `ζ⋆(t) ∈ (0, 1)`: on `[0, 1]`, `ē_ss(·, t)` decreases strictly and vanishes inside, so it
is negative at `ζ = 1` (full heat input) and positive at `ζ = 0`. -/
lemma ess_signs {ess slope : ℝ → ℝ → ℝ} {me t : ℝ} (hme : 0 < me)
    (hslope : ∀ x ∈ Icc (0 : ℝ) 1, HasDerivAt (fun y => ess y t) (-slope x t) x)
    (hm : ∀ x ∈ Icc (0 : ℝ) 1, me ≤ slope x t) (hzero : ∃ s ∈ Ioo (0 : ℝ) 1, ess s t = 0) :
    ess 1 t < 0 ∧ 0 < ess 0 t := by
  have hanti : StrictAntiOn (fun y => ess y t) (Icc 0 1) :=
    strictAntiOn_of_deriv_neg (convex_Icc 0 1)
      (fun x hx => (hslope x hx).continuousAt.continuousWithinAt)
      (fun x hx => by
        have hx' := interior_subset hx
        rw [(hslope x hx').deriv]
        linarith [hm x hx'])
  obtain ⟨s, ⟨hs0, hs1⟩, hs⟩ := hzero
  have h1 : ess 1 t < ess s t := hanti ⟨hs0.le, hs1.le⟩ ⟨zero_le_one, le_rfl⟩ hs1
  have h0 : ess s t < ess 0 t := hanti ⟨le_rfl, zero_le_one⟩ ⟨hs0.le, hs1.le⟩ hs0
  exact ⟨by linarith, by linarith⟩

/-- The projection in (7) is active only where `ē` and `z = ē_ss` have opposite signs: if
`z ē > 0`, then `ζ` is not saturated and pushed outward. -/
lemma gate_free {ess : ℝ → ℝ → ℝ} {ζ e t : ℝ} (hsign : ess 1 t < 0 ∧ 0 < ess 0 t)
    (hpos : 0 < ess ζ t * e) : ¬((ζ = 1 ∧ 0 < e) ∨ (ζ = 0 ∧ e < 0)) := by
  rintro (⟨rfl, he⟩ | ⟨rfl, he⟩)
  · nlinarith [hsign.1]
  · nlinarith [hsign.2]

/-- **Theorem 1(ii)**: the bound (14) for `v = |ē_ss(ζ, t)|`, `a = k̄_I m_e` and
`b = Δ̄ + L_⋆ ρ_⋆ / (k̄_I m_e)` (here `kI` is `k̄_I` and `Lρ` is `L_⋆ ρ_⋆`), on an interval where
Assumption 1 holds. The map `ē_ss(·, t)` is constrained on `[0, 1]` only. -/
theorem temperature_bound {ess slope : ℝ → ℝ → ℝ} {ζ ζdot p Δ ebar : ℝ → ℝ}
    {kI me Δbar Lρ t₀ T : ℝ} (hk : 0 < kI) (hme : 0 < me)
    -- `ζ` stays in `[0, 1]`
    (hζ : ∀ t ∈ Ico t₀ T, ζ t ∈ Icc (0 : ℝ) 1)
    -- Assumption 1, on the interval
    (he : ∀ t ∈ Ico t₀ T, ebar t = ess (ζ t) t + Δ t) (hΔ : ∀ t ∈ Ico t₀ T, |Δ t| ≤ Δbar)
    (hslope : ∀ t ∈ Ico t₀ T, ∀ x ∈ Icc (0 : ℝ) 1, HasDerivAt (fun y => ess y t) (-slope x t) x)
    (hm : ∀ t ∈ Ico t₀ T, ∀ x ∈ Icc (0 : ℝ) 1, me ≤ slope x t)
    (hzero : ∀ t ∈ Ico t₀ T, ∃ s ∈ Ioo (0 : ℝ) 1, ess s t = 0) (hp : ∀ t ∈ Ico t₀ T, |p t| ≤ Lρ)
    -- the projected integral law of (7): unprojected unless saturated and pushed outward
    (hgate : ∀ t ∈ Ico t₀ T,
      ¬((ζ t = 1 ∧ 0 < ebar t) ∨ (ζ t = 0 ∧ ebar t < 0)) → ζdot t = kI * ebar t)
    -- chain rule for `z(t) = ē_ss(ζ(t), t)`, with `p = ∂_t ē_ss`
    (hz : ∀ t ∈ Ico t₀ T,
      HasDerivWithinAt (fun s => ess (ζ s) s) (-slope (ζ t) t * ζdot t + p t) (Ici t) t)
    (hzc : ContinuousOn (fun s => ess (ζ s) s) (Icc t₀ T)) :
    ∀ t ∈ Icc t₀ T, |ess (ζ t) t| ≤ (Δbar + Lρ / (kI * me)) +
      Real.exp (-(kI * me) * (t - t₀)) * max (|ess (ζ t₀) t₀| - (Δbar + Lρ / (kI * me))) 0 := by
  set b := Δbar + Lρ / (kI * me) with hb_def
  rcases le_or_gt T t₀ with hT | hT
  · -- an interval with one point: the bound reads `|z t₀| ≤ b + max (|z t₀| - b) 0`
    intro t ht
    have : t = t₀ := le_antisymm (ht.2.trans hT) ht.1
    subst this
    rw [sub_self, mul_zero, Real.exp_zero, one_mul]
    linarith [le_max_left (|ess (ζ t) t| - b) 0]
  have h₀ : t₀ ∈ Ico t₀ T := ⟨le_rfl, hT⟩
  have ha : 0 < kI * me := mul_pos hk hme
  have hΔ0 : 0 ≤ Δbar := (abs_nonneg _).trans (hΔ t₀ h₀)
  have hbΔ : Δbar ≤ b :=
    le_add_of_nonneg_right (div_nonneg ((abs_nonneg _).trans (hp t₀ h₀)) ha.le)
  have hab : kI * me * b = kI * me * Δbar + Lρ := by rw [hb_def, mul_add, mul_div_cancel₀ _ ha.ne']
  have key := norm_comparison (x := fun s => ess (ζ s) s)
    (xdot := fun s => -slope (ζ s) s * ζdot s + p s) ha (hΔ0.trans hbΔ) hzc fun t ht hlt => by
      refine ⟨hz t ht, ?_⟩
      have hlt' : b < |ess (ζ t) t| := by simpa [Real.norm_eq_abs] using hlt
      show ⟪ess (ζ t) t, -slope (ζ t) t * ζdot t + p t⟫ ≤
        -(kI * me) * ‖ess (ζ t) t‖ * (‖ess (ζ t) t‖ - b)
      rw [Real.inner_apply, Real.norm_eq_abs]
      set z := ess (ζ t) t
      -- `z ē ≥ |z| (|z| - Δ̄) > 0`: the projection is inactive
      have hzΔ : -(|z| * Δbar) ≤ z * Δ t := by
        have := neg_abs_le (z * Δ t)
        rw [abs_mul] at this
        nlinarith [mul_le_mul_of_nonneg_left (hΔ t ht) (abs_nonneg z)]
      have hze : |z| * (|z| - Δbar) ≤ z * ebar t := by
        rw [he t ht]
        nlinarith [sq_abs z]
      have hpos : 0 < z * ebar t := lt_of_lt_of_le (mul_pos (by linarith) (by linarith)) hze
      have hsign := ess_signs hme (hslope t ht) (hm t ht) (hzero t ht)
      rw [hgate t ht (gate_free hsign hpos)]
      -- `z ż = -m k̄_I z ē + z ∂_t ē_ss ≤ -m_e k̄_I |z| (|z| - Δ̄) + |z| L_⋆ ρ_⋆`
      have h1 : 0 ≤ (slope (ζ t) t - me) * kI * (z * ebar t) :=
        mul_nonneg (mul_nonneg (sub_nonneg.2 (hm t ht _ (hζ t ht))) hk.le) hpos.le
      have h2 := mul_le_mul_of_nonneg_left hze (mul_pos hme hk).le
      have h3 : z * p t ≤ |z| * Lρ :=
        (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hp t ht) (abs_nonneg z))
      have h4 : |z| * (kI * me * b) = |z| * (kI * me * Δbar + Lρ) := by rw [hab]
      linarith
  simpa only [Real.norm_eq_abs] using key

/-- **Theorem 1(ii), mean error**: `|ē| ≤ |ē_ss| + Δ̄`. -/
lemma mean_error_le {x Δ Δbar : ℝ} (hΔ : |Δ| ≤ Δbar) : |x + Δ| ≤ |x| + Δbar :=
  (abs_add_le x Δ).trans (by linarith)

end ThermoformingStability
