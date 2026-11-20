import ThermoformingStability.Comparison

/-!
# Theorem 1(i): gripper loads (the paper, Sec. V)

For each barrier `h` of (11), the condition (12) at the applied command reads
`p̂ - ε_J |p̂| ≥ -α (h - ε_h h̄)`, and Assumption 2(i) bounds the prediction error by
`ḣ ≥ p̂ - ε_J |p̂| - r̄`. Then `v = ε_h h̄ - h` satisfies (14) with `a = α` and `b = r̄ / α`, and,
if `r̄ ≤ α ε_h h̄`, a barrier that starts nonnegative stays nonnegative (the load stays within its
limit). The conditions (12) must hold as hard constraints of the QP (13), as in Assumption 2(i)
(feasible without slack): a positive slack relaxes them, and the statement then no longer applies.
-/

open Set

namespace ThermoformingStability

/-- The rate inequality of the proof of Theorem 1(i): `ḣ ≥ -α (h - ε_h h̄) - r̄`. -/
lemma barrier_rate {p εJ α h εh hbar hdot rbar : ℝ}
    (hrow : -α * (h - εh * hbar) ≤ p - εJ * |p|) (hpred : p - εJ * |p| - rbar ≤ hdot) :
    -α * (h - εh * hbar) - rbar ≤ hdot := by
  linarith

/-- **Theorem 1(i)**: the bound (14) for `v = ε_h h̄ - h`, `a = α`, `b = r̄ / α`. -/
theorem loads_bound {h h' p : ℝ → ℝ} {α εJ εh hbar rbar t₀ T : ℝ} (hα : 0 < α)
    (hh : ContinuousOn h (Icc t₀ T)) (hd : ∀ t ∈ Ico t₀ T, HasDerivWithinAt h (h' t) (Ici t) t)
    (hrow : ∀ t ∈ Ico t₀ T, -α * (h t - εh * hbar) ≤ p t - εJ * |p t|)
    (hpred : ∀ t ∈ Ico t₀ T, p t - εJ * |p t| - rbar ≤ h' t) :
    ∀ t ∈ Icc t₀ T, εh * hbar - h t ≤
      rbar / α + Real.exp (-α * (t - t₀)) * max (εh * hbar - h t₀ - rbar / α) 0 := by
  refine comparison (v := fun s => εh * hbar - h s) (v' := fun s => -h' s) hα
    (continuousOn_const.sub hh) fun t ht _ => ⟨(hd t ht).const_sub _, ?_⟩
  show -h' t ≤ -α * (εh * hbar - h t - rbar / α)
  have := barrier_rate (hrow t ht) (hpred t ht)
  have hα' : α * (rbar / α) = rbar := mul_div_cancel₀ rbar hα.ne'
  linarith

/-- **Theorem 1(i), invariance**: with `r̄ ≤ α ε_h h̄`, every gripper load that starts within its
limit (`h ≥ 0`) remains within it. -/
theorem loads_invariant {h h' p : ℝ → ℝ} {α εJ εh hbar rbar t₀ T : ℝ} (hα : 0 < α)
    (hh : ContinuousOn h (Icc t₀ T)) (hd : ∀ t ∈ Ico t₀ T, HasDerivWithinAt h (h' t) (Ici t) t)
    (hrow : ∀ t ∈ Ico t₀ T, -α * (h t - εh * hbar) ≤ p t - εJ * |p t|)
    (hpred : ∀ t ∈ Ico t₀ T, p t - εJ * |p t| - rbar ≤ h' t)
    (hr : rbar ≤ α * εh * hbar) (h0 : 0 ≤ h t₀) :
    ∀ t ∈ Icc t₀ T, 0 ≤ h t := by
  intro t ht
  have hb := loads_bound hα hh hd hrow hpred t ht
  have hbα : rbar / α ≤ εh * hbar := by
    rw [div_le_iff₀ hα]
    linarith
  have hm : max (εh * hbar - h t₀ - rbar / α) 0 ≤ εh * hbar - rbar / α :=
    max_le (by linarith) (by linarith)
  have hm0 : 0 ≤ max (εh * hbar - h t₀ - rbar / α) 0 := le_max_right _ _
  have hE : Real.exp (-α * (t - t₀)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have := mul_nonneg hα.le (sub_nonneg.2 ht.1)
    linarith
  have := (mul_le_of_le_one_left hm0 hE).trans hm
  linarith

end ThermoformingStability
