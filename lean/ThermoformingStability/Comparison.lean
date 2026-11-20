import ThermoformingStability.Basic

/-!
# The comparison bound (14) (the paper, Sec. V)

If a continuous signal `v` satisfies `v' ≤ -a (v - b)` wherever `v > b`, with `a > 0`, then on
`[t₀, T]`

  `v t ≤ b + exp (-a (t - t₀)) * max (v t₀ - b) 0`.

The paper states (14) for an absolutely continuous `v`. Here `v` is continuous on `[t₀, T]` and has
a right derivative satisfying the inequality at every point of `[t₀, T)` where `v > b`. Theorem 1
uses (14) in two forms: `comparison` for the scalar signal `ε_h h̄ - h` of Theorem 1(i), and
`norm_comparison` for the norms `|ē_ss|` of Theorem 1(ii) and `‖η‖` of Theorem 1(iii), which are
differentiable wherever they exceed `b ≥ 0`.
-/

open Set Filter Topology
open scoped RealInnerProductSpace

namespace ThermoformingStability

/-- Mathlib's fencing theorem `image_le_of_liminf_slope_right_lt_deriv_boundary'`, with the right
derivative of `f` required only at the points where `f` touches the barrier `B`. The proof is
Mathlib's; only the place where the derivative hypothesis is used changes. -/
theorem fence {f f' B B' : ℝ → ℝ} {a b : ℝ} (hf : ContinuousOn f (Icc a b))
    (ha : f a ≤ B a) (hB : ContinuousOn B (Icc a b))
    (hB' : ∀ x ∈ Ico a b, HasDerivWithinAt B (B' x) (Ici x) x)
    (hf' : ∀ x ∈ Ico a b, f x = B x → HasDerivWithinAt f (f' x) (Ici x) x ∧ f' x < B' x) :
    ∀ ⦃x⦄, x ∈ Icc a b → f x ≤ B x := by
  change Icc a b ⊆ { x | f x ≤ B x }
  set s := { x | f x ≤ B x } ∩ Icc a b
  have A : ContinuousOn (fun x => (f x, B x)) (Icc a b) := hf.prodMk hB
  have : IsClosed s := by
    simp only [s, inter_comm]
    exact A.preimage_isClosed_of_isClosed isClosed_Icc OrderClosedTopology.isClosed_le'
  apply this.Icc_subset_of_forall_exists_gt ha
  rintro x ⟨hxB : f x ≤ B x, xab⟩ y hy
  rcases hxB.lt_or_eq with hxB | hxB
  · -- below the barrier: continuity of both sides
    refine nonempty_of_mem (inter_mem ?_ (Ioc_mem_nhdsGT hy))
    have : ∀ᶠ x in 𝓝[Icc a b] x, f x < B x :=
      A x (Ico_subset_Icc_self xab) (IsOpen.mem_nhds (isOpen_lt continuous_fst continuous_snd) hxB)
    have : ∀ᶠ x in 𝓝[>] x, f x < B x := nhdsWithin_le_of_mem (Icc_mem_nhdsGT_of_mem xab) this
    exact this.mono fun y => le_of_lt
  · -- on the barrier: the slopes of `f` stay below those of `B`
    obtain ⟨hfx, hlt⟩ := hf' x xab hxB
    rcases exists_between hlt with ⟨r, hfr, hrB⟩
    have HB : ∀ᶠ z in 𝓝[>] x, r < slope B x z :=
      (hasDerivWithinAt_iff_tendsto_slope' <| lt_irrefl x).1 (hB' x xab).Ioi_of_Ici
        (Ioi_mem_nhds hrB)
    obtain ⟨z, hfz, hzB, hz⟩ : ∃ z, slope f x z < r ∧ r < slope B x z ∧ z ∈ Ioc x y :=
      (hfx.liminf_right_slope_le hfr).and_eventually (HB.and (Ioc_mem_nhdsGT hy)) |>.exists
    refine ⟨z, ?_, hz⟩
    have := (hfz.trans hzB).le
    rwa [slope_def_field, slope_def_field, div_le_div_iff_of_pos_right (sub_pos.2 hz.1), hxB,
      sub_le_sub_iff_right] at this

/-- **The comparison bound (14).** -/
theorem comparison {v v' : ℝ → ℝ} {a b t₀ T : ℝ} (ha : 0 < a) (hv : ContinuousOn v (Icc t₀ T))
    (hv' : ∀ t ∈ Ico t₀ T, b < v t →
      HasDerivWithinAt v (v' t) (Ici t) t ∧ v' t ≤ -a * (v t - b)) :
    ∀ t ∈ Icc t₀ T, v t ≤ b + Real.exp (-a * (t - t₀)) * max (v t₀ - b) 0 := by
  intro t ht
  set c := max (v t₀ - b) 0 with hc_def
  have hc : 0 ≤ c := le_max_right _ _
  have hc0 : v t₀ - b ≤ c := le_max_left _ _
  -- fence `v` by `b + ε + (c + ε) exp (-a (s - t₀))`, for every `ε > 0`
  have key : ∀ ε > 0, v t ≤ b + ε + (c + ε) * Real.exp (-a * (t - t₀)) := by
    intro ε hε
    have hBd : ∀ s, HasDerivAt (fun s => b + ε + (c + ε) * Real.exp (-a * (s - t₀)))
        ((c + ε) * (Real.exp (-a * (s - t₀)) * -a)) s := by
      intro s
      have h1 : HasDerivAt (fun s => -a * (s - t₀)) (-a) s := by
        simpa using ((hasDerivAt_id s).sub_const t₀).const_mul (-a)
      exact (h1.exp.const_mul (c + ε)).const_add (b + ε)
    refine fence (f := v) (f' := v') hv ?_ (fun s _ => (hBd s).continuousAt.continuousWithinAt)
      (fun s _ => (hBd s).hasDerivWithinAt) ?_ ht
    · show v t₀ ≤ b + ε + (c + ε) * Real.exp (-a * (t₀ - t₀))
      rw [sub_self, mul_zero, Real.exp_zero, mul_one]
      linarith
    · intro s hs hvs
      have hvs' : v s = b + ε + (c + ε) * Real.exp (-a * (s - t₀)) := hvs
      have hE : 0 < Real.exp (-a * (s - t₀)) := Real.exp_pos _
      have hpos : 0 ≤ (c + ε) * Real.exp (-a * (s - t₀)) :=
        mul_nonneg (by linarith) hE.le
      have hb : b < v s := by rw [hvs']; linarith
      obtain ⟨hd, hle⟩ := hv' s hs hb
      refine ⟨hd, ?_⟩
      show v' s < (c + ε) * (Real.exp (-a * (s - t₀)) * -a)
      rw [hvs'] at hle
      have haε : 0 < a * ε := mul_pos ha hε
      linarith
  -- let `ε → 0`
  have hexp : Real.exp (-a * (t - t₀)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have := mul_nonneg ha.le (sub_nonneg.2 ht.1)
    linarith
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have h := key (δ / 2) (by positivity)
  have hδE := mul_le_mul_of_nonneg_left hexp hδ.le
  linarith

/-- **The comparison bound (14) for a norm.** If `⟪x, ẋ⟫ ≤ -a ‖x‖ (‖x‖ - b)` wherever
`‖x‖ > b ≥ 0`, then (14) holds for `v = ‖x‖`, since `d/dt ‖x‖ = ⟪x, ẋ⟫ / ‖x‖` wherever `x ≠ 0`. -/
theorem norm_comparison {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {x xdot : ℝ → E} {a b t₀ T : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (hx : ContinuousOn x (Icc t₀ T))
    (hx' : ∀ t ∈ Ico t₀ T, b < ‖x t‖ →
      HasDerivWithinAt x (xdot t) (Ici t) t ∧ ⟪x t, xdot t⟫ ≤ -a * ‖x t‖ * (‖x t‖ - b)) :
    ∀ t ∈ Icc t₀ T, ‖x t‖ ≤ b + Real.exp (-a * (t - t₀)) * max (‖x t₀‖ - b) 0 := by
  refine comparison (v := fun s => ‖x s‖) (v' := fun s => ⟪x s, xdot s⟫ / ‖x s‖) ha hx.norm ?_
  intro t ht hlt
  have hlt' : b < ‖x t‖ := hlt
  have hn : 0 < ‖x t‖ := hb.trans_lt hlt'
  obtain ⟨hd, hle⟩ := hx' t ht hlt'
  refine ⟨?_, ?_⟩
  · -- `‖x‖ = √(‖x‖²)`, differentiable where `x ≠ 0`
    convert (hd.norm_sq).sqrt (pow_pos hn 2).ne' using 1
    · funext y
      simp
    · show ⟪x t, xdot t⟫ / ‖x t‖ = 2 * ⟪x t, xdot t⟫ / (2 * √(‖x t‖ ^ 2))
      rw [Real.sqrt_sq (norm_nonneg _), mul_div_mul_left _ _ two_ne_zero]
  · show ⟪x t, xdot t⟫ / ‖x t‖ ≤ -a * (‖x t‖ - b)
    rw [div_le_iff₀ hn]
    linarith

end ThermoformingStability
