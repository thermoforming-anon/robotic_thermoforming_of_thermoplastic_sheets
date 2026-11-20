import ThermoformingStability.Basic

/-!
# The projection property of the CBF-QP (13) (the paper, Sec. V, after Theorem 1)

`ũ⋆` minimizes `½ (ũ - ū)ᵀ H (ũ - ū)` over the convex feasible set `C` of (13). If `0 ∈ C`, then
`ũ⋆ᵀ H ū ≥ ũ⋆ᵀ H ũ⋆`, i.e. `ũ⋆` lies in the `H`-ball whose diameter joins `0` and `ū`. For exact
estimates without drift (`H ū = λ Jᵀ e_s`, `ė_s = -J ũ⋆`), the shape error then satisfies
`d/dt ‖e_s‖² = 2 ⟪e_s, -J ũ⋆⟫ ≤ -2 ũ⋆ᵀ H ũ⋆ / λ ≤ 0`.
-/

open scoped RealInnerProductSpace InnerProduct

namespace ThermoformingStability

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Projection property**: `ũ⋆ᵀ H ũ⋆ ≤ ũ⋆ᵀ H ū` when the feasible set contains the zero
command. -/
theorem qp_projection {H : E →L[ℝ] E} {C : Set E} {ubar ustar : E}
    (hsym : ∀ x y, ⟪H x, y⟫ = ⟪x, H y⟫) (hpos : ∀ x, 0 ≤ ⟪H x, x⟫)
    (hC : Convex ℝ C) (h0 : (0 : E) ∈ C) (hstar : ustar ∈ C)
    (hmin : ∀ u ∈ C, ⟪H (ustar - ubar), ustar - ubar⟫ ≤ ⟪H (u - ubar), u - ubar⟫) :
    ⟪H ustar, ustar⟫ ≤ ⟪H ustar, ubar⟫ := by
  have hs1 : ⟪H ubar, ustar⟫ = ⟪H ustar, ubar⟫ := by rw [hsym, real_inner_comm]
  -- moving from `ũ⋆` toward `0` does not lower the cost: `2 K ≤ t Q` for `t ∈ (0, 1]`
  have key : ∀ t : ℝ, 0 < t → t ≤ 1 →
      2 * (⟪H ustar, ustar⟫ - ⟪H ustar, ubar⟫) ≤ t * ⟪H ustar, ustar⟫ := by
    intro t ht ht1
    have hmem : (1 - t) • ustar ∈ C := by
      have := hC hstar h0 (by linarith : (0 : ℝ) ≤ 1 - t) ht.le (by ring)
      simpa using this
    have h := hmin _ hmem
    simp only [map_sub, map_smul, inner_sub_left, inner_sub_right, real_inner_smul_left,
      real_inner_smul_right] at h
    rw [hs1] at h
    have h' : t * (2 * (⟪H ustar, ustar⟫ - ⟪H ustar, ubar⟫)) ≤ t * (t * ⟪H ustar, ustar⟫) := by
      nlinarith
    exact le_of_mul_le_mul_left h' ht
  by_contra hcon
  rw [not_le] at hcon
  have hQ := hpos ustar
  set Q := ⟪H ustar, ustar⟫
  set K := Q - ⟪H ustar, ubar⟫ with hK
  have hKpos : 0 < K := by linarith
  have hQ1 : 0 < Q + 1 := by linarith
  have ht : 0 < min 1 (K / (Q + 1)) := lt_min one_pos (div_pos hKpos hQ1)
  have htK : min 1 (K / (Q + 1)) * (Q + 1) ≤ K :=
    (le_div_iff₀ hQ1).1 (min_le_right _ _)
  have := key (min 1 (K / (Q + 1))) ht (min_le_left _ _)
  nlinarith

/-- The applied command lies in the `H`-ball whose diameter joins `0` and `ū`. -/
theorem qp_ball {H : E →L[ℝ] E} {ubar ustar : E} (hsym : ∀ x y, ⟪H x, y⟫ = ⟪x, H y⟫)
    (hproj : ⟪H ustar, ustar⟫ ≤ ⟪H ustar, ubar⟫) :
    ⟪H (ustar - (1 / 2 : ℝ) • ubar), ustar - (1 / 2 : ℝ) • ubar⟫ ≤
      ⟪H ((1 / 2 : ℝ) • ubar), (1 / 2 : ℝ) • ubar⟫ := by
  have hs1 : ⟪H ubar, ustar⟫ = ⟪H ustar, ubar⟫ := by rw [hsym, real_inner_comm]
  simp only [map_sub, map_smul, inner_sub_left, inner_sub_right, real_inner_smul_left,
    real_inner_smul_right, hs1]
  linarith

variable [CompleteSpace E] [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- **The shape error does not increase** for exact estimates without drift: with `H ū = λ Jᵀ e_s`,
the projection property, and the plant `ė_s = -J ũ⋆`, the derivative of `‖e_s‖²` at `t` is
`2 ⟪e_s, ė_s⟫ ≤ -2 ũ⋆ᵀ H ũ⋆ / λ ≤ 0`. -/
theorem shape_error_rate {J : E →L[ℝ] F} {H : E →L[ℝ] E} {e : ℝ → F} {ubar ustar : E} {lam t : ℝ}
    (hlam : 0 < lam) (hsym : ∀ x y, ⟪H x, y⟫ = ⟪x, H y⟫) (hpos : ∀ x, 0 ≤ ⟪H x, x⟫)
    (hnom : H ubar = lam • (J†) (e t)) (hproj : ⟪H ustar, ustar⟫ ≤ ⟪H ustar, ubar⟫)
    (hplant : HasDerivAt e (-J ustar) t) :
    HasDerivAt (fun s => ‖e s‖ ^ 2) (2 * ⟪e t, -J ustar⟫) t ∧
      2 * ⟪e t, -J ustar⟫ ≤ -2 * ⟪H ustar, ustar⟫ / lam ∧ -2 * ⟪H ustar, ustar⟫ / lam ≤ 0 := by
  have h1 : ⟪e t, J ustar⟫ = ⟪H ustar, ubar⟫ / lam := by
    rw [← ContinuousLinearMap.adjoint_inner_left]
    have : (J†) (e t) = lam⁻¹ • H ubar := by
      rw [hnom, smul_smul, inv_mul_cancel₀ hlam.ne', one_smul]
    rw [this, real_inner_smul_left, hsym, real_inner_comm]
    ring
  have h2 := div_le_div_of_nonneg_right hproj hlam.le
  have e2 : -2 * ⟪H ustar, ustar⟫ / lam = -2 * (⟪H ustar, ustar⟫ / lam) := by ring
  refine ⟨hplant.norm_sq, ?_, ?_⟩
  · rw [inner_neg_right, h1, e2]
    linarith
  · have : 0 ≤ ⟪H ustar, ustar⟫ / lam := div_nonneg (hpos ustar) hlam.le
    rw [e2]
    linarith

/-- The two results chained: if the QP (13) returns `ũ⋆` while the zero command is feasible, the
shape error does not increase (exact estimates, no drift). -/
theorem shape_error_rate_qp {J : E →L[ℝ] F} {H : E →L[ℝ] E} {C : Set E} {e : ℝ → F}
    {ubar ustar : E} {lam t : ℝ}
    (hlam : 0 < lam) (hsym : ∀ x y, ⟪H x, y⟫ = ⟪x, H y⟫) (hpos : ∀ x, 0 ≤ ⟪H x, x⟫)
    (hC : Convex ℝ C) (h0 : (0 : E) ∈ C) (hstar : ustar ∈ C)
    (hmin : ∀ u ∈ C, ⟪H (ustar - ubar), ustar - ubar⟫ ≤ ⟪H (u - ubar), u - ubar⟫)
    (hnom : H ubar = lam • (J†) (e t)) (hplant : HasDerivAt e (-J ustar) t) :
    HasDerivAt (fun s => ‖e s‖ ^ 2) (2 * ⟪e t, -J ustar⟫) t ∧ 2 * ⟪e t, -J ustar⟫ ≤ 0 := by
  obtain ⟨hd, h1, h2⟩ :=
    shape_error_rate hlam hsym hpos hnom (qp_projection hsym hpos hC h0 hstar hmin) hplant
  exact ⟨hd, h1.trans h2⟩

end ThermoformingStability
