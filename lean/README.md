# Lean formalization of the analysis (Sec. V)

A Lean 4 / Mathlib formalization of the analysis in Sec. V of the paper: the comparison bound (14),
the three rows of Theorem 1 with condition (15), the estimation bound `ē_J`, and the projection
property of the CBF-QP (13).

The theorems are **conditional**. Their hypotheses encode Assumptions 1 and 2 and the regularity
of the closed-loop signals, and the theorems prove that the bounds of the paper follow from them.
The formalization does not check that the assumptions hold for the simulated sheet (or for any
physical sheet), and it says nothing about the numerical results.

## Paper statements and Lean theorems

All names are in the namespace `ThermoformingStability`; files are in `ThermoformingStability/`.

| Paper (Sec. V) | Lean | File |
|---|---|---|
| Comparison bound (14), for a scalar signal and for a norm | `comparison`, `norm_comparison` (auxiliary: `fence`) | `Comparison.lean` |
| Theorem 1(i), loads: (14) with `v = ε_h h̄ - h`, `a = α`, `b = r̄_h/α` | `barrier_rate`, `loads_bound` | `Loads.lean` |
| Theorem 1(i): a load that starts within its limit stays within it | `loads_invariant` | `Loads.lean` |
| Theorem 1(ii), temperature: (14) with `v = \|ē_ss\|`, `a = k̄_I m_e`, `b = Δ̄ + L⋆ρ⋆/(k̄_I m_e)` | `ess_signs`, `gate_free`, `temperature_bound` | `Temperature.lean` |
| Theorem 1(ii): `\|ē\| ≤ \|ē_ss\| + Δ̄` | `mean_error_le` | `Temperature.lean` |
| Proof of Theorem 1(iii): `η̇` along the plant (2) | `eta_dot` | `Shape.lean` |
| Proof of Theorem 1(iii): `σ_min(Ĵ_s) ≥ σ̂₀`, the eigenvalue and norm bounds, the `e_⊥` terms | `perturbed_lower`, `dls_first`, `dls_norm`, `dls_perp`, `pinv_dot` | `Shape.lean` |
| Proof of Theorem 1(iii): `⟨η, η̇⟩ ≤ -c_s‖η‖² + r̄_η‖η‖` at a fixed time | `shape_pointwise` | `Shape.lean` |
| Theorem 1(iii), shape: (14) with `v = ‖η‖`, `a = c_s`, `b = r̄_η/c_s` under (15) | `shape_theorem` | `Shape.lean` |
| `ē_J = ε₀ + ℓ⁻¹(L₀Δt + γν̄/δ_q)` for the updates (8.3)-(8.4), initialized at the prior | `secant_contraction`, `secant_step`, `secant_step_le`, `estimator_bound`, `estimator_bound_of_updates` | `Estimator.lean` |
| Projection property of (13): `ũ⋆ᵀHū ≥ ũ⋆ᵀHũ⋆` when the zero command is feasible | `qp_projection`, `qp_ball` | `Projection.lean` |
| `d/dt ‖e_s‖² ≤ -2ũ⋆ᵀHũ⋆/λ ≤ 0` for exact estimates without drift | `shape_error_rate`, `shape_error_rate_qp` | `Projection.lean` |

The proofs follow those of the paper. Rows (ii) and (iii) both use `norm_comparison` (for
`x = ē_ss ∈ ℝ` and `x = η`). Row (ii) uses the paper's argument that the projection in (7) acts
only where `ē` and `ē_ss` have opposite signs. Row (iii) splits
`ū + Ĵ_{s,μ}^† d̂_s = λ(x₁ + x₂ + x₃)` and bounds each term with one lemma.

## What is assumed rather than derived

- Regularity: each closed-loop signal is continuous and has the stated right derivative, and
  `J_s` has the right derivative `J̇_s`. In (ii), the chain rule for `z(t) = ē_ss(ζ(t), t)` is a
  hypothesis. In (iii), `η̇` is derived from the plant (2) with a fixed target and `ũ⋆ = ū`.
- (14) is proved for a continuous `v` with a right derivative satisfying the inequality at every
  point where `v > b`, rather than for an absolutely continuous `v`.
- (i) uses the conditions (12) as hard constraints of (13) (Assumption 2(i)); while a slack
  variable is positive, the bound does not apply.
- `ē_J` is a per-period bound (indexed by `k : ℕ`). Assumption 2(ii) used in (iii) is the
  continuous-time bound `‖Ĵ_s(t) - J_s(t)‖ ≤ ē_J`; the step between the two (sample and hold) is
  not formalized.
- The estimation bound is stated for one output block at a time, so it applies to `J_s` and `J_w`
  separately. For the stacked `J = [J_s; J_w]` it requires every update to act on all rows, as
  (8.3) is written; an update that skips a block (as `thermoshape/estimation.py` does for
  implausible shape responses) keeps the bound of each block, not of the stacked error.

## Modeling choices

- `E` (inputs, `ℝ¹²`) and `F` (features, `ℝ^{3K}`) are arbitrary finite-dimensional real inner
  product spaces.
- `σ_min(J_s) ≥ σ₀` is stated as `σ₀‖x‖ ≤ ‖J_s x‖` for all `x`; with `σ₀ > 0` this includes full
  column rank.
- Pseudoinverses enter through normal equations, so no matrix is inverted: `x = J^†v` is
  `JᵀJx = Jᵀv`, and `x = Ĵ_{s,μ}^†v` is `(ĴᵀĴ + μ²I)x = Ĵᵀv` (`metric`).
- Assumptions are required on the interval `[t₀, T)` only, and those on `ē_ss(·, t)` on `[0, 1]`
  only. The Lean names call the heat-input authority `ζ` the gate (`gate_free`, `hgate`).

## Build

Requirements: [elan](https://github.com/leanprover/elan), the Lean toolchain manager. The toolchain
(Lean v4.36.0, `lean-toolchain`) and Mathlib (commit `35f4946`, `lake-manifest.json`) are pinned.

```
cd lean
lake exe cache get   # downloads the compiled Mathlib (about 5 GB unpacked)
lake build           # builds ThermoformingStability with no errors or warnings
```

`lake exe cache get` can fail on a flaky connection; running it again fetches the missing files.

**Windows.** `ThermoformingStability/Basic.lean` imports only the Mathlib modules it needs, instead
of `import Mathlib`. In a deep checkout directory, the 260-character path limit can make
`lake exe cache get` fail to unpack one deeply nested Mathlib file; the build does not use that
module, so the error can be ignored. Cloning into a short path avoids it.

## Checking the axioms

The sources contain no `sorry`, `admit`, `axiom`, `native_decide` or `unsafe`. To list the axioms
of a theorem, write a file such as `Axioms.lean`:

```lean
import ThermoformingStability

#print axioms ThermoformingStability.comparison
#print axioms ThermoformingStability.loads_invariant
#print axioms ThermoformingStability.temperature_bound
#print axioms ThermoformingStability.shape_theorem
#print axioms ThermoformingStability.estimator_bound_of_updates
#print axioms ThermoformingStability.shape_error_rate_qp
```

and run `lake env lean path/to/Axioms.lean` from `lean/`. Every declaration of the project
depends only on Lean's standard axioms:

```
'ThermoformingStability.shape_theorem' depends on axioms: [propext, Classical.choice, Quot.sound]
```

A `sorry` anywhere in a proof would appear in this list as `sorryAx`.
