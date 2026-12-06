# Four-Lever Opt-In Solver & Evaluator API Design (Tier 3 Gate)

This document records the architecture, design alternatives, information-hiding boundaries, API evolution contract, caller inventory, and rollback plan for the opt-in modules introduced on `feat/four-levers-vs-gil` relative to baseline `58e78b0`.

## 1. Risk Tier Classification and Scope

- **Risk Tier:** Tier 3 (new and hardened public opt-in solver and evaluator APIs with numerical, serialization, and cross-module contract surfaces).
- **Additive Boundary:** The legacy solver accepts the shared point-rejection signal. All 17 golden trajectories remain bit-identical.
- **Public Modules & Entry Points:**
  1. `simsopt_alm.adaptive`: `AdaptiveALMSettings`, `AdaptiveALMCheckpoint`, `AdaptiveALMOuterRecord`, `AdaptiveALMResult`, `fourier_sobolev_scales`, `minimize_adaptive_alm`.
  2. `simsopt_alm.sqp`: `SQPSettings`, `KKTWitness`, `SQPOuterRecord`, `SQPResult`, `HybridALMSQPResult`, `nonnegative_kkt_witness`, `minimize_boxed_sqp`, `minimize_alm_sqp_hybrid`.
  3. `simsopt_alm.signed_constraints`: `distance_kernel_stats`, `reset_distance_kernel_stats`, plus optional `num_basecurves` symmetry-orbit reduction in `smooth_min_curve_curve_signed_constraint`.
  4. `simsopt_alm.jax_evaluator`: `Stage2JAXSpec`, `Stage2JAXEvaluator`, `stage2_spec_from_simsopt`.
  5. `simsopt_alm.continuation`: `ContinuationStage`, `StageResult`, `StageBudgetExceeded`, `ContinuationResult`, `anneal_temperature_schedule`, `arclength_variation_curve_objective`, `arclength_variation_value_and_grad`, `prolongate_curve_fourier_coeffs`, `prolongate_fourier_dofs`, `run_continuation`, `transfer_curve_and_current_dofs`.

## 2. Named Abstractions and Design-It-Twice Comparisons

### 2.1 Dynamic-Reference PHR ALM (`simsopt_alm.adaptive`)
- **Abstraction:** Outer Powell–Hestenes–Rockafellar (PHR) augmented Lagrangian loop re-normalized per outer iteration by the current objective reference `max(|f(x_k)|, reference_floor)`, with adaptive penalty relaxation, Fourier-Sobolev diagonal coordinate scaling, explicit safety margins (`constraint_margins`), topological gating (`topological_constraint_indices`, `topological_check_fn`), and JSON checkpointing.
- **Compared Approaches:**
  1. *Fixed objective scale with monotonic penalty growth (legacy `minimize_alm`):* Preserves legacy contracts and golden replays, but when stellarator squared flux drops `10^2-10^4x`, fixed physical penalty becomes stiff and stalls late descent.
  2. *Dynamic reference with hard physical penalty floor while infeasible (`infeasible_penalty_floor`, evaluated and rolled back):* Prevented penalty decay when infeasible, but caused a `133x` relative-penalty jump on HSX as flux dropped `26x`, trapping coils in a `3x-7x` higher-flux valley.
  3. *Chosen — Dynamic reference without physical floor, plus directional bad-trial barrier:* Keeps the penalty proportional to the live objective scale (`relative_penalty * reference`), relaxes penalty once constraints are controlled, and replaces the `(1e30, 0)` L-BFGS-B fallback with a finite directional barrier anchored on the accepted iterate so Moré–Thuente line search backtracks smoothly instead of aborting at `nit=1`.

When the objective starts at or can reach zero, set `AdaptiveALMSettings.reference_floor` or, for dynamically scaled boxed SQP, `SQPSettings.objective_scale_floor` to the objective's natural scale. A very small reference can leave the penalty too weak to enforce constraints. When initializing the reference from the starting objective, either solver warns if the floor setting still has its default value and the objective magnitude is at or below it.

Both `AdaptiveALMResult.max_violation` and `SQPResult.max_violation` report the maximum hard violation before margins, consistent with `ALMResult.max_violation`. This equals `hard_max_violation` and must be at most `feasibility_tol` for `success`. On every non-topological row, both solvers also require the smooth, surrogate and hard signed values plus the row's margin to be at most that tolerance in the evaluator's constraint units. If the channels differ, the raw smooth violation `max(constraint_values[i], 0)` can exceed `max_violation` even on success. A raw smooth violation above tolerance implies an unsuccessful solve for a non-topological row. Topological rows require a nonpositive hard signed value.

### 2.2 Trust-Boxed SQP, Hybrid Handoff, and KKT Witness (`simsopt_alm.sqp`)
- **Abstraction:** Safeguarded sequential `SLSQP` polish inside scaled trust boxes with filter/merit acceptance, independent physical-unit KKT certification (`nonnegative_kkt_witness`), and two-phase ALM-to-SQP handoff (`minimize_alm_sqp_hybrid`).
- **Compared Approaches:**
  1. *Unconstrained SLSQP directly on raw coil DOFs:* Violates topological invariants on large steps and mixes ill-conditioned high-order Fourier modes.
  2. *Stationarity-only NNLS KKT witness:* Fast, but on nonunique or near-parallel active constraints picks an arbitrary dual representative that fails complementarity and depends on constraint row order.
  3. *Chosen — Trust-boxed scaled SLSQP + joint stationarity/complementarity KKT witness:* Uses compact QR reduction plus an optimal-face complementarity LP (always active), slack-capped qualification when tolerances are supplied, and exact-residual SVD iterative refinement + 1-ULP polish, making KKT residuals and certification outcome invariant to constraint row order and consistent with `adaptive.py`'s smooth/hard/topological margin contracts. Residuals are scored truthfully in physical units across finite float64 scales without overflow or `RuntimeWarning`; multiplier fitting guarantees standard IEEE-754 float64 accuracy `O(eps_mach * (||g|| + ||A^T|| ||u||))` (absolute sub-ULP exact cancellation where one float64 ULP exceeds `stationarity_tol` is NP-hard integer feasibility and outside the certification contract—callers with extreme units should rescale or match `stationarity_tol` to problem scale). Converged KKT iterates are preserved rather than overwritten by earlier nonstationary incumbents.

### 2.3 Symmetry-Reduced Sparse Distance Constraints (`simsopt_alm.signed_constraints`)
- **Abstraction:** Symmetry-orbit pair weighting (`num_basecurves`) layered cleanly onto the existing bounded `cKDTree` sparse soft-min distance kernel with dense fallback and thread-safe dispatch telemetry (`distance_kernel_stats`).
- **Compared Approaches:**
  1. *Evaluate all `N*(N-1)/2` coil pairs:* Exact, but scales quadratically in `nfp * stellsym` copies.
  2. *Drop symmetry images without orbit multiplicity weights:* Breaks exact log-sum-exp value parity with full-set distance constraints.
  3. *Chosen — Orbit-weighted unique base-curve pairs (`pair_weights`) with widened sparse tail cutoff (`+ log(max_w / min_w)`):* Exact parity (`~1e-15`) with unweighted full evaluation while cutting pair count proportionally to symmetry group order (`~4.6x` wall-time speedup on QA Order 10).

### 2.4 Pure-JAX Stage-2 Evaluator & Batched PHR (`simsopt_alm.jax_evaluator`)
- **Abstraction:** Zero-SIMSOPT-import JAX float64 evaluator extracted via duck typing (`stage2_spec_from_simsopt`), exposing single-point `ALMPhysics`, batched `evaluate_batch`, and fully on-device `solve_batch_adaptive_alm`.
- **Compared Approaches:**
  1. *Host-looped SciPy/SIMSOPT multi-start:* Easy to reuse CPU code, but cannot batch across GPU streams or run without the C++ SIMSOPT build.
  2. *Chosen — Static `Stage2JAXSpec` + `jax.jit`/`jax.vmap` evaluator and `lax.scan` batched PHR:* Achieves machine-precision parity (`~1e-15`) with native SIMSOPT on CPU and CUDA GPUs, validates inputs strictly before JIT compilation, and raises `simsopt_alm.errors.UnusableEvaluation` for non-finite scalar and batch outputs.

### 2.5 Multi-Resolution Continuation (`simsopt_alm.continuation`)
- **Abstraction:** Budgeted staged continuation (`run_continuation`) that maps lower-order Fourier coil vectors to higher-order stages and enforces cumulative evaluation limits across stages.
- **Compared Approaches:**
  1. *Monolithic full-order optimization from step 0:* Spends early evaluations adjusting noisy high-order modes.
  2. *Chosen — Explicit stage schedule with immutable `ContinuationStage` records and cumulative budget accounting:* Decouples mode lifting from the choice of inner solver (`minimize_alm`, `minimize_adaptive_alm`, or `minimize_boxed_sqp`).

## 3. Information-Hiding Test

Changing any one module's internal representation does **not** require coordinated edits across sibling modules:
- **Constraint/margin/topology validation:** Owned by `adaptive.py` (`_validate_constraint_names`, `_validate_constraint_margins`, `_validate_topological_constraint_indices`, `_run_topological_check`, `_hard_channels`) and imported directly by `sqp.py` rather than duplicated. Changing validation rules updates one owner.
- **Evaluator failures.** Evaluators can raise `simsopt_alm.errors.UnusableEvaluation` (a `ValueError`) for numerical failures specific to a point. Adaptive ALM and boxed SQP reject trials on this signal, `RuntimeError` or `FloatingPointError` from the evaluator, and propagate a plain evaluator `ValueError`, initial evaluator failures and schema errors in returned physics. Their results report the rejected call count and the last exception type and text; `termination_reason` is `all_trials_rejected` when every trial of an inner solve fails or no trial in the run is usable (adaptive ALM), or when no trial in the run is usable (boxed SQP).
- **Legacy solver isolation:** `_src/loop/outer.py` has zero imports from `adaptive.py`, `sqp.py`, `jax_evaluator.py`, or `continuation.py`.
- **SIMSOPT isolation in JAX:** `jax_evaluator.py` never imports `simsopt`; duck-typed extraction is isolated in `stage2_spec_from_simsopt`, so GPU environments without SIMSOPT C++ extensions import `Stage2JAXEvaluator` directly from serialized specs.
- **Distance kernel dispatch:** Sparse vs. dense selection and tile sizes remain private inside `signed_constraints.py`; callers observe only `(signed_value, grad, hard_signed_value)` and read-only copies from `distance_kernel_stats()`.

## 4. API Evolution Gate (Tier 3)

### 4.1 Observable Behavior Delta
- **Existing APIs:** Unweighted `soft_min_pair_distance` uses the sparse kernel for localized minima (sampled minimum agrees with dense; tail truncation and summation order can change the last digits of the smooth value and gradients). Legacy `minimize_alm` now backtracks on a raised `UnusableEvaluation` at trial points (and `smooth_max_curvature_signed_constraint` raises `UnusableEvaluation` instead of plain `ValueError` on non-finite curvature), and accepts `inner_options=None` for defaults. Boxed SQP propagates a plain evaluator `ValueError` instead of rejecting the trial, and adaptive, boxed, hybrid and continuation drivers raise `TypeError` for non-callable evaluators or callbacks. All 17 legacy solver trajectories replay bit-identically.
- **Golden metadata (`tests/alm_golden/manifest.json`, `sensitivity.json`, `generate_alm_golden.py`):** Excludes opt-in modules from the legacy-closure provenance hash so adding opt-in modules does not invalidate legacy golden trajectories.
- **New opt-in APIs:**
  - `adaptive.py` / `sqp.py`: Reject invalid dtypes (`bool`, `np.bool_`, complex, `timedelta64`, string-coerced numbers) in `constraint_names`, `constraint_margins`, `topological_constraint_indices`, and `nonnegative_kkt_witness` tolerances (`active_tol`, `stationarity_tol`, `complementarity_tol`) before invoking `evaluate_physics`; return immutable read-only NumPy arrays; re-certify resumed checkpoint incumbents under active bounds, margins, and topology; preserve KKT-converged iterates during final selection.
  - `jax_evaluator.py`: `evaluate_batch` and `solve_batch_adaptive_alm` validate all inputs/controls (accepting 0-d real numeric scalars, rejecting bool/complex/strings) before JIT compilation and raise `UnusableEvaluation` naming the first bad batch row on non-finite outputs (matching `__call__`).

### 4.2 Caller Inventory
- **Package exports & tests:**
  - `tests/test_adaptive_alm.py` -> `simsopt_alm.adaptive`
  - `tests/test_boxed_sqp.py` -> `simsopt_alm.sqp`, `simsopt_alm.adaptive`
  - `tests/test_signed_constraints.py` -> `simsopt_alm.signed_constraints`
  - `tests/test_jax_evaluator.py` -> `simsopt_alm.jax_evaluator`
  - `tests/test_continuation.py` -> `simsopt_alm.continuation`
  - `tests/test_alm.py`, `tests/test_alm_extension_contracts.py`, `tests/test_alm_golden_trajectories.py`, `tests/test_alm_hybrid_rules.py` -> legacy `minimize_alm` and extension-contract invariants
- **External / legacy consumers:** Existing scripts importing `from simsopt_alm import minimize_alm, ALMSettings, ALMPhysics` require no API migration; runs that do not raise `UnusableEvaluation` (including all 17 golden trajectories) replay bit-identically, while trial `UnusableEvaluation` signals now trigger backtracking instead of aborting.

### 4.3 Migration Path (Opt-In Adoption)
Existing `minimize_alm` callers keep the same call signature and golden-trajectory behavior. To opt into adaptive PHR ALM with margins and topological gating:

```python
from simsopt_alm.adaptive import (
    AdaptiveALMSettings,
    fourier_sobolev_scales,
    minimize_adaptive_alm,
)

scales = fourier_sobolev_scales(dof_names, power=2.0)
result = minimize_adaptive_alm(
    x0,
    constraint_names,
    evaluate_physics,
    AdaptiveALMSettings(max_physics_evals=550),
    variable_scales=scales,
    constraint_margins=margins,
    topological_constraint_indices=(topo_idx,),
    topological_check_fn=check_unlinked,
)
```

To opt into symmetry-reduced curve-curve distance constraints:

```python
from simsopt_alm.signed_constraints import smooth_min_curve_curve_signed_constraint

val, grad, hard = smooth_min_curve_curve_signed_constraint(
    all_curves,
    minimum_distance,
    temperature,
    objective,
    num_basecurves=len(base_curves),
)
```

### 4.4 Compatibility Tests
- Legacy trajectory invariance: `tests/test_alm_golden_trajectories.py` (all 17 golden trajectories bit-identical under `OPENBLAS_CORETYPE=Haswell`).
- Legacy contract suite: `tests/test_alm.py`, `tests/test_alm_extension_contracts.py`, `tests/test_alm_hybrid_rules.py`, and the full 30-file runnable repo test suite.
- Checkpoint backward compatibility: `tests/test_adaptive_alm.py` verifies JSON checkpoints saved with or without newer/obsolete optional fields (`best_feasible_is_margined`, removed `infeasible_penalty_floor`) deserialize cleanly and re-certify under active bounds, margins, and topology.
- Fast-path activation: `tests/test_signed_constraints.py` verifies `distance_kernel_stats()` activates the sparse kernel on separated coil geometries and falls back to dense on overlapping geometries.

### 4.5 Deprecation Timeline
- Not applicable for legacy APIs: no existing public symbol, argument, or default is removed or deprecated.
- `infeasible_penalty_floor` was never released on `main`; legacy/intermediate JSON checkpoints carrying that key ignore it cleanly during deserialization and omit it on re-serialization.

### 4.6 Rollback Plan
- Because all four levers are isolated opt-in modules (`adaptive.py`, `sqp.py`, `jax_evaluator.py`, `continuation.py`) plus an optional keyword argument (`num_basecurves=None`) in `signed_constraints.py`, reverting `58e78b0..HEAD` cleanly restores the baseline without data migration, schema loss, or impact on `minimize_alm` callers.
- Saved `AdaptiveALMCheckpoint` JSON files are plain JSON dictionaries containing physical iterate arrays and scalar solver state (`x`, `multipliers_physical`, `penalty_physical`) that remain human-readable if an application rolls back.
