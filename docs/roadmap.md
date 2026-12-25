# NuclearMatter-Backend — forward roadmap

> **Current reading guide (2026-11-09):** the sequencing below originated on
> 2026-06-02 and retains historical diagnostics. See [capabilities](capabilities.rst)
> and [validation evidence](validation.rst) for the current inventory and scope.
> RMFT, DD-RMF/Skyrme, tabular ingestion, nonparametric/PCA tooling and RIFT
> sequence integration are implemented. gwkokab remains planned; rotation and
> cooling have separate external-reference/conditional paths. The later
> [surface/interpolation report](devlog/2026-06-02f-consistent-interpolation.md)
> reports ~3–10 m in R and <0.1% in Λ against RePrimAnd 1.7 for compared cases;
> the initial ~200 m discrepancy below is historical, not a current open headline.

*v0.0.1 (2026-06-02).  Sequencing per RO: harden the solver first, then add physics
(RMFT), then wire to RIFT.  Proof-of-concept is the milestone; surrogates only if we
need the acceleration.*

Status today: a differentiable JAX TOV solver (adaptive diffrax default) + a
nuclear metamodel EOS + a Maxwell phase-transition path with the tidal junction,
all cross-validated **internally** to <0.1% (diffrax vs an independent radius-domain
(H,β) reference) and now driving **RePrimAnd 1.7** as an external reference.

The initial external check surfaced this historical science issue:

> **RePrimAnd vs ours disagree by ~200 m in R in some cases** (~1–2% at R≈11–12 km),
> far above our internal diffrax-vs-SciPy agreement (~2 m, 2e-4).  This is the
> accuracy gap to close before the backend is trustworthy for precision EOS
> inference.

## 0. Accuracy target (why hardening comes first)

3G detectors (ET/CE) and **stacked / population** measurements drive the radius and
Λ *statistical* precision toward the sub-percent / tens-of-meters level.  Solver and
EOS-representation **systematics must sit an order of magnitude below** that — call
it a budget of **≲10 m in R** and **≲0.5% in Λ** for the numerics alone.  The initial
~200 m RePrimAnd-vs-ours discrepancy was ~20× over budget; the later report
reduced it to ~3–10 m on the compared cases. Broad coverage remains the gate.
We already have the adversarial machinery (independent (H,β) reference, the
phase-transition junction tests, RePrimAnd, and — newly — MUSES `qlimr`) to drive
it down quantitatively, which is exactly why hardening is cheap to do now and
expensive to defer.

## Phase 1 — Harden the solver (FIRST)

Goal: bring the multi-solver M–R–Λ(–I) spread under the §0 budget across a ladder of
EOS, and understand *every* residual.

1. **Diagnose the ~200 m R discrepancy.**  Likely contributors, in rough order:
   - *EOS representation.*  RePrimAnd rebuilds its own monotone spline from our table
     and integrates in its own enthalpy; we currently use **log-linear `jnp.interp`**
     and **clip cs² / `cummax`-smear pressure** when building the table.  R is most
     sensitive at low density, where these differ most.  → switch to a
     thermodynamically consistent, monotone (PCHIP/cubic) reconstruction; stop
     clipping cs²; derive cs² analytically where the EOS allows.
   - *Surface definition.*  We stop integrating at the table's `h_min` (lowest
     tabulated density); RePrimAnd integrates to its own surface.  A mismatched
     surface is a ~100 m R effect.  → define a single, shared surface convention and
     a consistent low-density continuation.
   - *Baryon-mass / unit conventions* (we already match RePrimAnd's 1.66e-27 kg;
     verify end-to-end with a units round-trip test).
2. **Reference matrix + error tables.**  One harness that runs, on the same EOS:
   our diffrax solver, the SciPy (H,β) reference, RePrimAnd, MUSES `qlimr`, and
   lalsim (named EOS).  Emit per-quantity (M, R, Λ, M_b, I) relative-difference
   tables vs the most accurate reference.  Track against the §0 budget.
3. **Convergence study.**  Richardson in diffrax tolerances *and* in EOS-table
   resolution; confirm RK/Dopri order on smooth EOS and bounded error across
   transitions.  Publish the curves.
4. **Adversarial EOS ladder** (extend `tests/`):
   analytic (Tolman VII / constant-density, closed-form k₂) → smooth tabulated
   (SLy/APR/MPA1 via lalsim) → metamodel → **higher-order percolated transitions
   with non-monotonic $c_s^2$ bumps** (Clevinger+2026 `arXiv:2506.24069`,
   Hammond+2026 `arXiv:2508.10698`; 3rd/4th-order bump covered in
   `tests/test_phase_transition.py`) →
   **strong first-order transition + twin stars** (already have the junction;
   add the RePrimAnd cross-check) → multi-segment.
5. **Tidal sector.**  Validate Λ and k₂ to the §0 budget, including the discontinuity
   junction, against RePrimAnd and `qlimr`.
6. **Moment of inertia / slow rotation** (cheap, high-value): add I(M) and the
   I–Love–Q quasi-universal check (`qlimr` is the natural reference); a strong
   internal consistency test that catches metric-sector bugs.

Exit criterion: multi-solver spread ≤ budget on the smooth + metamodel ladder, and
characterized (not necessarily ≤ budget) on the transition ladder, with every
residual attributed.

## Phase 2 — Add physics: RMFT (after hardening)

Keep the fast **NEP metamodel** as the lightweight inference model; add a faithful
**relativistic mean-field** sibling under the same `EOSModel`/`EOSTable` interface.

1. **Self-consistent RMFT Lagrangian solver — DONE.** `eos.rmft.RMFTEOS`: σ-ω-ρ
   mean-field with nonlinear scalar (Boguta–Bodmer) self-couplings; the scalar field
   Φ = g_σσ is solved self-consistently (Newton on its gap equation) and β-equilibrium
   with leptons fixes the proton fraction — both differentiable (AD flows through the
   nested solves). Pressure from the Gibbs relation p = μ_n n_B − ε (thermodynamically
   consistent). **Validated against GM1**: saturation reproduced essentially exactly
   (n₀=0.153, B/A=−16.3, m*/M=0.70, K≈300) and the NS branch gives M_max=2.39 M⊙
   (lit. ~2.36), R(1.4)=13.3 km (lit. ~13.7). Slots into all tooling (RIFT adapter,
   reference matrix) via the standard `EOSTable`. *Next within this item:* fit
   couplings from NEPs (vs fixed sets), optional δ-meson/hyperons, density-dependent
   couplings.
2. **Reuse MUSES `cmf_solver`** (Chiral Mean Field — RMFT-class, with hyperons) as a
   *reference EOS generator* and a validation target; cross-check our RMFT against it.
   MUSES `eos_taylor_4d` validates the metamodel branch; `njl`/quark modules feed the
   hybrid path; `qlimr` is a TOV/observables reference for Phase 1.
   **Integration model:** MUSES is a containerized Django/Celery stack (PostgreSQL +
   RabbitMQ + Celery + MinIO), brought up via Docker (`docker/launch.sh`, API on
   :4000) — see `2026-04-22-Explore-MUSES/`.  We interface with it *out of band*:
   trigger module workflows via the API and **mount the resulting CompOSE-format
   tables** (from the MinIO/volume outputs) into the backend.  It is an EOS
   *provider* and reference, never in the inference hot path.
3. **CompOSE / tabular ingestion — DONE.** `eos.compose`: reads the CompOSE
   ``eos.nb`` + ``eos.thermo`` pair (p = Q1 n_B, eps = (Q7+1) n_B m_n) and a simple
   3-column table into the standard `EOSTable` (`load_compose`, `load_simple`,
   `TabularEOS`); `write_compose` exports.  **Round-trip exact**: RMFT(GM1) ->
   CompOSE files -> table -> TOV reproduces M_max/R/Lambda identically (~1e-11), and
   the ingested table cross-codes (diffrax vs SciPy) at the internal floor -- i.e.
   the thermodynamically consistent h(mu) interpolation handles real tabular EOS.
   (Verify column conventions against a real CompOSE download; self-consistent with
   the writer and round-trip tested.)
4. Re-run the Phase-1 reference matrix on the RMFT and tabular EOS.

## Phase 3 — Wire to RIFT (after physics)

1. Emit `EOSSequenceLandry`-format HDF5 (per-EOS precomputed M–R–Λ) so the new
   backend drops into the existing tabular hyperpipeline.
2. Thread the `EOSConcreteNMB` adapter through `util_RIFT_pseudo_pipe.py`'s
   `--internal-tabular-eos-file` path; reproduce a GW170817 per-EOS evidence run.
3. gwkokab adapter (numpyro Distribution over low-dim EOS params + selection
   function); GP/nonparametric representation feeding the same `EOSTable`/TOV path.

## The crust (explicit caveat)

A correct, *consistent* crust (matching the core EOS at the crust–core transition,
with the right composition and the inner-crust pasta) is genuinely hard and is a
real systematic for R and Λ.  Plan: (a) treat the crust as a **documented systematic
budget**, not a solved problem; (b) use a unified crust–core table where the model
provides one (MUSES `crust_dft`), else a standard SLy/BPS outer+inner crust matched
at a transition density; (c) quantify the crust-induced R/Λ spread as part of the
Phase-1 error budget and, for inference, consider marginalizing over crust choice
rather than fixing it.

Status: (b) is implemented as `nmbackend.eos.crust` -- the SLy crust (BPS/HP94
outer, Douchin-Haensel inner) below n_t = 0.055 fm^-3, joined by P(eps)
matching (Fortin et al. 2016).  Varying n_t over 0.5x-2x gives the matching
systematic; `crust="polytrope"` keeps the old surface continuation.

## Proof-of-concept milestone

After Phases 1–3 we have a hardened, physically-grounded, RIFT-wired backend = the
intended proof of concept.  **Surrogates are deferred** and only pursued if the
hardened solver is too slow in the inference loop: NN surrogates for M–R–Λ(–I) and
for `dm/dh`, `dh/dm` (Zhu arXiv:2604.05428 / 2604.24949), trained on the hardened
solver and validated against it on held-out EOS.  Rotating NS (RNS) sits with the
surrogate/acceleration work.

## Near-term next actions

1. ~~Build the Phase-1 reference matrix harness~~ **DONE** —
   `nmbackend/validation/reference_matrix.py` (+ `scripts/reference_matrix.py`).
   Compares at fixed gravitational mass across an adversarial ladder (3 metamodel
   variants + L_sym variant + hybrid); guarded columns for `diffrax`, `scipy_hbeta`,
   `reprimand` (auto when installed), with `lalsim`/`qlimr` slots reserved; ΔR in
   metres, ΔΛ in %, optional CSV for tracking vs the budget. Today it shows the
   internal floor: diffrax vs SciPy (H,β) agree to **~1–2 m in R, ~0.1–0.4% in Λ**.
   RePrimAnd lights up the column where the ~200 m gap appears.
2. **Surface convention — DONE (the predicted big win).**
   `eos.base.extend_to_surface` continues the EOS below its tabulated base as a
   thermodynamically consistent polytrope down to p→0 (`n_surface`, `gamma_crust`
   knobs), now the default in `MetaModelEOS` (and inherited by `HybridEOS`).
   Measured effect: integrating the star to the surface instead of truncating at
   n_min≈3e-4 fm⁻³ **raises R(1.4) by ~114 m** (converged by n_surf~1e-7), with Λ
   stable to <0.2% — i.e. most of the ~200 m RePrimAnd gap was surface convention.
   AD still flows (dR/dL_sym matches FD to ~1e-3). Disable with `n_surface=None`.
   - **Thermodynamically consistent interpolation — DONE.** `eos.base.at_h` now
     uses a **cubic-Hermite of p(h) with node slopes set to the exact dp/dh = ε+p**,
     so ε = dp/dh − p is *derived* and the enthalpy-formulation structure equations
     are consistent by construction. cs² is interpolated from accurate node values
     (consistent at nodes) and **left free to be non-monotone** — never monotonized
     (it dips to ~3e-5 at a transition and the solver handles it). The natural
     parameter is h ≡ ln(μ/μ_surface); the baryon chemical potential μ = (ε+p)/n is
     exposed (`EOSTable.mu`) so realistic tabulated EOS can be driven by μ or h.
     Effect: Λ *value* accuracy improved ~25× (0.109%→0.004% vs SciPy); R values
     ~1–3 m. **Gradient note:** the stiff low-cs² surface shell makes forward-mode
     *tangents* tolerance-sensitive — Λ-gradient converges to FD as rtol tightens
     (1e-8: ~90%, 1e-10: ~16%, 1e-12: ~3%); R-gradient has a ~0.5% interpolation-
     tangent residual (hand-rolled Hermite is less smooth under AD than jnp.interp).
     ~~**Use rtol ≲ 1e-10 for gradient/Fisher work**~~; default tol is fine for values.
     Future: a smoother differentiable interpolation primitive to tighten gradients.
     (2026-09-27: these gradient residuals were a jaxlib <= 0.9 `jacfwd` defect
     triggered by `jnp.maximum` floors in the Hermite evaluator, now fixed; see
     docs/backlog.md.)
     (2026-10-12: the rtol advice was a symptom of a second defect. The adaptive
     solve stepped across the table nodes, where the right-hand side has slope
     kinks. Half the steps were rejected there, and ForwardMode differentiated
     the mesh position relative to the kinks. That left a 0.01–4% tangent bias
     at rtol 1e-11, falling only erratically with rtol. `jump_ts` at the nodes
     fixes the EOS-parameter tangents (~3e-5 at the default rtol); a frozen
     start fixes the h_c tangent (~1e-4 at the default rtol, ~5e-7 at 1e-9).
     First h_c derivatives only. See docs/devlog/2026-10-12-tov-jump-ts.md.)
3. **RePrimAnd residual: surface fix already lands R within ~3–10 m** of RePrimAnd
   (was ~200 m) and Λ within <0.1% — i.e. at the ≲10 m budget. Remaining attribution
   (interpolation, crust Γ, RePrimAnd low-density handling) is the last ≲10 m.

> Note on MUSES `qlimr`: its source is not on disk (only the Docker image at
> `registry.gitlab.com/nsf-muses/calculation-engine`) and its license is unverified,
> so it is **not yet vendored**. The harness reserves a `qlimr` slot; to wire it we
> either clone the repo and extract the TOV kernel (license permitting) or run it
> via the local Docker stack and ingest its output tables.
