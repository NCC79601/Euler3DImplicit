# Euler3DImplicit.jl

`Euler3DImplicit.jl` is a pure-Julia, MPI-parallel 3D unstructured **Jacobian-Free Newton-Krylov (JFNK)** compressible Euler solver and **discrete adjoint** solver built on median-dual finite-volume discretization and `Enzyme.jl` automatic differentiation.

## Key Capabilities

- **3D Unstructured Median-Dual Discretization**:
  - Reads Simcenter STAR-CCM+ HDF5 `.cgns` tetrahedral meshes with automatic translational periodic patch matching (`Master-Owned + Periodic Ghost 1-Ring Halo`).
  - Nondimensionalized ideal-gas Euler equations with second-order Weighted Least-Squares (WLSQ) primitive gradients, smooth Nishikawa R3 or Venkatakrishnan limiters, and HLLC Riemann fluxes.
  - Weak Riemann boundary enforcement for `slip_wall`, subsonic `inlet`, `supersonic_inlet`, subsonic/supersonic `outlet` (with both pointwise `uniform` and area-weighted `average` static pressure + `profile_blend` modes), and `farfield`.
- **Distributed MPI Parallelism & Preconditioning**:
  - Periodic-contracted `Metis.jl` graph partitioning, element-based 1-ring halo + periodic ghost communication plans (`HaloPlan`), and `SymRCM.jl` local vertex reordering with halo slots trailing owned DOFs.
  - Right-preconditioned restarted GMRES (`Krylov.jl` + `MPIVector`) accelerated by exact edge-local forward-mode `Enzyme` 1st-order block Jacobian assembly, 0-overlap Restricted Additive Schwarz (RAS), and `5×5` `SMatrix` Point-Block ILU(0).
- **Nonlinear Globalization & Acceleration**:
  - Pseudo-Transient Continuation (PTC) with Switched Evolution Relaxation (SER) and Blazek coordinate-projected spectral radius time steps.
  - Zhang-Hager non-monotone backtracking line search with Gaussian low-CFL rise envelope, Kelley 3-point quadratic step prediction, positivity/relative-change safeguards, 1st-order warm-start, adaptive preconditioner lagging, and limiter freezing.
- **Physical Monitors & Discrete Adjoint Solver**:
  - Surface, volume, and topologically sorted DAG composite monitors evaluated in SI physical units, including shift-stabilized Kreisselmeier-Steinhauser (KS) smooth extrema.
  - Discrete adjoint solver following the JRRA Martins implicit-function formulation with custom reversible MPI `EnzymeRules`, transpose Point-Block ILU(0), Adjoint-PTC defect-correction stabilization, and coupled geometric ($\mathrm{d}J/\mathrm{d}\mathbf{X}$) + boundary-parameter ($\mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}$) derivatives verified against Forward-AD and central finite differences.
- **Extensibility & Live Diagnostics**:
  - `InteractiveUtils.subtypes`-based self-discovering YAML configuration system, structured logs (`solver.log`, `adjoint_solver.log`), YAML/CSV metadata and histories, terminal Unicode Braille convergence plots, `.vtu`/`.pvtu` export for ParaView, and a modular Dash live monitoring app.

## Minimal Quick Start

Run the bundled 3D transonic bump-in-channel benchmark on 4 MPI ranks:

```bash
julia --project=. scripts/run.jl examples/bump_channel_flow/bump_channel_flow_config.yml --np 4
```

Or run programmatically from Julia:

```julia
using Euler3DImplicit

cfg = load_config("examples/bump_channel_flow/bump_channel_flow_config.yml")
sim = solve(cfg)
println("Converged: ", sim.result.converged, ", final rel_R = ", sim.result.final_rel_R)
```

## Documentation Map

- **[Getting Started](@ref getting_started)**: Installation, MPI launcher flags, bundled examples, and terminal output overview.
- **[Julia API & Extensions](@ref julia_api)**: Programmatic `solve` workflow and adding new config-driven field quantities, limiters, fluxes, or boundary conditions.
- **[Outputs & Live Dashboard](@ref outputs_and_dashboard)**: Reference for logs, CSV convergence histories, YAML summaries (`solver_meta.yml`, `adjoint_meta.yml`, `monitors.yml`, `adjoint_derivatives.yml`), ParaView `.pvtu`/`.vtu` fields, and the Dash dashboard.
- **[Configuration Reference](@ref configuration_reference)**: Complete YAML schema reference cross-linked to the underlying numerical theory.
- **Theory & Algorithms**: Mathematical derivations for [Spatial Discretization](@ref theory_spatial), [Boundary Conditions](@ref theory_bc), [Linear Solver & Parallelism](@ref theory_linear), [Nonlinear Solver & Globalization](@ref theory_nonlinear), and [Monitors & Discrete Adjoint](@ref theory_monitors_adjoint).
- **[Public API](@ref public_api)** and **Developer Guide** ([Architecture & AD Invariants](@ref dev_architecture), [Testing & Coverage](@ref dev_testing)).
