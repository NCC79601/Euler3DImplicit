# Euler3DImplicit.jl

`Euler3DImplicit.jl` is a pure-Julia, MPI-parallel 3D unstructured **Jacobian-Free Newton-Krylov (JFNK)** compressible Euler solver and **discrete adjoint** solver built on median-dual finite-volume discretization and [`Enzyme.jl`](https://github.com/EnzymeAD/Enzyme.jl) automatic differentiation.

!!! warning "Warning"
    This repository is intended for personal learning and experimentation only; it is NOT suitable for production use. Further maintenance is not guaranteed.
    
    Much of the code was generated using AI. I have worked to guide the agents toward clean, elegant, maintainable implementations and thorough unit tests. I have also been manually reviewing and improving the generated documentation. However, the solver has not been validated across a wide range of cases (actually there is only one bump channel flow test case). Use it at your own risk.

## Key Capabilities

- **3D Unstructured Median-Dual Discretization**:
  - Reads Simcenter STAR-CCM+ HDF5 [`.cgns`](https://cgns.org/) tetrahedral meshes with automatic translational periodic patch matching (periodic ghost 1-ring halo).
  - Nondimensionalized ideal-gas Euler equations with second-order weighted least-squares (WLSQ) primitive gradients, smooth Nishikawa R3 or Venkatakrishnan limiters, and HLLC Riemann fluxes.
  - Weak Riemann boundary enforcement for `slip_wall`, subsonic `inlet`, `supersonic_inlet`, subsonic/supersonic `outlet` (with pointwise `uniform` and opt-in area-weighted `average` static pressure plus normal total-condition backflow), and `farfield`.
- **Distributed MPI Parallelism & Preconditioning**:
  - Periodic-contracted [`Metis.jl`](https://github.com/JuliaSparse/Metis.jl) graph partitioning, element-based 1-ring halo + periodic ghost communication plans (`HaloPlan`), and [`SymRCM.jl`](https://github.com/PetrKryslUCSD/SymRCM.jl) local vertex reordering with halo slots trailing owned DOFs.
  - Right-preconditioned restarted GMRES / BiCGSTAB ([`Krylov.jl`](https://github.com/JuliaSmoothOptimizers/Krylov.jl) + `MPIVector`) accelerated by exact edge-local forward-mode `Enzyme` 1st-order block Jacobian assembly, 0-overlap Restricted Additive Schwarz (RAS), and `5×5` `SMatrix` (using [`StaticArrays.jl`](https://github.com/JuliaArrays/StaticArrays.jl)) Point-Block ILU(0).
- **Nonlinear Globalization & Acceleration**:
  - Pseudo-Transient Continuation (PTC) with Switched Evolution Relaxation (SER) and coordinate-projected spectral radius time steps.
  - Analytical positivity/relative-change step limiting and monotone Armijo backtracking line search on the PTC nonlinear residual $\mathbf{G}_k(\mathbf{U})$ with 2-point quadratic / 3-point cubic step prediction, 1st-order warm-start, adaptive preconditioner lagging, and limiter freezing.
- **Physical Monitors & Discrete Adjoint Solver**:
  - Composite monitors evaluated in SI physical units, supporting basic algebraic operations including shift-stabilized Kreisselmeier-Steinhauser (KS) smooth extrema.
  - Discrete adjoint solver with custom reversible MPI `EnzymeRules`, transpose Point-Block ILU(0), SER Adjoint-PTC defect-correction stabilization, and geometric ($\mathrm{d}J/\mathrm{d}\mathbf{X}$) + boundary-parameter ($\mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}$) derivatives verified against Forward-AD and central finite differences.
- **Extensibility & Live Diagnostics**:
  - [`InteractiveUtils.subtypes`](https://docs.julialang.org/en/v1/stdlib/InteractiveUtils/#InteractiveUtils.subtypes)-based self-discovering YAML configuration system, structured logs (`solver.log`, `adjoint_solver.log`), terminal Unicode Braille convergence plots, `.vtu`/`.pvtu` export for ParaView, and a modular Dash live monitoring app.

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
- **Theory & Algorithms**: Mathematical derivations for [Spatial Discretization](@ref theory_spatial), [Boundary Conditions](@ref theory_bc), [Linear Solver](@ref theory_linear), [Nonlinear Solver](@ref theory_nonlinear), [Monitors](@ref theory_monitors), and [Discrete Adjoint](@ref theory_adjoint).
- **[Public API](@ref public_api)** and **Developer Guide** ([Architecture & AD Invariants](@ref dev_architecture), [Testing & Coverage](@ref dev_testing)).
