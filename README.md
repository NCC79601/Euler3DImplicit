# Euler3DImplicit.jl

[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://NCC79601.github.io/Euler3DImplicit/dev/)
[![CI](https://github.com/NCC79601/Euler3DImplicit/actions/workflows/ci.yml/badge.svg)](https://github.com/NCC79601/Euler3DImplicit/actions/workflows/ci.yml)
[![Codecov](https://codecov.io/gh/NCC79601/Euler3DImplicit/branch/main/graph/badge.svg)](https://codecov.io/gh/NCC79601/Euler3DImplicit)
[![Code Style: SciML](https://img.shields.io/badge/code%20style-SciML-9558B2.svg)](https://github.com/SciML/SciMLStyle)

Pure-Julia, MPI-parallel 3D unstructured **Jacobian-Free Newton-Krylov (JFNK)** compressible Euler solver and **discrete adjoint** solver built on median-dual finite-volume discretization and `Enzyme.jl` automatic differentiation.

---

> [!warning]
> This repository is intended for personal learning and experimentation only; it is not suitable for production use. Further maintenance is not guaranteed.
> 
> Much of the code was generated using AI. I have worked to guide the agents toward clean, elegant, maintainable implementations and thorough unit tests. I have also been manually reviewing and improving the generated documentation. However, the solver has not been validated across a wide range of cases (actually there is only one bump channel flow test case). Use it at your own risk.

## Key Features

A little flooding might it be, but here are all the key features of the solver:

- **3D Unstructured Median-Dual FVM**: Simcenter STAR-CCM+ HDF5 `.cgns` mesh reader (currently only supports tetrahedral mesh), translational periodic pairing based on k-d tree (periodic ghost 1-ring halo), WLSQ primitive gradients reconstruction (so a 2nd-order accuracy in space is achieved), Nishikawa R3 / Venkatakrishnan limiters, and HLLC Riemann fluxes.
- **MPI Parallelism & Preconditioning**: Periodic-contracted `Metis.jl` partitioning, `SymRCM.jl` reordering, right-preconditioned restarted GMRES / BiCGSTAB (`Krylov.jl` + `MPIVector`) with Eisenstat-Walker forcing, edge-local forward-mode `Enzyme` 1st-order block Jacobian assembly, 0-overlap RAS, and `5×5` `SMatrix` Point-Block ILU(0).
- **Nonlinear Globalization**: Pseudo-Transient Continuation (PTC) with step-coupled SER CFL evolution, analytical positivity step limiting, monotone Armijo backtracking line search on the PTC nonlinear residual $\mathbf{G}_k(\mathbf{U})$ with 2-point quadratic / 3-point cubic step prediction, 1st-order warm-start, adaptive preconditioner lagging, and limiter freezing.
- **Physical Monitors & Discrete Adjoint**: Monitors for flow quantities, with support for basic algebraic operations; discrete adjoints ($(\partial\mathbf{R}/\partial\mathbf{U})^{\mathsf{T}} \psi = (\partial J/\partial\mathbf{U})^{\mathsf{T}}$) with reversible MPI `EnzymeRules`, SER Adjoint-PTC stabilization, and geometric ($\mathrm{d}J/\mathrm{d}\mathbf{X}$) + BC parameter ($\mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}$) derivatives computation.
- **Configurations & Outputs**: YAML configuration files, ParaView `.vtu`/`.pvtu` export, and a Dash live dashboard for plotting residuals and monitors.

---

## Quick Start

```bash
git clone https://github.com/NCC79601/Euler3DImplicit.git
cd Euler3DImplicit
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Run the 3D transonic bump-channel benchmark on 4 MPI ranks
julia --project=. scripts/run.jl examples/bump_channel_flow/bump_channel_flow_config.yml --np 4

# Run the refined benchmark with monitors and discrete adjoint derivatives
julia --project=. scripts/run.jl examples/bump_channel_flow_refine/bump_channel_flow_refine_config.yml --np 4 --output-dir examples/bump_channel_flow_refine/output

# Or submit a single-node MPI job on a SLURM cluster (output defaults to <config_dir>/output)
sbatch -p <partition> -n 8 scripts/run_slurm.sh examples/bump_channel_flow/bump_channel_flow_config.yml
```

Or run programmatically in Julia:

```julia
using Euler3DImplicit

cfg = load_config("examples/bump_channel_flow/bump_channel_flow_config.yml")
sim = solve(cfg)
```

Launch the interactive Dash convergence monitor:

```bash
julia --project=apps/dashboard -e 'using Pkg; Pkg.instantiate()'
julia --project=apps/dashboard apps/dashboard/app.jl examples --port 8050
```

Then you can visit `http://127.0.0.1:8050` (or simply `http://localhost:8050`) in your browser to see the monitor page.

---

## Testing & Coverage

```bash
# Fast tier (Aqua/JET + 12 serial unit & invariant suites)
E3DI_TEST_SUITE=fast julia --project=. -e 'using Pkg; Pkg.test()'

# Full tier (serial + all 6 1/2/4-rank MPI workers)
julia --project=. -e 'using Pkg; Pkg.test()'

# Merged multi-rank LCOV coverage report
julia --project=. scripts/coverage.jl --suite full --lcov lcov.info --clean
```

---

## Project Layout & Documentation

```text
├── src/                  # Core solver modules (config, parallel, mesh, physics, discretization,
│                         # linear_solver, monitors, logging, nonlinear_solver, adjoint_solver, io)
├── scripts/              # CLI MPI launcher (run.jl), SLURM script (run_slurm.sh), and LCOV merger (coverage.jl)
├── apps/dashboard/       # Standalone Plotly/Dash live convergence monitoring app
├── examples/             # Transonic bump-channel benchmark configs and STAR-CCM+ CGNS meshes
├── docs/                 # Documenter.jl guide, YAML reference, theory derivations, and API manual
└── test/                 # QA (Aqua/JET), unit/invariant suites, and 1/2/4-rank MPI workers
```

See the [User Guide](docs/src/guide/getting_started.md), [Configuration Reference](docs/src/reference/configuration.md), and [Theory Chapters](docs/src/theory/spatial_discretization.md) for mathematical derivations and complete schema documentation.
