# [Testing & Coverage](@id dev_testing)

## Test Suite Architecture

The test suite in `test/runtests.jl` combines static QA checks, serial unit/mathematical-invariant tests, and 1/2/4-rank MPI integration workers. Controlled by `E3DI_TEST_SUITE`:
- `E3DI_TEST_SUITE=fast` runs QA + all 12 serial test files (~4–5 minutes, ideal for PR checks).
- `E3DI_TEST_SUITE=full` (default locally and on `main`) adds all 6 MPI multi-rank integration tests.

| Suite Module | Verified Scope & Invariants |
| :--- | :--- |
| `qa/test_aqua_jet.jl` | `Aqua.test_all`, 100% docstring coverage across all 128 exported symbols, and `JET.@test_opt` type stability across mesh, physics, flux, limiter, ILU(0), Krylov, globalization, and monitor kernels. |
| `config/test_config.jl` | Self-discovery registry (`available_names`/`available_types`), unknown-option `ConfigError` hints, all defaults, `OutputConfig`, `AdjointSolverConfig`, and cyclic composite monitor DAG detection. |
| `mesh/test_cgns_reader.jl` | STAR-CCM+ HDF5 `.cgns` tetrahedral & boundary triangle extraction and unit scaling. |
| `mesh/test_periodic.jl` | KDTree translational periodic pairing, `"auto"` pitch detection, and bijection validation. |
| `mesh/test_geometry.jl` | Median-dual volumes & edge normals, total volume conservation ``\sum_i V_i = \sum_e V_e``, and machine-precision closed-surface GCL ``\sum \mathbf{S}_f = \mathbf{0}``. |
| `mesh/test_vtk_writer.jl` | Serial `.vtu` and multi-piece `.pvtu` mesh & patch export. |
| `mesh/test_partition.jl` | Periodic vertex contraction + `Metis.jl`, 1-ring halo & periodic ghost `HaloPlan`, `SymRCM` reordering, and `halo_exchange!`/`halo_accumulate!` round-trip symmetry. |
| `physics/test_physics.jl` | Ideal-gas EOS, `ReferenceScales` nondimensionalization invariance, HLLC consistency/positivity, and all 5 weak BCs. |
| `discretization/test_discretization.jl` | Exact linear-field WLSQ gradient recovery, Nishikawa R3 & Venkatakrishnan limiters, and 2nd-order free-stream preservation to machine zero. |
| `linear_solver/test_linear_solver.jl` | Forward-AD `Enzyme` JVP vs centered finite differences, edge-local 1st-order block Jacobian vs FD Jacobian, Point-Block ILU(0), and `Krylov.gmres!` right-preconditioned convergence. |
| `nonlinear_solver/test_nonlinear_solver.jl` | SER CFL evolution, Kelley quadratic step, positivity checks, `SolverLogger` exclusive `solver.log`/`adjoint_solver.log` routing, YAML `solver_meta.yml`, Braille plots, and end-to-end serial `bump_channel_flow` (`rel_R <= 1e-10`, global mass conservation `< 1e-10`). |
| `monitors/test_monitors.jl` | All 15 `AbstractFieldQuantity` formulas, uniform-flow invariance, KS monotonicity & scaling invariance, boundary integrals, composite DAG evaluation, `monitor_history.csv`, and `monitors.yml`. |
| `adjoint/test_adjoint.jl` | Shape/BC differentiation, VJP-vs-JVP transpose identity (``< 10^{-13}``), 3 simultaneous objectives (`total_pressure_ratio`, `bump_drag`, `max_mach_ks`), Adjoint-PTC equivalence, `verify_adjoint_forward_ad` (``< 10^{-6}``), finite differences wrt `outlet.static_pressure` (``< 10^{-4}``), `"average"` outlet mode adjoint, `adjoint_meta.yml`, and `adjoint_derivatives.{yml,csv}`. |
| `mpi/test_mpi.jl` | 6 MPI worker scripts (`1/2/4` ranks mesh distribution, 4-rank residual/JVP/monitor/steady/adjoint equivalence vs serial, and `.pvtu` parallel IO). |

## Running Tests Locally

```bash
# Run full suite (all serial + MPI workers)
julia --project=. -e 'using Pkg; Pkg.test()'

# Run fast serial + QA subset only
E3DI_TEST_SUITE=fast julia --project=. -e 'using Pkg; Pkg.test()'

# Run a single test file directly
julia --project=. -e 'push!(LOAD_PATH, joinpath(pwd(), "test")); using Test, Euler3DImplicit; include("test/monitors/test_monitors.jl")'
```

## MPI-Aware Test Coverage (`scripts/coverage.jl`)

When running `Pkg.test(; coverage = true)`, `test/mpi/test_mpi.jl` inspects `Base.JLOptions().code_coverage` and automatically propagates `--code-coverage=user` to every spawned MPI worker process. Each rank produces its own `.jl.<pid>.cov` file under `src/`, which `scripts/coverage.jl` collects, sums per executable line, exports to standard `lcov.info`, and summarizes by module:

```bash
# Run full suite (serial + all MPI workers) with coverage, write lcov.info, and clean .cov files
julia --project=. scripts/coverage.jl --suite full --lcov lcov.info --clean

# Run fast serial subset only or merge pre-existing .cov files
julia --project=. scripts/coverage.jl --suite fast --clean
julia --project=. scripts/coverage.jl --merge-only --lcov lcov.info --summary-md coverage_summary.md
```

