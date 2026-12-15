# [Getting Started](@id getting_started)

## Environment & Prerequisites

- **Julia**: `1.13+` (tested on Julia `1.13.4`).
- **MPI**: Uses `MPI.jl`'s bundled JLL (`MPICH_jll` / `OpenMPI_jll`) by default, so no separate system MPI installation is required.
- **Optional Visualization Tools**:
  - [ParaView](https://www.paraview.org/) to inspect `.vtu` / `.pvtu` solution and adjoint derivative fields.
  - Dash web dashboard in `apps/dashboard/` for live convergence plotting.

## Installation

Clone the repository and instantiate both the main solver environment and (optionally) the dashboard or test dependencies:

```bash
git clone https://github.com/NCC79601/Euler3DImplicit.git
cd Euler3DImplicit
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

To verify the installation using the fast serial test suite or the full suite (including 4-rank MPI tests):

```bash
# Fast suite (QA + serial unit tests)
E3DI_TEST_SUITE=fast julia --project=. -e 'using Pkg; Pkg.test()'

# Full suite (serial + all 6 MPI workers)
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Running Simulations via CLI (`scripts/run.jl`)

Use [`scripts/run.jl`](https://github.com/NCC79601/Euler3DImplicit/blob/main/scripts/run.jl) for both serial (`--np 1`) and MPI (`--np N`) execution:

```bash
julia --project=. scripts/run.jl <config.yml> [--np N] [--output-dir DIR]
```

- If `--np` is omitted, the launcher reads `solver.parallel.processes` from the YAML config.
- When `N > 1`, the launcher automatically spawns `mpiexec -n N` with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid thread oversubscription across MPI ranks.
- `--output-dir DIR` redirects all logs, CSVs, YAML summaries, and VTK files without editing the YAML file.

## Running on SLURM Clusters (`scripts/run_slurm.sh`)

For single-node MPI runs managed by SLURM, [`scripts/run_slurm.sh`](https://github.com/NCC79601/Euler3DImplicit/blob/main/scripts/run_slurm.sh) wraps `scripts/run.jl` with single-threaded BLAS/OpenMP/Julia settings and `HYDRA_BOOTSTRAP=fork` for `MPI.jl`'s bundled `MPICH_jll`:

```bash
# Default output directory: <dirname(config.yml)>/output (auto-created if absent)
sbatch -p <partition> -n 8 scripts/run_slurm.sh examples/bump_channel_flow/bump_channel_flow_config.yml

# Custom output directory (positional or via --output-dir)
sbatch -p <partition> -n 10 -t 00:30:00 scripts/run_slurm.sh \
    examples/bump_channel_flow_refine/bump_channel_flow_refine_config.yml \
    --output-dir outputs/refine_run
```

- `<config.yml>` is required; invalid or missing arguments abort immediately with usage instructions.
- Solver output directories do not need to exist beforehand (they are created automatically). However, if you override SLURM's own log path with `sbatch -o <dir>/...`, SLURM requires `<dir>` to exist prior to submission.
- Multi-node allocations (`--nodes > 1`) are rejected because bundled `MPICH_jll` fork bootstrap targets single-node runs.

## Bundled Examples

### 1. Transonic Bump-in-Channel Flow (`bump_channel_flow`)

Config: `examples/bump_channel_flow/bump_channel_flow_config.yml`

- **Physics**: 3D transonic inviscid channel flow over a wall bump (`p0 = 101,325 Pa`, `T0 = 300 K` inlet; `p = 80,000 Pa` outlet; translational periodic spanwise walls).
- **Solver**: 2nd-order WLSQ + Nishikawa R3 + HLLC, SER PTC, backtracking line search, adaptive preconditioner lagging, converged to `1e-10` relative residual drop.

Run on 4 MPI ranks:

```bash
julia --project=. scripts/run.jl examples/bump_channel_flow/bump_channel_flow_config.yml --np 4
```

### 2. Refined Channel with Monitors & Discrete Adjoint (`bump_channel_flow_refine`)

Config: `examples/bump_channel_flow_refine/bump_channel_flow_refine_config.yml`

- Adds `inlet_mass_flow_raw`, `inlet_mass_flow`, `outlet_mass_flow`, `bump_drag`, `inlet_p0`, `outlet_p0`, `total_pressure_ratio`, and `max_mach_ks` monitors, with `adjoint: true` objectives (`bump_drag`, `total_pressure_ratio`).
- Exports primal `.pvtu`, `monitors.yml`, `adjoint_meta.yml`, `adjoint_derivatives.{yml,csv}`, and adjoint `.pvtu` (`ψ` and `dJ/dX` vector fields).

Run on 4 MPI ranks:

```bash
julia --project=. scripts/run.jl examples/bump_channel_flow_refine/bump_channel_flow_refine_config.yml --np 4
```

## Reading Terminal Convergence Output

During a primal Newton-PTC solve, `SolverLogger` prints a structured progress table:

```text
Euler3DImplicit Newton-PTC | case=bump_channel_flow | ranks=4 | global_DOFs=12480
-------------------------------------------------------------------------------------------------------------
 Iter |     CFL    |  ||R||_2   |  Rel ||R|| |  alpha  | GMRES |  JVP  | PC | RSS(MB) |  Time(s) | Step(s)
-------------------------------------------------------------------------------------------------------------
    0 |  5.000e-01 |  1.245e+00 |  1.000e+00 |  0.0000 |     0 |     0 |  - |   512.3 |     0.12 |    0.00
    1 |  5.000e-01 |  8.912e-01 |  7.158e-01 |  1.0000 |     6 |     7 |  Y |   518.1 |     0.45 |    0.33
    ...
```

- `PC = Y` indicates the 1st-order block Jacobian was reassembled and `BlockILU0Preconditioner` was refactorized on that nonlinear iteration; `-` indicates preconditioner lagging reused the previous factorization.
- `alpha < 1.0` indicates analytical positivity limiting and/or polynomial backtracking line search.
- When `output.terminal_plot: true`, an ASCII Braille $\log_{10}(\|\mathbf{R}\|_2/\|\mathbf{R}_0\|_2)$ curve is printed after primal and each discrete adjoint objective solve.
