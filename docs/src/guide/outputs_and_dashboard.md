# [Outputs & Live Dashboard](@id outputs_and_dashboard)

All solver outputs are written on MPI rank 0 to `output.directory` (with distributed VTK piece `.vtu` files written in parallel per rank inside a `<prefix>/` subdirectory and assembled by rank 0 into `<prefix>.pvtu`).

## Output Directory Layout

| File | Produced When | Purpose |
| :--- | :--- | :--- |
| `solver.log` | Always (when `output.log_file != ""`) | Setup telemetry, primal Newton-PTC table, Braille convergence curve, VTK status, and 1-line start/finish pointers to `adjoint_solver.log`. |
| `adjoint_solver.log` | Discrete adjoint runs (`adjoint: true`) | Exclusive detailed log of all adjoint objectives: GMRES / Adjoint-PTC progress tables, per-objective summary, Braille curves, and export notices (not duplicated in `solver.log`). |
| `solver_history.csv` | Always (when `output.history_file != ""`) | Full per-iteration primal residual, equation-wise norms, CFL, line-search step $\alpha$, GMRES/JVP counts, memory, and timing telemetry. |
| `solver_meta.yml` | Always during/after `solve_steady!` | Atomically updated YAML run metadata (`status`, `n_ranks`, `global_DOFs`, `ptc`, `lagging`, `limiter`, `iter`, `rel_R`, `wall_time_s`, `rss_total_mib`). |
| `monitor_history.csv` | Configured monitors with `output: true` | Per-iteration SI physical values for all output-enabled monitors. |
| `monitors.yml` | Any configured `monitors:` | Final converged/stopped SI value, derived unit, type, category, and flags (`output`, `adjoint`) for every monitor (including `output: false`). |
| `adjoint_history.csv` | Discrete adjoint runs | Per-objective GMRES / Adjoint-PTC residual history (`objective,iter,abs_residual,rel_residual,ptc_step,cfl,wall_time_s`). |
| `adjoint_meta.yml` | Discrete adjoint runs | Atomically updated YAML metadata for the adjoint stage (`status`: `Running`/`CONVERGED`/`PARTIAL`/`FAILED`, `n_objectives`, `n_converged`, `total_gmres_iters`, per-objective summary). |
| `adjoint_derivatives.yml` & `.csv` | Discrete adjoint runs (`derivative_file != ""`) | Scalar non-geometric boundary-condition total derivatives $\mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}$ in physical units. |
| `<vtk_prefix>.vtu` / `.pvtu` | `output.write_vtk: true` | Dimensional primal fields: `Density`, `Velocity`, `VelocityMag`, `Pressure`, `Temperature`, `Mach`, `TotalPressure`, `TotalTemperature`, `Entropy`, `Rank`. |
| `<adj_vtk_prefix>.vtu` / `.pvtu` | `solver.adjoint.export_vtk: true` | Adjoint state components `<obj>_psi_{rho,rhou,rhov,rhow,rhoE}`, volumetric shape derivative vectors `<obj>_dJ_dX`, and magnitudes `<obj>_dJ_dX_mag`. |

## Convergence History Schemas

### `solver_history.csv` Columns

| Column | Description |
| :--- | :--- |
| `iter` | Nonlinear iteration index (`0` = initial residual before updates). |
| `cfl` | CFL number used on that iteration. |
| `norm_R`, `rel_R` | Global L2 residual norm $\lVert\mathbf{R}\rVert_2$ and relative norm $\lVert\mathbf{R}\rVert_2 / \lVert\mathbf{R}_0\rVert_2$. |
| `norm_{rho,rhou,rhov,rhow,rhoE}` | Individual equation L2 norms. |
| `rel_{rho,rhou,rhov,rhow,rhoE}` | Floored per-equation normalized norms ($\text{floor} = 10^{-2}\lVert\mathbf{R}_0\rVert_2$). |
| `alpha` | Accepted line-search step size $\alpha$. |
| `gmres_iters`, `jvp_evals` | Inner GMRES iterations and forward-AD JVP calls on that step. |
| `pc_rebuilt`, `limiter_frozen` | Boolean flags (`0`/`1`) indicating preconditioner rebuild and limiter freezing state. |
| `wall_time_s`, `step_time_s` | Cumulative wall-clock time and single-iteration duration in seconds. |
| `rss_max_mib`, `rss_total_mib`, `heap_total_mib` | Cross-rank memory telemetry in MiB. |

### Structured YAML Summaries (`monitors.yml` & `adjoint_derivatives.yml`)

`monitors.yml` records every configured monitor regardless of `output: true/false`, making post-processing scripts independent of CSV column filtering:

```yaml
case_name: "bump_channel_flow_refine"
status: CONVERGED
iteration: 42
monitors:
  bump_drag:
    value: 1.234567890123e+02
    unit: "N"
    type: "force"
    category: "surface"
    patches: ["FlowDomain.Wall_bump"]
    output: true
    adjoint: true
```

`adjoint_derivatives.yml` stores objective values, convergence flags, and non-geometric boundary-condition derivatives $\mathrm{d}J/\mathrm{d}\alpha_{\mathrm{bc}}$ in SI units under `objectives.<name>.bc_derivatives.<bc_key>.{derivative, unit}`.

## Live Dash Convergence Dashboard

An interactive Plotly/Dash web monitor lives in the self-contained subproject [`apps/dashboard/`](https://github.com/NCC79601/Euler3DImplicit/tree/main/apps/dashboard):

```bash
julia --project=apps/dashboard -e 'using Pkg; Pkg.instantiate()'
julia --project=apps/dashboard apps/dashboard/app.jl examples --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050` in a browser. The dashboard recursively scans the target directory for active or completed runs (`solver_history.csv`, plus legacy `residuals.csv` runs), polls live runs at a configurable interval, and renders:
- Multi-run comparison for global and per-equation residuals (Normalized or Raw L2, Log or Linear scale, optional iteration-0 skip),
- CFL evolution, GMRES & JVP work per step, and cross-rank RSS memory usage,
- Monitor history curves (`monitor_history.csv`) and per-objective adjoint GMRES convergence (`adjoint_history.csv`),
- Summary tables backed by `solver_meta.yml` (with backward-compatible fallback to `run_meta.json`).
