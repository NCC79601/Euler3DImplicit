# [Configuration Reference](@id configuration_reference)

Simulation inputs are specified in a single YAML file parsed by [`load_config`](@ref) and validated by [`validate_config`](@ref). Component selections (`mesh_reader`, `fluid`, `gradient`, `flux`, `limiter`, `boundary_conditions[].type`, `linear_solver.backend`, `preconditioner.type`, `convergence_criteria.method`, `ptc.method`, `preconditioner_lagging.method`, `monitors[].field`) use `Euler3DImplicit.jl`'s self-discovering trait registry—unknown values automatically report all registered options in a [`ConfigError`](@ref).

---

## Top-Level Structure

```yaml
metadata: ...
mesh: ...
physics: ...
solver: ...
output: ...     # optional (all keys have defaults)
monitors: ...   # optional
```

---

## `metadata`

Optional simulation metadata block.

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `String` | `"unnamed_simulation"` | Case identifier used for default `output.vtk_prefix` and metadata files (`solver_meta.yml`, `adjoint_meta.yml`, `monitors.yml`). |
| `description` | `String` | `""` | Free-text description. |

---

## `mesh`

Mesh zones and periodic/interface topology definitions. See [Spatial Discretization](@ref theory_spatial) and [Linear Solver & Parallelism](@ref theory_linear).

### `mesh.zones[]` (required, non-empty list)

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `String` | *required* | Unique zone identifier referenced by `mesh.interfaces`. |
| `mesh_file` | `String` | *required* | Path to mesh file (resolved relative to the YAML config file directory if relative). |
| `mesh_reader` | `String` | *required* | Mesh reader component name (`StarCGNS`). |
| `reader_properties` | `Dict` | `nothing` | Optional reader-specific property mapping. |
| `unit` | `String` | `"m"` | Length unit of stored coordinates (`"m"`, `"mm"`, `"cm"`, `"in"`, `"ft"`), converted to meters via `unit_scale`. |

### `mesh.interfaces[]` (optional list)

Currently supports `type: translational_periodic` (`TranslationalPeriodicConfig`):

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `String` | `"interface"` | Interface identifier. |
| `type` | `String` | *required* | `"translational_periodic"`. |
| `pitch` | `"auto"` or `[dx, dy, dz]` | `"auto"` | Translation vector shifting `patch_pair[1]` onto `patch_pair[2]`; `"auto"` infers pitch from patch centroids. |
| `patch_pair` | `Vector` (length 2) | *required* | Two mappings, each specifying `zone: <String>` and `patch_name: <String or Vector{String}>`. |

---

## `physics`

Governing equations, thermodynamics, spatial discretization, boundary conditions, and initial conditions.

### Core Physics Keys

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `equation_type` | `String` | *required* | Governing equation model (`"Euler"`). |
| `fluid` | `String` or `Dict` | *required* | `"air_ideal"`, or `{type: air_ideal, gamma: 1.4, R: 287.058}`. |
| `accuracy_order` | `Int` | `2` | Spatial reconstruction order (`1` or `2`). See [Spatial Discretization](@ref theory_spatial). |
| `flux` | `String` or `Dict` | `"HLLC"` | Riemann flux scheme (`"HLLC"`). |

### `physics.reference_state` (optional)

Reference scales for internal nondimensionalization (see [Linear Solver & Parallelism](@ref theory_linear)):

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `method` | `String` | `"auto"` | `"auto"` infers `(p_ref, T_ref)` from `farfield` -> `inlet` -> `supersonic_inlet` -> `uniform` IC; `"manual"` requires explicit `pressure` and `temperature`. |
| `pressure` | `Float64` | `nothing` | Reference pressure $p_{\mathrm{ref}}$ `[Pa]` (required when `method: manual`). |
| `temperature` | `Float64` | `nothing` | Reference temperature $T_{\mathrm{ref}}$ `[K]` (required when `method: manual`). |
| `length` | `Float64` | `nothing` | Reference length $L_{\mathrm{ref}}$ `[m]`; `nothing` uses global axis-aligned bounding-box max extent. |

### `physics.gradient` (optional)

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `type` | `String` | `"wlsq"` | Gradient reconstruction scheme (`"wlsq"`). |
| `weighted` | `Bool` | `true` | Enable inverse-distance weights $w_{ij} = \lVert\mathbf{x}_j - \mathbf{x}_i\rVert^{-p}$. |
| `weight_power` | `Float64` | `1.0` (`0.0` if unweighted) | Distance exponent $p \ge 0$. |
| `solver` | `String` | `"qr"` | Least-squares factorization (`"qr"`, 3-column Modified Gram-Schmidt). |

### `physics.limiter` (optional)

Defaults to unconstrained 2nd-order reconstruction (`NoLimiter`) if omitted.

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `type` | `String` | *required* | `"Nishikawa_R3"`, `"Venkatakrishnan"`, or `"none"`. See [Spatial Discretization](@ref theory_spatial). |
| `properties.K` | `Float64` | `1.0` | Smoothness parameter $K$ controlling limiter threshold $\epsilon$. |
| `properties.epsilon_floor` | `Float64` | `1e-30` | Minimum floor $\epsilon_{\mathrm{floor}}$ preventing division by zero in uniform regions. |

### `physics.boundary_conditions[]` (required, non-empty list)

Each entry specifies `name`, `type`, `patch_name` (`String` or `Vector{String}`), and `properties`. See [Boundary Conditions](@ref theory_bc) for weak Riemann boundary formulations.

| `type` | Properties & Defaults |
| :--- | :--- |
| `"inlet"` | `total_pressure` (req, Pa), `total_temperature` (req, K), `velocity_direction: {method: "normal_to_patch" \| "vector", vector: [dx, dy, dz]}`. |
| `"supersonic_inlet"` | `mach` (req), `pressure` (req, Pa), `temperature` (req, K), `direction: [dx, dy, dz]` (req). |
| `"outlet"` | `static_pressure` (req, Pa), `backflow_temperature` (`300.0` K), `pressure_mode` (`"uniform"` or `"average"`), `profile_blend` (`0.1`, relaxation factor $\beta_{\mathrm{blend}} \in [0, 1]$ for `"average"` mode). |
| `"slip_wall"` | *(none)* — inviscid Galerkin wall pressure force integration. |
| `"farfield"` | `mach` (req), `pressure` (req, Pa), `temperature` (req, K), `direction: [dx, dy, dz]` (req), `method` (`"riemann"`; `"nrbc_1d"` reserved). |

### `physics.initial_conditions` (required)

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `method` | `String` | *required* | `"uniform"`. |
| `properties.velocity` | `Vector{Float64}` | *required* | Initial velocity $[u, v, w]$ `[m/s]`. |
| `properties.pressure` | `Float64` | *required* | Initial static pressure `[Pa]`. |
| `properties.temperature` | `Float64` | *required* | Initial static temperature `[K]`. |

---

## `solver`

Linear solver, nonlinear Newton-PTC solver, parallel process hint, and discrete adjoint configuration.

### `solver.parallel` (optional)

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `processes` | `Int` | `1` | Default MPI rank count used by `scripts/run.jl` when `--np` is not passed. |

### `solver.linear_solver` (required)

See [Linear Solver & Parallelism](@ref theory_linear).

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `backend` | `String` | `"Julia_native"` | Linear solver backend (`"Julia_native"`). |
| `solver` | `String` | `"GMRES"` | Krylov method (`"GMRES"`). |
| `restart` | `Int` | `30` | GMRES restart subspace size $m$. |
| `max_iterations` | `Int` | `1000` | Maximum GMRES iterations per linear solve. |
| `preconditioner.type` | `String` | *required* | `"ILU"`. |
| `preconditioner.fillin_level` | `Int` | `0` | Point-block ILU fill level (`0`). |
| `preconditioner.RAS_overlap` | `Int` | `0` | Restricted Additive Schwarz overlap (`0`). |
| `convergence_criteria.method` | `String` | *required* | `"const_relative_residual_drop"` (`value`) or `"eisenstat_walker"` (`eta_init: 0.1`, `eta_max: 0.1`, `gamma: 0.9`, `alpha: 2.0`, `eta_min: 1e-6`). |

### `solver.nonlinear_solver` (required)

See [Nonlinear Solver & Globalization](@ref theory_nonlinear).

| Subsection / Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_iterations` | `Int` | `1000` | Maximum Newton-PTC outer iterations. |
| `convergence_criteria` | `Dict` | *required* | `method: "const_relative_residual_drop"`, `value: <Float64>` (drop in $\lVert\mathbf{R}\rVert_2 / \lVert\mathbf{R}_0\rVert_2$). |
| `ptc.method` | `String` | `"switched_evolution_relaxation"` | CFL evolution law (`CFL_init: 0.5`, `CFL_min: min(0.1, CFL_init)`, `CFL_max: 1e6`, `beta: 1.0`, `shrink_on_failure: 0.5`, `max_growth_factor: 10.0`). |
| `line_search` | `Dict` or `String` | `"backtracking"` | `alpha_init: 1.0`, `alpha_min: 1e-4`, `shrink: 0.5`, `max_steps: 10`, `c1: 1e-4`, `mu_rise: 1.5`, `cfl_ref: 10.0`, `nonmonotone_window: 5`, `max_rel_change: 0.5`, `use_quadratic_model: true`, `quadratic_safeguard: [0.1, 0.5]`. |
| `preconditioner_lagging` | `Dict` | `"none"` | `"none"`, `"fixed_interval"` (`interval: 5`), or `"adaptive"` (`max_interval: 10`, `gmres_ratio_threshold: 1.5`, `gmres_abs_threshold: 40`, `cfl_ratio_threshold: 2.0`). |
| `first_order_startup` | `Dict` | `enabled: false` | Optional 1st-order spatial warm-start (`enabled: false`, `max_iterations: 50`, `residual_threshold: 1e-2`, `cfl_max: 50.0`, `cfl_after_switch: 1.0`). |
| `limiter_freezing` | `Dict` | `enabled: false` | Freeze limiter coefficients $\boldsymbol{\Psi}$ once `rel_R <= residual_threshold` (`enabled: false`, `residual_threshold: 1e-4`, `min_iterations: 20`). |

### `solver.adjoint` (optional)

Automatically active whenever one or more items in `monitors:` specify `adjoint: true`. See [Monitors & Discrete Adjoint](@ref theory_monitors_adjoint).

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `restart` | `Int` | `100` | Adjoint GMRES restart subspace size. |
| `max_iterations` | `Int` | `500` | Maximum GMRES iterations (or inner budget per Adjoint-PTC step). |
| `tolerance` | `Float64` | `1e-10` | Relative adjoint residual target $\lVert(\partial\mathbf{R}/\partial\mathbf{U})^{\mathsf{T}}\psi - (\partial J/\partial\mathbf{U})^{\mathsf{T}}\rVert_2 / \lVert(\partial J/\partial\mathbf{U})^{\mathsf{T}}\rVert_2$. |
| `export_vtk` | `Bool` | `true` | Export $\psi$ and $\mathrm{d}J/\mathrm{d}\mathbf{X}$ fields to `.vtu`/`.pvtu`. |
| `vtk_prefix` | `String` | `""` | File prefix (`""` uses `"adjoint_" * output.vtk_prefix`). |
| `derivative_file` | `String` | `"adjoint_derivatives"` | Output base filename (`<derivative_file>.{yml,csv}`); `""` disables export. |
| `ptc_cfl` | `Float64` or `null` | `Inf` | Finite values (e.g. `100.0`) enable Adjoint-PTC defect-correction stabilization before pure steady GMRES. |

---

## `output`

Optional output, logging, and terminal plotting settings (`OutputConfig`).

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `directory` | `String` | `"output"` | Output folder (resolved relative to YAML file directory). |
| `vtk_prefix` | `String` | `metadata.name` | Prefix for primal solution `.vtu`/`.pvtu` files. |
| `write_vtk` | `Bool` | `true` | Write dimensional primal VTK files after steady solve. |
| `log_file` | `String` | `"solver.log"` | Primal solver log filename (`""` disables log file). |
| `history_file` | `String` | `"solver_history.csv"` | Nonlinear convergence CSV filename (`""` disables CSV). |
| `monitor_file` | `String` | `"monitor_history.csv"` | Monitor time-series CSV filename (`""` disables CSV). |
| `print_interval` | `Int` | `1` | Terminal & log table print frequency (every `print_interval` nonlinear iterations). |
| `monitor_interval` | `Int` | `1` | Frequency for evaluating and appending monitors to `monitor_history.csv`. |
| `header_interval` | `Int` | `50` | Repeat table column headers every `header_interval` printed rows. |
| `terminal_plot` | `Bool` | `true` | Render Unicode Braille log-residual curves for primal and adjoint solves. |

---

## `monitors`

Optional list of engineering quantities and discrete adjoint objectives evaluated in SI units. See [Monitors & Discrete Adjoint](@ref theory_monitors_adjoint).

Common flags on every monitor entry:
- `name` *(req, `String`)*: Unique identifier.
- `type` *(req, `String`)*: Monitor reduction or composite operator (listed below).
- `output` *(`Bool`, default `true`)*: Write column to `monitor_history.csv` (all monitors still appear in `monitors.yml`).
- `adjoint` *(`Bool`, default `false`)*: Trigger a discrete adjoint solve for this monitor as an objective $J$.

### Monitor Categories & Types

1. **Surface Monitors** (`patch_name: <String or Vector{String}>`):
   - `surface_integral`, `area_average`, `mass_flow_average`, `surface_min`, `surface_max`, `surface_ks_min`, `surface_ks_max`: require `field`; `surface_ks_*` accept `ks_rho` (default `50.0`).
   - `mass_flow`: discrete flux-consistent mass flow rate (optional `field`).
   - `force`: integrated pressure force projected onto unit vector `direction: [dx, dy, dz]` (req).
2. **Volume Monitors** (domain-wide):
   - `volume_integral`, `volume_average`, `volume_min`, `volume_max`, `volume_ks_min`, `volume_ks_max`: require `field`; `volume_ks_*` accept `ks_rho` (default `50.0`).
3. **Composite Monitors** (DAG topological expressions over prior/other monitors):
   - `linear_combination`: `operands: [...]`, `weights: [w1, ...]` (default ones), `offset: 0.0`.
   - `ratio`: `numerator` & `denominator` (or `operands: [num, den]`).
   - `product`: `operands: [...]`.
   - `power`: `operand` (or `operands: [op]`), `exponent` (req).
   - `abs`: `operand` (or `operands: [op]`).

### Built-in Field Quantities (`AbstractFieldQuantity`)

`"density"` (`kg/m^3`), `"pressure"` (`Pa`), `"temperature"` (`K`), `"mach"` (`-`), `"total_pressure"` (`Pa`), `"total_temperature"` (`K`), `"entropy"` (`J/(kg*K)`), `"enthalpy"` (`J/kg`), `"total_enthalpy"` (`J/kg`), `"dynamic_pressure"` (`Pa`), `"velocity_x"` (`m/s`), `"velocity_y"` (`m/s`), `"velocity_z"` (`m/s`), `"velocity_mag"` (`m/s`), `"normal_velocity"` (`m/s`).
