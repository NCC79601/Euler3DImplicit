# [Julia API & Extensions](@id julia_api)

## Programmatic End-to-End Execution

All solver stages can be driven from Julia via [`load_config`](@ref) and [`solve`](@ref):

```julia
using Euler3DImplicit
using Euler3DImplicit: MPI

cfg = load_config("examples/bump_channel_flow_refine/bump_channel_flow_refine_config.yml")
validate_config(cfg)

sim = solve(cfg; output_dir = mktempdir(), print_stdout = true)
```

For MPI runs started via `mpiexec -n 4 julia --project=. my_script.jl`, initialize MPI and pass `MPI.COMM_WORLD`:

```julia
using Euler3DImplicit
using Euler3DImplicit: MPI

MPI.Init()
try
    sim = solve("config.yml", MPI.COMM_WORLD)
    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        println("Primal converged = ", sim.result.converged)
        for adj in sim.adjoint
            println("Objective ", adj.name, " = ", adj.value,
                    ", BC derivatives = ", adj.bc_derivatives)
        end
    end
finally
    MPI.Finalize()
end
```

### Returned `NamedTuple` Fields

`solve` returns a `NamedTuple` containing:

| Field | Type | Description |
| :--- | :--- | :--- |
| `dmesh` | [`DistributedMesh`](@ref) | Local owned/halo/periodic-ghost mesh, partition map, and [`HaloPlan`](@ref). |
| `disc` | [`SpatialDiscretization`](@ref) | Nondimensional geometry, [`ReferenceScales`](@ref), WLSQ operators, limiters, and BCs. |
| `U` | `Matrix{Float64}` (`5 × n_local`) | Nondimensional conservative flow state $\mathbf{U} = (\rho, \rho u, \rho v, \rho w, \rho E)^{\mathsf{T}}$. |
| `result` | [`NonlinearSolveResult`](@ref) | Primal convergence status, residual history, GMRES/JVP counts, and peak RSS telemetry. |
| `monitors` | `Union{Nothing, MonitorManager}` | Evaluated monitor histories and latest values (`latest_monitor_values(sim.monitors)`). |
| `adjoint` | `Vector{AdjointObjectiveResult}` | Solved adjoint vectors $\boldsymbol{\psi}$, shape derivatives `dJ_dX`, and `bc_derivatives` for each `adjoint: true` objective. |
| `vtk_files` | `Vector{String}` | Paths to written primal `.vtu` / `.pvtu` files (empty if `output.write_vtk = false`). |

## Staged Control (Mesh, Discretization, Solve & Verify)

Each pipeline stage can also be called directly:

```julia
# build distributed mesh
dmesh = distribute_mesh(cfg, comm)

# build discretizations
disc = build_spatial_discretization(dmesh, cfg, comm)

# create working vectors
ws = ResidualWorkspace(dmesh)
U = Matrix{Float64}(undef, 5, dmesh.n_local)

# apply initial conditions
initialize_flow!(U, cfg, disc)

# create monitor manager
mon_mgr = MonitorManager(dmesh, disc, cfg, comm)

# perform primal solution
result = solve_steady!(U, disc, ws, cfg, comm; monitor_manager = mon_mgr)

# perfrom adjoint solution
adj_results = solve_adjoints!(U, dmesh, disc, ws, mon_mgr, cfg, comm)
```

To verify discrete adjoint derivatives against exact forward-mode `Enzyme` tangent AD along an arbitrary perturbation `(dX_dir, dα_bc_dir)`, call [`verify_adjoint_forward_ad`](@ref):

```julia
fwd = verify_adjoint_forward_ad(U, dmesh, disc, ws, mon_mgr, cfg, "bump_drag", dX_dir, dα_bc_dir, comm)
```

## Extending via Self-Discovering Abstract Types

The YAML configuration parser uses `InteractiveUtils.subtypes(AbstractType)` combined with [`config_name`](@ref) and [`from_config`](@ref) traits to auto-discover concrete implementations with zero central `if/elseif` registries.

### Example: Adding a Custom `AbstractFieldQuantity`

To add a custom monitor field (usable immediately under `monitors[].field` in YAML, and automatically compatible with reverse-mode discrete adjoints when written in type-generic, zero-allocation AD-safe Julia):

```julia
using Euler3DImplicit
using Euler3DImplicit: SVector

struct KineticEnergyField <: AbstractFieldQuantity end

Euler3DImplicit.config_name(::Type{KineticEnergyField}) = "kinetic_energy"
Euler3DImplicit.from_config(::Type{KineticEnergyField}, ::AbstractDict) = KineticEnergyField()
Euler3DImplicit.field_unit(::KineticEnergyField)::String = "J/kg"
Euler3DImplicit.field_reference_scale(::KineticEnergyField, ref::ReferenceScales)::Float64 = ref.u_ref^2

@inline function Euler3DImplicit.evaluate_field(
        ::KineticEnergyField,
        W::SVector{5, T},
        ::SVector{3, T}, # face normal, but here it is not needed
        ::GasProperties
)::T where {T}
    return T(0.5) * (W[2]^2 + W[3]^2 + W[4]^2)
end
```

Once evaluated in the Julia session, the `monitors:` entries with `field: kinetic_energy`  in the configuration file resolve automatically. When unsupported configurations are specified in the config file, the solver will throw a `ConfigError`, displaying a list of supported options by utilizing [`available_names`](@ref)`(AbstractFieldQuantity)`, in which `"kinetic_energy"` has been automatically appended. This mechanism makes the extension of the functionality as a easy, elegant, one-shot task, without the need of any other modifications of the existing code.

The same two-trait pattern (`config_name` + `from_config`) applies to:
- [`AbstractLimiter`](@ref) (plus `limiter_phi` and `_limiter_eps_param`),
- [`AbstractFlux`](@ref) (plus `compute_flux`),
- [`AbstractBoundaryCondition`](@ref), [`AbstractPTCConfig`](@ref), [`AbstractConvergenceCriterion`](@ref), [`AbstractLineSearchConfig`](@ref), [`AbstractPreconditionerLagging`](@ref), and [`AbstractMeshReader`](@ref).
