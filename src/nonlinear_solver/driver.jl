"""
    compute_boundary_integrals(
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Dict{String, NamedTuple}

Compute dimensional patch integrals (`area`, `mass_flow`, `mean_p`, `mean_p0`, `mean_T0`,
`mean_mach`) using the exact discrete FVM boundary mass flux across all MPI ranks.
"""
function compute_boundary_integrals(
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL
) where {T}
    ref = disc.ref
    gas_nd = disc.gas
    L2 = ref.L_ref^2
    m_scale = ref.ρ_ref * ref.u_ref * L2
    γ = ref.γ
    γm1 = γ - 1.0
    γ_exp = γ / γm1

    results = Dict{String,
        @NamedTuple{
            area::Float64,
            mass_flow::Float64,
            mean_p::Float64,
            mean_p0::Float64,
            mean_T0::Float64,
            mean_mach::Float64
        }}()

    for (pdata, bc) in disc.bcs
        loc_area = 0.0
        loc_mdot = 0.0
        loc_p_a = 0.0
        loc_p0_a = 0.0
        loc_T0_a = 0.0
        loc_M_a = 0.0

        p_mean_out = if bc isa OutletBC && bc.pressure_mode == "average"
            _outlet_mean_pressure_from_U(U, pdata, gas_nd, comm)
        else
            0.0
        end

        @inbounds for k in eachindex(pdata.owned_nodes)
            i = pdata.owned_nodes[k]
            S_nd = SVector{3, Float64}(
                Float64(pdata.owned_normals[1, k]),
                Float64(pdata.owned_normals[2, k]),
                Float64(pdata.owned_normals[3, k])
            )
            area_nd = norm(S_nd)
            area_nd <= 0.0 && continue
            n = S_nd / area_nd
            a = area_nd * L2

            Ui = SVector{5, Float64}(U[1, i], U[2, i], U[3, i], U[4, i], U[5, i])
            W_nd = conservative_to_primitive(Ui, gas_nd)
            W_dim = redim_primitive(W_nd, ref)
            ρ, u, v, w, p = W_dim[1], W_dim[2], W_dim[3], W_dim[4], W_dim[5]
            Temp = p / (ρ * ref.R_dim)
            a_snd = sqrt(γ * ref.R_dim * Temp)
            mach = hypot(u, v, w) / a_snd
            isen = 1.0 + 0.5 * γm1 * mach^2
            p0 = p * isen^γ_exp
            T0 = Temp * isen

            loc_area += a
            loc_mdot += _bc_discrete_mass_flux(
                W_nd, S_nd, n, bc, disc.flux, gas_nd, p_mean_out
            ) * m_scale
            loc_p_a += p * a
            loc_p0_a += p0 * a
            loc_T0_a += T0 * a
            loc_M_a += mach * a
        end

        glob = Float64[loc_area, loc_mdot, loc_p_a, loc_p0_a, loc_T0_a, loc_M_a]
        comm != MPI.COMM_NULL && MPI.Allreduce!(glob, +, comm)
        area = glob[1]
        inv_a = area > 0.0 ? 1.0 / area : 0.0
        results[pdata.name] = (
            area = area,
            mass_flow = glob[2],
            mean_p = glob[3] * inv_a,
            mean_p0 = glob[4] * inv_a,
            mean_T0 = glob[5] * inv_a,
            mean_mach = glob[6] * inv_a
        )
    end
    return results
end

"""
    run_simulation(
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing,
    )

Execute the complete end-to-end JFNK simulation pipeline: mesh distribution, spatial
discretization, flow initialization, Newton-PTC steady solve, and VTK solution export.
"""
function run_simulation(
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing
)
    eff_cfg = if output_dir === nothing
        cfg
    else
        dir = abspath(output_dir)
        out = cfg.output
        new_out = OutputConfig(
            dir,
            out.vtk_prefix,
            out.write_vtk,
            isempty(out.log_file) ? "" : joinpath(dir, basename(out.log_file)),
            isempty(out.history_file) ? "" : joinpath(dir, basename(out.history_file)),
            isempty(out.monitor_file) ? "" : joinpath(dir, basename(out.monitor_file)),
            out.print_interval,
            out.monitor_interval,
            out.header_interval,
            out.terminal_plot
        )
        SimulationConfig(
            cfg.metadata, cfg.mesh, cfg.physics, cfg.solver, new_out, cfg.monitors
        )
    end

    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    n_ranks = comm == MPI.COMM_NULL ? 1 : MPI.Comm_size(comm)
    if n_ranks > 1
        LinearAlgebra.BLAS.set_num_threads(1)
    end
    logger = ResidualLogger(eff_cfg, comm; print_stdout = print_stdout)
    try
        if eff_cfg.solver.parallel.processes > 1 && n_ranks == 1
            log_warn!(
                logger,
                "Config specifies `solver.parallel.processes = $(eff_cfg.solver.parallel.processes)` but Julia was launched on 1 rank. Use `julia --project=. tools/run.jl <config.yml>` or `mpiexec` for MPI parallelism."
            )
        end

        t0 = time()
        log_info!(
            logger,
            "Reading mesh, matching periodic pairs & partitioning across $(n_ranks) rank(s)..."
        )
        dmesh = distribute_mesh(eff_cfg, comm)
        log_info!(
            logger,
            @sprintf("Distributed mesh ready: global_DOFs=%d (%.2fs).", dmesh.n_global_dofs,
                time() - t0)
        )

        t1 = time()
        log_info!(logger, "Building median-dual geometry, WLSQ operators & boundary patches...")
        disc = build_spatial_discretization(dmesh, eff_cfg, comm)
        ws = ResidualWorkspace(dmesh)
        U = Matrix{Float64}(undef, 5, dmesh.n_local)
        initialize_flow!(U, eff_cfg, disc)
        monitor_mgr = isempty(eff_cfg.monitors) ? nothing :
                      MonitorManager(dmesh, disc, eff_cfg, comm)
        log_info!(
            logger,
            @sprintf("Spatial discretization & flow initialization ready (%.2fs).",
                time() - t1)
        )

        result = solve_steady!(
            U, disc, ws, eff_cfg, comm; logger = logger, monitor_manager = monitor_mgr
        )

        vtk_files = String[]
        if eff_cfg.output.write_vtk
            t2 = time()
            vtk_prefix = joinpath(eff_cfg.output.directory, eff_cfg.output.vtk_prefix)
            log_info!(logger, "Exporting dimensional VTK solution to $(vtk_prefix)...")
            vtk_files = export_solution_vtk(vtk_prefix, dmesh, disc, U, comm)
            log_info!(logger, @sprintf("VTK export completed in %.2fs.", time() - t2))
        end

        adj_results = AdjointObjectiveResult[]
        if has_adjoint_monitors(eff_cfg)
            if result.converged && monitor_mgr !== nothing
                adj_results = solve_adjoints!(
                    U, dmesh, disc, ws, monitor_mgr, eff_cfg, comm; logger = logger
                )
            else
                log_warn!(
                    logger,
                    "Skipping discrete adjoint solve because the primal steady-state solve did not converge."
                )
            end
        end

        return (
            dmesh = dmesh,
            disc = disc,
            U = U,
            result = result,
            monitors = monitor_mgr,
            adjoint = adj_results,
            vtk_files = vtk_files
        )
    finally
        close_logger!(logger)
    end
end

function run_simulation(
        cfg_path::AbstractString,
        comm::MPI.Comm = MPI.COMM_NULL;
        print_stdout::Bool = true,
        output_dir::Union{Nothing, AbstractString} = nothing
)
    cfg = load_config(cfg_path)
    return run_simulation(cfg, comm; print_stdout = print_stdout, output_dir = output_dir)
end
