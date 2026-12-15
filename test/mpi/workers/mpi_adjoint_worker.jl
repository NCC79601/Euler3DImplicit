using Test
using Euler3DImplicit
using Euler3DImplicit: AdjointLinearOperator, JFNKLinearOperator, MPI, MPIVector,
                       compute_jvp!, compute_vjp!, dot, norm, parse_monitors

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "..", "test_resources.jl"))

function _make_mpi_adjoint_cfg(
        out_dir::AbstractString;
        pressure_mode::String = "uniform"
)
    base_cfg = load_config(BUMP_FLOW_CONFIG)
    bcs = AbstractBoundaryCondition[bc isa OutletBC ?
                                    OutletBC(
                                        bc.name,
                                        bc.patch_names,
                                        70.0e3,
                                        bc.backflow_temperature,
                                        pressure_mode
                                    ) : bc
                                    for bc in base_cfg.physics.boundary_conditions]
    phys = PhysicsConfig(
        base_cfg.physics.equation,
        base_cfg.physics.fluid,
        base_cfg.physics.reference_state,
        base_cfg.physics.accuracy_order,
        base_cfg.physics.gradient,
        base_cfg.physics.flux,
        base_cfg.physics.limiter,
        bcs,
        base_cfg.physics.initial_conditions
    )
    nl = base_cfg.solver.nonlinear_solver
    nl_new = NonlinearSolverConfig(
        nl.ptc,
        nl.line_search,
        nl.preconditioner_lagging,
        nl.limiter_freezing,
        nl.first_order_startup,
        ConstRelativeResidualDrop(1.0e-12),
        nl.max_iterations
    )
    adj_cfg = AdjointSolverConfig(;
        restart = 100,
        max_iterations = 500,
        tolerance = 1.0e-11,
        export_vtk = true,
        vtk_prefix = "",
        derivative_file = "adjoint_derivatives",
        ptc = nothing
    )
    solver_new = SolverConfig(
        base_cfg.solver.parallel,
        base_cfg.solver.linear_solver,
        nl_new,
        adj_cfg
    )
    out_new = OutputConfig(;
        directory = String(out_dir),
        vtk_prefix = "bump_mpi_adj",
        write_vtk = false,
        log_file = base_cfg.output.log_file,
        history_file = base_cfg.output.history_file,
        monitor_file = base_cfg.output.monitor_file,
        print_interval = base_cfg.output.print_interval,
        monitor_interval = base_cfg.output.monitor_interval,
        header_interval = base_cfg.output.header_interval,
        terminal_plot = false
    )
    mons = parse_monitors([
        Dict(
            "name" => "inlet_p0",
            "type" => "mass_flow_average",
            "field" => "total_pressure",
            "patch_name" => ["FlowDomain.Inlet"],
            "output" => false
        ),
        Dict(
            "name" => "outlet_p0",
            "type" => "mass_flow_average",
            "field" => "total_pressure",
            "patch_name" => ["FlowDomain.Outlet"],
            "output" => false
        ),
        Dict(
            "name" => "total_pressure_ratio",
            "type" => "ratio",
            "numerator" => "outlet_p0",
            "denominator" => "inlet_p0",
            "adjoint" => true
        ),
        Dict(
            "name" => "bump_drag",
            "type" => "force",
            "patch_name" => ["FlowDomain.Wall_bump"],
            "direction" => [0.0, 0.0, 1.0],
            "adjoint" => true
        ),
        Dict(
            "name" => "max_mach_ks",
            "type" => "volume_ks_max",
            "field" => "mach",
            "ks_rho" => 50.0,
            "adjoint" => true
        )
    ])
    return SimulationConfig(
        base_cfg.metadata,
        base_cfg.mesh,
        phys,
        solver_new,
        out_new,
        mons
    )
end

function run_adjoint_worker()
    MPI.Init()
    try
        comm = MPI.COMM_WORLD
        rank = MPI.Comm_rank(comm)
        n_ranks = MPI.Comm_size(comm)

        tmp_dir = rank == 0 ? mktempdir() : ""
        tmp_dir = MPI.bcast(tmp_dir, 0, comm)
        cfg = _make_mpi_adjoint_cfg(tmp_dir)

        sim = solve(cfg, comm; print_stdout = false)
        @assert sim.result.converged "MPI primal failed to converge on rank $rank"
        @assert length(sim.adjoint) == 3

        # 1. Parallel VJP vs JVP dot-product identity across 4 ranks
        disc = sim.disc
        dmesh = sim.dmesh
        ws = ResidualWorkspace(dmesh)
        n_owned = disc.n_owned
        n_vec = 5 * n_owned
        Δτ = ones(Float64, n_owned)
        gdofs = dmesh.local_to_global_dof
        v = [sin(0.31 * gdofs[div(k - 1, 5) + 1] + 0.17 * mod1(k, 5)) for k in 1:n_vec]
        z = [cos(0.43 * gdofs[div(k - 1, 5) + 1] - 0.13 * mod1(k, 5)) for k in 1:n_vec]

        op_jvp = JFNKLinearOperator(
            sim.U, Δτ, disc, ws;
            prec = nothing, comm = comm,
            order = 2, include_time_term = false,
            exchange_halo = true, freeze_limiter = false
        )
        op_vjp = AdjointLinearOperator(
            sim.U, Δτ, disc, ws;
            prec = nothing, comm = comm,
            order = 2, include_time_term = false,
            exchange_halo = true, freeze_limiter = false
        )
        Jv = similar(v)
        JTz = similar(z)
        compute_jvp!(Jv, op_jvp, v; apply_prec = false)
        compute_vjp!(JTz, op_vjp, z; apply_prec = false)
        lhs = dot(MPIVector(z, comm), MPIVector(Jv, comm))
        rhs = dot(MPIVector(v, comm), MPIVector(JTz, comm))
        dp_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0e-30)
        @assert dp_err < 1.0e-13 "MPI VJP vs JVP dot-product error too large: $dp_err"

        # 1b. Parallel VJP vs JVP dot-product identity for "average" outlet (_mpi_sum)
        cfg_avg = _make_mpi_adjoint_cfg(tmp_dir; pressure_mode = "average")
        disc_avg = build_spatial_discretization(dmesh, cfg_avg, comm)
        op_jvp_avg = JFNKLinearOperator(
            sim.U, Δτ, disc_avg, ws;
            prec = nothing, comm = comm,
            order = 2, include_time_term = false,
            exchange_halo = true, freeze_limiter = false
        )
        op_vjp_avg = AdjointLinearOperator(
            sim.U, Δτ, disc_avg, ws;
            prec = nothing, comm = comm,
            order = 2, include_time_term = false,
            exchange_halo = true, freeze_limiter = false
        )
        compute_jvp!(Jv, op_jvp_avg, v; apply_prec = false)
        compute_vjp!(JTz, op_vjp_avg, z; apply_prec = false)
        lhs_avg = dot(MPIVector(z, comm), MPIVector(Jv, comm))
        rhs_avg = dot(MPIVector(v, comm), MPIVector(JTz, comm))
        dp_err_avg = abs(lhs_avg - rhs_avg) / max(abs(lhs_avg), abs(rhs_avg), 1.0e-30)
        @assert dp_err_avg < 1.0e-13 "MPI average-outlet VJP vs JVP error too large: $dp_err_avg"

        # 2. Gather global adjoint fields and compare against serial on rank 0
        g_psi_list = [gather_owned_field(r.ψ, dmesh, comm) for r in sim.adjoint]
        g_dX_list = [gather_owned_field(r.dJ_dX, dmesh, comm) for r in sim.adjoint]
        MPI.Barrier(comm)

        if rank == 0
            @assert isfile(joinpath(tmp_dir, "adjoint_bump_mpi_adj.pvtu"))
            for p in 1:n_ranks
                part_vtu = joinpath(
                    tmp_dir, "adjoint_bump_mpi_adj", "adjoint_bump_mpi_adj_$(p).vtu"
                )
                @assert isfile(part_vtu) && filesize(part_vtu) > 0
            end
            @assert isfile(joinpath(tmp_dir, "adjoint_derivatives.yml"))
            @assert isfile(joinpath(tmp_dir, "adjoint_derivatives.csv"))
            @assert isfile(joinpath(tmp_dir, "adjoint_history.csv"))
            @assert isfile(joinpath(tmp_dir, "adjoint_solver.log"))
            @assert isfile(joinpath(tmp_dir, "adjoint_meta.yml"))
            @assert isfile(joinpath(tmp_dir, "solver_meta.yml"))
            @assert isfile(joinpath(tmp_dir, "monitors.yml"))

            cfg_ser = _make_mpi_adjoint_cfg(joinpath(tmp_dir, "serial_ref"))
            sim_ser = solve(cfg_ser, MPI.COMM_NULL; print_stdout = false)
            @assert sim_ser.result.converged
            @assert length(sim_ser.adjoint) == length(sim.adjoint)

            for (idx, (r_mpi, r_ser)) in enumerate(zip(sim.adjoint, sim_ser.adjoint))
                @assert r_mpi.converged && r_ser.converged
                @assert r_mpi.rel_residual <= 1.0e-10
                val_err = abs(r_mpi.value - r_ser.value) / max(abs(r_ser.value), 1.0)
                @assert val_err < 1.0e-10 "Objective $(r_mpi.name) J mismatch: $val_err"

                g_psi_ser = gather_owned_field(r_ser.ψ, sim_ser.dmesh, MPI.COMM_NULL)
                g_dX_ser = gather_owned_field(r_ser.dJ_dX, sim_ser.dmesh, MPI.COMM_NULL)
                psi_err = norm(g_psi_list[idx] .- g_psi_ser) /
                          max(norm(g_psi_ser), 1.0e-30)
                dX_err = norm(g_dX_list[idx] .- g_dX_ser) /
                         max(norm(g_dX_ser), 1.0e-30)
                @assert psi_err < 1.0e-8 "Objective $(r_mpi.name) psi MPI vs serial mismatch: $psi_err"
                @assert dX_err < 1.0e-8 "Objective $(r_mpi.name) dJ_dX MPI vs serial mismatch: $dX_err"

                for ((k_m, v_m, _), (k_s, v_s, _)) in zip(r_mpi.bc_derivatives, r_ser.bc_derivatives)
                    @assert k_m == k_s
                    @assert isapprox(v_m, v_s; rtol = 1.0e-6, atol = 1.0e-11) "Objective $(r_mpi.name) BC[$k_m] MPI vs serial mismatch: mpi=$v_m, ser=$v_s"
                end
            end

            rm(tmp_dir; recursive = true, force = true)
        end
    finally
        MPI.Finalize()
    end
end

run_adjoint_worker()
