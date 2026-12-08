using Euler3DImplicit
using Euler3DImplicit: BlockILU0Preconditioner, JFNKLinearOperator, MPI, SVector,
                       assemble_jacobian_1st!, build_block_csr_pattern,
                       build_local_distributed_mesh, compute_jvp!,
                       compute_local_timestep!, compute_residual_2nd!,
                       extract_partition_submeshes, factorize!, match_periodic_interfaces,
                       norm, partition_mesh, solve_linear_system!

function _fill_mpi_periodic_state!(U::Matrix{Float64}, disc::SpatialDiscretization)
    pitch_y = 0.3 / disc.ref.L_ref
    @inbounds for i in 1:(disc.n_owned)
        x = disc.geom.coords[1, i]
        y = disc.geom.coords[2, i]
        z = disc.geom.coords[3, i]
        phase = 2π * y / pitch_y
        W_i = SVector(
            1.0 + 0.05 * sin(phase + 1.7 * x - 0.9 * z) + 0.04 * (x + 0.37 * z),
            0.05 * cos(phase - 1.3 * x + 2.1 * z) + 0.08 * (x - 0.43 * z),
            0.04 * sin(phase + 2.3 * x + 1.1 * z) + 0.07 * (0.61 * x + z),
            0.35 + 0.12 * z + 0.05 * cos(phase + 1.9 * x - 1.4 * z) + 0.06 * x,
            0.92 - 0.14 * z + 0.05 * sin(phase - 2.1 * x + 0.8 * z) + 0.04 * x
        )
        Ui = primitive_to_conservative(W_i, disc.gas)
        for c in 1:5
            U[c, i] = Ui[c]
        end
    end
    return U
end

function _fill_mpi_perturbation(disc::SpatialDiscretization)
    pitch_y = 0.3 / disc.ref.L_ref
    v = Vector{Float64}(undef, 5 * disc.n_owned)
    @inbounds for i in 1:(disc.n_owned)
        x = disc.geom.coords[1, i]
        y = disc.geom.coords[2, i]
        z = disc.geom.coords[3, i]
        phase = 2π * y / pitch_y
        off = 5 * (i - 1)
        v[off + 1] = 0.05 * (1.0 + 0.3 * sin(phase) * cos(π * z))
        v[off + 2] = 0.03 * cos(π * x + phase)
        v[off + 3] = -0.02 * sin(2 * phase)
        v[off + 4] = 0.06 * (0.5 + z) * cos(phase)
        v[off + 5] = 0.08 * (1.0 - 0.2 * z + 0.1 * sin(phase))
    end
    return v
end

function _check_mpi_linear_mode(cfg::SimulationConfig, comm::MPI.Comm, tag::String)
    rank = MPI.Comm_rank(comm)
    dmesh = distribute_mesh(cfg, comm)
    disc = build_spatial_discretization(dmesh, cfg, comm)
    ws = ResidualWorkspace(dmesh)

    U = zeros(Float64, 5, dmesh.n_local)
    _fill_mpi_periodic_state!(U, disc)
    halo_exchange!(U, disc.halo_plan, comm)

    Δτ = Vector{Float64}(undef, disc.n_owned)
    compute_local_timestep!(Δτ, U, disc, 10.0)

    M = build_block_csr_pattern(disc.topo, disc.n_owned)
    assemble_jacobian_1st!(M, U, Δτ, disc, comm; include_time_term = true)
    ilu = BlockILU0Preconditioner(M)
    factorize!(ilu, M)

    op = JFNKLinearOperator(
        U,
        Δτ,
        disc,
        ws;
        prec = ilu,
        comm = comm,
        order = 2,
        include_time_term = true,
        exchange_halo = true
    )

    v = _fill_mpi_perturbation(disc)
    w_mpi = compute_jvp!(zeros(Float64, length(v)), op, v; apply_prec = false)
    g_w = gather_owned_field(reshape(w_mpi, 5, disc.n_owned), dmesh, comm)

    R2 = zeros(Float64, 5, disc.n_owned)
    compute_residual_2nd!(R2, U, disc, ws, comm)
    ΔU = zeros(Float64, 5, disc.n_owned)
    res = solve_linear_system!(ΔU, op, R2, cfg; rtol = 1.0e-10)
    @assert res.converged "[$tag] 4-rank GMRES failed to converge"
    g_ΔU = gather_owned_field(ΔU, dmesh, comm)

    if rank == 0
        mesh_s = read_mesh(cfg)
        mps_s = match_periodic_interfaces(mesh_s, cfg)
        red_s, part_s = partition_mesh(mesh_s, mps_s, 1)
        sub_s = extract_partition_submeshes(mesh_s, red_s, part_s, 1)[1]
        dmesh_s = build_local_distributed_mesh(sub_s, red_s.n_dofs)
        disc_s = build_spatial_discretization(dmesh_s, cfg)
        ws_s = ResidualWorkspace(dmesh_s)

        U_s = zeros(Float64, 5, dmesh_s.n_local)
        _fill_mpi_periodic_state!(U_s, disc_s)
        halo_exchange!(U_s, disc_s.halo_plan, MPI.COMM_NULL)

        Δτ_s = Vector{Float64}(undef, disc_s.n_owned)
        compute_local_timestep!(Δτ_s, U_s, disc_s, 10.0)
        M_s = build_block_csr_pattern(disc_s.topo, disc_s.n_owned)
        assemble_jacobian_1st!(M_s, U_s, Δτ_s, disc_s; include_time_term = true)
        ilu_s = BlockILU0Preconditioner(M_s)
        factorize!(ilu_s, M_s)
        op_s = JFNKLinearOperator(U_s, Δτ_s, disc_s, ws_s; prec = ilu_s, order = 2)

        v_s = _fill_mpi_perturbation(disc_s)
        w_s = compute_jvp!(zeros(Float64, length(v_s)), op_s, v_s; apply_prec = false)
        w_s_mat = reshape(w_s, 5, disc_s.n_owned)

        R2_s = zeros(Float64, 5, disc_s.n_owned)
        compute_residual_2nd!(R2_s, U_s, disc_s, ws_s)
        ΔU_s = zeros(Float64, 5, disc_s.n_owned)
        res_s = solve_linear_system!(ΔU_s, op_s, R2_s, cfg; rtol = 1.0e-10)
        @assert res_s.converged

        w_ref = Matrix{Float64}(undef, 5, dmesh_s.n_global_dofs)
        ΔU_ref = Matrix{Float64}(undef, 5, dmesh_s.n_global_dofs)
        for (k, gdof) in enumerate(dmesh_s.local_to_global_dof[1:(dmesh_s.n_owned)])
            w_ref[:, gdof] .= @view w_s_mat[:, k]
            ΔU_ref[:, gdof] .= @view ΔU_s[:, k]
        end

        jvp_err = maximum(abs, g_w .- w_ref)
        sol_err = norm(vec(g_ΔU) - vec(ΔU_ref)) / max(norm(vec(ΔU_ref)), 1.0e-30)
        @assert jvp_err < 1.0e-12 "[$tag] 4-rank vs 1-rank 2nd-order JVP mismatch: $jvp_err"
        @assert sol_err < 1.0e-6 "[$tag] 4-rank vs 1-rank GMRES ΔU mismatch: $sol_err"
    end
end

function run_linear_worker()
    MPI.Init()
    try
        comm = MPI.COMM_WORLD
        cfg_path = joinpath(
            @__DIR__,
            "..",
            "..",
            "..",
            "examples",
            "bump_channel_flow",
            "bump_channel_flow_config.yml"
        )
        cfg_uniform = load_config(cfg_path)
        _check_mpi_linear_mode(cfg_uniform, comm, "uniform_outlet")

        bcs_avg = AbstractBoundaryCondition[
            cfg_uniform.physics.boundary_conditions[1],
            OutletBC("outlet", ["FlowDomain.Outlet"], 80000.0, 288.15, "average"),
            cfg_uniform.physics.boundary_conditions[3]
        ]
        phys_avg = PhysicsConfig(
            cfg_uniform.physics.equation,
            cfg_uniform.physics.fluid,
            cfg_uniform.physics.reference_state,
            2,
            cfg_uniform.physics.gradient,
            cfg_uniform.physics.flux,
            cfg_uniform.physics.limiter,
            bcs_avg,
            cfg_uniform.physics.initial_conditions
        )
        cfg_avg = SimulationConfig(
            cfg_uniform.metadata,
            cfg_uniform.mesh,
            phys_avg,
            cfg_uniform.solver
        )
        _check_mpi_linear_mode(cfg_avg, comm, "average_outlet")
    finally
        MPI.Finalize()
    end
end

run_linear_worker()
