using Euler3DImplicit
using Euler3DImplicit: MPI, SVector, build_local_distributed_mesh, compute_residual_1st!,
                       compute_residual_2nd!, extract_partition_submeshes,
                       match_periodic_interfaces, partition_mesh

function _eval_and_check(cfg::SimulationConfig, comm::MPI.Comm, mode_tag::String)
    rank = MPI.Comm_rank(comm)
    dmesh = distribute_mesh(cfg, comm)
    disc = build_spatial_discretization(dmesh, cfg, comm)
    ws = ResidualWorkspace(dmesh)

    # 1. Free-stream check on initial uniform stagnation field (internal + inlet + walls)
    U_fs = Matrix{Float64}(undef, 5, dmesh.n_local)
    initialize_flow!(U_fs, cfg, disc)
    R_fs = zeros(Float64, 5, dmesh.n_owned)
    compute_residual_2nd!(R_fs, U_fs, disc, ws, comm)
    @assert all(isfinite, R_fs)

    # 2. Spatially varying y-periodic 3D flow field for serial vs 4-rank residual comparison
    pitch_y = 0.3 / disc.ref.L_ref
    U = Matrix{Float64}(undef, 5, dmesh.n_local)
    for i in 1:(dmesh.n_owned)
        x = disc.geom.coords[1, i]
        y = disc.geom.coords[2, i]
        z = disc.geom.coords[3, i]
        phase = 2π * y / pitch_y
        W_i = SVector(
            1.0 + 0.08 * sin(phase) * cos(π * z),
            0.05 * cos(phase) * sin(π * x),
            0.04 * sin(phase),
            0.35 + 0.12 * z + 0.03 * cos(phase),
            0.95 - 0.15 * z + 0.04 * sin(phase)
        )
        Ui = primitive_to_conservative(W_i, disc.gas)
        for c in 1:5
            U[c, i] = Ui[c]
        end
    end

    R1 = zeros(Float64, 5, dmesh.n_owned)
    R2 = zeros(Float64, 5, dmesh.n_owned)
    compute_residual_1st!(R1, U, disc, ws, comm)
    compute_residual_2nd!(R2, U, disc, ws, comm)

    g_R1 = gather_owned_field(R1, dmesh, comm)
    g_R2 = gather_owned_field(R2, dmesh, comm)

    if rank == 0
        # Compare 4-rank gathered residuals against a local serial 1-rank reference on rank 0
        mesh_s = read_mesh(cfg)
        mps_s = match_periodic_interfaces(mesh_s, cfg)
        red_s, part_s = partition_mesh(mesh_s, mps_s, 1)
        sub_s = extract_partition_submeshes(mesh_s, red_s, part_s, 1)[1]
        dmesh_s = build_local_distributed_mesh(sub_s, red_s.n_dofs)
        disc_s = build_spatial_discretization(dmesh_s, cfg)
        ws_s = ResidualWorkspace(dmesh_s)

        U_s = Matrix{Float64}(undef, 5, dmesh_s.n_local)
        for i in 1:(dmesh_s.n_owned)
            x = disc_s.geom.coords[1, i]
            y = disc_s.geom.coords[2, i]
            z = disc_s.geom.coords[3, i]
            phase = 2π * y / pitch_y
            W_i = SVector(
                1.0 + 0.08 * sin(phase) * cos(π * z),
                0.05 * cos(phase) * sin(π * x),
                0.04 * sin(phase),
                0.35 + 0.12 * z + 0.03 * cos(phase),
                0.95 - 0.15 * z + 0.04 * sin(phase)
            )
            Ui = primitive_to_conservative(W_i, disc_s.gas)
            for c in 1:5
                U_s[c, i] = Ui[c]
            end
        end

        R1_s = zeros(Float64, 5, dmesh_s.n_owned)
        R2_s = zeros(Float64, 5, dmesh_s.n_owned)
        compute_residual_1st!(R1_s, U_s, disc_s, ws_s)
        compute_residual_2nd!(R2_s, U_s, disc_s, ws_s)

        # Map serial owned columns to global DOF order for exact comparison
        R1_ref = Matrix{Float64}(undef, 5, dmesh_s.n_global_dofs)
        R2_ref = Matrix{Float64}(undef, 5, dmesh_s.n_global_dofs)
        for (k, gdof) in enumerate(dmesh_s.local_to_global_dof[1:(dmesh_s.n_owned)])
            R1_ref[:, gdof] .= @view R1_s[:, k]
            R2_ref[:, gdof] .= @view R2_s[:, k]
        end

        err1 = maximum(abs, g_R1 .- R1_ref)
        err2 = maximum(abs, g_R2 .- R2_ref)
        @assert err1 < 1.0e-12 "[$mode_tag] 1st-order MPI residual mismatch: $err1"
        @assert err2 < 1.0e-12 "[$mode_tag] 2nd-order MPI residual mismatch: $err2"
    end
end

function run_residual_worker()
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
        _eval_and_check(cfg_uniform, comm, "uniform_outlet")

        # Also test area-weighted average static pressure outlet mode under MPI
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
        _eval_and_check(cfg_avg, comm, "average_outlet")
    finally
        MPI.Finalize()
    end
end

run_residual_worker()
