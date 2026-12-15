using Test
using Euler3DImplicit.LinearAlgebra: mul!
using Euler3DImplicit: BlockILU0Preconditioner, CGNS_TETRA_4, CGNS_TRI_3,
                       JFNKLinearOperator, KrylovBicgstabWorkspace, KrylovGmresWorkspace,
                       MPI, SMatrix, SVector, _solve_right_preconditioned_krylov!,
                       assemble_jacobian_1st!, block_matvec!, build_block_csr_pattern,
                       build_local_distributed_mesh, compute_forcing_term, compute_jvp!,
                       compute_local_timestep!, compute_residual_1st!,
                       compute_residual_2nd!, dot, extract_partition_submeshes, factorize!,
                       ldiv!, match_periodic_interfaces, norm, partition_mesh,
                       solve_linear_system!

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) ||
    include(joinpath(@__DIR__, "..", "test_resources.jl"))

function _make_single_tet_raw()
    coords = [0.0 1.0 0.0 0.0
              0.0 0.0 1.0 0.0
              0.0 0.0 0.0 1.0]
    patches = Dict(
        "x0" => BoundaryPatch("x0", UInt8[CGNS_TRI_3], [1, 4, 3], [1, 4]),
        "y0" => BoundaryPatch("y0", UInt8[CGNS_TRI_3], [1, 2, 4], [1, 4]),
        "z0" => BoundaryPatch("z0", UInt8[CGNS_TRI_3], [1, 3, 2], [1, 4]),
        "hyp" => BoundaryPatch("hyp", UInt8[CGNS_TRI_3], [2, 3, 4], [1, 4])
    )
    return RawMesh{Float64}(
        coords,
        UInt8[CGNS_TETRA_4],
        [1, 2, 3, 4],
        [1, 5],
        patches
    )
end

function _populate_periodic_perturbed_state!(U::Matrix{Float64}, disc::SpatialDiscretization)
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

function _make_perturbation_vector(disc::SpatialDiscretization)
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

@testset "Linear Solver: CFL Method 2, Block J1, ILU(0), JVP & GMRES" begin
    cfg = load_config(BUMP_FLOW_CONFIG)
    mesh = read_mesh(cfg)
    mappings = match_periodic_interfaces(mesh, cfg)
    red, part = partition_mesh(mesh, mappings, 1)
    sub = extract_partition_submeshes(mesh, red, part, 1)[1]
    dmesh = build_local_distributed_mesh(sub, red.n_dofs)

    disc = build_spatial_discretization(dmesh, cfg)
    ws = ResidualWorkspace(dmesh)
    U = zeros(Float64, 5, dmesh.n_local)
    _populate_periodic_perturbed_state!(U, disc)
    halo_exchange!(U, disc.halo_plan, MPI.COMM_NULL)

    Δτ = Vector{Float64}(undef, disc.n_owned)
    compute_local_timestep!(Δτ, U, disc, 10.0)

    @testset "Blazek Method 2 Projected Areas & Local Timestep" begin
        @test all(>(0.0), disc.proj_areas)
        @test all(isfinite, Δτ) && all(>(0.0), Δτ)
        Δτ_2 = similar(Δτ)
        compute_local_timestep!(Δτ_2, U, disc, 20.0)
        @test Δτ_2 ≈ 2.0 .* Δτ
        @test (@allocated compute_local_timestep!(Δτ, U, disc, 10.0)) == 0
    end

    @testset "1st-Order Enzyme Block-CSR Jacobian vs JVP & FD" begin
        M1 = build_block_csr_pattern(disc.topo, disc.n_owned)
        assemble_jacobian_1st!(M1, U, Δτ, disc; include_time_term = false)

        op1 = JFNKLinearOperator(
            U,
            Δτ,
            disc,
            ws;
            order = 1,
            include_time_term = false,
            exchange_halo = true
        )
        v = _make_perturbation_vector(disc)
        # M1 is 0-overlap RAS (drops periodic-ghost couplings j > n_owned); zeroing periodic
        # master perturbation components isolates exact agreement across all owned edges & BCs.
        v_ras = copy(v)
        for src in disc.halo_plan.local_src_indices
            off = 5 * (src - 1)
            for q in 1:5
                v_ras[off + q] = 0.0
            end
        end
        w_mat = block_matvec!(zeros(Float64, length(v)), M1, v_ras)
        w_mul = mul!(zeros(Float64, length(v)), M1, v_ras)
        @test w_mul == w_mat
        @test occursin("BlockCSRMatrix{Float64}(", sprint(show, M1))
        w_jvp_ras = compute_jvp!(zeros(Float64, length(v)), op1, v_ras; apply_prec = false)
        @test maximum(abs, w_mat - w_jvp_ras) < 1.0e-12

        w_jvp = compute_jvp!(zeros(Float64, length(v)), op1, v; apply_prec = false)

        # Finite-difference check on 1st-order residual directional derivative
        ε = 1.0e-6
        U_p = copy(U)
        U_m = copy(U)
        for i in 1:(disc.n_owned), q in 1:5

            idx = 5 * (i - 1) + q
            U_p[q, i] += ε * v[idx]
            U_m[q, i] -= ε * v[idx]
        end
        R_p = zeros(Float64, 5, disc.n_owned)
        R_m = zeros(Float64, 5, disc.n_owned)
        compute_residual_1st!(R_p, U_p, disc, ws)
        compute_residual_1st!(R_m, U_m, disc, ws)
        w_fd = vec(R_p .- R_m) ./ (2 * ε)
        @test norm(w_jvp - w_fd) / norm(w_fd) < 1.0e-6

        # Check SupersonicInletBC + FarfieldBC assembly on single-tet complete graph
        tet_raw = _make_single_tet_raw()
        red1, part1 = partition_mesh(tet_raw, PeriodicMapping[], 1)
        sub1 = extract_partition_submeshes(tet_raw, red1, part1, 1)[1]
        dmesh1 = build_local_distributed_mesh(sub1, red1.n_dofs)
        bcs1 = AbstractBoundaryCondition[
            SupersonicInletBC(
                "in", ["x0", "y0"], 1.4, 101325.0, 300.0, SVector(0.5, 0.3, 0.8)),
            FarfieldBC("out", ["z0", "hyp"], 0.6, 95000.0, 290.0,
                SVector(0.5, 0.3, 0.8), "riemann")
        ]
        phys1 = PhysicsConfig(
            cfg.physics.equation,
            cfg.physics.fluid,
            cfg.physics.reference_state,
            1,
            cfg.physics.gradient,
            cfg.physics.flux,
            NoLimiter(),
            bcs1,
            cfg.physics.initial_conditions
        )
        cfg1 = SimulationConfig(cfg.metadata, cfg.mesh, phys1, cfg.solver)
        disc1 = build_spatial_discretization(dmesh1, cfg1)
        ws1 = ResidualWorkspace(dmesh1)
        U1 = zeros(Float64, 5, dmesh1.n_local)
        initialize_flow!(U1, cfg1, disc1)
        Δτ1 = fill(0.1, dmesh1.n_owned)
        M_tet = build_block_csr_pattern(disc1.topo, disc1.n_owned)
        assemble_jacobian_1st!(M_tet, U1, Δτ1, disc1; include_time_term = true)
        op_tet = JFNKLinearOperator(
            U1, Δτ1, disc1, ws1; order = 1, include_time_term = true)
        v1 = Float64[0.02 * sin(0.7 * k) for k in 1:(5 * dmesh1.n_owned)]
        w1_mat = block_matvec!(similar(v1), M_tet, v1)
        w1_jvp = compute_jvp!(similar(v1), op_tet, v1; apply_prec = false)
        @test maximum(abs, w1_mat - w1_jvp) < 1.0e-12

        # Zero-fill-in ILU(0) is exact on the complete 4-node tet graph
        ilu_tet = BlockILU0Preconditioner(M_tet)
        factorize!(ilu_tet, M_tet)
        z_tet = ldiv!(similar(w1_mat), ilu_tet, w1_mat)
        @test maximum(abs, z_tet - v1) < 1.0e-12
    end

    @testset "2nd-Order Enzyme JVP vs FD (Uniform & Average Outlet)" begin
        v = _make_perturbation_vector(disc)

        # Smooth NoLimiter 2nd-order residual verifies exact machine-smooth WLSQ + HLLC + BCs JVP.
        phys_nl = PhysicsConfig(
            cfg.physics.equation,
            cfg.physics.fluid,
            cfg.physics.reference_state,
            2,
            cfg.physics.gradient,
            cfg.physics.flux,
            NoLimiter(),
            cfg.physics.boundary_conditions,
            cfg.physics.initial_conditions
        )
        cfg_nl = SimulationConfig(cfg.metadata, cfg.mesh, phys_nl, cfg.solver)
        disc_nl = build_spatial_discretization(dmesh, cfg_nl)

        bcs_avg = AbstractBoundaryCondition[
            cfg.physics.boundary_conditions[1],
            OutletBC("outlet", ["FlowDomain.Outlet"], 80000.0, 288.15, "average"),
            cfg.physics.boundary_conditions[3]
        ]
        phys_avg = PhysicsConfig(
            cfg.physics.equation,
            cfg.physics.fluid,
            cfg.physics.reference_state,
            2,
            cfg.physics.gradient,
            cfg.physics.flux,
            cfg.physics.limiter,
            bcs_avg,
            cfg.physics.initial_conditions
        )
        cfg_avg = SimulationConfig(cfg.metadata, cfg.mesh, phys_avg, cfg.solver)
        disc_avg = build_spatial_discretization(dmesh, cfg_avg)

        for (tag, d_cur, ε, rel_tol) in (
            ("no_limiter", disc_nl, 1.0e-6, 1.0e-7),
            ("uniform_r3", disc, 1.0e-8, 1.0e-4),
            ("average_r3", disc_avg, 1.0e-8, 1.0e-4)
        )
            op2 = JFNKLinearOperator(
                U,
                Δτ,
                d_cur,
                ws;
                order = 2,
                include_time_term = true,
                exchange_halo = true
            )
            w_jvp = compute_jvp!(zeros(Float64, length(v)), op2, v; apply_prec = false)

            U_p = copy(U)
            U_m = copy(U)
            for i in 1:(d_cur.n_owned), q in 1:5

                idx = 5 * (i - 1) + q
                U_p[q, i] += ε * v[idx]
                U_m[q, i] -= ε * v[idx]
            end
            R_p = zeros(Float64, 5, d_cur.n_owned)
            R_m = zeros(Float64, 5, d_cur.n_owned)
            compute_residual_2nd!(R_p, U_p, d_cur, ws)
            compute_residual_2nd!(R_m, U_m, d_cur, ws)
            w_fd = vec(R_p .- R_m) ./ (2 * ε)
            for i in 1:(d_cur.n_owned), q in 1:5

                idx = 5 * (i - 1) + q
                w_fd[idx] += (d_cur.geom.volumes[i] / Δτ[i]) * v[idx]
            end

            rel_err = norm(w_jvp - w_fd) / norm(w_fd)
            @test rel_err < rel_tol
        end
    end

    @testset "5×5 Block ILU(0) & Krylov.jl Right-Preconditioned GMRES" begin
        M = build_block_csr_pattern(disc.topo, disc.n_owned)
        assemble_jacobian_1st!(M, U, Δτ, disc; include_time_term = true)
        ilu = BlockILU0Preconditioner(M)
        factorize!(ilu, M)
        v = _make_perturbation_vector(disc)
        z = similar(v)
        ldiv!(z, ilu, v)

        @test (@allocated factorize!(ilu, M)) == 0
        @test (@allocated ldiv!(z, ilu, v)) == 0

        # S9-11: BlockILU0 throws diagnostic ErrorException on singular / non-finite diagonal blocks
        M_sing = build_block_csr_pattern(disc.topo, disc.n_owned)
        copyto!(M_sing.blocks, M.blocks)
        for p in M_sing.row_ptr[2]:(M_sing.row_ptr[3] - 1)
            M_sing.blocks[p] = zero(SMatrix{5, 5, Float64, 25})
        end
        ilu_sing = BlockILU0Preconditioner(M_sing)
        err_sing = try
            factorize!(ilu_sing, M_sing)
            nothing
        catch e
            e
        end
        @test err_sing isa ErrorException
        @test occursin("vertex 2", err_sing.msg)

        M_nan = build_block_csr_pattern(disc.topo, disc.n_owned)
        copyto!(M_nan.blocks, M.blocks)
        M_nan.blocks[M_nan.diag_ptr[1]] = fill(NaN, SMatrix{5, 5, Float64, 25})
        ilu_nan = BlockILU0Preconditioner(M_nan)
        @test_throws ErrorException factorize!(ilu_nan, M_nan)

        R2 = zeros(Float64, 5, disc.n_owned)
        compute_residual_2nd!(R2, U, disc, ws)

        op_prec = JFNKLinearOperator(U, Δτ, disc, ws; prec = ilu, order = 2)
        op_noprec = JFNKLinearOperator(U, Δτ, disc, ws; prec = nothing, order = 2)

        ΔU_prec = zeros(Float64, 5, disc.n_owned)
        ΔU_noprec = zeros(Float64, 5, disc.n_owned)

        res_prec = solve_linear_system!(ΔU_prec, op_prec, R2, cfg; rtol = 1.0e-8)
        res_noprec = solve_linear_system!(ΔU_noprec, op_noprec, R2, cfg; rtol = 1.0e-8)

        @test res_prec.converged
        @test res_prec.rel_residual < 1.0e-7
        @test res_prec.n_iters < res_noprec.n_iters

        # Verify reusable KrylovGmresWorkspace matches fresh allocations across calls
        lin_ws = KrylovGmresWorkspace(op_prec, cfg.solver.linear_solver)
        ΔU_ws1 = zeros(Float64, 5, disc.n_owned)
        ΔU_ws2 = zeros(Float64, 5, disc.n_owned)
        res_ws1 = solve_linear_system!(
            ΔU_ws1, op_prec, R2, cfg; rtol = 1.0e-8, lin_ws = lin_ws
        )
        res_ws2 = solve_linear_system!(
            ΔU_ws2, op_prec, 0.5 .* R2, cfg; rtol = 1.0e-8, lin_ws = lin_ws
        )
        @test res_ws1.converged && res_ws2.converged
        @test ΔU_ws1 ≈ ΔU_prec atol = 1.0e-12
        @test ΔU_ws2 ≈ 0.5 .* ΔU_prec atol = 1.0e-10

        # Verify right-preconditioned BiCGSTAB helper matches GMRES solution
        bicg_ws = KrylovBicgstabWorkspace(op_prec)
        ΔU_bicg = zeros(Float64, 5, disc.n_owned)
        res_bicg = _solve_right_preconditioned_krylov!(
            ΔU_bicg, op_prec, R2, -1.0, 1.0e-8, 200, bicg_ws
        )
        @test res_bicg.converged
        @test res_bicg.rel_residual < 1.0e-7
        @test occursin("LinearSolveResult(", sprint(show, res_bicg))
        @test norm(vec(ΔU_bicg) - vec(ΔU_prec)) / norm(vec(ΔU_prec)) < 1.0e-6

        # Verify unpreconditioned residual ‖A ΔU + R₂‖ / ‖R₂‖ directly
        w_chk = compute_jvp!(similar(v), op_prec, vec(ΔU_prec); apply_prec = false)
        true_rel = norm(w_chk .+ vec(R2)) / norm(vec(R2))
        @test true_rel < 1.0e-7

        # S9-02: Eisenstat-Walker Choice 2 defaults, >0.1 safeguard & Kelley final-iteration floor
        ew_def = from_config(EisenstatWalkerCriterion, Dict{String, Any}())
        @test ew_def.η_init == 0.1
        @test ew_def.η_max == 0.5
        @test ew_def.γ_ew == 0.9
        @test ew_def.α_ew == 2.0
        @test ew_def.η_min == 1.0e-12
        @test compute_forcing_term(ew_def, 1.0e-3, 0.0, 0.0) == 0.1
        # Choice 2 safeguard activates under eta_max=0.5: 0.9 * 0.4^2 = 0.144 > 0.1
        @test compute_forcing_term(ew_def, 1.0e-4, 1.0e-2, 0.4) ≈ 0.144
        # Below 0.1 threshold safeguard is inactive: 0.9 * 0.3^2 = 0.081 <= 0.1
        @test compute_forcing_term(ew_def, 1.0e-4, 1.0e-2, 0.3) ≈ 0.9e-4
        # Kelley (2003, p. 63) final-iteration oversolving floor: 0.5 * τ_t / ||R_k||
        @test compute_forcing_term(ew_def, 2.0e-10, 1.0e-8, 0.1; nl_abs_tol = 1.0e-10) ≈
              0.25
        # Clamped above by η_max = 0.5 when 0.5 * τ_t / ||R_k|| > η_max
        @test compute_forcing_term(ew_def, 5.0e-11, 1.0e-8, 0.1; nl_abs_tol = 1.0e-10) ==
              0.5
        # Safety lower clamp η_min when nl_abs_tol == 0
        @test compute_forcing_term(ew_def, 1.0e-20, 1.0, 0.1) == 1.0e-12
        @test compute_forcing_term(ConstRelativeResidualDrop(1.0e-4), 1.0, 2.0, 0.5) ==
              1.0e-4

        # Frozen-limiter JVP matches FD of residual with Ψ frozen
        R_base = zeros(Float64, 5, disc.n_owned)
        compute_residual_2nd!(R_base, U, disc, ws; freeze_limiter = false)
        op_frozen = JFNKLinearOperator(
            U, Δτ, disc, ws; prec = ilu, order = 2, freeze_limiter = true)
        w_f_jvp = compute_jvp!(similar(v), op_frozen, v; apply_prec = false)
        ε = 1.0e-6
        U_fp = copy(U)
        U_fm = copy(U)
        for i in 1:(disc.n_owned), q in 1:5

            U_fp[q, i] += ε * v[5 * (i - 1) + q]
            U_fm[q, i] -= ε * v[5 * (i - 1) + q]
        end
        R_fp = zeros(Float64, 5, disc.n_owned)
        R_fm = zeros(Float64, 5, disc.n_owned)
        compute_residual_2nd!(R_fp, U_fp, disc, ws; freeze_limiter = true)
        compute_residual_2nd!(R_fm, U_fm, disc, ws; freeze_limiter = true)
        w_f_fd = vec(R_fp .- R_fm) ./ (2 * ε)
        for i in 1:(disc.n_owned), q in 1:5

            idx = 5 * (i - 1) + q
            w_f_fd[idx] += (disc.geom.volumes[i] / Δτ[i]) * v[idx]
        end
        @test norm(w_f_jvp - w_f_fd) / norm(w_f_fd) < 1.0e-7

        bad_lin = LinearSolverConfig(
            cfg.solver.linear_solver.backend,
            "GMRES",
            30,
            ILUPreconditionerConfig(1, 0),
            cfg.solver.linear_solver.convergence_criteria,
            100
        )
        bad_sol = SolverConfig(cfg.solver.parallel, bad_lin, cfg.solver.nonlinear_solver)
        bad_cfg = SimulationConfig(cfg.metadata, cfg.mesh, cfg.physics, bad_sol)
        @test_throws ErrorException solve_linear_system!(ΔU_prec, op_prec, R2, bad_cfg)
    end
end
