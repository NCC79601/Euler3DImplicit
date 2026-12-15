using Test
using Aqua
using JET
using Euler3DImplicit: BlockILU0Preconditioner, CGNS_TETRA_4, CGNS_TRI_3, MPIVector,
                       SMatrix, SVector, WLSQOperators, block_matvec!,
                       build_block_csr_pattern, cell_vertices, check_state_positivity,
                       compute_eq_ref_scales, compute_forcing_term, compute_gcl_residuals,
                       compute_gradients!, compute_median_dual, compute_residual_norms,
                       convective_flux, factorize!, ldiv!, node_coord,
                       patch_face_vertices, shrink_cfl, update_cfl

@testset "Package Hygiene & Static Analysis (Aqua & JET)" begin
    @testset "Aqua.test_all" begin
        Aqua.test_all(Euler3DImplicit; ambiguities = false)
    end

    @testset "Exported Public API Docstring Coverage" begin
        exported = filter(s -> s !== :Euler3DImplicit, names(Euler3DImplicit))
        missing_docs = Symbol[]
        for sym in exported
            d = Base.Docs.doc(Base.Docs.Binding(Euler3DImplicit, sym))
            if occursin("No documentation found", string(d))
                push!(missing_docs, sym)
            end
        end
        @test isempty(missing_docs)
    end

    @testset "JET Type Stability on Mesh & Discretization Hot Kernels" begin
        coords = [0.0 1.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0]
        patch = BoundaryPatch("tri", UInt8[CGNS_TRI_3], [1, 2, 3], [1, 4])
        mesh = RawMesh{Float64}(
            coords,
            UInt8[CGNS_TETRA_4],
            [1, 2, 3, 4],
            [1, 5],
            Dict("tri" => patch)
        )
        topo, geom = compute_median_dual(mesh)

        JET.@test_opt node_coord(mesh, 1)
        JET.@test_opt cell_vertices(mesh, 1)
        JET.@test_opt patch_face_vertices(patch, 1)
        JET.@test_opt Euler3DImplicit.cgns_num_nodes(CGNS_TETRA_4)
        JET.@test_opt compute_gcl_residuals(topo, geom)

        plan = HaloPlan(
            1,
            1,
            SVector{3, Float64}[],
            Int[],
            Int[],
            Int[],
            Int[],
            Vector{Int}[],
            Int[],
            Vector{Int}[],
            Vector{Int}[]
        )
        arr = zeros(Float64, 5, 1)
        JET.@test_opt halo_exchange!(arr, plan, Euler3DImplicit.MPI.COMM_NULL)
        JET.@test_opt halo_accumulate!(arr, plan, Euler3DImplicit.MPI.COMM_NULL)

        gas = GasProperties(1.4, 1.0)
        W = SVector(1.0, 0.2, -0.1, 0.3, 1.0)
        S = SVector(0.1, 0.2, 0.3)
        JET.@test_opt primitive_to_conservative(W, gas)
        JET.@test_opt conservative_to_primitive(primitive_to_conservative(W, gas), gas)
        JET.@test_opt convective_flux(W, S, gas)
        JET.@test_opt compute_flux(HLLCFlux(), W, W, S, gas)
        JET.@test_opt limiter_phi(NishikawaR3Limiter(1.0, 1.0e-30), 0.5, 1.0, 1.0e-6)
        JET.@test_opt Euler3DImplicit._inlet_boundary_state(
            W,
            SVector(0.0, 0.0, -1.0),
            InletBC("in", String[], 1.0, 1.0, "normal_to_patch"),
            gas
        )

        # Sprint 4 hot kernels: BlockCSR matvec, Block ILU(0) solve & forcing term
        M_tiny = build_block_csr_pattern(topo, topo.n_nodes)
        eye5 = SMatrix{5, 5, Float64, 25}(
            1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1)
        for i in 1:M_tiny.n_blocks
            M_tiny.blocks[M_tiny.diag_ptr[i]] = 2.0 * eye5
        end
        ilu_tiny = BlockILU0Preconditioner(M_tiny)
        factorize!(ilu_tiny, M_tiny)
        v_tiny = ones(Float64, 5 * M_tiny.n_blocks)
        z_tiny = similar(v_tiny)
        JET.@test_opt block_matvec!(z_tiny, M_tiny, v_tiny)
        JET.@test_opt factorize!(ilu_tiny, M_tiny)
        JET.@test_opt ldiv!(z_tiny, ilu_tiny, v_tiny)
        JET.@test_opt compute_forcing_term(EisenstatWalkerCriterion(0.5, 0.9, 0.9, 2.0), 1.0, 2.0, 0.5)
        mv_a = MPIVector(v_tiny, Euler3DImplicit.MPI.COMM_NULL)
        mv_b = MPIVector(z_tiny, Euler3DImplicit.MPI.COMM_NULL)
        JET.@test_opt Euler3DImplicit.Krylov.kdot(length(v_tiny), mv_a, mv_b)
        JET.@test_opt Euler3DImplicit.Krylov.kaxpy!(length(v_tiny), 2.0, mv_a, mv_b)

        # WLSQ gradient kernel type stability (Sprint 11 Decision 4)
        wlsq_tiny = WLSQOperators{Float64}(
            4,
            [1, 4, 7, 10, 13],
            [2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3],
            zeros(Float64, 3, 12)
        )
        W_tiny = ones(Float64, 5, 4)
        ∇W_tiny = zeros(Float64, 3, 5, 4)
        JET.@test_opt compute_gradients!(∇W_tiny, W_tiny, wlsq_tiny)

        # Sprint 5 & 9 hot kernels: SER CFL, polynomial backtracking, analytical positivity & norms
        ptc_cfg = SwitchedEvolutionRelaxationConfig(;
            cfl_init = 0.5, cfl_min = 0.1, cfl_max = 1.0e6,
            β = 1.0, shrink_on_failure = 0.5, max_growth_factor = 10.0
        )
        JET.@test_opt update_cfl(ptc_cfg, 1.0, 0.5, 1.0)
        JET.@test_opt shrink_cfl(ptc_cfg, 1.0)
        JET.@test_opt Euler3DImplicit._polynomial_backtrack_step(
            0.5, 1.2, 1.5, -3.0, 0.1, 0.5; α_prev = 1.0, ϕ_prev = 2.0)
        JET.@test_opt compute_residual_norms(arr, 1, Euler3DImplicit.MPI.COMM_NULL)
        U_pos = repeat(Vector(primitive_to_conservative(W, gas)), 1, 1)
        ΔU_pos = zeros(Float64, 5, 1)
        JET.@test_opt check_state_positivity(U_pos, 1, gas, Euler3DImplicit.MPI.COMM_NULL)
        JET.@test_opt Euler3DImplicit._compute_positivity_step_limit(
            U_pos, ΔU_pos, 1, gas, 0.5, 1.0, Euler3DImplicit.MPI.COMM_NULL)
        JET.@test_opt Euler3DImplicit._compute_ptc_and_steady_norms(
            arr, ΔU_pos, ones(Float64, 1), ones(Float64, 1), 0.5, 1,
            Euler3DImplicit.MPI.COMM_NULL)
        eq0 = SVector(1.0, 0.0, 0.0, 0.5, 2.0)
        JET.@test_opt compute_eq_ref_scales(eq0, 2.3)

        # Sprint 6 monitor field evaluators & Sprint 7 adjoint hot helpers
        n_unit = SVector(0.0, 0.0, 1.0)
        JET.@test_opt evaluate_field(TotalPressureField(), W, n_unit, gas)
        JET.@test_opt evaluate_field(MachField(), W, n_unit, gas)
        JET.@test_opt evaluate_field(EntropyField(), W, n_unit, gas)
        JET.@test_opt Euler3DImplicit._zero_workspace!(ResidualWorkspace{Float64}(4))
        JET.@test_opt Euler3DImplicit._bc_param_count(
            InletBC("in", String[], 1.0, 1.0, "normal_to_patch")
        )
        U_tmp = ones(Float64, 5, 2)
        JET.@test_opt Euler3DImplicit._load_state(U_tmp, 1)
        JET.@test_opt Euler3DImplicit._derived_thermodynamics(
            SVector(1.2, 100.0, 0.0, 0.0, 101325.0),
            ReferenceScales(1.0, 101325.0, 300.0, IdealAir(1.4, 287.058))
        )
        JET.@test_opt Euler3DImplicit._finalize_ks(1.0, 2.0, 1.0, 50.0, 1.0, true)
    end
end
