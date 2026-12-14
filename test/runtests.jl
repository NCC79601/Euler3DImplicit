using Test
using Euler3DImplicit
using Euler3DImplicit: @sprintf

isdefined(@__MODULE__, :BUMP_FLOW_CONFIG) || include("test_resources.jl")

const TEST_SUITE_MODE = lowercase(strip(get(ENV, "E3DI_TEST_SUITE", "full")))
if !(TEST_SUITE_MODE in ("fast", "full"))
    throw(
        ArgumentError(
        "Invalid E3DI_TEST_SUITE=\"$(TEST_SUITE_MODE)\" (expected \"fast\" or \"full\").",
    ),
    )
end

const _FAST_SUITES = (
    ("QA: Aqua & JET", "qa/test_aqua_jet.jl"),
    ("Config Registry & Loader", "config/test_config.jl"),
    ("Mesh: STAR-CCM+ CGNS Reader", "mesh/test_cgns_reader.jl"),
    ("Mesh: Translational Periodic Matching", "mesh/test_periodic.jl"),
    ("Mesh: Median-Dual Geometry & GCL", "mesh/test_geometry.jl"),
    ("Mesh: VTK Debug Export", "mesh/test_vtk_writer.jl"),
    ("Mesh: Metis Partition, Halo & RCMK", "mesh/test_partition.jl"),
    ("Physics: EOS, Nondim, HLLC & BCs", "physics/test_physics.jl"),
    ("Discretization: WLSQ, R3 & Residual", "discretization/test_discretization.jl"),
    ("Linear Solver: Block ILU(0), JVP & GMRES", "linear_solver/test_linear_solver.jl"),
    ("Nonlinear Solver: Newton-PTC & Steady Solve",
        "nonlinear_solver/test_nonlinear_solver.jl"),
    ("Monitors: Fields, Integrals, KS & DAG", "monitors/test_monitors.jl"),
    ("Discrete Adjoint: VJP, Forward-AD & FD", "adjoint/test_adjoint.jl")
)

@testset "Euler3DImplicit.jl ($(TEST_SUITE_MODE))" begin
    suites = if TEST_SUITE_MODE == "full"
        vcat(
            collect(_FAST_SUITES),
            ("MPI Integration (1/2/4 ranks)", "mpi/test_mpi.jl")
        )
    else
        collect(_FAST_SUITES)
    end

    n_total = length(suites)
    println("==> Euler3DImplicit.jl test suite: mode=$(TEST_SUITE_MODE) ($(n_total) files)")
    flush(stdout)

    for (idx, (label, path)) in enumerate(suites)
        println(@sprintf("[%2d/%d] Running %-44s ...", idx, n_total, label))
        flush(stdout)
        t0 = time()
        include(path)
        println(@sprintf("[%2d/%d] Done    %-44s (%.1fs)", idx, n_total, label,
            time() - t0))
        flush(stdout)
    end

    if TEST_SUITE_MODE != "full"
        @info "Skipping MPI integration tests (E3DI_TEST_SUITE=fast)."
    end
end
