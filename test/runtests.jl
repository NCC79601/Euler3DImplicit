using Test
using Euler3DImplicit

const TEST_SUITE_MODE = lowercase(strip(get(ENV, "E3DI_TEST_SUITE", "full")))
if !(TEST_SUITE_MODE in ("fast", "full"))
    throw(
        ArgumentError(
        "Invalid E3DI_TEST_SUITE=\"$(TEST_SUITE_MODE)\" (expected \"fast\" or \"full\").",
    ),
    )
end

@testset "Euler3DImplicit.jl ($(TEST_SUITE_MODE))" begin
    include("qa/test_aqua_jet.jl")
    include("config/test_config.jl")
    include("mesh/test_cgns_reader.jl")
    include("mesh/test_periodic.jl")
    include("mesh/test_geometry.jl")
    include("mesh/test_vtk_writer.jl")
    include("mesh/test_partition.jl")
    include("physics/test_physics.jl")
    include("discretization/test_discretization.jl")
    include("linear_solver/test_linear_solver.jl")
    include("nonlinear_solver/test_nonlinear_solver.jl")
    include("monitors/test_monitors.jl")
    include("adjoint/test_adjoint.jl")

    if TEST_SUITE_MODE == "full"
        include("mpi/test_mpi.jl")
    else
        @info "Skipping MPI integration tests (E3DI_TEST_SUITE=fast)."
    end
end
