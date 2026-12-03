using Test
using Euler3DImplicit

@testset "Euler3DImplicit.jl" begin
    include("test_aqua_jet.jl")
    include("test_config.jl")
    include("test_cgns_reader.jl")
    include("test_periodic.jl")
    include("test_geometry.jl")
    include("test_vtk_writer.jl")
    include("test_partition.jl")
    include("test_physics.jl")
    include("test_discretization.jl")
    include("test_linear_solver.jl")
    include("test_nonlinear_solver.jl")
    include("test_mpi.jl")
end
