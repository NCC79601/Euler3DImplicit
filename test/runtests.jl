using Test
using Euler3DImplicit

@testset "Euler3DImplicit.jl" begin
    include("test_aqua_jet.jl")
    include("test_config.jl")
    include("test_cgns_reader.jl")
end
