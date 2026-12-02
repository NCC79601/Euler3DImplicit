using Test
using Euler3DImplicit: MPI

@testset "MPI Distributed Mesh & Halo Exchange" begin
    proj_dir = normpath(joinpath(@__DIR__, ".."))
    worker = joinpath(@__DIR__, "mpi_distribute_worker.jl")
    julia_exe = Base.julia_cmd()
    mpi_cmd = MPI.mpiexec()

    for np in (1, 2, 4)
        @testset "MPI ranks = $np" begin
            proc = run(`$mpi_cmd -n $np $julia_exe --project=$proj_dir $worker`)
            @test success(proc)
        end
    end
end
