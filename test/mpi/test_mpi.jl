using Test
using Euler3DImplicit: MPI

@testset "MPI Distributed Mesh, Halo & Residual Equivalence" begin
    proj_dir = normpath(joinpath(@__DIR__, "..", ".."))
    dist_worker = joinpath(@__DIR__, "workers", "mpi_distribute_worker.jl")
    res_worker = joinpath(@__DIR__, "workers", "mpi_residual_worker.jl")
    lin_worker = joinpath(@__DIR__, "workers", "mpi_linear_worker.jl")
    nl_worker = joinpath(@__DIR__, "workers", "mpi_nonlinear_worker.jl")
    mon_worker = joinpath(@__DIR__, "workers", "mpi_monitors_worker.jl")
    adj_worker = joinpath(@__DIR__, "workers", "mpi_adjoint_worker.jl")
    julia_exe = Base.julia_cmd()
    mpi_cmd = MPI.mpiexec()

    for np in (1, 2, 4)
        @testset "MPI Distribute ranks = $np" begin
            proc = run(`$mpi_cmd -n $np $julia_exe --project=$proj_dir $dist_worker`)
            @test success(proc)
        end
    end

    @testset "MPI 4-Rank vs 1-Rank Residual Equivalence" begin
        proc = run(`$mpi_cmd -n 4 $julia_exe --project=$proj_dir $res_worker`)
        @test success(proc)
    end

    @testset "MPI 4-Rank vs 1-Rank Enzyme JVP & GMRES Equivalence" begin
        proc = run(`$mpi_cmd -n 4 $julia_exe --project=$proj_dir $lin_worker`)
        @test success(proc)
    end

    @testset "MPI 4-Rank Steady Newton-PTC & Parallel PVTU" begin
        proc = run(`$mpi_cmd -n 4 $julia_exe --project=$proj_dir $nl_worker`)
        @test success(proc)
    end

    @testset "MPI 4-Rank vs 1-Rank Monitor Equivalence" begin
        proc = run(`$mpi_cmd -n 4 $julia_exe --project=$proj_dir $mon_worker`)
        @test success(proc)
    end

    @testset "MPI 4-Rank Discrete Adjoint Equivalence & PVTU" begin
        proc = run(`$mpi_cmd -n 4 $julia_exe --project=$proj_dir $adj_worker`)
        @test success(proc)
    end
end
