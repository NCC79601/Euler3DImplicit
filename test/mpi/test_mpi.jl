using Test
using Euler3DImplicit: MPI

function _coverage_worker_flags()::Vector{String}
    cov = Base.JLOptions().code_coverage
    if cov == 2
        return String["--code-coverage=all"]
    elseif cov == 1 || cov >= 3
        return String["--code-coverage=user"]
    end
    return String[]
end

function _run_mpi_worker(
        mpi_cmd,
        julia_exe,
        cov_flags::Vector{String},
        proj_dir::String,
        np::Int,
        worker::String
)
    cmd = `$mpi_cmd -n $np $julia_exe --project=$proj_dir $cov_flags $worker`
    cmd = addenv(cmd, "OPENBLAS_NUM_THREADS" => "1", "OMP_NUM_THREADS" => "1")
    return run(cmd)
end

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
    cov_flags = _coverage_worker_flags()

    for np in (1, 2, 4)
        @testset "MPI Distribute ranks = $np" begin
            proc = _run_mpi_worker(mpi_cmd, julia_exe, cov_flags, proj_dir, np, dist_worker)
            @test success(proc)
        end
    end

    @testset "MPI 4-Rank vs 1-Rank Residual Equivalence" begin
        proc = _run_mpi_worker(mpi_cmd, julia_exe, cov_flags, proj_dir, 4, res_worker)
        @test success(proc)
    end

    @testset "MPI 4-Rank vs 1-Rank Enzyme JVP & GMRES Equivalence" begin
        proc = _run_mpi_worker(mpi_cmd, julia_exe, cov_flags, proj_dir, 4, lin_worker)
        @test success(proc)
    end

    @testset "MPI 4-Rank Steady Newton-PTC & Parallel PVTU" begin
        proc = _run_mpi_worker(mpi_cmd, julia_exe, cov_flags, proj_dir, 4, nl_worker)
        @test success(proc)
    end

    @testset "MPI 4-Rank vs 1-Rank Monitor Equivalence" begin
        proc = _run_mpi_worker(mpi_cmd, julia_exe, cov_flags, proj_dir, 4, mon_worker)
        @test success(proc)
    end

    @testset "MPI 4-Rank Discrete Adjoint Equivalence & PVTU" begin
        proc = _run_mpi_worker(mpi_cmd, julia_exe, cov_flags, proj_dir, 4, adj_worker)
        @test success(proc)
    end
end
