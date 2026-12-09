using Printf: @sprintf
using Test
using Euler3DImplicit: MPI

function _coverage_worker_flags(julia_exe, proj_dir::AbstractString)::Vector{String}
    # Preserve `Pkg.test(; coverage = true)` package-scoped `--code-coverage=@<pkg>`
    # flags already embedded in `Base.julia_cmd()` so workers do not instrument all deps.
    if any(arg -> startswith(arg, "--code-coverage"), julia_exe.exec)
        return String[]
    elseif Base.JLOptions().code_coverage != 0
        return String["--code-coverage=@$(proj_dir)"]
    end
    return String[]
end

function _run_mpi_worker(
        step_idx::Int,
        n_steps::Int,
        label::AbstractString,
        mpi_cmd,
        julia_exe,
        cov_flags::Vector{String},
        proj_dir::String,
        np::Int,
        worker::String
)
    println(@sprintf("  [MPI %d/%d] Running %-48s ...", step_idx, n_steps, label))
    flush(stdout)
    t0 = time()
    cmd = `$mpi_cmd -n $np $julia_exe --project=$proj_dir $cov_flags $worker`
    cmd = addenv(cmd, "OPENBLAS_NUM_THREADS" => "1", "OMP_NUM_THREADS" => "1")
    proc = run(cmd)
    println(@sprintf("  [MPI %d/%d] Done    %-48s (%.1fs)", step_idx, n_steps, label,
        time() - t0))
    flush(stdout)
    return proc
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
    cov_flags = _coverage_worker_flags(julia_exe, proj_dir)

    mpi_jobs = (
        ("MPI Distribute ranks = 1", 1, dist_worker),
        ("MPI Distribute ranks = 2", 2, dist_worker),
        ("MPI Distribute ranks = 4", 4, dist_worker),
        ("MPI 4-Rank vs 1-Rank Residual Equivalence", 4, res_worker),
        ("MPI 4-Rank vs 1-Rank Enzyme JVP & GMRES Equivalence", 4, lin_worker),
        ("MPI 4-Rank Steady Newton-PTC & Parallel PVTU", 4, nl_worker),
        ("MPI 4-Rank vs 1-Rank Monitor Equivalence", 4, mon_worker),
        ("MPI 4-Rank Discrete Adjoint Equivalence & PVTU", 4, adj_worker)
    )

    n_jobs = length(mpi_jobs)
    for (idx, (label, np, worker)) in enumerate(mpi_jobs)
        @testset "$label" begin
            proc = _run_mpi_worker(
                idx, n_jobs, label, mpi_cmd, julia_exe, cov_flags, proj_dir, np, worker
            )
            @test success(proc)
        end
    end
end
