using MPI
using Printf

if "--mpi-worker" in ARGS
    MPI.Init()
    t_pkg = time()
    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        @info "MPI worker processes initialized; loading Euler3DImplicit..." ranks=MPI.Comm_size(MPI.COMM_WORLD)
        flush(stderr)
    end
    using Euler3DImplicit
    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        @info @sprintf("Euler3DImplicit loaded (%.2fs); loading configuration...",
            time() - t_pkg)
        flush(stderr)
    end
else
    using Euler3DImplicit
end

function _parse_cli_args(args::Vector{String})
    cfg_path = ""
    np_override::Union{Nothing, Int} = nothing
    output_dir::Union{Nothing, String} = nothing
    is_worker = false

    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--mpi-worker"
            is_worker = true
            i += 1
        elseif a == "--np"
            i < length(args) || error("Missing integer value after `--np`.")
            np_override = parse(Int, args[i + 1])
            i += 2
        elseif a == "--output-dir"
            i < length(args) || error("Missing path after `--output-dir`.")
            output_dir = args[i + 1]
            i += 2
        elseif startswith(a, "--")
            error("Unknown flag: $a")
        elseif isempty(cfg_path)
            cfg_path = a
            i += 1
        else
            error("Unexpected positional argument: $a")
        end
    end
    isempty(cfg_path) && error(
        "Usage: julia --project=. scripts/run.jl <config.yml> [--np N] [--output-dir DIR]",
    )
    return (
        cfg_path = abspath(cfg_path),
        np_override = np_override,
        output_dir = output_dir === nothing ? nothing : abspath(output_dir),
        is_worker = is_worker
    )
end

function main()
    opts = _parse_cli_args(ARGS)
    if opts.is_worker
        MPI.Initialized() || MPI.Init()
        try
            solve(opts.cfg_path, MPI.COMM_WORLD; output_dir = opts.output_dir)
        finally
            MPI.Finalize()
        end
        return nothing
    end

    cfg = load_config(opts.cfg_path)
    np = opts.np_override === nothing ? cfg.solver.parallel.processes : opts.np_override
    np >= 1 || error("Process count `--np` must be >= 1, got $np.")

    if np == 1
        solve(cfg; output_dir = opts.output_dir)
        return nothing
    end

    proj_dir = dirname(Base.active_project())
    mpi_cmd = MPI.mpiexec()
    julia_exe = Base.julia_cmd()
    script_path = @__FILE__
    color_flag = Base.have_color === true ? "--color=yes" :
                 (Base.have_color === false ? "--color=no" : "--color=auto")
    worker_args = String[
        "--project=$proj_dir",
        color_flag,
        script_path,
        "--mpi-worker",
        opts.cfg_path
    ]
    if opts.output_dir !== nothing
        push!(worker_args, "--output-dir", opts.output_dir)
    end
    @info "Launching MPI simulation" ranks=np config=basename(opts.cfg_path)
    flush(stderr)
    cmd = `$mpi_cmd -n $np $julia_exe $worker_args`
    if np > 1
        cmd = addenv(cmd, "OPENBLAS_NUM_THREADS" => "1", "OMP_NUM_THREADS" => "1")
    end
    run(cmd)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
