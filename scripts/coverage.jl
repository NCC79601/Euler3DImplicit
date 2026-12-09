using Printf

function _parse_cov_args(args::Vector{String})
    suite = lowercase(strip(get(ENV, "E3DI_TEST_SUITE", "full")))
    merge_only = false
    clean = false
    lcov_path = "lcov.info"
    summary_md = ""

    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--suite"
            i < length(args) || error("Missing value after `--suite`.")
            suite = lowercase(strip(args[i + 1]))
            i += 2
        elseif a == "--merge-only"
            merge_only = true
            i += 1
        elseif a == "--clean"
            clean = true
            i += 1
        elseif a == "--lcov"
            i < length(args) || error("Missing path after `--lcov`.")
            lcov_path = args[i + 1]
            i += 2
        elseif a == "--summary-md"
            i < length(args) || error("Missing path after `--summary-md`.")
            summary_md = args[i + 1]
            i += 2
        else
            error("Unknown option `$a`. Usage: julia --project=. scripts/coverage.jl [--suite fast|full] [--merge-only] [--clean] [--lcov lcov.info] [--summary-md path.md]")
        end
    end

    suite in ("fast", "full") ||
        error("Invalid suite \"$suite\" (expected \"fast\" or \"full\").")
    return (
        suite = suite,
        merge_only = merge_only,
        clean = clean,
        lcov_path = lcov_path,
        summary_md = summary_md
    )
end

function _remove_cov_files!(root_dir::AbstractString)::Int
    n_removed = 0
    for (dir, _, files) in walkdir(root_dir)
        for f in files
            if endswith(f, ".cov")
                rm(joinpath(dir, f); force = true)
                n_removed += 1
            end
        end
    end
    return n_removed
end

function _discover_src_and_cov(src_dir::AbstractString)
    src_files = String[]
    cov_map = Dict{String, Vector{String}}()
    for (dir, _, files) in walkdir(src_dir)
        for f in files
            p = normpath(joinpath(dir, f))
            if endswith(f, ".jl")
                push!(src_files, p)
                get!(cov_map, p, String[])
            elseif endswith(f, ".cov")
                m = match(r"^(.+\.jl)(?:\.\d+)?\.cov$", p)
                if m !== nothing
                    jl_path = normpath(m.captures[1])
                    push!(get!(cov_map, jl_path, String[]), p)
                end
            end
        end
    end
    sort!(src_files)
    return src_files, cov_map
end

function _parse_cov_line(line::AbstractString)::Union{Nothing, Int}
    isempty(line) && return nothing
    prefix_len = min(lastindex(line), 9)
    raw = strip(SubString(line, 1, prefix_len))
    if isempty(raw) || raw == "-"
        return nothing
    end
    v = tryparse(Int, raw)
    return v === nothing ? nothing : max(0, v)
end

function _merge_file_coverage(cov_paths::Vector{String})::Vector{Union{Nothing, Int}}
    isempty(cov_paths) && return Union{Nothing, Int}[]
    merged = Union{Nothing, Int}[]
    for cp in cov_paths
        lines = readlines(cp)
        if length(lines) > length(merged)
            old_n = length(merged)
            resize!(merged, length(lines))
            for k in (old_n + 1):length(merged)
                merged[k] = nothing
            end
        end
        for (idx, line) in enumerate(lines)
            cnt = _parse_cov_line(line)
            if cnt !== nothing
                prev = merged[idx]
                merged[idx] = prev === nothing ? cnt : prev + cnt
            end
        end
    end
    return merged
end

function _module_group(rel_path::AbstractString)::String
    parts = splitpath(rel_path)
    length(parts) <= 2 && return "src (root)"
    return join(parts[1:2], "/")
end

function _write_lcov(
        lcov_path::AbstractString,
        file_records::Vector{Tuple{String, Vector{Union{Nothing, Int}}, Int, Int}}
)
    parent = dirname(abspath(lcov_path))
    isdir(parent) || mkpath(parent)
    open(lcov_path, "w") do io
        for (rel_path, counts, lf, lh) in file_records
            println(io, "TN:")
            println(io, "SF:", replace(rel_path, '\\' => '/'))
            for (lno, cnt) in enumerate(counts)
                cnt === nothing && continue
                println(io, "DA:", lno, ",", cnt)
            end
            println(io, "LF:", lf)
            println(io, "LH:", lh)
            println(io, "end_of_record")
        end
    end
    return nothing
end

function _write_summary_tables(
        summary_md::AbstractString,
        group_stats::Vector{Tuple{String, Int, Int}},
        total_covered::Int,
        total_lines::Int,
        n_cov_files::Int
)
    pct_str(cov, tot) = tot == 0 ? "     N/A" : @sprintf("%7.2f%%", 100.0 * cov / tot)
    pct_md(cov, tot) = tot == 0 ? "N/A" : @sprintf("**%.2f%%**", 100.0 * cov / tot)
    println("\nEuler3DImplicit Test Coverage Summary ($(n_cov_files) .cov files merged)")
    println(repeat("-", 56))
    @printf("%-24s | %9s | %7s | %8s\n", "Module", "Covered", "Total", "Percent")
    println(repeat("-", 56))
    for (grp, cov, tot) in group_stats
        @printf("%-24s | %9d | %7d | %8s\n", grp, cov, tot, pct_str(cov, tot))
    end
    println(repeat("-", 56))
    @printf("%-24s | %9d | %7d | %8s\n",
        "Total", total_covered, total_lines, pct_str(total_covered, total_lines))
    println(repeat("-", 56))

    if !isempty(summary_md)
        parent = dirname(abspath(summary_md))
        isdir(parent) || mkpath(parent)
        open(summary_md, "w") do io
            println(io, "## Code Coverage Summary ($(n_cov_files) `.cov` files merged)")
            println(io)
            println(io, "| Module | Covered Lines | Tracked Lines | Coverage |")
            println(io, "| :--- | ---: | ---: | ---: |")
            for (grp, cov, tot) in group_stats
                println(io, @sprintf("| `%s` | %d | %d | %s |", grp, cov, tot,
                    pct_md(cov, tot)))
            end
            println(
                io,
                @sprintf("| **Total** | **%d** | **%d** | %s |",
                    total_covered,
                    total_lines,
                    pct_md(total_covered, total_lines))
            )
        end
    end
    return nothing
end

function main()
    opts = _parse_cov_args(ARGS)
    proj_dir = normpath(joinpath(@__DIR__, ".."))
    src_dir = joinpath(proj_dir, "src")

    if !opts.merge_only
        _remove_cov_files!(src_dir)
        julia_exe = Base.julia_cmd()
        color_flag = Base.have_color === true ? "--color=yes" :
                     (Base.have_color === false ? "--color=no" : "--color=auto")
        # `Pkg.test(; coverage = true)` sets package-scoped `--code-coverage=@<proj_dir>`
        # on its test subprocess automatically without instrumenting third-party dependencies.
        cmd = `$julia_exe --project=$proj_dir $color_flag -e 'using Pkg; Pkg.test(; coverage = true)'`
        cmd = addenv(
            cmd,
            "E3DI_TEST_SUITE" => opts.suite,
            "OPENBLAS_NUM_THREADS" => "1",
            "OMP_NUM_THREADS" => "1"
        )
        run(cmd)
    end

    src_files, cov_map = _discover_src_and_cov(src_dir)
    n_cov_files = sum(length(get(cov_map, p, String[])) for p in src_files; init = 0)
    n_cov_files > 0 ||
        error("No `.cov` files found under `$src_dir`. Run without `--merge-only` or generate coverage files first.")

    file_records = Tuple{String, Vector{Union{Nothing, Int}}, Int, Int}[]
    group_acc = Dict{String, Tuple{Int, Int}}()
    total_covered = 0
    total_lines = 0

    for sf in src_files
        rel_p = relpath(sf, proj_dir)
        counts = _merge_file_coverage(get(cov_map, sf, String[]))
        lf = count(!isnothing, counts)
        lh = count(c -> c !== nothing && c > 0, counts)
        push!(file_records, (rel_p, counts, lf, lh))

        grp = _module_group(rel_p)
        prev_c, prev_t = get(group_acc, grp, (0, 0))
        group_acc[grp] = (prev_c + lh, prev_t + lf)
        total_covered += lh
        total_lines += lf
    end

    group_stats = sort!(
        Tuple{String, Int, Int}[(k, v[1], v[2]) for (k, v) in group_acc];
        by = x -> x[1]
    )

    lcov_out = isabspath(opts.lcov_path) ? opts.lcov_path :
               joinpath(proj_dir, opts.lcov_path)
    _write_lcov(lcov_out, file_records)

    sum_out = if isempty(opts.summary_md)
        ""
    elseif isabspath(opts.summary_md)
        opts.summary_md
    else
        joinpath(proj_dir, opts.summary_md)
    end
    _write_summary_tables(sum_out, group_stats, total_covered, total_lines, n_cov_files)
    println("Wrote LCOV report to $(lcov_out).")

    if opts.clean
        removed = _remove_cov_files!(src_dir)
        println("Cleaned $(removed) `.cov` file(s) under `src/`.")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
