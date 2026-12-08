"""
    discover_runs(scan_root::AbstractString) -> Vector{String}

Recursively discover run directories containing `solver_history.csv` (or legacy
`residuals.csv`) under `scan_root`.
"""
function discover_runs(scan_root::AbstractString)::Vector{String}
    runs = String[]
    isdir(scan_root) || return runs
    for (root, _, files) in walkdir(scan_root)
        if "solver_history.csv" in files || "residuals.csv" in files
            push!(runs, normpath(root))
        end
    end
    sort!(runs)
    return runs
end

function _safe_float(s::AbstractString, default::Float64 = NaN)::Float64
    v = tryparse(Float64, strip(s))
    return v === nothing ? default : v
end

function _parse_csv_columns(csv_path::AbstractString)
    lines = isfile(csv_path) ? readlines(csv_path) : String[]
    cols = Dict{String, Vector{Float64}}()
    headers = String[]
    if length(lines) >= 2
        headers = String[strip(h) for h in split(lines[1], ',')]
        for h in headers
            cols[h] = Float64[]
        end
        for row in @view lines[2:end]
            isempty(strip(row)) && continue
            vals = split(row, ',')
            length(vals) == length(headers) || continue
            for (k, h) in enumerate(headers)
                push!(cols[h], _safe_float(vals[k]))
            end
        end
    end
    return cols, headers
end

function _parse_adjoint_history(csv_path::AbstractString)
    objectives = String[]
    series = Dict{String, Dict{String, Vector{Float64}}}()
    isfile(csv_path) || return objectives, series
    lines = readlines(csv_path)
    length(lines) >= 2 || return objectives, series
    headers = String[strip(h) for h in split(lines[1], ',')]
    idx_map = Dict{String, Int}(h => k for (k, h) in enumerate(headers))
    haskey(idx_map, "objective") || return objectives, series

    obj_col = idx_map["objective"]
    num_cols = ("iter", "abs_residual", "rel_residual", "ptc_step", "cfl", "wall_time_s")
    for row in @view lines[2:end]
        isempty(strip(row)) && continue
        vals = split(row, ',')
        length(vals) == length(headers) || continue
        obj = String(strip(vals[obj_col]))
        isempty(obj) && continue
        if !haskey(series, obj)
            push!(objectives, obj)
            series[obj] = Dict{String, Vector{Float64}}(c => Float64[] for c in num_cols)
        end
        sdict = series[obj]
        for c in num_cols
            k = get(idx_map, c, 0)
            push!(sdict[c], k > 0 ? _safe_float(vals[k]) : NaN)
        end
    end
    return objectives, series
end

"""
    load_run_data(run_dir::AbstractString) -> NamedTuple

Load `solver_history.csv` (or legacy `residuals.csv`), optional `monitor_history.csv` (or
`monitors.csv`), optional `adjoint_history.csv`, and optional `solver_meta.yml` (or legacy
`run_meta.json`) from `run_dir`, normalizing legacy runs dynamically if per-equation
normalized columns are absent.
"""
function load_run_data(run_dir::AbstractString)
    hist_path = isfile(joinpath(run_dir, "solver_history.csv")) ?
                joinpath(run_dir, "solver_history.csv") :
                joinpath(run_dir, "residuals.csv")
    mon_path = isfile(joinpath(run_dir, "monitor_history.csv")) ?
               joinpath(run_dir, "monitor_history.csv") :
               joinpath(run_dir, "monitors.csv")
    cols, _ = _parse_csv_columns(hist_path)
    mon_cols, mon_headers = _parse_csv_columns(mon_path)
    mon_names = String[h for h in mon_headers if h != "iter"]
    adj_objs, adj_series = _parse_adjoint_history(joinpath(run_dir, "adjoint_history.csv"))

    # Backfill normalized equation columns cleanly for legacy Sprint 5 baseline CSVs.
    if haskey(cols, "norm_rho") && !haskey(cols, "rel_rho") && !isempty(cols["norm_rho"])
        n0 = max(get(cols, "norm_R", [1.0])[1], 1.0e-30)
        mom0 = hypot(cols["norm_rhou"][1], cols["norm_rhov"][1], cols["norm_rhow"][1])
        fl = max(1.0e-2 * n0, 1.0e-30)
        scales = (
            ("norm_rho", "rel_rho", max(cols["norm_rho"][1], fl)),
            ("norm_rhou", "rel_rhou", max(mom0, fl)),
            ("norm_rhov", "rel_rhov", max(mom0, fl)),
            ("norm_rhow", "rel_rhow", max(mom0, fl)),
            ("norm_rhoE", "rel_rhoE", max(cols["norm_rhoE"][1], fl))
        )
        for (raw_k, rel_k, sc) in scales
            cols[rel_k] = cols[raw_k] ./ sc
        end
    end

    yml_meta = joinpath(run_dir, "solver_meta.yml")
    json_meta = joinpath(run_dir, "run_meta.json")
    meta = if isfile(yml_meta)
        parsed = YAML.load_file(yml_meta)
        parsed isa AbstractDict ? Dict{String, Any}(string(k) => v for (k, v) in parsed) :
        Dict{String, Any}()
    elseif isfile(json_meta)
        JSON.parsefile(json_meta)
    else
        Dict{String, Any}()
    end
    return (
        cols = cols,
        mon_cols = mon_cols,
        mon_names = mon_names,
        adj_hist = (objectives = adj_objs, series = adj_series),
        meta = meta
    )
end

function _discover_monitor_names(runs::AbstractVector)::Vector{String}
    names = String[]
    seen = Set{String}()
    for rdir in runs
        d = load_run_data(String(rdir))
        for m in d.mon_names
            if !(m in seen)
                push!(seen, m)
                push!(names, m)
            end
        end
    end
    return names
end

function _json_safe_values(
        vals::AbstractVector{Float64};
        positive_only::Bool = false
)::Vector{Union{Float64, Nothing}}
    out = Vector{Union{Float64, Nothing}}(undef, length(vals))
    @inbounds for k in eachindex(vals)
        v = vals[k]
        ok = isfinite(v) && (!positive_only || v > 0.0)
        out[k] = ok ? v : nothing
    end
    return out
end

function _as_string_vec(val)::Vector{String}
    val === nothing && return String[]
    return String[string(x) for x in val]
end
