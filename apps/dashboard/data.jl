"""
    discover_runs(scan_root::AbstractString) -> Vector{String}

Recursively discover run directories containing `solver_history.csv` under `scan_root`.
"""
function discover_runs(scan_root::AbstractString)::Vector{String}
    runs = String[]
    isdir(scan_root) || return runs
    for (root, _, files) in walkdir(scan_root)
        if "solver_history.csv" in files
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

mutable struct _FileTailState
    inode::UInt64
    mtime::Float64
    size::Int64
    offset::Int64
end

_FileTailState() = _FileTailState(UInt64(0), -1.0, -1, 0)

function _read_new_complete_lines!(st::_FileTailState, path::AbstractString)
    if !isfile(path)
        changed = st.size >= 0
        st.inode = UInt64(0)
        st.mtime = -1.0
        st.size = -1
        st.offset = 0
        return (changed ? :reset : :unchanged), String[]
    end
    fs = stat(path)
    if fs.mtime == st.mtime && fs.size == st.size && fs.inode == st.inode
        return :unchanged, String[]
    end
    reset = (st.size < 0) || (fs.size < st.offset) || (fs.inode != st.inode)
    if reset
        st.offset = 0
    end
    new_lines = String[]
    open(path, "r") do io
        seek(io, st.offset)
        raw = read(io)
        last_nl = findlast(==(UInt8('\n')), raw)
        if last_nl !== nothing
            chunk = String(raw[1:last_nl])
            st.offset += last_nl
            append!(new_lines, split(chunk, '\n'; keepempty = false))
        end
    end
    st.inode = fs.inode
    st.mtime = fs.mtime
    st.size = fs.size
    return (reset ? :reset : :appended), new_lines
end

mutable struct _CsvCache
    tail::_FileTailState
    headers::Vector{String}
    cols::Dict{String, Vector{Float64}}
end

_CsvCache() = _CsvCache(_FileTailState(), String[], Dict{String, Vector{Float64}}())

function _update_csv_cache!(cache::_CsvCache, csv_path::AbstractString)
    status, lines = _read_new_complete_lines!(cache.tail, csv_path)
    status == :unchanged && return cache.cols, cache.headers
    if status == :reset
        empty!(cache.headers)
        empty!(cache.cols)
    end
    start_idx = 1
    if isempty(cache.headers) && !isempty(lines)
        for h in split(lines[1], ',')
            hs = String(strip(h))
            push!(cache.headers, hs)
            cache.cols[hs] = Float64[]
        end
        start_idx = 2
    end
    n_hdr = length(cache.headers)
    for idx in start_idx:length(lines)
        row = lines[idx]
        isempty(strip(row)) && continue
        vals = split(row, ',')
        length(vals) == n_hdr || continue
        for (k, h) in enumerate(cache.headers)
            push!(cache.cols[h], _safe_float(vals[k]))
        end
    end
    return cache.cols, cache.headers
end

const _ADJOINT_NUM_COLS = (
    "iter", "abs_residual", "rel_residual", "ptc_step", "cfl", "wall_time_s"
)

mutable struct _AdjointCsvCache
    tail::_FileTailState
    idx_map::Dict{String, Int}
    objectives::Vector{String}
    series::Dict{String, Dict{String, Vector{Float64}}}
end

function _AdjointCsvCache()
    return _AdjointCsvCache(
        _FileTailState(),
        Dict{String, Int}(),
        String[],
        Dict{String, Dict{String, Vector{Float64}}}()
    )
end

function _update_adjoint_cache!(cache::_AdjointCsvCache, csv_path::AbstractString)
    status, lines = _read_new_complete_lines!(cache.tail, csv_path)
    status == :unchanged && return cache.objectives, cache.series
    if status == :reset
        empty!(cache.idx_map)
        empty!(cache.objectives)
        empty!(cache.series)
    end
    start_idx = 1
    if isempty(cache.idx_map) && !isempty(lines)
        for (k, h) in enumerate(split(lines[1], ','))
            cache.idx_map[String(strip(h))] = k
        end
        start_idx = 2
    end
    obj_col = get(cache.idx_map, "objective", 0)
    obj_col > 0 || return cache.objectives, cache.series
    n_hdr = length(cache.idx_map)
    for idx in start_idx:length(lines)
        row = lines[idx]
        isempty(strip(row)) && continue
        vals = split(row, ',')
        length(vals) == n_hdr || continue
        obj = String(strip(vals[obj_col]))
        isempty(obj) && continue
        if !haskey(cache.series, obj)
            push!(cache.objectives, obj)
            cache.series[obj] = Dict{String, Vector{Float64}}(
                c => Float64[] for c in _ADJOINT_NUM_COLS
            )
        end
        sdict = cache.series[obj]
        for c in _ADJOINT_NUM_COLS
            k = get(cache.idx_map, c, 0)
            push!(sdict[c], k > 0 ? _safe_float(vals[k]) : NaN)
        end
    end
    return cache.objectives, cache.series
end

mutable struct _RunCacheEntry
    hist::_CsvCache
    mon::_CsvCache
    adj::_AdjointCsvCache
    meta_state::_FileTailState
    meta::Dict{String, Any}
end

function _RunCacheEntry()
    return _RunCacheEntry(
        _CsvCache(), _CsvCache(), _AdjointCsvCache(), _FileTailState(), Dict{String, Any}()
    )
end

function _update_meta_cache!(entry::_RunCacheEntry, yml_path::AbstractString)
    if !isfile(yml_path)
        entry.meta_state.size >= 0 && empty!(entry.meta)
        entry.meta_state.inode = UInt64(0)
        entry.meta_state.mtime = -1.0
        entry.meta_state.size = -1
        return entry.meta
    end
    fs = stat(yml_path)
    st = entry.meta_state
    if fs.mtime == st.mtime && fs.size == st.size && fs.inode == st.inode
        return entry.meta
    end
    parsed = YAML.load_file(yml_path)
    entry.meta = parsed isa AbstractDict ?
                 Dict{String, Any}(string(k) => v for (k, v) in parsed) :
                 Dict{String, Any}()
    st.inode = fs.inode
    st.mtime = fs.mtime
    st.size = fs.size
    return entry.meta
end

"""
    load_run_data(run_dir::AbstractString; cache = nothing) -> NamedTuple

Load `solver_history.csv`, optional `monitor_history.csv`, optional `adjoint_history.csv`,
and optional `solver_meta.yml` from `run_dir`. When `cache::Dict{String, _RunCacheEntry}`
is provided, unchanged files are skipped via `stat` and appended CSV rows are read
incrementally from the last byte offset.
"""
function load_run_data(
        run_dir::AbstractString;
        cache::Union{Nothing, Dict{String, _RunCacheEntry}} = nothing
)
    key = normpath(String(run_dir))
    entry = cache === nothing ? _RunCacheEntry() : get!(_RunCacheEntry, cache, key)
    cols, _ = _update_csv_cache!(entry.hist, joinpath(key, "solver_history.csv"))
    mon_cols, mon_headers = _update_csv_cache!(
        entry.mon, joinpath(key, "monitor_history.csv")
    )
    mon_names = String[h for h in mon_headers if h != "iter"]
    adj_objs, adj_series = _update_adjoint_cache!(
        entry.adj, joinpath(key, "adjoint_history.csv")
    )
    meta = _update_meta_cache!(entry, joinpath(key, "solver_meta.yml"))
    return (
        cols = cols,
        mon_cols = mon_cols,
        mon_names = mon_names,
        adj_hist = (objectives = adj_objs, series = adj_series),
        meta = meta
    )
end

function _discover_monitor_names(
        runs::AbstractVector,
        run_data::AbstractDict
)::Vector{String}
    names = String[]
    seen = Set{String}()
    for rdir in runs
        d = get(run_data, String(rdir), nothing)
        d === nothing && continue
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
