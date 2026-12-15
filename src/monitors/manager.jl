function _write_atomic(write_fn, path::AbstractString)
    abs_path = abspath(path)
    mkpath(dirname(abs_path))
    tmp = abs_path * ".tmp"
    open(write_fn, tmp, "w")
    mv(tmp, abs_path; force = true)
    return path
end

"""
    MonitorManager

Runtime coordinator for evaluating configured monitors and recording convergence histories
to `monitor_history.csv` and final summaries to `monitors.yml` on rank 0 without cluttering
terminal stdout logs.
"""
mutable struct MonitorManager
    names::Vector{String}
    output_indices::Vector{Int}
    output_names::Vector{String}
    configs::Vector{AbstractMonitorConfig}
    resolved::Vector{AbstractResolvedMonitor}
    topo_order::Vector{Int}
    output_dir::String
    csv_path::String
    interval::Int
    is_root::Bool
    csv_io::Union{Nothing, IOStream}
    last_recorded_iter::Int
    history::Vector{Tuple{Int, Vector{Float64}}}
end

function Base.show(io::IO, mgr::MonitorManager)
    n_adj = count(m -> m.adjoint, mgr.configs)
    print(
        io,
        "MonitorManager(n_monitors=",
        length(mgr.names),
        ", recorded=",
        length(mgr.history),
        ", adjoint=",
        n_adj,
        ")"
    )
end

function MonitorManager(
        dmesh::DistributedMesh,
        disc::SpatialDiscretization,
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL
)
    resolved, topo_order = resolve_monitors(dmesh, disc, cfg, comm)
    names = String[m.name for m in cfg.monitors]
    output_indices = Int[k for (k, m) in enumerate(cfg.monitors) if m.output]
    output_names = String[cfg.monitors[k].name for k in output_indices]
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    return MonitorManager(
        names,
        output_indices,
        output_names,
        copy(cfg.monitors),
        resolved,
        topo_order,
        cfg.output.directory,
        cfg.output.monitor_file,
        cfg.output.monitor_interval,
        is_root,
        nothing,
        -1,
        Tuple{Int, Vector{Float64}}[]
    )
end

"""
    close_monitors!(mgr::MonitorManager)

Flush and close any open monitor CSV stream held by `mgr`.
"""
function close_monitors!(mgr::MonitorManager)
    if mgr.csv_io !== nothing
        close(mgr.csv_io)
        mgr.csv_io = nothing
    end
    return nothing
end

function _write_monitor_csv_row!(mgr::MonitorManager, iter::Int, vals::Vector{Float64})
    (!mgr.is_root || isempty(mgr.csv_path) || isempty(mgr.output_indices)) && return nothing
    if mgr.csv_io === nothing
        mkpath(dirname(abspath(mgr.csv_path)))
        io = open(mgr.csv_path, "w")
        println(io, "iter," * join(mgr.output_names, ","))
        mgr.csv_io = io
    end
    io = mgr.csv_io
    print(io, iter)
    for idx in mgr.output_indices
        print(io, ",", @sprintf("%.12e", vals[idx]))
    end
    println(io)
    flush(io)
    return nothing
end

"""
    record_monitors!(
        mgr::MonitorManager,
        iter::Int,
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL;
        force::Bool = false,
    ) -> Union{Nothing, Vector{Float64}}

Evaluate all monitors when `force || iter == 0 || (iter % mgr.interval == 0)`, store the
row in `mgr.history`, and append it to `monitor_history.csv` on rank 0.
"""
function record_monitors!(
        mgr::MonitorManager,
        iter::Int,
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL;
        force::Bool = false
) where {T}
    isempty(mgr.configs) && return nothing
    if iter == mgr.last_recorded_iter
        return isempty(mgr.history) ? nothing : mgr.history[end][2]
    end
    if !(force || iter == 0 || (iter % mgr.interval == 0))
        return nothing
    end
    vals = Float64.(evaluate_monitors(mgr.resolved, mgr.topo_order, U, disc, comm))
    mgr.last_recorded_iter = iter
    push!(mgr.history, (iter, vals))
    _write_monitor_csv_row!(mgr, iter, vals)
    return vals
end

"""
    latest_monitor_values(mgr::MonitorManager) -> Dict{String, Float64}

Return a dictionary mapping each monitor name to its most recently recorded value.
"""
function latest_monitor_values(mgr::MonitorManager)::Dict{String, Float64}
    out = Dict{String, Float64}()
    isempty(mgr.history) && return out
    vals = mgr.history[end][2]
    for (k, name) in enumerate(mgr.names)
        out[name] = vals[k]
    end
    return out
end

function _monitor_unit(m::SurfaceMonitorConfig, ::Dict{String, String})::String
    if m.monitor_type == "mass_flow"
        return "kg/s"
    elseif m.monitor_type == "force"
        return "N"
    elseif m.monitor_type == "surface_integral"
        fu = m.field === nothing ? "-" : field_unit(m.field)
        return fu == "-" ? "m^2" : "$(fu)*m^2"
    end
    return m.field === nothing ? "-" : field_unit(m.field)
end

function _monitor_unit(m::VolumeMonitorConfig, ::Dict{String, String})::String
    fu = field_unit(m.field)
    if m.monitor_type == "volume_integral"
        return fu == "-" ? "m^3" : "$(fu)*m^3"
    end
    return fu
end

function _monitor_unit(m::CompositeMonitorConfig, unit_map::Dict{String, String})::String
    op_units = String[get(unit_map, op, "-") for op in m.operands]
    isempty(op_units) && return "-"
    if m.monitor_type == "abs"
        return op_units[1]
    elseif m.monitor_type == "linear_combination"
        first_u = op_units[1]
        return all(==(first_u), op_units) ? first_u : "-"
    elseif m.monitor_type == "ratio"
        u1, u2 = op_units[1], length(op_units) >= 2 ? op_units[2] : "-"
        if u1 == u2
            return "-"
        elseif u2 == "-"
            return u1
        end
        return "($(u1))/($(u2))"
    elseif m.monitor_type == "power"
        u1 = op_units[1]
        if u1 == "-" || m.exponent == 0.0
            return "-"
        elseif m.exponent == 1.0
            return u1
        end
        exp_str = isinteger(m.exponent) ? string(Int(m.exponent)) : string(m.exponent)
        return "($(u1))^$(exp_str)"
    elseif m.monitor_type == "product"
        dims = filter(!=("-"), op_units)
        return isempty(dims) ? "-" : join(dims, "*")
    end
    return "-"
end

function _compute_monitor_units(mgr::MonitorManager)::Dict{String, String}
    unit_map = Dict{String, String}()
    for idx in mgr.topo_order
        m = mgr.configs[idx]
        unit_map[m.name] = _monitor_unit(m, unit_map)
    end
    return unit_map
end

"""
    write_monitor_summary!(
        mgr::MonitorManager,
        case_name::AbstractString,
        status::AbstractString,
    ) -> Union{Nothing, String}

Write the latest evaluated monitor values, derived SI units, and metadata on rank 0 to
`<output_dir>/monitors.yml`.
"""
function write_monitor_summary!(
        mgr::MonitorManager,
        case_name::AbstractString,
        status::AbstractString
)::Union{Nothing, String}
    (!mgr.is_root || isempty(mgr.output_dir) || isempty(mgr.configs) ||
     isempty(mgr.history)) && return nothing

    last_iter, vals = mgr.history[end]
    unit_map = _compute_monitor_units(mgr)
    path = joinpath(mgr.output_dir, "monitors.yml")
    return _write_atomic(path) do io
        println(io, "case_name: \"$(escape_string(String(case_name)))\"")
        println(io, "status: $(status)")
        println(io, "iteration: $(last_iter)")
        println(io, "monitors:")
        for (k, m) in enumerate(mgr.configs)
            u_str = get(unit_map, m.name, "-")
            println(io, "  $(m.name):")
            println(io, @sprintf("    value: %.12e", vals[k]))
            println(io, "    unit: \"$(escape_string(u_str))\"")
            println(io, "    type: \"$(escape_string(m.monitor_type))\"")
            if m isa SurfaceMonitorConfig
                println(io, "    category: \"surface\"")
                if m.field !== nothing
                    fname = string(config_name(typeof(m.field)))
                    println(io, "    field: \"$(escape_string(fname))\"")
                end
                patches_yaml = join(["\"$(escape_string(p))\"" for p in m.patch_names], ", ")
                println(io, "    patches: [$(patches_yaml)]")
            elseif m isa VolumeMonitorConfig
                println(io, "    category: \"volume\"")
                fname = string(config_name(typeof(m.field)))
                println(io, "    field: \"$(escape_string(fname))\"")
            elseif m isa CompositeMonitorConfig
                println(io, "    category: \"composite\"")
                ops_yaml = join(["\"$(escape_string(op))\"" for op in m.operands], ", ")
                println(io, "    operands: [$(ops_yaml)]")
            end
            println(io, "    output: $(m.output)")
            println(io, "    adjoint: $(m.adjoint)")
        end
    end
end
