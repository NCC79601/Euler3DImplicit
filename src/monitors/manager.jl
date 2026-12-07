"""
    MonitorManager

Runtime coordinator for evaluating configured monitors and recording convergence histories
to `monitors.csv` on rank 0 without cluttering terminal stdout logs.
"""
mutable struct MonitorManager
    names::Vector{String}
    output_indices::Vector{Int}
    output_names::Vector{String}
    configs::Vector{AbstractMonitorConfig}
    resolved::Vector{Any}
    topo_order::Vector{Int}
    csv_path::String
    interval::Int
    is_root::Bool
    csv_initialized::Bool
    last_recorded_iter::Int
    history::Vector{Tuple{Int, Vector{Float64}}}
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
        cfg.output.monitor_file,
        cfg.output.monitor_interval,
        is_root,
        false,
        -1,
        Tuple{Int, Vector{Float64}}[]
    )
end

function _write_monitor_csv_row!(mgr::MonitorManager, iter::Int, vals::Vector{Float64})
    (!mgr.is_root || isempty(mgr.csv_path) || isempty(mgr.output_indices)) && return nothing
    mkpath(dirname(abspath(mgr.csv_path)))
    mode = mgr.csv_initialized ? "a" : "w"
    open(mgr.csv_path, mode) do io
        if !mgr.csv_initialized
            println(io, "iter," * join(mgr.output_names, ","))
            mgr.csv_initialized = true
        end
        print(io, iter)
        for idx in mgr.output_indices
            print(io, ",", @sprintf("%.12e", vals[idx]))
        end
        println(io)
        flush(io)
    end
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
row in `mgr.history`, and append it to `monitors.csv` on rank 0.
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
