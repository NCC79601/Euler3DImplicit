@inline function _mpi_sum(val::T, comm::MPI.Comm)::T where {T}
    comm == MPI.COMM_NULL && return val
    return MPI.Allreduce(val, +, comm)
end

@inline function _mpi_extrema(val::T, is_max::Bool, comm::MPI.Comm)::T where {T}
    comm == MPI.COMM_NULL && return val
    return MPI.Allreduce(val, is_max ? max : min, comm)
end

@inline function _load_primitive(
        U::AbstractMatrix{T},
        i::Int,
        gas::GasProperties
)::SVector{5, T} where {T}
    @inbounds Ui = SVector{5, T}(U[1, i], U[2, i], U[3, i], U[4, i], U[5, i])
    return conservative_to_primitive(Ui, gas)
end

"""
    ResolvedSurfaceMonitor{T, F, BC, PB}

Pre-resolved boundary patch geometry, field evaluator, and optional matching boundary
condition for fast, type-stable surface monitor evaluation.
"""
struct ResolvedSurfaceMonitor{T <: AbstractFloat, F, BC, PB}
    cfg::SurfaceMonitorConfig
    pdata::BoundaryPatchData{T}
    field::F
    bc::BC
    bc_pdata::PB
end

"""
    ResolvedVolumeMonitor{F}

Pre-resolved volumetric monitor holding its configuration and concrete field evaluator.
"""
struct ResolvedVolumeMonitor{F}
    cfg::VolumeMonitorConfig
    field::F
end

"""
    ResolvedCompositeMonitor

Pre-resolved scalar composite monitor storing topological operand indices.
"""
struct ResolvedCompositeMonitor
    cfg::CompositeMonitorConfig
    operand_indices::Vector{Int}
end

function _match_bc_from_cfg(
        patch_names::Vector{String},
        disc::SpatialDiscretization{T},
        phys_bcs::Vector{AbstractBoundaryCondition}
) where {T}
    pset = Set(patch_names)
    for (idx, cfg_bc) in enumerate(phys_bcs)
        if all(p -> p in cfg_bc.patch_names, pset)
            bc_pdata, bc_nd = disc.bcs[idx]
            return (bc_nd, bc_pdata)
        end
    end
    return (nothing, nothing)
end

function _topological_monitor_order(monitors::Vector{AbstractMonitorConfig})::Vector{Int}
    n = length(monitors)
    name_to_idx = Dict{String, Int}(m.name => idx for (idx, m) in enumerate(monitors))
    state = zeros(Int, n) # 0 = unvisited, 1 = visiting, 2 = visited
    order = Int[]
    sizehint!(order, n)

    function visit(idx::Int)
        st = state[idx]
        st == 2 && return nothing
        st == 1 && throw(
            ConfigError("Circular dependency detected for monitor \"$(monitors[idx].name)\"."),
        )
        state[idx] = 1
        m = monitors[idx]
        if m isa CompositeMonitorConfig
            for op in m.operands
                haskey(name_to_idx, op) || throw(
                    ConfigError("Composite monitor \"$(m.name)\" references unknown monitor \"$op\"."),
                )
                visit(name_to_idx[op])
            end
        end
        state[idx] = 2
        push!(order, idx)
        return nothing
    end

    for idx in 1:n
        visit(idx)
    end
    return order
end

"""
    resolve_monitors(
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Tuple{Vector{Any}, Vector{Int}}

Resolve all configured monitors into topologically ordered evaluators and return
`(resolved, topo_order)` where `topo_order[k]` is the index in `cfg.monitors`.
"""
function resolve_monitors(
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        cfg::SimulationConfig,
        comm::MPI.Comm = MPI.COMM_NULL
) where {T <: AbstractFloat}
    monitors = cfg.monitors
    isempty(monitors) && return Any[], Int[]

    topo_order = _topological_monitor_order(monitors)
    topo_pos_by_name = Dict{String, Int}()
    for (k, orig_idx) in enumerate(topo_order)
        topo_pos_by_name[monitors[orig_idx].name] = k
    end

    opp_map = _build_boundary_face_opposite_map(dmesh.raw_mesh)
    resolved = Vector{Any}(undef, length(monitors))
    phys_bcs = cfg.physics.boundary_conditions

    for (k, orig_idx) in enumerate(topo_order)
        m = monitors[orig_idx]
        if m isa SurfaceMonitorConfig
            for pname in m.patch_names
                has_local = haskey(dmesh.topo.patch_id_map, pname) ||
                            haskey(dmesh.raw_mesh.patches, pname)
                has_glob = comm == MPI.COMM_NULL ? has_local :
                           MPI.Allreduce(has_local, |, comm)
                has_glob || throw(
                    ConfigError("Monitor \"$(m.name)\" references unknown mesh patch \"$pname\"."),
                )
            end
            pdata = _build_patch_data(
                dmesh, disc.geom, opp_map, m.name, m.patch_names, disc.ref.L_ref
            )
            bc_nd, bc_pdata = _match_bc_from_cfg(m.patch_names, disc, phys_bcs)
            resolved[k] = ResolvedSurfaceMonitor(m, pdata, m.field, bc_nd, bc_pdata)
        elseif m isa VolumeMonitorConfig
            resolved[k] = ResolvedVolumeMonitor(m, m.field)
        elseif m isa CompositeMonitorConfig
            op_indices = Int[topo_pos_by_name[op] for op in m.operands]
            resolved[k] = ResolvedCompositeMonitor(m, op_indices)
        else
            error("Unsupported monitor config type $(typeof(m)).")
        end
    end
    return resolved, topo_order
end
