"""
    PeriodicReduction

Global degree-of-freedom (DOF) contraction mapping induced by periodic interfaces.
Each matched `(master, slave)` vertex pair shares a single `dof_id`, ensuring Metis
co-locates periodic partners on the same MPI rank.
"""
struct PeriodicReduction
    n_raw::Int
    n_dofs::Int
    raw_to_master::Vector{Int}
    dof_id::Vector{Int}
    dof_to_raw::Vector{Int}
    raw_shift_id::Vector{Int}
    pitches::Vector{SVector{3, Float64}}
    periodic_patch_names::Set{String}
end

@inline function _find_root(parent::Vector{Int}, v::Int)::Int
    r = v
    while parent[r] != r
        parent[r] = parent[parent[r]]
        r = parent[r]
    end
    return r
end

"""
    build_periodic_reduction(
        mesh::RawMesh,
        mappings::AbstractVector{PeriodicMapping},
    ) -> PeriodicReduction

Contract periodic master/slave vertices into unique global DOF indices.
"""
function build_periodic_reduction(
        mesh::RawMesh,
        mappings::AbstractVector{PeriodicMapping}
)::PeriodicReduction
    nv = n_nodes(mesh)
    parent = collect(1:nv)
    raw_shift_id = zeros(Int, nv)
    pitches = Vector{SVector{3, Float64}}(undef, length(mappings))
    periodic_patch_names = Set{String}()

    for (k, mp) in enumerate(mappings)
        pitches[k] = mp.pitch
        for pname in mp.master_patches
            push!(periodic_patch_names, pname)
        end
        for pname in mp.slave_patches
            push!(periodic_patch_names, pname)
        end
        for idx in eachindex(mp.master_nodes)
            m = mp.master_nodes[idx]
            s = mp.slave_nodes[idx]
            raw_shift_id[s] == 0 || error(
                "Vertex $s appears as slave in multiple periodic interfaces (unsupported).",
            )
            raw_shift_id[s] = k
            rm = _find_root(parent, m)
            rs = _find_root(parent, s)
            if rm != rs
                parent[rs] = rm
            end
        end
    end

    root_to_dof = zeros(Int, nv)
    dof_to_raw = Int[]
    dof_id = Vector{Int}(undef, nv)
    raw_to_master = Vector{Int}(undef, nv)
    sizehint!(dof_to_raw, nv)

    for v in 1:nv
        r = _find_root(parent, v)
        raw_to_master[v] = r
        if root_to_dof[r] == 0
            push!(dof_to_raw, r)
            root_to_dof[r] = length(dof_to_raw)
        end
        dof_id[v] = root_to_dof[r]
    end

    return PeriodicReduction(
        nv,
        length(dof_to_raw),
        raw_to_master,
        dof_id,
        dof_to_raw,
        raw_shift_id,
        pitches,
        periodic_patch_names
    )
end

"""
    build_contracted_adjacency(mesh::RawMesh, red::PeriodicReduction) -> SparseMatrixCSC{Int, Int}

Build the symmetric `n_dofs × n_dofs` dual-edge graph on periodic-contracted DOFs.
"""
function build_contracted_adjacency(
        mesh::RawMesh,
        red::PeriodicReduction
)::SparseMatrixCSC{Int, Int}
    nc = n_cells(mesh)
    row_idx = Int[]
    col_idx = Int[]
    sizehint!(row_idx, 12 * nc)
    sizehint!(col_idx, 12 * nc)

    @inbounds for c in 1:nc
        cv = cell_vertices(mesh, c)
        nv_cell = length(cv)
        for a in 1:(nv_cell - 1)
            da = red.dof_id[cv[a]]
            for b in (a + 1):nv_cell
                db = red.dof_id[cv[b]]
                if da != db
                    push!(row_idx, da, db)
                    push!(col_idx, db, da)
                end
            end
        end
    end

    adj = sparse(row_idx, col_idx, ones(Int, length(row_idx)), red.n_dofs, red.n_dofs)
    fill!(adj.nzval, 1)
    return adj
end

"""
    partition_mesh(
        mesh::RawMesh,
        mappings::AbstractVector{PeriodicMapping},
        n_parts::Int,
    ) -> Tuple{PeriodicReduction, Vector{Int}}

Partition the periodic-contracted mesh graph into `n_parts` subdomains via `Metis.jl`.
Returns `(reduction, dof_part)` where `dof_part[d] ∈ 1:n_parts`.
"""
function partition_mesh(
        mesh::RawMesh,
        mappings::AbstractVector{PeriodicMapping},
        n_parts::Int
)::Tuple{PeriodicReduction, Vector{Int}}
    n_parts >= 1 || throw(ArgumentError("`n_parts` must be >= 1, got $n_parts."))
    red = build_periodic_reduction(mesh, mappings)
    if n_parts == 1
        return red, ones(Int, red.n_dofs)
    end
    adj = build_contracted_adjacency(mesh, red)
    part = Int.(Metis.partition(adj, n_parts))
    return red, part
end

"""
    partition_mesh(
        mesh::RawMesh,
        mappings::AbstractVector{PeriodicMapping},
        cfg::SimulationConfig,
    ) -> Tuple{PeriodicReduction, Vector{Int}}

Partition `mesh` using `cfg.solver.parallel.processes`.
"""
function partition_mesh(
        mesh::RawMesh,
        mappings::AbstractVector{PeriodicMapping},
        cfg::SimulationConfig
)::Tuple{PeriodicReduction, Vector{Int}}
    return partition_mesh(mesh, mappings, cfg.solver.parallel.processes)
end
