"""
    DistributedMesh{T<:AbstractFloat}

Rank-local distributed mesh ready for finite-volume assembly and JFNK iteration.
Owned DOFs reside in `1:n_owned`; halo and periodic ghosts reside in `n_owned+1:n_local`.
Active dual edges (having at least one owned endpoint) occupy `1:n_active_edges`.
"""
struct DistributedMesh{T <: AbstractFloat}
    rank::Int
    n_ranks::Int
    n_global_dofs::Int
    n_owned::Int
    n_local::Int
    n_active_edges::Int
    local_to_global_dof::Vector{Int}
    local_shift_ids::Vector{Int}
    old2new::Vector{Int}
    new2old::Vector{Int}
    raw_mesh::RawMesh{T}
    topo::DualTopology
    geom::DualGeometry{T}
    halo_plan::HaloPlan
end

function Base.show(io::IO, dmesh::DistributedMesh{T}) where {T}
    print(
        io,
        "DistributedMesh{",
        T,
        "}(rank=",
        dmesh.rank,
        "/",
        dmesh.n_ranks,
        ", owned=",
        dmesh.n_owned,
        ", local=",
        dmesh.n_local,
        ", global_dofs=",
        dmesh.n_global_dofs,
        ", active_edges=",
        dmesh.n_active_edges,
        ")"
    )
end

function _reorder_active_edges_first(
        topo::DualTopology,
        geom::DualGeometry{T},
        n_owned::Int
) where {T}
    n_e = n_edges(topo)
    active_perm = Int[]
    inactive_perm = Int[]
    sizehint!(active_perm, n_e)
    sizehint!(inactive_perm, n_e)

    @inbounds for e in 1:n_e
        if topo.edge_i[e] <= n_owned || topo.edge_j[e] <= n_owned
            push!(active_perm, e)
        else
            push!(inactive_perm, e)
        end
    end

    n_active = length(active_perm)
    perm = vcat(active_perm, inactive_perm)

    new_ei = topo.edge_i[perm]
    new_ej = topo.edge_j[perm]
    new_normals = geom.edge_normals[:, perm]
    offsets, edge_indices, neighbors = _build_node_adjacency(topo.n_nodes, new_ei, new_ej)

    new_topo = DualTopology(
        topo.n_nodes,
        new_ei,
        new_ej,
        offsets,
        edge_indices,
        neighbors,
        topo.patch_names,
        topo.patch_id_map,
        topo.patch_nodes
    )
    new_geom = DualGeometry{T}(geom.coords, geom.volumes, new_normals, geom.patch_normals)
    return n_active, new_topo, new_geom
end

"""
    build_local_distributed_mesh(
        sub::PartitionSubmesh,
        n_global_dofs::Int,
    ) -> DistributedMesh{Float64}

Apply local RCMK reordering (`SymRCM`) and build `DualTopology` and `DualGeometry`
on a single `PartitionSubmesh`.
"""
function build_local_distributed_mesh(
        sub::PartitionSubmesh,
        n_global_dofs::Int
)::DistributedMesh{Float64}
    reordered, old2new, new2old = reorder_local_rcmk(sub)
    topo, geom = compute_median_dual(reordered.raw_mesh)
    n_active, topo_act, geom_act = _reorder_active_edges_first(topo, geom, reordered.n_owned)

    return DistributedMesh{Float64}(
        reordered.rank,
        reordered.n_ranks,
        n_global_dofs,
        reordered.n_owned,
        reordered.n_local,
        n_active,
        reordered.local_to_global_dof,
        reordered.local_shift_ids,
        old2new,
        new2old,
        reordered.raw_mesh,
        topo_act,
        geom_act,
        reordered.halo_plan
    )
end

"""
    distribute_mesh(cfg::SimulationConfig, comm::MPI.Comm=MPI.COMM_NULL) -> DistributedMesh{Float64}

Read the global mesh on rank 0, partition via `Metis.jl` with periodic vertex contraction,
scatter element-based 1-ring + periodic-ghost submeshes to all MPI ranks, apply local
RCMK reordering, and construct rank-local median-dual geometry.
"""
function distribute_mesh(
        cfg::SimulationConfig, comm::MPI.Comm = MPI.COMM_NULL
)::DistributedMesh{Float64}
    if comm == MPI.COMM_NULL
        raw_global = read_mesh(cfg)
        mappings = match_periodic_interfaces(raw_global, cfg)
        red, dof_part = partition_mesh(raw_global, mappings, 1)
        subs = extract_partition_submeshes(raw_global, red, dof_part, 1)
        return build_local_distributed_mesh(subs[1], red.n_dofs)
    end

    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    local sub::PartitionSubmesh
    n_global_dofs = 0

    if rank == 0
        raw_global = read_mesh(cfg)
        mappings = match_periodic_interfaces(raw_global, cfg)
        red, dof_part = partition_mesh(raw_global, mappings, n_ranks)
        n_global_dofs = red.n_dofs
        subs = extract_partition_submeshes(raw_global, red, dof_part, n_ranks)

        n_global_dofs = MPI.bcast(n_global_dofs, 0, comm)
        sub = subs[1]
        for r in 1:(n_ranks - 1)
            MPI.send(subs[r + 1], comm; dest = r, tag = 200)
        end
    else
        n_global_dofs = MPI.bcast(0, 0, comm)
        sub = MPI.recv(comm; source = 0, tag = 200)
    end

    return build_local_distributed_mesh(sub, n_global_dofs)
end

"""
    gather_owned_field(
        local_field::AbstractMatrix{T},
        dmesh::DistributedMesh,
        comm::MPI.Comm,
    ) -> Union{Matrix{T}, Nothing} where {T}

Gather owned DOF columns (`1:dmesh.n_owned`) from all MPI ranks to rank 0 and assemble
a global `n_comp × n_global_dofs` matrix. Returns `nothing` on non-root ranks.
"""
function gather_owned_field(
        local_field::AbstractMatrix{T},
        dmesh::DistributedMesh,
        comm::MPI.Comm
) where {T}
    n_comp = size(local_field, 1)
    size(local_field, 2) >= dmesh.n_owned || throw(
        DimensionMismatch(
        "Expected at least $(dmesh.n_owned) columns in `local_field`, got $(size(local_field, 2)).",
    ),
    )

    owned_dofs = dmesh.local_to_global_dof[1:(dmesh.n_owned)]
    owned_vals = Matrix{T}(local_field[:, 1:(dmesh.n_owned)])

    if comm == MPI.COMM_NULL
        global_field = Matrix{T}(undef, n_comp, dmesh.n_global_dofs)
        @inbounds for (k, gdof) in enumerate(owned_dofs)
            for c in 1:n_comp
                global_field[c, gdof] = owned_vals[c, k]
            end
        end
        return global_field
    end

    rank = MPI.Comm_rank(comm)
    n_ranks = MPI.Comm_size(comm)

    if rank == 0
        global_field = Matrix{T}(undef, n_comp, dmesh.n_global_dofs)
        @inbounds for (k, gdof) in enumerate(owned_dofs)
            for c in 1:n_comp
                global_field[c, gdof] = owned_vals[c, k]
            end
        end
        for r in 1:(n_ranks - 1)
            r_dofs = MPI.recv(comm; source = r, tag = 210)::Vector{Int}
            r_vals = MPI.recv(comm; source = r, tag = 211)::Matrix{T}
            @inbounds for (k, gdof) in enumerate(r_dofs)
                for c in 1:n_comp
                    global_field[c, gdof] = r_vals[c, k]
                end
            end
        end
        return global_field
    else
        MPI.send(owned_dofs, comm; dest = 0, tag = 210)
        MPI.send(owned_vals, comm; dest = 0, tag = 211)
        return nothing
    end
end
