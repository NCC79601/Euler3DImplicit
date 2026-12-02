"""
    matrix_bandwidth(adj::SparseMatrixCSC) -> Int

Compute the maximum half-bandwidth `max(|i - j|)` of sparse matrix `adj`.
"""
function matrix_bandwidth(adj::SparseMatrixCSC)::Int
    bw = 0
    rows = rowvals(adj)
    @inbounds for j in 1:size(adj, 2)
        for idx in nzrange(adj, j)
            bw = max(bw, abs(rows[idx] - j))
        end
    end
    return bw
end

function _build_owned_adjacency(sub::PartitionSubmesh)::SparseMatrixCSC{Int, Int}
    n_owned = sub.n_owned
    row_idx = Int[]
    col_idx = Int[]
    nc = n_cells(sub.raw_mesh)
    sizehint!(row_idx, 12 * nc)
    sizehint!(col_idx, 12 * nc)

    @inbounds for c in 1:nc
        cv = cell_vertices(sub.raw_mesh, c)
        nv_cell = length(cv)
        for a in 1:(nv_cell - 1)
            va = cv[a]
            va <= n_owned || continue
            for b in (a + 1):nv_cell
                vb = cv[b]
                vb <= n_owned || continue
                if va != vb
                    push!(row_idx, va, vb)
                    push!(col_idx, vb, va)
                end
            end
        end
    end

    adj = sparse(row_idx, col_idx, ones(Int, length(row_idx)), n_owned, n_owned)
    fill!(adj.nzval, 1)
    return adj
end

"""
    reorder_local_rcmk(
        sub::PartitionSubmesh,
    ) -> Tuple{PartitionSubmesh, Vector{Int}, Vector{Int}}

Reorder owned vertices (`1:n_owned`) using Reverse Cuthill-McKee (`SymRCM.symrcm`) while
keeping all halo and periodic-ghost vertices fixed at `n_owned+1:n_local`.
Returns `(reordered_submesh, old2new, new2old)`.
"""
function reorder_local_rcmk(
        sub::PartitionSubmesh,
)::Tuple{PartitionSubmesh, Vector{Int}, Vector{Int}}
    n_owned = sub.n_owned
    n_local = sub.n_local

    new2old = collect(1:n_local)
    if n_owned > 1
        adj_owned = _build_owned_adjacency(sub)
        perm_owned = symrcm(adj_owned)
        @inbounds for new_i in 1:n_owned
            new2old[new_i] = perm_owned[new_i]
        end
    end

    old2new = Vector{Int}(undef, n_local)
    @inbounds for new_i in 1:n_local
        old2new[new2old[new_i]] = new_i
    end

    # Permute coordinates and metadata according to `new2old`.
    old_coords = sub.raw_mesh.coords
    new_coords = Matrix{Float64}(undef, 3, n_local)
    @inbounds for new_i in 1:n_local
        old_i = new2old[new_i]
        new_coords[1, new_i] = old_coords[1, old_i]
        new_coords[2, new_i] = old_coords[2, old_i]
        new_coords[3, new_i] = old_coords[3, old_i]
    end

    new_dofs = sub.local_to_global_dof[new2old]
    new_shifts = sub.local_shift_ids[new2old]

    new_cell_nodes = Int[old2new[v] for v in sub.raw_mesh.cell_nodes]
    new_patches = Dict{String, BoundaryPatch}()
    for (pname, p) in sub.raw_mesh.patches
        new_fnodes = Int[old2new[v] for v in p.face_nodes]
        new_patches[pname] = BoundaryPatch(
            p.name,
            copy(p.face_types),
            new_fnodes,
            copy(p.face_offsets)
        )
    end

    new_raw = RawMesh{Float64}(
        new_coords,
        copy(sub.raw_mesh.cell_types),
        new_cell_nodes,
        copy(sub.raw_mesh.cell_offsets),
        new_patches
    )

    plan = sub.halo_plan
    new_plan = HaloPlan(
        plan.n_owned,
        plan.n_local,
        copy(plan.pitches),
        Int[old2new[i] for i in plan.local_src_indices],
        Int[old2new[i] for i in plan.local_dst_indices],
        copy(plan.local_shift_ids),
        copy(plan.send_ranks),
        [Int[old2new[i] for i in v] for v in plan.send_indices],
        copy(plan.recv_ranks),
        [Int[old2new[i] for i in v] for v in plan.recv_indices],
        [copy(v) for v in plan.recv_shift_ids]
    )

    new_sub = PartitionSubmesh(
        sub.rank,
        sub.n_ranks,
        n_owned,
        n_local,
        new_dofs,
        new_shifts,
        new_raw,
        new_plan
    )
    return new_sub, old2new, new2old
end
