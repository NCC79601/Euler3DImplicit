"""
    HaloPlan

Symmetric halo & periodic-ghost communication plan for a single MPI rank.
Owned DOFs occupy indices `1:n_owned`; cross-rank halo and periodic-ghost nodes
occupy `n_owned+1:n_local`. The same plan supports forward scatter (`halo_exchange!`)
and transpose reverse-mode adjoint accumulation (`halo_accumulate!`).
Fields `pitches`, `local_shift_ids`, and `recv_shift_ids` preserve periodic-pair shift
metadata for geometry reconstruction and future rotational-periodicity vector transforms.
"""
struct HaloPlan
    n_owned::Int
    n_local::Int
    pitches::Vector{SVector{3, Float64}}
    local_src_indices::Vector{Int}
    local_dst_indices::Vector{Int}
    local_shift_ids::Vector{Int}
    send_ranks::Vector{Int}
    send_indices::Vector{Vector{Int}}
    recv_ranks::Vector{Int}
    recv_indices::Vector{Vector{Int}}
    recv_shift_ids::Vector{Vector{Int}}
    send_bufs::Vector{Vector{Float64}}
    recv_bufs::Vector{Vector{Float64}}
end

function HaloPlan(
        n_owned::Int,
        n_local::Int,
        pitches::Vector{SVector{3, Float64}},
        local_src_indices::Vector{Int},
        local_dst_indices::Vector{Int},
        local_shift_ids::Vector{Int},
        send_ranks::Vector{Int},
        send_indices::Vector{Vector{Int}},
        recv_ranks::Vector{Int},
        recv_indices::Vector{Vector{Int}},
        recv_shift_ids::Vector{Vector{Int}}
)
    return HaloPlan(
        n_owned,
        n_local,
        pitches,
        local_src_indices,
        local_dst_indices,
        local_shift_ids,
        send_ranks,
        send_indices,
        recv_ranks,
        recv_indices,
        recv_shift_ids,
        [Float64[] for _ in eachindex(send_ranks)],
        [Float64[] for _ in eachindex(recv_ranks)]
    )
end

function Base.show(io::IO, plan::HaloPlan)
    n_send_nodes = sum(length, plan.send_indices; init = 0)
    n_recv_nodes = sum(length, plan.recv_indices; init = 0)
    print(
        io,
        "HaloPlan(owned=",
        plan.n_owned,
        ", local=",
        plan.n_local,
        ", local_periodic=",
        length(plan.local_src_indices),
        ", send=",
        n_send_nodes,
        " to ",
        length(plan.send_ranks),
        " rank(s), recv=",
        n_recv_nodes,
        " from ",
        length(plan.recv_ranks),
        " rank(s))"
    )
end

"""
    PartitionSubmesh

Rank-local mesh partition containing owned vertices (`1:n_owned`), element-based
1-ring + periodic ghost halo vertices (`n_owned+1:n_local`), local cells, physical
non-periodic boundary patches, and its `HaloPlan`.
"""
struct PartitionSubmesh
    rank::Int
    n_ranks::Int
    n_owned::Int
    n_local::Int
    local_to_global_dof::Vector{Int}
    local_shift_ids::Vector{Int}
    raw_mesh::RawMesh{Float64}
    halo_plan::HaloPlan
end

function _register_local_node!(
        key_to_local::Dict{Tuple{Int, Int}, Int},
        local_dofs::Vector{Int},
        local_shifts::Vector{Int},
        local_coords::Vector{SVector{3, Float64}},
        dof::Int,
        shift_key::Int,
        coord::SVector{3, Float64}
)::Int
    key = (dof, shift_key)
    idx = get(key_to_local, key, 0)
    if idx != 0
        return idx
    end
    push!(local_dofs, dof)
    push!(local_shifts, shift_key)
    push!(local_coords, coord)
    idx = length(local_dofs)
    key_to_local[key] = idx
    return idx
end

function _map_vertex_for_shift(
        mesh::RawMesh,
        red::PeriodicReduction,
        raw_v::Int,
        shift_key::Int
)::Tuple{Int, Int, SVector{3, Float64}}
    if shift_key == 0
        dof = red.dof_id[raw_v]
        return dof, red.raw_shift_id[raw_v], node_coord(mesh, raw_v)
    end
    k = -shift_key
    if red.raw_shift_id[raw_v] == k
        master_raw = red.raw_to_master[raw_v]
        return red.dof_id[raw_v], 0, node_coord(mesh, master_raw)
    else
        dof = red.dof_id[raw_v]
        return dof, -k, node_coord(mesh, raw_v) - red.pitches[k]
    end
end

function _collect_active_shifts(
        verts,
        red::PeriodicReduction,
        dof_part::Vector{Int},
        p::Int
)::Vector{Int}
    # Check shift_key = 0 (unshifted) and shift_key = -k (periodic mirror of slave side).
    active_shifts = Int[]
    for v in verts
        sh = red.raw_shift_id[v]
        if dof_part[red.dof_id[v]] == p
            cand = sh == 0 ? 0 : -sh
            if !(cand in active_shifts)
                push!(active_shifts, cand)
            end
        end
    end
    return active_shifts
end

function _append_shifted_entity!(
        types::Vector{UInt8},
        nodes::Vector{Int},
        offsets::Vector{Int},
        etype::UInt8,
        verts,
        s_key::Int,
        mesh::RawMesh,
        red::PeriodicReduction,
        key_to_local::Dict{Tuple{Int, Int}, Int},
        local_dofs::Vector{Int},
        local_shifts::Vector{Int},
        local_coords::Vector{SVector{3, Float64}}
)
    push!(types, etype)
    for v in verts
        dof, node_sh, x = _map_vertex_for_shift(mesh, red, v, s_key)
        loc = _register_local_node!(
            key_to_local, local_dofs, local_shifts, local_coords, dof, node_sh, x
        )
        push!(nodes, loc)
    end
    push!(offsets, length(nodes) + 1)
    return nothing
end

function _collect_local_cells_and_patches(
        mesh::RawMesh,
        red::PeriodicReduction,
        dof_part::Vector{Int},
        p::Int,
        key_to_local::Dict{Tuple{Int, Int}, Int},
        local_dofs::Vector{Int},
        local_shifts::Vector{Int},
        local_coords::Vector{SVector{3, Float64}}
)
    cell_types = UInt8[]
    cell_nodes = Int[]
    cell_offsets = Int[1]
    seen_cells = Set{Tuple{Int, Int}}()

    for c in 1:n_cells(mesh)
        cv = cell_vertices(mesh, c)
        for s_key in _collect_active_shifts(cv, red, dof_part, p)
            (c, s_key) in seen_cells && continue
            push!(seen_cells, (c, s_key))
            _append_shifted_entity!(
                cell_types,
                cell_nodes,
                cell_offsets,
                mesh.cell_types[c],
                cv,
                s_key,
                mesh,
                red,
                key_to_local,
                local_dofs,
                local_shifts,
                local_coords
            )
        end
    end

    patches = Dict{String, BoundaryPatch}()
    for (pname, patch) in mesh.patches
        pname in red.periodic_patch_names && continue
        ftypes = UInt8[]
        fnodes = Int[]
        foffsets = Int[1]
        for f in 1:n_faces(patch)
            fv = patch_face_vertices(patch, f)
            for s_key in _collect_active_shifts(fv, red, dof_part, p)
                _append_shifted_entity!(
                    ftypes,
                    fnodes,
                    foffsets,
                    patch.face_types[f],
                    fv,
                    s_key,
                    mesh,
                    red,
                    key_to_local,
                    local_dofs,
                    local_shifts,
                    local_coords
                )
            end
        end
        if !isempty(ftypes)
            patches[pname] = BoundaryPatch(pname, ftypes, fnodes, foffsets)
        end
    end

    return cell_types, cell_nodes, cell_offsets, patches
end

function _sort_halo_tail!(
        n_owned::Int,
        local_dofs::Vector{Int},
        local_shifts::Vector{Int},
        local_coords::Vector{SVector{3, Float64}},
        cell_nodes::Vector{Int},
        patches::Dict{String, BoundaryPatch},
        dof_part::Vector{Int}
)
    n_local = length(local_dofs)
    n_halo = n_local - n_owned
    if n_halo <= 1
        return nothing
    end
    halo_perm = sortperm(
        (n_owned + 1):n_local;
        by = idx -> (dof_part[local_dofs[idx]], local_dofs[idx], local_shifts[idx])
    )
    old2new = collect(1:n_local)
    for (k, h_rel) in enumerate(halo_perm)
        old2new[n_owned + h_rel] = n_owned + k
    end

    new_dofs = copy(local_dofs)
    new_shifts = copy(local_shifts)
    new_coords = copy(local_coords)
    @inbounds for old_i in (n_owned + 1):n_local
        ni = old2new[old_i]
        new_dofs[ni] = local_dofs[old_i]
        new_shifts[ni] = local_shifts[old_i]
        new_coords[ni] = local_coords[old_i]
    end
    copyto!(local_dofs, new_dofs)
    copyto!(local_shifts, new_shifts)
    copyto!(local_coords, new_coords)

    @inbounds for i in eachindex(cell_nodes)
        cell_nodes[i] = old2new[cell_nodes[i]]
    end
    for patch in values(patches)
        @inbounds for i in eachindex(patch.face_nodes)
            patch.face_nodes[i] = old2new[patch.face_nodes[i]]
        end
    end
    return nothing
end

"""
    extract_partition_submeshes(
        mesh::RawMesh,
        red::PeriodicReduction,
        dof_part::Vector{Int},
        n_parts::Int,
    ) -> Vector{PartitionSubmesh}

Build element-based 1-ring + periodic-ghost `PartitionSubmesh` objects and symmetric
`HaloPlan`s for all `n_parts` ranks (`1:n_parts`).
"""
function extract_partition_submeshes(
        mesh::RawMesh,
        red::PeriodicReduction,
        dof_part::Vector{Int},
        n_parts::Int
)::Vector{PartitionSubmesh}
    owned_dof_to_local = Vector{Dict{Int, Int}}(undef, n_parts)
    sub_data = Vector{Tuple{Int, Int, Vector{Int}, Vector{Int}, RawMesh{Float64}}}(
        undef,
        n_parts
    )

    for p in 1:n_parts
        key_to_local = Dict{Tuple{Int, Int}, Int}()
        local_dofs = Int[]
        local_shifts = Int[]
        local_coords = SVector{3, Float64}[]
        d2l = Dict{Int, Int}()

        # Register all owned DOFs first in indices 1:n_owned.
        for d in 1:red.n_dofs
            if dof_part[d] == p
                raw_v = red.dof_to_raw[d]
                loc = _register_local_node!(
                    key_to_local,
                    local_dofs,
                    local_shifts,
                    local_coords,
                    d,
                    0,
                    node_coord(mesh, raw_v)
                )
                d2l[d] = loc
            end
        end
        n_owned = length(local_dofs)
        owned_dof_to_local[p] = d2l

        ctypes, cnodes, coffsets, patches = _collect_local_cells_and_patches(
            mesh,
            red,
            dof_part,
            p,
            key_to_local,
            local_dofs,
            local_shifts,
            local_coords
        )
        _sort_halo_tail!(
            n_owned,
            local_dofs,
            local_shifts,
            local_coords,
            cnodes,
            patches,
            dof_part
        )

        n_local = length(local_dofs)
        coords_mat = Matrix{Float64}(undef, 3, n_local)
        @inbounds for i in 1:n_local
            x = local_coords[i]
            coords_mat[1, i] = x[1]
            coords_mat[2, i] = x[2]
            coords_mat[3, i] = x[3]
        end
        raw_sub = RawMesh{Float64}(coords_mat, ctypes, cnodes, coffsets, patches)
        sub_data[p] = (n_owned, n_local, local_dofs, local_shifts, raw_sub)
    end

    # Construct symmetric send/recv tables across all partition pairs.
    send_tables = [Dict{Int, Vector{Int}}() for _ in 1:n_parts]
    recv_tables = [Dict{Int, Tuple{Vector{Int}, Vector{Int}}}() for _ in 1:n_parts]
    local_ghosts = [Tuple{Vector{Int}, Vector{Int}, Vector{Int}}((Int[], Int[], Int[]))
                    for _ in 1:n_parts]

    for p in 1:n_parts
        n_owned, n_local, local_dofs, local_shifts, _ = sub_data[p]
        for h in (n_owned + 1):n_local
            d = local_dofs[h]
            sh = local_shifts[h]
            owner = dof_part[d]
            src_idx = owned_dof_to_local[owner][d]
            if owner == p
                srcs, dsts, shs = local_ghosts[p]
                push!(srcs, src_idx)
                push!(dsts, h)
                push!(shs, sh)
            else
                owner_rank = owner - 1
                recv_rank = p - 1
                r_entry = get!(recv_tables[p], owner_rank) do
                    (Int[], Int[])
                end
                push!(r_entry[1], h)
                push!(r_entry[2], sh)

                s_entry = get!(send_tables[owner], recv_rank) do
                    Int[]
                end
                push!(s_entry, src_idx)
            end
        end
    end

    submeshes = Vector{PartitionSubmesh}(undef, n_parts)
    for p in 1:n_parts
        n_owned, n_local, local_dofs, local_shifts, raw_sub = sub_data[p]
        l_src, l_dst, l_sh = local_ghosts[p]
        s_ranks = sort!(collect(keys(send_tables[p])))
        s_indices = [send_tables[p][r] for r in s_ranks]
        r_ranks = sort!(collect(keys(recv_tables[p])))
        r_indices = [recv_tables[p][r][1] for r in r_ranks]
        r_shifts = [recv_tables[p][r][2] for r in r_ranks]

        plan = HaloPlan(
            n_owned,
            n_local,
            copy(red.pitches),
            l_src,
            l_dst,
            l_sh,
            s_ranks,
            s_indices,
            r_ranks,
            r_indices,
            r_shifts
        )
        submeshes[p] = PartitionSubmesh(
            p - 1,
            n_parts,
            n_owned,
            n_local,
            local_dofs,
            local_shifts,
            raw_sub,
            plan
        )
    end
    return submeshes
end
