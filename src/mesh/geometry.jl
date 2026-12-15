"""
    DualTopology

Integer-only median-dual graph and boundary-patch incidence topology.
Kept strictly separate from `DualGeometry` so automatic differentiation tools
(e.g., `Enzyme.jl`) never trace integer topology arrays during shape adjoints.
"""
struct DualTopology
    n_nodes::Int
    edge_i::Vector{Int}
    edge_j::Vector{Int}
    node_edge_offsets::Vector{Int}
    node_edge_indices::Vector{Int}
    node_neighbors::Vector{Int}
    patch_names::Vector{String}
    patch_id_map::Dict{String, Int}
    patch_nodes::Vector{Vector{Int}}
end

"""
    DualGeometry{T<:AbstractFloat}

Pure floating-point median-dual geometric quantities corresponding to `DualTopology`.
All fields are plain dense numeric arrays friendly to `Enzyme` `Duplicated` shadows.
"""
struct DualGeometry{T <: AbstractFloat}
    coords::Matrix{T}
    volumes::Vector{T}
    edge_normals::Matrix{T}
    patch_normals::Vector{Matrix{T}}
end

"""
    n_edges(topo::DualTopology) -> Int

Return the number of unique undirected internal dual edges.
"""
@inline n_edges(topo::DualTopology)::Int = length(topo.edge_i)

@inline function _sorted_tri_key(a::Int, b::Int, c::Int)::NTuple{3, Int}
    a, b = a <= b ? (a, b) : (b, a)
    b, c = b <= c ? (b, c) : (c, b)
    a, b = a <= b ? (a, b) : (b, a)
    return (a, b, c)
end

@inline function _oriented_tri_area(
        mesh::RawMesh{T},
        a::Int,
        b::Int,
        c::Int,
        opp_map::Dict{NTuple{3, Int}, Int},
        pname::AbstractString
)::SVector{3, T} where {T}
    d = opp_map[_sorted_tri_key(a, b, c)]
    d != 0 ||
        error("Boundary face ($a, $b, $c) on patch \"$pname\" has no adjacent tet.")
    xa = node_coord(mesh, a)
    xb = node_coord(mesh, b)
    xc = node_coord(mesh, c)
    xd = node_coord(mesh, d)
    xf = (xa + xb + xc) / T(3)
    af = T(0.5) * cross(xb - xa, xc - xa)
    return dot(af, xf - xd) < zero(T) ? -af : af
end

@inline function _edge_key(a::Int, b::Int)::Tuple{Int, Int}
    return a < b ? (a, b) : (b, a)
end

@inline function _tet_dual_facet_contribution(
        xa::SVector{3, T},
        xb::SVector{3, T},
        xc::SVector{3, T},
        xd::SVector{3, T},
        xe::SVector{3, T}
)::SVector{3, T} where {T}
    # For an even permutation (a, b, c, d) of a positively oriented tet,
    # both sub-triangles (x_ab, x_abc, x_e) and (x_ab, x_e, x_abd) point from a to b.
    xab = T(0.5) * (xa + xb)
    xabc = (xa + xb + xc) / T(3)
    xabd = (xa + xb + xd) / T(3)
    return T(0.5) * (cross(xabc - xab, xe - xab) + cross(xe - xab, xabd - xab))
end

function _build_node_adjacency(
        n_nodes::Int,
        edge_i::Vector{Int},
        edge_j::Vector{Int}
)::Tuple{Vector{Int}, Vector{Int}, Vector{Int}}
    deg = zeros(Int, n_nodes)
    n_e = length(edge_i)
    @inbounds for e in 1:n_e
        deg[edge_i[e]] += 1
        deg[edge_j[e]] += 1
    end

    offsets = Vector{Int}(undef, n_nodes + 1)
    offsets[1] = 1
    @inbounds for i in 1:n_nodes
        offsets[i + 1] = offsets[i] + deg[i]
    end

    total_entries = offsets[end] - 1
    edge_indices = Vector{Int}(undef, total_entries)
    neighbors = Vector{Int}(undef, total_entries)
    cursor = copy(offsets)

    @inbounds for e in 1:n_e
        i = edge_i[e]
        j = edge_j[e]
        pos_i = cursor[i]
        edge_indices[pos_i] = e
        neighbors[pos_i] = j
        cursor[i] = pos_i + 1

        pos_j = cursor[j]
        edge_indices[pos_j] = e
        neighbors[pos_j] = i
        cursor[j] = pos_j + 1
    end

    return offsets, edge_indices, neighbors
end

function _build_boundary_face_opposite_map(mesh::RawMesh)::Dict{NTuple{3, Int}, Int}
    needed_faces = Dict{NTuple{3, Int}, Int}()
    for patch in values(mesh.patches)
        for f in 1:n_faces(patch)
            patch.face_types[f] == CGNS_TRI_3 || error(
                "Only CGNS_TRI_3 boundary faces are supported in median-dual builder.",
            )
            fv = patch_face_vertices(patch, f)
            needed_faces[_sorted_tri_key(fv[1], fv[2], fv[3])] = 0
        end
    end

    @inbounds for c in 1:n_cells(mesh)
        cv = cell_vertices(mesh, c)
        v1, v2, v3, v4 = cv[1], cv[2], cv[3], cv[4]
        for (a, b, c3, opp) in (
            (v1, v2, v3, v4),
            (v1, v2, v4, v3),
            (v1, v3, v4, v2),
            (v2, v3, v4, v1)
        )
            k = _sorted_tri_key(a, b, c3)
            if haskey(needed_faces, k)
                needed_faces[k] = opp
            end
        end
    end

    return needed_faces
end

"""
    compute_median_dual(mesh::RawMesh{T}) -> Tuple{DualTopology, DualGeometry{T}}

Construct the tetrahedral median-dual graph (`DualTopology`) and compute nodal control
volumes, internal dual edge face vectors `S_{ij}`, and outward boundary patch area
vectors `S_b` (`DualGeometry`).
"""
function compute_median_dual(mesh::RawMesh{T}) where {T <: AbstractFloat}
    nv = n_nodes(mesh)
    nc = n_cells(mesh)
    all(==(CGNS_TETRA_4), mesh.cell_types) ||
        error("Median-dual geometry builder currently supports pure TETRA_4 meshes only.")

    volumes = zeros(T, nv)
    edge_dict = Dict{Tuple{Int, Int}, Int}()
    sizehint!(edge_dict, 7 * nv)
    edge_i = Int[]
    edge_j = Int[]
    edge_normals_list = SVector{3, T}[]
    sizehint!(edge_i, 7 * nv)
    sizehint!(edge_j, 7 * nv)
    sizehint!(edge_normals_list, 7 * nv)

    for c in 1:nc
        cv = cell_vertices(mesh, c)
        v1, v2, v3, v4 = cv[1], cv[2], cv[3], cv[4]
        x1 = node_coord(mesh, v1)
        x2 = node_coord(mesh, v2)
        x3 = node_coord(mesh, v3)
        x4 = node_coord(mesh, v4)

        vol = dot(x2 - x1, cross(x3 - x1, x4 - x1)) / T(6)
        if vol < zero(T)
            # Swap v3 and v4 to restore positive tet orientation.
            v3, v4 = v4, v3
            x3, x4 = x4, x3
            vol = -vol
        end
        vol > zero(T) || error("Degenerate tetrahedron $c with non-positive volume $vol.")

        vol_quarter = T(0.25) * vol
        volumes[v1] += vol_quarter
        volumes[v2] += vol_quarter
        volumes[v3] += vol_quarter
        volumes[v4] += vol_quarter

        xe = T(0.25) * (x1 + x2 + x3 + x4)

        # Six even permutations of (v1, v2, v3, v4), one per undirected edge.
        for (a, b, c3, d4, xa, xb, xc, xd) in (
            (v1, v2, v3, v4, x1, x2, x3, x4),
            (v1, v3, v4, v2, x1, x3, x4, x2),
            (v1, v4, v2, v3, x1, x4, x2, x3),
            (v2, v3, v1, v4, x2, x3, x1, x4),
            (v2, v4, v3, v1, x2, x4, x3, x1),
            (v3, v4, v1, v2, x3, x4, x1, x2)
        )
            s_ab = _tet_dual_facet_contribution(xa, xb, xc, xd, xe)
            key = _edge_key(a, b)
            signed_s = a < b ? s_ab : -s_ab
            eidx = get(edge_dict, key, 0)
            if eidx == 0
                push!(edge_i, key[1])
                push!(edge_j, key[2])
                push!(edge_normals_list, signed_s)
                edge_dict[key] = length(edge_i)
            else
                edge_normals_list[eidx] += signed_s
            end
        end
    end

    n_e = length(edge_i)
    edge_normals = Matrix{T}(undef, 3, n_e)
    @inbounds for e in 1:n_e
        s = edge_normals_list[e]
        edge_normals[1, e] = s[1]
        edge_normals[2, e] = s[2]
        edge_normals[3, e] = s[3]
    end

    offsets, node_edge_indices, node_neighbors = _build_node_adjacency(nv, edge_i, edge_j)

    # Assemble outward boundary area vectors per patch and per patch vertex.
    opp_map = _build_boundary_face_opposite_map(mesh)
    patch_names = sort!(collect(keys(mesh.patches)))
    patch_id_map = Dict{String, Int}(pname => pid
    for (pid, pname) in enumerate(patch_names))
    patch_nodes = Vector{Vector{Int}}(undef, length(patch_names))
    patch_normals = Vector{Matrix{T}}(undef, length(patch_names))

    for (pid, pname) in enumerate(patch_names)
        patch = mesh.patches[pname]
        pverts = patch_unique_vertices(mesh, [pname])
        patch_nodes[pid] = pverts
        local_idx = Dict{Int, Int}(v => k for (k, v) in enumerate(pverts))
        pnorm = zeros(T, 3, length(pverts))

        for f in 1:n_faces(patch)
            fv = patch_face_vertices(patch, f)
            a, b, c3 = fv[1], fv[2], fv[3]
            af_third = _oriented_tri_area(mesh, a, b, c3, opp_map, pname) / T(3)
            for v in (a, b, c3)
                k = local_idx[v]
                pnorm[1, k] += af_third[1]
                pnorm[2, k] += af_third[2]
                pnorm[3, k] += af_third[3]
            end
        end
        patch_normals[pid] = pnorm
    end

    topo = DualTopology(
        nv,
        edge_i,
        edge_j,
        offsets,
        node_edge_indices,
        node_neighbors,
        patch_names,
        patch_id_map,
        patch_nodes
    )
    geom = DualGeometry{T}(copy(mesh.coords), volumes, edge_normals, patch_normals)
    return topo, geom
end

"""
    compute_gcl_residuals(topo::DualTopology, geom::DualGeometry{T}) -> Matrix{T}

Compute the closed control-volume geometric conservation residual
`∑ S_{ij} + ∑ S_{b,i}` (`3 × n_nodes`) for every vertex `i`.
"""
function compute_gcl_residuals(topo::DualTopology, geom::DualGeometry{T})::Matrix{T} where {T}
    res = zeros(T, 3, topo.n_nodes)
    n_e = n_edges(topo)
    @inbounds for e in 1:n_e
        i = topo.edge_i[e]
        j = topo.edge_j[e]
        sx = geom.edge_normals[1, e]
        sy = geom.edge_normals[2, e]
        sz = geom.edge_normals[3, e]
        res[1, i] += sx
        res[2, i] += sy
        res[3, i] += sz
        res[1, j] -= sx
        res[2, j] -= sy
        res[3, j] -= sz
    end
    @inbounds for pid in eachindex(topo.patch_nodes)
        pverts = topo.patch_nodes[pid]
        pnorm = geom.patch_normals[pid]
        for (k, v) in enumerate(pverts)
            res[1, v] += pnorm[1, k]
            res[2, v] += pnorm[2, k]
            res[3, v] += pnorm[3, k]
        end
    end
    return res
end
