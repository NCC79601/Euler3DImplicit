"""
    PatchFaceDiff

Fixed integer orientation metadata for one boundary triangle contributing to
`DualGeometry.patch_normals`.
"""
struct PatchFaceDiff
    a::Int
    b::Int
    c::Int
    ka::Int
    kb::Int
    kc::Int
    sign::Int8
end

"""
    PatchDataDiff

Fixed integer mappings updating one `BoundaryPatchData` (`owned_normals` from
`DualGeometry.patch_normals` and `face_areas` from mesh triangle vertices).
"""
struct PatchDataDiff
    node_pid::Vector{Int}
    node_kp::Vector{Int}
    node_kbc::Vector{Int}
    face_signs::Vector{Int8}
end

"""
    GeometryDiffTopology

Pure integer/Int8 topological metadata precomputed once for reverse- and forward-mode
differentiation of median-dual geometry, boundary patches, and WLSQ gradient weights
with respect to volumetric mesh coordinates `X`.
"""
struct GeometryDiffTopology
    tet_v1::Vector{Int}
    tet_v2::Vector{Int}
    tet_v3::Vector{Int}
    tet_v4::Vector{Int}
    tet_edge_idx::Matrix{Int}
    tet_edge_sign::Matrix{Int8}
    patch_faces::Vector{Vector{PatchFaceDiff}}
    bc_diffs::Vector{PatchDataDiff}
    mon_diffs::Vector{Union{Nothing, PatchDataDiff}}
    max_deg::Int
end

function _build_patch_data_diff(
        topo::DualTopology,
        raw::RawMesh,
        pdata::BoundaryPatchData,
        patch_names::Vector{String},
        opp_map::Dict{NTuple{3, Int}, Int}
)::PatchDataDiff
    node_pid = Int[]
    node_kp = Int[]
    node_kbc = Int[]
    owned_lookup = Dict{Int, Int}(v => k for (k, v) in enumerate(pdata.owned_nodes))

    for pname in patch_names
        haskey(topo.patch_id_map, pname) || continue
        pid = topo.patch_id_map[pname]
        pverts = topo.patch_nodes[pid]
        for (kp, v) in enumerate(pverts)
            k_bc = get(owned_lookup, v, 0)
            k_bc == 0 && continue
            push!(node_pid, pid)
            push!(node_kp, kp)
            push!(node_kbc, k_bc)
        end
    end

    n_f = length(pdata.face_v1)
    face_signs = Vector{Int8}(undef, n_f)
    @inbounds for f in 1:n_f
        a, b, c = pdata.face_v1[f], pdata.face_v2[f], pdata.face_v3[f]
        d = opp_map[_sorted_tri_key(a, b, c)]
        xa, xb, xc, xd = node_coord(raw, a), node_coord(raw, b), node_coord(raw, c),
        node_coord(raw, d)
        xf = (xa + xb + xc) / 3.0
        af = 0.5 * cross(xb - xa, xc - xa)
        face_signs[f] = dot(af, xf - xd) < 0.0 ? Int8(-1) : Int8(1)
    end

    return PatchDataDiff(node_pid, node_kp, node_kbc, face_signs)
end

"""
    build_geometry_diff_topology(
        dmesh::DistributedMesh,
        disc::SpatialDiscretization,
        cfg::SimulationConfig,
        resolved_monitors::AbstractVector = Any[],
    ) -> GeometryDiffTopology

Precompute fixed-orientation tetrahedral, dual-patch, boundary-patch, and WLSQ stencil
metadata so `recompute_geometry_and_wlsq!` runs with zero allocations or branches.
"""
function build_geometry_diff_topology(
        dmesh::DistributedMesh,
        disc::SpatialDiscretization,
        cfg::SimulationConfig,
        resolved_monitors::AbstractVector = Any[]
)::GeometryDiffTopology
    raw = dmesh.raw_mesh
    topo = dmesh.topo
    nc = n_cells(raw)

    edge_dict = Dict{Tuple{Int, Int}, Int}()
    sizehint!(edge_dict, n_edges(topo))
    @inbounds for e in 1:n_edges(topo)
        edge_dict[_edge_key(topo.edge_i[e], topo.edge_j[e])] = e
    end

    tet_v1 = Vector{Int}(undef, nc)
    tet_v2 = Vector{Int}(undef, nc)
    tet_v3 = Vector{Int}(undef, nc)
    tet_v4 = Vector{Int}(undef, nc)
    tet_edge_idx = Matrix{Int}(undef, 6, nc)
    tet_edge_sign = Matrix{Int8}(undef, 6, nc)

    @inbounds for c in 1:nc
        cv = cell_vertices(raw, c)
        v1, v2, v3, v4 = cv[1], cv[2], cv[3], cv[4]
        x1, x2, x3, x4 = node_coord(raw, v1), node_coord(raw, v2), node_coord(raw, v3),
        node_coord(raw, v4)
        if dot(x2 - x1, cross(x3 - x1, x4 - x1)) < 0.0
            v3, v4 = v4, v3
        end
        tet_v1[c] = v1
        tet_v2[c] = v2
        tet_v3[c] = v3
        tet_v4[c] = v4

        pairs = ((v1, v2), (v1, v3), (v1, v4), (v2, v3), (v2, v4), (v3, v4))
        for (p, (a, b)) in enumerate(pairs)
            key = _edge_key(a, b)
            tet_edge_idx[p, c] = edge_dict[key]
            tet_edge_sign[p, c] = a < b ? Int8(1) : Int8(-1)
        end
    end

    opp_map = _build_boundary_face_opposite_map(raw)
    n_patches = length(topo.patch_names)
    patch_faces = Vector{Vector{PatchFaceDiff}}(undef, n_patches)
    for (pid, pname) in enumerate(topo.patch_names)
        patch = raw.patches[pname]
        pverts = topo.patch_nodes[pid]
        local_idx = Dict{Int, Int}(v => k for (k, v) in enumerate(pverts))
        faces_vec = PatchFaceDiff[]
        sizehint!(faces_vec, n_faces(patch))
        for f in 1:n_faces(patch)
            fv = patch_face_vertices(patch, f)
            a, b, c3 = fv[1], fv[2], fv[3]
            d = opp_map[_sorted_tri_key(a, b, c3)]
            xa, xb, xc, xd = node_coord(raw, a), node_coord(raw, b), node_coord(raw, c3),
            node_coord(raw, d)
            xf = (xa + xb + xc) / 3.0
            af = 0.5 * cross(xb - xa, xc - xa)
            sgn = dot(af, xf - xd) < 0.0 ? Int8(-1) : Int8(1)
            push!(
                faces_vec,
                PatchFaceDiff(a, b, c3, local_idx[a], local_idx[b], local_idx[c3], sgn)
            )
        end
        patch_faces[pid] = faces_vec
    end

    bc_diffs = PatchDataDiff[_build_patch_data_diff(
                                 topo, raw, disc.bcs[k][1],
                                 cfg.physics.boundary_conditions[k].patch_names, opp_map
                             )
                             for k in eachindex(disc.bcs)]

    mon_diffs = Union{Nothing, PatchDataDiff}[]
    for rmon in resolved_monitors
        if rmon isa ResolvedSurfaceMonitor
            push!(
                mon_diffs,
                _build_patch_data_diff(
                    topo, raw, rmon.pdata, rmon.cfg.patch_names, opp_map)
            )
        else
            push!(mon_diffs, nothing)
        end
    end

    max_deg = 0
    @inbounds for i in 1:(disc.wlsq.n_owned)
        max_deg = max(max_deg, disc.wlsq.offsets[i + 1] - disc.wlsq.offsets[i])
    end

    return GeometryDiffTopology(
        tet_v1,
        tet_v2,
        tet_v3,
        tet_v4,
        tet_edge_idx,
        tet_edge_sign,
        patch_faces,
        bc_diffs,
        mon_diffs,
        max_deg
    )
end
