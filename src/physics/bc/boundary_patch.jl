"""
    BoundaryPatchData{T<:AbstractFloat}

Nondimensional boundary patch connectivity and geometry for a single BC entry.
- `owned_nodes` (`1:n_owned`) and `owned_normals` (`3 × n_bc_nodes`) support node-based BCs;
- `face_v1`, `face_v2`, `face_v3`, and `face_areas` (`3 × n_bc_faces`, strictly outward)
  support face-loop linearly-exact median-dual boundary pressure quadrature (e.g., `slip_wall`).
"""
struct BoundaryPatchData{T <: AbstractFloat}
    name::String
    owned_nodes::Vector{Int}
    owned_normals::Matrix{T}
    face_v1::Vector{Int}
    face_v2::Vector{Int}
    face_v3::Vector{Int}
    face_areas::Matrix{T}
end

function _build_patch_data(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        opp_map::Dict{NTuple{3, Int}, Int},
        bc_name::String,
        patch_names::Vector{String},
        L_ref::Float64
)::BoundaryPatchData{T} where {T}
    n_owned = dmesh.n_owned
    topo = dmesh.topo
    raw = dmesh.raw_mesh
    inv_L2 = one(T) / T(L_ref)^2

    # Merge owned boundary nodes and outward lumped normals across all listed patches.
    node_normals = Dict{Int, SVector{3, T}}()
    fv1 = Int[]
    fv2 = Int[]
    fv3 = Int[]
    f_areas = SVector{3, T}[]

    for pname in patch_names
        if haskey(topo.patch_id_map, pname)
            pid = topo.patch_id_map[pname]
            pverts = topo.patch_nodes[pid]
            pnorm = geom_nd.patch_normals[pid]
            for (k, v) in enumerate(pverts)
                v <= n_owned || continue
                s = SVector{3, T}(pnorm[1, k], pnorm[2, k], pnorm[3, k])
                node_normals[v] = get(node_normals, v, zero(SVector{3, T})) + s
            end
        end

        if haskey(raw.patches, pname)
            patch = raw.patches[pname]
            for f in 1:n_faces(patch)
                patch.face_types[f] == CGNS_TRI_3 ||
                    error("Only CGNS_TRI_3 boundary faces are supported in BC assembly.")
                fv = patch_face_vertices(patch, f)
                a, b, c = fv[1], fv[2], fv[3]
                (a <= n_owned || b <= n_owned || c <= n_owned) || continue

                d = opp_map[_sorted_tri_key(a, b, c)]
                d != 0 || error(
                    "Boundary face ($a, $b, $c) on patch \"$pname\" has no adjacent tet.",
                )
                xa = node_coord(raw, a)
                xb = node_coord(raw, b)
                xc = node_coord(raw, c)
                xd = node_coord(raw, d)
                xf = (xa + xb + xc) / T(3)

                af = T(0.5) * cross(xb - xa, xc - xa)
                if dot(af, xf - xd) < zero(T)
                    af = -af
                end
                push!(fv1, a)
                push!(fv2, b)
                push!(fv3, c)
                push!(f_areas, af * inv_L2)
            end
        end
    end

    owned_nodes = sort!(collect(keys(node_normals)))
    owned_normals = Matrix{T}(undef, 3, length(owned_nodes))
    @inbounds for (k, v) in enumerate(owned_nodes)
        s = node_normals[v]
        owned_normals[1, k] = s[1]
        owned_normals[2, k] = s[2]
        owned_normals[3, k] = s[3]
    end

    n_f = length(fv1)
    face_areas = Matrix{T}(undef, 3, n_f)
    @inbounds for f in 1:n_f
        af = f_areas[f]
        face_areas[1, f] = af[1]
        face_areas[2, f] = af[2]
        face_areas[3, f] = af[3]
    end

    return BoundaryPatchData{T}(
        bc_name,
        owned_nodes,
        owned_normals,
        fv1,
        fv2,
        fv3,
        face_areas
    )
end
