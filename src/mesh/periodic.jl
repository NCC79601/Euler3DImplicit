"""
    PeriodicMapping

Validated bijective vertex pairing between translational periodic boundary patches.
`master_nodes[k]` on `master_patches` maps to `slave_nodes[k]` on `slave_patches`
via translation `x_slave ≈ x_master + pitch`.
"""
struct PeriodicMapping
    name::String
    pitch::SVector{3, Float64}
    master_patches::Vector{String}
    slave_patches::Vector{String}
    master_nodes::Vector{Int}
    slave_nodes::Vector{Int}
    max_error::Float64
end

"""
    patch_unique_vertices(mesh::RawMesh, patch_names::AbstractVector{<:AbstractString}) -> Vector{Int}

Return the sorted unique 1-based vertex indices belonging to the named patches in `mesh`.
"""
function patch_unique_vertices(
        mesh::RawMesh,
        patch_names::AbstractVector{<:AbstractString}
)::Vector{Int}
    vert_set = Set{Int}()
    for pname in patch_names
        haskey(mesh.patches, pname) || error(
            "Patch \"$pname\" not found in mesh. Available patches: $(sort!(collect(keys(mesh.patches)))).",
        )
        patch = mesh.patches[pname]
        for v in patch.face_nodes
            push!(vert_set, v)
        end
    end
    verts = collect(vert_set)
    sort!(verts)
    return verts
end

@inline function _sorted_face_key(v1::Int, v2::Int, v3::Int, v4::Int = 0)::NTuple{4, Int}
    # Sort 4 integers with a minimal network so triangle/quad keys allocate zero heap memory.
    a, b = v1 <= v2 ? (v1, v2) : (v2, v1)
    c, d = v3 <= v4 ? (v3, v4) : (v4, v3)
    a, c = a <= c ? (a, c) : (c, a)
    b, d = b <= d ? (b, d) : (d, b)
    b, c = b <= c ? (b, c) : (c, b)
    return (a, b, c, d)
end

function _collect_patch_face_keys(
        mesh::RawMesh,
        patch_names::AbstractVector{<:AbstractString}
)::Set{NTuple{4, Int}}
    keys_set = Set{NTuple{4, Int}}()
    for pname in patch_names
        patch = mesh.patches[pname]
        for f in 1:n_faces(patch)
            fv = patch_face_vertices(patch, f)
            v4 = length(fv) == 4 ? fv[4] : 0
            push!(keys_set, _sorted_face_key(fv[1], fv[2], fv[3], v4))
        end
    end
    return keys_set
end

function _verify_periodic_face_conformality(
        mesh::RawMesh,
        master_patches::AbstractVector{String},
        slave_patches::AbstractVector{String},
        m2s::Dict{Int, Int},
        iface_name::AbstractString
)
    slave_faces = _collect_patch_face_keys(mesh, slave_patches)
    for pname in master_patches
        patch = mesh.patches[pname]
        for f in 1:n_faces(patch)
            fv = patch_face_vertices(patch, f)
            s1 = m2s[fv[1]]
            s2 = m2s[fv[2]]
            s3 = m2s[fv[3]]
            s4 = length(fv) == 4 ? m2s[fv[4]] : 0
            key = _sorted_face_key(s1, s2, s3, s4)
            key in slave_faces || error(
                "Periodic interface \"$iface_name\" is not face-conformal: mapped face $key from patch \"$pname\" has no counterpart in slave patches.",
            )
        end
    end
    return nothing
end

function _characteristic_length(mesh::RawMesh, verts::Vector{Int}, pitch::SVector{
        3, Float64})::Float64
    c_min = node_coord(mesh, verts[1])
    c_max = c_min
    for v in verts
        x = node_coord(mesh, v)
        c_min = min.(c_min, x)
        c_max = max.(c_max, x)
    end
    return max(norm(c_max - c_min), norm(pitch), 1.0)
end

"""
    match_translational_periodic(
        mesh::RawMesh,
        iface::TranslationalPeriodicConfig;
        rtol::Float64=1e-8,
    ) -> PeriodicMapping

Pair vertices between `iface.side_a` (master) and `iface.side_b` (slave) using a `KDTree`
under translation `pitch` (inferred from patch centroids when `iface.pitch === nothing`).
Verifies strict vertex bijection and face-level conformality.
"""
function match_translational_periodic(
        mesh::RawMesh,
        iface::TranslationalPeriodicConfig;
        rtol::Float64 = 1.0e-8
)::PeriodicMapping
    master_verts = patch_unique_vertices(mesh, iface.side_a.patch_names)
    slave_verts = patch_unique_vertices(mesh, iface.side_b.patch_names)
    n_m = length(master_verts)
    n_s = length(slave_verts)
    n_m > 0 || error("Periodic interface \"$(iface.name)\" master side has zero vertices.")
    n_m == n_s || error(
        "Periodic interface \"$(iface.name)\" vertex count mismatch: master=$n_m, slave=$n_s.",
    )

    pitch = if iface.pitch === nothing
        mean_m = zero(SVector{3, Float64})
        mean_s = zero(SVector{3, Float64})
        for i in 1:n_m
            mean_m += node_coord(mesh, master_verts[i])
            mean_s += node_coord(mesh, slave_verts[i])
        end
        (mean_s - mean_m) / n_m
    else
        iface.pitch
    end

    slave_coords = Matrix{Float64}(undef, 3, n_s)
    @inbounds for i in 1:n_s
        v = slave_verts[i]
        slave_coords[1, i] = mesh.coords[1, v]
        slave_coords[2, i] = mesh.coords[2, v]
        slave_coords[3, i] = mesh.coords[3, v]
    end
    tree = KDTree(slave_coords)

    tol = rtol * _characteristic_length(mesh, master_verts, pitch)
    slave_nodes = Vector{Int}(undef, n_m)
    used = falses(n_s)
    m2s = Dict{Int, Int}()
    sizehint!(m2s, n_m)
    max_err = 0.0

    for (k, m) in enumerate(master_verts)
        target = node_coord(mesh, m) + pitch
        local_s, dist = nn(tree, target)
        dist <= tol || error(
            "Periodic interface \"$(iface.name)\" match tolerance exceeded at master node $m: dist=$dist > tol=$tol.",
        )
        used[local_s] && error(
            "Periodic interface \"$(iface.name)\" mapping is not bijective: slave node $(slave_verts[local_s]) matched multiple master nodes.",
        )
        used[local_s] = true
        s = slave_verts[local_s]
        slave_nodes[k] = s
        m2s[m] = s
        max_err = max(max_err, dist)
    end

    _verify_periodic_face_conformality(
        mesh,
        iface.side_a.patch_names,
        iface.side_b.patch_names,
        m2s,
        iface.name
    )

    return PeriodicMapping(
        iface.name,
        pitch,
        copy(iface.side_a.patch_names),
        copy(iface.side_b.patch_names),
        master_verts,
        slave_nodes,
        max_err
    )
end

function _match_periodic_interface(
        ::RawMesh, iface::AbstractInterfaceConfig; rtol::Float64 = 1.0e-8
)
    error("Unsupported interface configuration type $(typeof(iface)).")
end

function _match_periodic_interface(
        mesh::RawMesh, iface::TranslationalPeriodicConfig; rtol::Float64 = 1.0e-8
)::PeriodicMapping
    return match_translational_periodic(mesh, iface; rtol = rtol)
end

"""
    match_periodic_interfaces(
        mesh::RawMesh,
        cfg::SimulationConfig;
        rtol::Float64=1e-8,
    ) -> Vector{PeriodicMapping}

Match all periodic interfaces configured in `cfg`.
"""
function match_periodic_interfaces(
        mesh::RawMesh,
        cfg::SimulationConfig;
        rtol::Float64 = 1.0e-8
)::Vector{PeriodicMapping}
    return PeriodicMapping[_match_periodic_interface(mesh, iface; rtol = rtol)
                           for iface in cfg.mesh.interfaces]
end
