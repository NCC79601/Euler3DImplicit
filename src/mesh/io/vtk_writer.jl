@inline function _vtk_cell_type(etype::UInt8)
    etype == CGNS_TRI_3 && return VTKCellTypes.VTK_TRIANGLE
    etype == CGNS_QUAD_4 && return VTKCellTypes.VTK_QUAD
    etype == CGNS_TETRA_4 && return VTKCellTypes.VTK_TETRA
    etype == CGNS_PYRA_5 && return VTKCellTypes.VTK_PYRAMID
    etype == CGNS_PENTA_6 && return VTKCellTypes.VTK_WEDGE
    etype == CGNS_HEXA_8 && return VTKCellTypes.VTK_HEXAHEDRON
    error("Unsupported CGNS element code $(Int(etype)) for VTK export.")
end

"""
    export_mesh_vtk(
        prefix::AbstractString,
        mesh::RawMesh,
        topo::DualTopology,
        geom::DualGeometry;
        periodic_mappings::AbstractVector{PeriodicMapping}=PeriodicMapping[],
    ) -> Vector{String}

Write the volume mesh and median-dual geometric diagnostics (`dual_volume`,
`gcl_residual_norm`, `periodic_role`, `periodic_pair_id`) to a `.vtu` file at `prefix`.
"""
function export_mesh_vtk(
        prefix::AbstractString,
        mesh::RawMesh,
        topo::DualTopology,
        geom::DualGeometry;
        periodic_mappings::AbstractVector{PeriodicMapping} = PeriodicMapping[]
)::Vector{String}
    nc = n_cells(mesh)
    cells = Vector{MeshCell}(undef, nc)
    for c in 1:nc
        cells[c] = MeshCell(_vtk_cell_type(mesh.cell_types[c]), collect(cell_vertices(mesh, c)))
    end

    gcl = compute_gcl_residuals(topo, geom)
    gcl_norm = Vector{Float64}(undef, topo.n_nodes)
    @inbounds for i in 1:topo.n_nodes
        gcl_norm[i] = hypot(gcl[1, i], gcl[2, i], gcl[3, i])
    end

    periodic_role = zeros(Int32, topo.n_nodes)
    periodic_pair_id = zeros(Int32, topo.n_nodes)
    for (pid, mp) in enumerate(periodic_mappings)
        for m in mp.master_nodes
            periodic_role[m] = Int32(1)
            periodic_pair_id[m] = Int32(pid)
        end
        for s in mp.slave_nodes
            periodic_role[s] = Int32(-1)
            periodic_pair_id[s] = Int32(pid)
        end
    end

    mkpath(dirname(abspath(prefix)))
    outfiles = vtk_grid(prefix, geom.coords, cells) do vtk
        vtk["dual_volume"] = geom.volumes
        vtk["gcl_residual_norm"] = gcl_norm
        vtk["periodic_role"] = periodic_role
        vtk["periodic_pair_id"] = periodic_pair_id
    end
    return outfiles
end

"""
    export_patches_vtk(prefix::AbstractString, mesh::RawMesh) -> Vector{String}

Write all boundary surface patches of `mesh` into a single `.vtu` file with integer
`patch_id` cell data for visual inspection in ParaView.
"""
function export_patches_vtk(prefix::AbstractString, mesh::RawMesh)::Vector{String}
    patch_names = sort!(collect(keys(mesh.patches)))
    total_faces = sum(n_faces(mesh.patches[p]) for p in patch_names; init = 0)
    cells = Vector{MeshCell}(undef, total_faces)
    patch_ids = Vector{Int32}(undef, total_faces)

    idx = 1
    for (pid, pname) in enumerate(patch_names)
        patch = mesh.patches[pname]
        for f in 1:n_faces(patch)
            cells[idx] = MeshCell(_vtk_cell_type(patch.face_types[f]), collect(patch_face_vertices(patch, f)))
            patch_ids[idx] = Int32(pid)
            idx += 1
        end
    end

    mkpath(dirname(abspath(prefix)))
    outfiles = vtk_grid(prefix, mesh.coords, cells) do vtk
        vtk["patch_id"] = patch_ids
    end
    return outfiles
end
