@inline function _vtk_cell_type(etype::UInt8)
    etype == CGNS_TRI_3 && return VTKCellTypes.VTK_TRIANGLE
    etype == CGNS_QUAD_4 && return VTKCellTypes.VTK_QUAD
    etype == CGNS_TETRA_4 && return VTKCellTypes.VTK_TETRA
    etype == CGNS_PYRA_5 && return VTKCellTypes.VTK_PYRAMID
    etype == CGNS_PENTA_6 && return VTKCellTypes.VTK_WEDGE
    etype == CGNS_HEXA_8 && return VTKCellTypes.VTK_HEXAHEDRON
    error("Unsupported CGNS element code $(Int(etype)) for VTK export.")
end

function _collect_local_physical_cells(dmesh::DistributedMesh)
    raw = dmesh.raw_mesh
    n_owned = dmesh.n_owned
    shifts = dmesh.local_shift_ids
    g_dofs = dmesh.local_to_global_dof

    owned_cell_ids = Int[]
    sizehint!(owned_cell_ids, n_cells(raw))
    @inbounds for c in 1:n_cells(raw)
        cv = cell_vertices(raw, c)
        # Skip periodic mirror ghost cells created across slave periodic boundaries.
        has_neg = false
        min_dof = typemax(Int)
        min_local = 0
        for v in cv
            sh = shifts[v]
            if sh < 0
                has_neg = true
                break
            elseif sh == 0
                gd = g_dofs[v]
                if gd < min_dof
                    min_dof = gd
                    min_local = v
                end
            end
        end
        has_neg && continue
        (min_local > 0 && min_local <= n_owned) && push!(owned_cell_ids, c)
    end

    used_flag = falses(dmesh.n_local)
    @inbounds for c in owned_cell_ids
        for v in cell_vertices(raw, c)
            used_flag[v] = true
        end
    end

    local_to_compact = zeros(Int, dmesh.n_local)
    compact_to_local = Int[]
    sizehint!(compact_to_local, dmesh.n_local)
    @inbounds for v in 1:(dmesh.n_local)
        if used_flag[v]
            push!(compact_to_local, v)
            local_to_compact[v] = length(compact_to_local)
        end
    end

    cells_out = Vector{MeshCell}(undef, length(owned_cell_ids))
    @inbounds for (k, c) in enumerate(owned_cell_ids)
        cv = cell_vertices(raw, c)
        remapped = Int[local_to_compact[v] for v in cv]
        cells_out[k] = MeshCell(_vtk_cell_type(raw.cell_types[c]), remapped)
    end

    return compact_to_local, cells_out
end

function _extract_physical_coords(
        dmesh::DistributedMesh, compact_to_local::Vector{Int}
)::Matrix{Float64}
    n_pts = length(compact_to_local)
    coords_out = Matrix{Float64}(undef, 3, n_pts)
    @inbounds for (p_idx, v) in enumerate(compact_to_local)
        coords_out[1, p_idx] = Float64(dmesh.raw_mesh.coords[1, v])
        coords_out[2, p_idx] = Float64(dmesh.raw_mesh.coords[2, v])
        coords_out[3, p_idx] = Float64(dmesh.raw_mesh.coords[3, v])
    end
    return coords_out
end

function _write_distributed_vtk!(
        write_fields!::Function,
        prefix::AbstractString,
        dmesh::DistributedMesh,
        coords_out::Matrix{Float64},
        cells_out::Vector{MeshCell},
        comm::MPI.Comm
)::Vector{String}
    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    is_root && mkpath(dirname(abspath(prefix)))
    comm != MPI.COMM_NULL && MPI.Barrier(comm)

    return if dmesh.n_ranks == 1 || comm == MPI.COMM_NULL
        vtk_grid(write_fields!, prefix, coords_out, cells_out)
    else
        pvtk_grid(
            write_fields!,
            prefix,
            coords_out,
            cells_out;
            part = dmesh.rank + 1,
            nparts = dmesh.n_ranks,
            ismain = (dmesh.rank == 0)
        )
    end
end
