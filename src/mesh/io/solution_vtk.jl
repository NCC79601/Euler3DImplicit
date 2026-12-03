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

"""
    export_solution_vtk(
        prefix::AbstractString,
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        U::AbstractMatrix{T},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Vector{String}

Redimensionalize the converged flow state `U` and export ParaView visualization files:
`.vtu` in serial or partitioned `.pvtu` + per-rank `.vtu` pieces in MPI.
"""
function export_solution_vtk(
        prefix::AbstractString,
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        U::AbstractMatrix{T},
        comm::MPI.Comm = MPI.COMM_NULL
)::Vector{String} where {T}
    halo_exchange!(U, disc.halo_plan, comm)

    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    if is_root
        mkpath(dirname(abspath(prefix)))
    end
    comm != MPI.COMM_NULL && MPI.Barrier(comm)

    compact_to_local, cells_out = _collect_local_physical_cells(dmesh)
    n_pts = length(compact_to_local)
    coords_out = Matrix{Float64}(undef, 3, n_pts)
    density = Vector{Float64}(undef, n_pts)
    velocity = Matrix{Float64}(undef, 3, n_pts)
    pressure_arr = Vector{Float64}(undef, n_pts)
    temperature = Vector{Float64}(undef, n_pts)
    mach_arr = Vector{Float64}(undef, n_pts)
    p0_arr = Vector{Float64}(undef, n_pts)
    T0_arr = Vector{Float64}(undef, n_pts)
    rank_id = fill(Int32(dmesh.rank), length(cells_out))

    ref = disc.ref
    gas_nd = disc.gas
    γ = ref.γ
    γm1 = γ - 1.0
    γ_exp = γ / γm1

    @inbounds for (p_idx, v) in enumerate(compact_to_local)
        coords_out[1, p_idx] = Float64(dmesh.raw_mesh.coords[1, v])
        coords_out[2, p_idx] = Float64(dmesh.raw_mesh.coords[2, v])
        coords_out[3, p_idx] = Float64(dmesh.raw_mesh.coords[3, v])

        Ui = SVector{5, T}(U[1, v], U[2, v], U[3, v], U[4, v], U[5, v])
        W_nd = conservative_to_primitive(Ui, gas_nd)
        W_dim = redim_primitive(W_nd, ref)
        ρ, u, v_vel, w, p = Float64(W_dim[1]), Float64(W_dim[2]), Float64(W_dim[3]),
        Float64(W_dim[4]), Float64(W_dim[5])
        Temp = p / (ρ * ref.R_dim)
        a_snd = sqrt(γ * ref.R_dim * Temp)
        M_val = hypot(u, v_vel, w) / a_snd
        isen = 1.0 + 0.5 * γm1 * M_val^2

        density[p_idx] = ρ
        velocity[1, p_idx] = u
        velocity[2, p_idx] = v_vel
        velocity[3, p_idx] = w
        pressure_arr[p_idx] = p
        temperature[p_idx] = Temp
        mach_arr[p_idx] = M_val
        p0_arr[p_idx] = p * isen^γ_exp
        T0_arr[p_idx] = Temp * isen
    end

    _write_fields!(vtk) = begin
        vtk["Density"] = density
        vtk["Velocity"] = velocity
        vtk["Pressure"] = pressure_arr
        vtk["Temperature"] = temperature
        vtk["Mach"] = mach_arr
        vtk["TotalPressure"] = p0_arr
        vtk["TotalTemperature"] = T0_arr
        vtk["Rank"] = rank_id
    end

    outfiles = if dmesh.n_ranks == 1 || comm == MPI.COMM_NULL
        vtk_grid(_write_fields!, prefix, coords_out, cells_out)
    else
        pvtk_grid(
            _write_fields!,
            prefix,
            coords_out,
            cells_out;
            part = dmesh.rank + 1,
            nparts = dmesh.n_ranks,
            ismain = (dmesh.rank == 0)
        )
    end
    return outfiles
end
