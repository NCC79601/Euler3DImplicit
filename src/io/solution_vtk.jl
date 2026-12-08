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

    compact_to_local, cells_out = _collect_local_physical_cells(dmesh)
    coords_out = _extract_physical_coords(dmesh, compact_to_local)
    n_pts = length(compact_to_local)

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

    @inbounds for (p_idx, v) in enumerate(compact_to_local)
        W_nd = _load_primitive(U, v, gas_nd)
        W_nd_f = SVector{5, Float64}(
            Float64(W_nd[1]), Float64(W_nd[2]), Float64(W_nd[3]), Float64(W_nd[4]), Float64(W_nd[5])
        )
        th = _derived_thermodynamics(redim_primitive(W_nd_f, ref), ref)

        density[p_idx] = th.ρ
        velocity[1, p_idx] = th.u
        velocity[2, p_idx] = th.v
        velocity[3, p_idx] = th.w
        pressure_arr[p_idx] = th.p
        temperature[p_idx] = th.T
        mach_arr[p_idx] = th.M
        p0_arr[p_idx] = th.p0
        T0_arr[p_idx] = th.T0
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

    return _write_distributed_vtk!(
        _write_fields!, prefix, dmesh, coords_out, cells_out, comm)
end
