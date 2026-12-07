"""
    export_adjoint_vtk(
        prefix::AbstractString,
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        adj_results::Vector{AdjointObjectiveResult},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Vector{String}

Export discrete adjoint fields (`<obj>_psi_rho/rhou/rhov/rhow/rhoE`, `<obj>_dJ_dX`,
and `<obj>_dJ_dX_mag`) to `.vtu` (serial) or `.pvtu` + piece `.vtu`s (MPI).
"""
function export_adjoint_vtk(
        prefix::AbstractString,
        dmesh::DistributedMesh{T},
        disc::SpatialDiscretization{T},
        adj_results::Vector{AdjointObjectiveResult},
        comm::MPI.Comm = MPI.COMM_NULL
)::Vector{String} where {T}
    isempty(adj_results) && return String[]

    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    is_root && mkpath(dirname(abspath(prefix)))
    comm != MPI.COMM_NULL && MPI.Barrier(comm)

    compact_to_local, cells_out = _collect_local_physical_cells(dmesh)
    n_pts = length(compact_to_local)
    coords_out = Matrix{Float64}(undef, 3, n_pts)
    @inbounds for (p_idx, v) in enumerate(compact_to_local)
        coords_out[1, p_idx] = Float64(dmesh.raw_mesh.coords[1, v])
        coords_out[2, p_idx] = Float64(dmesh.raw_mesh.coords[2, v])
        coords_out[3, p_idx] = Float64(dmesh.raw_mesh.coords[3, v])
    end

    psi_comp_names = ("rho", "rhou", "rhov", "rhow", "rhoE")
    field_arrays = Vector{Tuple{String, Union{Vector{Float64}, Matrix{Float64}}}}()
    for res in adj_results
        ψ_ex = copy(res.ψ)
        halo_exchange!(ψ_ex, disc.halo_plan, comm)
        dJ_dX_ex = copy(res.dJ_dX)
        halo_exchange!(dJ_dX_ex, disc.halo_plan, comm)

        for q in 1:5
            arr = Vector{Float64}(undef, n_pts)
            @inbounds for (p_idx, v) in enumerate(compact_to_local)
                arr[p_idx] = ψ_ex[q, v]
            end
            push!(field_arrays, ("$(res.name)_psi_$(psi_comp_names[q])", arr))
        end
        dx_mat = Matrix{Float64}(undef, 3, n_pts)
        dx_mag = Vector{Float64}(undef, n_pts)
        @inbounds for (p_idx, v) in enumerate(compact_to_local)
            gx, gy, gz = dJ_dX_ex[1, v], dJ_dX_ex[2, v], dJ_dX_ex[3, v]
            dx_mat[1, p_idx] = gx
            dx_mat[2, p_idx] = gy
            dx_mat[3, p_idx] = gz
            dx_mag[p_idx] = hypot(gx, gy, gz)
        end
        push!(field_arrays, ("$(res.name)_dJ_dX", dx_mat))
        push!(field_arrays, ("$(res.name)_dJ_dX_mag", dx_mag))
    end
    rank_id = fill(Int32(dmesh.rank), length(cells_out))

    _write_adj!(vtk) = begin
        for (fname, data) in field_arrays
            vtk[fname] = data
        end
        vtk["Rank"] = rank_id
    end

    return if dmesh.n_ranks == 1 || comm == MPI.COMM_NULL
        vtk_grid(_write_adj!, prefix, coords_out, cells_out)
    else
        pvtk_grid(
            _write_adj!,
            prefix,
            coords_out,
            cells_out;
            part = dmesh.rank + 1,
            nparts = dmesh.n_ranks,
            ismain = (dmesh.rank == 0)
        )
    end
end

"""
    export_adjoint_sensitivities(
        base_path::AbstractString,
        adj_results::Vector{AdjointObjectiveResult},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Tuple{String, String}

Write scalar boundary-condition adjoint sensitivities on rank 0 to both
`<base_path>.yml` (clean YAML) and `<base_path>.csv`.
"""
function export_adjoint_sensitivities(
        base_path::AbstractString,
        adj_results::Vector{AdjointObjectiveResult},
        comm::MPI.Comm = MPI.COMM_NULL
)::Tuple{String, String}
    clean_base = endswith(base_path, ".yml") ? base_path[1:(end - 4)] :
                 endswith(base_path, ".yaml") ? base_path[1:(end - 5)] :
                 endswith(base_path, ".csv") ? base_path[1:(end - 4)] : String(base_path)
    yml_path = clean_base * ".yml"
    csv_path = clean_base * ".csv"

    is_root = comm == MPI.COMM_NULL || MPI.Comm_rank(comm) == 0
    if is_root
        mkpath(dirname(abspath(yml_path)))
        open(yml_path, "w") do io
            println(io, "objectives:")
            for res in adj_results
                println(io, "  $(res.name):")
                println(io, @sprintf("    value: %.12e", res.value))
                println(io, "    converged: $(res.converged)")
                println(io, "    gmres_iters: $(res.n_iters)")
                println(io, @sprintf("    rel_residual: %.12e", res.rel_residual))
                println(io, "    bc_sensitivities:")
                for (pkey, pval, punit) in res.bc_sensitivities
                    println(io, "      $(pkey):")
                    println(io, @sprintf("        derivative: %.12e", pval))
                    println(io, "        unit: \"$(punit)\"")
                end
            end
        end

        open(csv_path, "w") do io
            println(io, "objective,parameter,value,unit")
            for res in adj_results
                for (pkey, pval, punit) in res.bc_sensitivities
                    println(io, @sprintf("%s,%s,%.12e,%s", res.name, pkey, pval, punit))
                end
            end
        end
    end
    return (yml_path, csv_path)
end
