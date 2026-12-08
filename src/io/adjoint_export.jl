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

    compact_to_local, cells_out = _collect_local_physical_cells(dmesh)
    coords_out = _extract_physical_coords(dmesh, compact_to_local)
    n_pts = length(compact_to_local)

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

    return _write_distributed_vtk!(_write_adj!, prefix, dmesh, coords_out, cells_out, comm)
end

"""
    export_adjoint_derivatives(
        base_path::AbstractString,
        adj_results::Vector{AdjointObjectiveResult},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Tuple{String, String}

Write scalar boundary-condition adjoint derivatives on rank 0 to both
`<base_path>.yml` (clean YAML) and `<base_path>.csv`.
"""
function export_adjoint_derivatives(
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
                println(io, "    bc_derivatives:")
                for (pkey, pval, punit) in res.bc_derivatives
                    println(io, "      $(pkey):")
                    println(io, @sprintf("        derivative: %.12e", pval))
                    println(io, "        unit: \"$(punit)\"")
                end
            end
        end

        open(csv_path, "w") do io
            println(io, "objective,parameter,value,unit")
            for res in adj_results
                for (pkey, pval, punit) in res.bc_derivatives
                    println(io, @sprintf("%s,%s,%.12e,%s", res.name, pkey, pval, punit))
                end
            end
        end
    end
    return (yml_path, csv_path)
end

function _write_adjoint_meta(
        out_dir::AbstractString,
        case_name::AbstractString,
        status::AbstractString,
        n_ranks::Int,
        n_dofs::Int,
        n_objectives::Int,
        results::Vector{AdjointObjectiveResult},
        wall_time_s::Float64,
        rss_total_mib::Float64
)
    isempty(out_dir) && return nothing
    mkpath(out_dir)
    path = joinpath(out_dir, "adjoint_meta.yml")
    tmp = path * ".tmp"
    n_conv = count(r -> r.converged, results)
    tot_gmres = sum(r.n_iters for r in results; init = 0)
    open(tmp, "w") do io
        println(io, "case_name: \"$(escape_string(String(case_name)))\"")
        println(io, "status: $(status)")
        println(io, "n_ranks: $(n_ranks)")
        println(io, "global_DOFs: $(n_dofs)")
        println(io, "n_objectives: $(n_objectives)")
        println(io, "n_converged: $(n_conv)")
        println(io, "total_gmres_iters: $(tot_gmres)")
        println(io, @sprintf("wall_time_s: %.4f", wall_time_s))
        println(io, @sprintf("rss_total_mib: %.2f", rss_total_mib))
        if isempty(results)
            println(io, "objectives: {}")
        else
            println(io, "objectives:")
            for res in results
                println(io, "  $(res.name):")
                println(io, "    converged: $(res.converged)")
                println(io, "    gmres_iters: $(res.n_iters)")
                println(io, @sprintf("    rel_residual: %.12e", res.rel_residual))
                println(io, @sprintf("    wall_time_s: %.4f", res.wall_time_s))
            end
        end
    end
    mv(tmp, path; force = true)
    return path
end
