"""
    compute_boundary_integrals(
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL,
    ) -> Dict{String, NamedTuple}

Compute dimensional patch integrals (`area`, `mass_flow`, `mean_p`, `mean_p0`, `mean_T0`,
`mean_mach`) using the exact discrete FVM boundary mass flux across all MPI ranks.
"""
function compute_boundary_integrals(
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm = MPI.COMM_NULL
) where {T}
    ref = disc.ref
    gas_nd = disc.gas
    L2 = ref.L_ref^2
    m_scale = ref.ρ_ref * ref.u_ref * L2

    results = Dict{String,
        @NamedTuple{
            area::Float64,
            mass_flow::Float64,
            mean_p::Float64,
            mean_p0::Float64,
            mean_T0::Float64,
            mean_mach::Float64
        }}()

    for (pdata, bc) in disc.bcs
        loc_area = 0.0
        loc_mdot = 0.0
        loc_p_a = 0.0
        loc_p0_a = 0.0
        loc_T0_a = 0.0
        loc_M_a = 0.0

        p_mean_out = if bc isa OutletBC && bc.pressure_mode == "average"
            _outlet_mean_pressure_from_U(U, pdata, gas_nd, comm)
        else
            0.0
        end

        @inbounds for k in eachindex(pdata.owned_nodes)
            i = pdata.owned_nodes[k]
            S_nd = SVector{3, Float64}(
                Float64(pdata.owned_normals[1, k]),
                Float64(pdata.owned_normals[2, k]),
                Float64(pdata.owned_normals[3, k])
            )
            area_nd = norm(S_nd)
            area_nd <= 0.0 && continue
            n = S_nd / area_nd
            a = area_nd * L2

            Wi = _load_primitive(U, i, gas_nd)
            W_nd = SVector{5, Float64}(
                Float64(Wi[1]), Float64(Wi[2]), Float64(Wi[3]), Float64(Wi[4]), Float64(Wi[5])
            )
            th = _derived_thermodynamics(redim_primitive(W_nd, ref), ref)

            loc_area += a
            loc_mdot += _bc_discrete_mass_flux(
                W_nd, S_nd, n, bc, disc.flux, gas_nd, p_mean_out
            ) * m_scale
            loc_p_a += th.p * a
            loc_p0_a += th.p0 * a
            loc_T0_a += th.T0 * a
            loc_M_a += th.M * a
        end

        glob = Float64[loc_area, loc_mdot, loc_p_a, loc_p0_a, loc_T0_a, loc_M_a]
        comm != MPI.COMM_NULL && MPI.Allreduce!(glob, +, comm)
        area = glob[1]
        inv_a = area > 0.0 ? 1.0 / area : 0.0
        results[pdata.name] = (
            area = area,
            mass_flow = glob[2],
            mean_p = glob[3] * inv_a,
            mean_p0 = glob[4] * inv_a,
            mean_T0 = glob[5] * inv_a,
            mean_mach = glob[6] * inv_a
        )
    end
    return results
end
