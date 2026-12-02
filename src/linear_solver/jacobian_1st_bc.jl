@inline function _inlet_flux_from_U(
        U_i::SVector{5, T},
        n::SVector{3, T},
        S::SVector{3, T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    W_b = _inlet_boundary_state(W_i, n, bc, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

@inline function _supersonic_inlet_flux_from_U(
        U_i::SVector{5, T},
        W_b::SVector{5, T},
        ::SVector{3, T},
        S::SVector{3, T},
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

@inline function _outlet_flux_from_U(
        U_i::SVector{5, T},
        n::SVector{3, T},
        S::SVector{3, T},
        Δp::T,
        p_target_base::T,
        T_back::T,
        is_avg::Bool,
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    p_t = is_avg ? max(W_i[5] + Δp, T(1.0e-6) * p_target_base) : p_target_base
    W_b = _outlet_boundary_state(W_i, n, p_t, T_back, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

@inline function _farfield_flux_from_U(
        U_i::SVector{5, T},
        W_inf::SVector{5, T},
        n::SVector{3, T},
        S::SVector{3, T},
        flux::AbstractFlux,
        gas::GasProperties
)::SVector{5, T} where {T}
    W_i = conservative_to_primitive(U_i, gas)
    W_b = _farfield_boundary_state(W_i, W_inf, n, gas)
    return compute_flux(flux, W_i, W_b, S, gas)
end

@inline function _pressure_grad_U(U_i::SVector{5, T}, gas::GasProperties)::SVector{
        5, T} where {T}
    inv_ρ = one(T) / U_i[1]
    u = U_i[2] * inv_ρ
    v = U_i[3] * inv_ρ
    w = U_i[4] * inv_ρ
    γm1 = T(gas.γm1)
    ke = T(0.5) * (u^2 + v^2 + w^2)
    return SVector{5, T}(γm1 * ke, -γm1 * u, -γm1 * v, -γm1 * w, γm1)
end

@inline function _slipwall_coupling_block(
        a_scaled::SVector{3, T},
        dp_dU::SVector{5, T}
)::SMatrix{5, 5, T, 25} where {T}
    z = zero(T)
    ax, ay, az = a_scaled[1], a_scaled[2], a_scaled[3]
    r1 = SVector{5, T}(z, ax * dp_dU[1], ay * dp_dU[1], az * dp_dU[1], z)
    r2 = SVector{5, T}(z, ax * dp_dU[2], ay * dp_dU[2], az * dp_dU[2], z)
    r3 = SVector{5, T}(z, ax * dp_dU[3], ay * dp_dU[3], az * dp_dU[3], z)
    r4 = SVector{5, T}(z, ax * dp_dU[4], ay * dp_dU[4], az * dp_dU[4], z)
    r5 = SVector{5, T}(z, ax * dp_dU[5], ay * dp_dU[5], az * dp_dU[5], z)
    return hcat(r1, r2, r3, r4, r5)
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        ::SlipWallBC,
        ::AbstractFlux,
        gas::GasProperties,
        n_owned::Int,
        ::MPI.Comm
) where {T}
    c6 = T(6) / T(8)
    c1 = T(1) / T(8)
    third = one(T) / T(3)

    @inbounds for f in eachindex(pdata.face_v1)
        verts = (pdata.face_v1[f], pdata.face_v2[f], pdata.face_v3[f])
        a_vec = third * SVector{3, T}(
            pdata.face_areas[1, f],
            pdata.face_areas[2, f],
            pdata.face_areas[3, f]
        )

        # Accumulate exact 5×5 diagonal and off-diagonal blocks across owned face vertices.
        for col_k in 1:3
            vb = verts[col_k]
            vb <= n_owned || continue
            dp_b = _pressure_grad_U(_load_U(U, vb), gas)
            for row_m in 1:3
                va = verts[row_m]
                va <= n_owned || continue
                w_ab = row_m == col_k ? c6 : c1
                p_idx = _find_block_ptr(M, va, vb)
                M.blocks[p_idx] += _slipwall_coupling_block(w_ab * a_vec, dp_b)
            end
        end
    end
    return nothing
end

function _assemble_nodal_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc_flux_fn::F,
        extra_args::Tuple
) where {T, F}
    basis = _unit_basis5(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = SVector{3, T}(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        area = norm(S)
        area <= zero(T) && continue
        n = S / area
        Ui = _load_U(U, i)
        B = _cols_to_smat5(
            Enzyme.autodiff(
            Forward,
            bc_flux_fn,
            BatchDuplicated(Ui, basis),
            Const(n),
            Const(S),
            map(Const, extra_args)...
        )[1]
        )
        M.blocks[M.diag_ptr[i]] += B
    end
    return nothing
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::InletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    _assemble_nodal_bc_jac!(M, U, pdata, _inlet_flux_from_U, (bc, flux, gas))
    return nothing
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::SupersonicInletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    W_b = _freestream_primitive_state(
        bc.mach, bc.pressure, bc.temperature, bc.direction, gas, T)
    basis = _unit_basis5(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        S = SVector{3, T}(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        Ui = _load_U(U, i)
        B = _cols_to_smat5(
            Enzyme.autodiff(
            Forward,
            _supersonic_inlet_flux_from_U,
            BatchDuplicated(Ui, basis),
            Const(W_b),
            Const(S),
            Const(S),
            Const(flux),
            Const(gas)
        )[1]
        )
        M.blocks[M.diag_ptr[i]] += B
    end
    return nothing
end

function _outlet_mean_pressure_from_U(
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        gas::GasProperties,
        comm::MPI.Comm
)::T where {T}
    p_area_loc = zero(T)
    area_loc = zero(T)
    @inbounds for k in eachindex(pdata.owned_nodes)
        i = pdata.owned_nodes[k]
        area = hypot(
            pdata.owned_normals[1, k],
            pdata.owned_normals[2, k],
            pdata.owned_normals[3, k]
        )
        p_i = pressure(_load_U(U, i), gas)
        p_area_loc += p_i * area
        area_loc += area
    end
    if comm != MPI.COMM_NULL
        p_area_glob = MPI.Allreduce(p_area_loc, +, comm)
        area_glob = MPI.Allreduce(area_loc, +, comm)
        return area_glob > zero(T) ? p_area_glob / area_glob : zero(T)
    end
    return area_loc > zero(T) ? p_area_loc / area_loc : zero(T)
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::OutletBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        comm::MPI.Comm
) where {T}
    p_target_base = T(bc.static_pressure)
    T_back = T(bc.backflow_temperature)
    is_avg = bc.pressure_mode == "average"
    Δp = is_avg ? p_target_base - _outlet_mean_pressure_from_U(U, pdata, gas, comm) :
         zero(T)
    _assemble_nodal_bc_jac!(
        M,
        U,
        pdata,
        _outlet_flux_from_U,
        (Δp, p_target_base, T_back, is_avg, flux, gas)
    )
    return nothing
end

function _assemble_bc_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        bc::FarfieldBC,
        flux::AbstractFlux,
        gas::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    bc.method == "riemann" ||
        error("Farfield method \"$(bc.method)\" is not implemented yet.")
    W_inf = _freestream_primitive_state(
        bc.mach,
        bc.pressure,
        bc.temperature,
        bc.direction,
        gas,
        T
    )
    # Reorder (n, S) vs W_inf via closure-free wrapper matching _assemble_nodal_bc_jac!
    _assemble_nodal_bc_jac!(
        M,
        U,
        pdata,
        (Ui, n, S, Wf, fl, g) -> _farfield_flux_from_U(Ui, Wf, n, S, fl, g),
        (W_inf, flux, gas)
    )
    return nothing
end

@inline function _assemble_bcs_jac!(
        ::BlockCSRMatrix{T},
        ::AbstractMatrix{T},
        ::Tuple{},
        ::AbstractFlux,
        ::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _assemble_bcs_jac!(
        M::BlockCSRMatrix{T},
        U::AbstractMatrix{T},
        bcs::Tuple,
        flux::AbstractFlux,
        gas::GasProperties,
        n_owned::Int,
        comm::MPI.Comm
) where {T}
    pdata, bc = first(bcs)
    _assemble_bc_jac!(M, U, pdata, bc, flux, gas, n_owned, comm)
    _assemble_bcs_jac!(M, U, Base.tail(bcs), flux, gas, n_owned, comm)
    return nothing
end
