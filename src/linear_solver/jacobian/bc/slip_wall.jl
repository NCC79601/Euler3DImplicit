@inline function _pressure_grad_U(
        U_i::SVector{5, T}, gas::GasProperties
)::SVector{5, T} where {T}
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
            dp_b = _pressure_grad_U(_load_state(U, vb), gas)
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
