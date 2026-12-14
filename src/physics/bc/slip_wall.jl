@inline _nondim_bc(bc::SlipWallBC, ::ReferenceScales)::SlipWallBC = bc

function _apply_bc!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        pdata::BoundaryPatchData{T},
        ::SlipWallBC,
        ::AbstractFlux,
        ::GasProperties,
        n_owned::Int,
        ::MPI.Comm
) where {T}
    # Linearly-exact median-dual boundary pressure quadrature
    # (Blazek 2015 Eq. 8.13; Nishikawa 2015): p_w = (6 p_1 + p_2 + p_3) / 8.
    c6 = T(6) / T(8)
    c1 = T(1) / T(8)
    third = one(T) / T(3)

    @inbounds for f in eachindex(pdata.face_v1)
        v1 = pdata.face_v1[f]
        v2 = pdata.face_v2[f]
        v3 = pdata.face_v3[f]
        p1 = W[5, v1]
        p2 = W[5, v2]
        p3 = W[5, v3]
        ax = third * pdata.face_areas[1, f]
        ay = third * pdata.face_areas[2, f]
        az = third * pdata.face_areas[3, f]

        if v1 <= n_owned
            pw1 = c6 * p1 + c1 * (p2 + p3)
            R[2, v1] += pw1 * ax
            R[3, v1] += pw1 * ay
            R[4, v1] += pw1 * az
        end
        if v2 <= n_owned
            pw2 = c6 * p2 + c1 * (p3 + p1)
            R[2, v2] += pw2 * ax
            R[3, v2] += pw2 * ay
            R[4, v2] += pw2 * az
        end
        if v3 <= n_owned
            pw3 = c6 * p3 + c1 * (p1 + p2)
            R[2, v3] += pw3 * ax
            R[3, v3] += pw3 * ay
            R[4, v3] += pw3 * az
        end
    end
    return nothing
end

@inline function _bc_discrete_mass_flux(
        ::SVector{5, T},
        ::SVector{3, T},
        ::SVector{3, T},
        ::SlipWallBC,
        ::AbstractFlux,
        ::GasProperties,
        ::T
)::T where {T}
    return zero(T)
end
