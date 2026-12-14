@inline function _patch_normal(pdata::BoundaryPatchData{T}, k::Int)::SVector{3, T} where {T}
    @inbounds return SVector{3, T}(
        pdata.owned_normals[1, k],
        pdata.owned_normals[2, k],
        pdata.owned_normals[3, k]
    )
end

@inline function _finalize_weighted_mean(glob_sum::T, glob_w::T, scale::T)::T where {T}
    return glob_w != zero(T) ? scale * (glob_sum / glob_w) : zero(T)
end

@inline function _finalize_ks(
        glob_ext::T,
        glob_wexp::T,
        glob_w::T,
        ks_rho::T,
        scale::T,
        is_max::Bool
)::T where {T}
    glob_w > zero(T) || return zero(T)
    log_term = log(glob_wexp / glob_w) / ks_rho
    return scale * (is_max ? (glob_ext + log_term) : (glob_ext - log_term))
end
