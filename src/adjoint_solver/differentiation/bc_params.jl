@inline _bc_param_count(::AbstractBoundaryCondition)::Int = 0
@inline _bc_param_count(::InletBC)::Int = 2
@inline _bc_param_count(::OutletBC)::Int = 1
@inline _bc_param_count(::SupersonicInletBC)::Int = 3
@inline _bc_param_count(::FarfieldBC)::Int = 3

function _push_bc_params!(
        ::Vector{Float64},
        ::Vector{BCParamMeta},
        ::Int,
        ::AbstractBoundaryCondition
)
    return nothing
end

function _push_bc_params!(
        vals::Vector{Float64},
        meta::Vector{BCParamMeta},
        idx::Int,
        bc::InletBC
)
    push!(vals, bc.total_pressure)
    push!(meta, BCParamMeta(
        idx, bc.name, "total_pressure", "$(bc.name).total_pressure", "Pa"
    ))
    push!(vals, bc.total_temperature)
    push!(meta, BCParamMeta(
        idx, bc.name, "total_temperature", "$(bc.name).total_temperature", "K"
    ))
    return nothing
end

function _push_bc_params!(
        vals::Vector{Float64},
        meta::Vector{BCParamMeta},
        idx::Int,
        bc::OutletBC
)
    push!(vals, bc.static_pressure)
    push!(meta, BCParamMeta(
        idx, bc.name, "static_pressure", "$(bc.name).static_pressure", "Pa"
    ))
    return nothing
end

function _push_bc_params!(
        vals::Vector{Float64},
        meta::Vector{BCParamMeta},
        idx::Int,
        bc::Union{SupersonicInletBC, FarfieldBC}
)
    push!(vals, bc.mach)
    push!(meta, BCParamMeta(idx, bc.name, "mach", "$(bc.name).mach", "-"))
    push!(vals, bc.pressure)
    push!(meta, BCParamMeta(idx, bc.name, "pressure", "$(bc.name).pressure", "Pa"))
    push!(vals, bc.temperature)
    push!(meta, BCParamMeta(idx, bc.name, "temperature", "$(bc.name).temperature", "K"))
    return nothing
end

"""
    extract_bc_params(cfg::SimulationConfig) -> BCParamPack

Extract all continuous scalar BC parameters (`total_pressure`, `total_temperature`,
`static_pressure`, `mach`, `pressure`, `temperature`) in deterministic order.
"""
function extract_bc_params(cfg::SimulationConfig)::BCParamPack
    vals = Float64[]
    meta = BCParamMeta[]
    for (idx, bc) in enumerate(cfg.physics.boundary_conditions)
        _push_bc_params!(vals, meta, idx, bc)
    end
    return BCParamPack(vals, meta)
end

@inline function _update_bc_with_params(
        bc::InletBC,
        pdata::BoundaryPatchData{T},
        α_bc::AbstractVector{Float64},
        offset::Int,
        ref::ReferenceScales
) where {T}
    new_bc = InletBC(
        bc.name,
        bc.patch_names,
        α_bc[offset] / ref.p_ref,
        α_bc[offset + 1] / ref.T_ref,
        bc.direction_method,
        bc.direction_vector
    )
    return (pdata, new_bc), offset + 2
end

@inline function _update_bc_with_params(
        bc::OutletBC,
        pdata::BoundaryPatchData{T},
        α_bc::AbstractVector{Float64},
        offset::Int,
        ref::ReferenceScales
) where {T}
    new_bc = OutletBC(
        bc.name,
        bc.patch_names,
        α_bc[offset] / ref.p_ref,
        bc.backflow_temperature,
        bc.pressure_mode,
        bc.profile_blend
    )
    return (pdata, new_bc), offset + 1
end

@inline function _update_bc_with_params(
        bc::SupersonicInletBC,
        pdata::BoundaryPatchData{T},
        α_bc::AbstractVector{Float64},
        offset::Int,
        ref::ReferenceScales
) where {T}
    new_bc = SupersonicInletBC(
        bc.name,
        bc.patch_names,
        α_bc[offset],
        α_bc[offset + 1] / ref.p_ref,
        α_bc[offset + 2] / ref.T_ref,
        bc.direction
    )
    return (pdata, new_bc), offset + 3
end

@inline function _update_bc_with_params(
        bc::FarfieldBC,
        pdata::BoundaryPatchData{T},
        α_bc::AbstractVector{Float64},
        offset::Int,
        ref::ReferenceScales
) where {T}
    new_bc = FarfieldBC(
        bc.name,
        bc.patch_names,
        α_bc[offset],
        α_bc[offset + 1] / ref.p_ref,
        α_bc[offset + 2] / ref.T_ref,
        bc.direction,
        bc.method
    )
    return (pdata, new_bc), offset + 3
end

@inline function _update_bc_with_params(
        bc::SlipWallBC,
        pdata::BoundaryPatchData{T},
        ::AbstractVector{Float64},
        offset::Int,
        ::ReferenceScales
) where {T}
    return (pdata, bc), offset
end

"""
    bc_param_offsets(bcs_nd::Tuple) -> Vector{Int}

Return the starting parameter index in `BCParamPack.values_dim` for each BC in `bcs_nd`.
"""
function bc_param_offsets(bcs_nd::Tuple)::Vector{Int}
    offs = Vector{Int}(undef, length(bcs_nd))
    pos = 1
    for (k, pair) in enumerate(bcs_nd)
        offs[k] = pos
        pos += _bc_param_count(pair[2])
    end
    return offs
end

@inline function _apply_bcs_active!(
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::Tuple{},
        ::AbstractVector{BoundaryPatchData{T}},
        ::Int,
        ::AbstractVector{Float64},
        ::Int,
        ::ReferenceScales,
        ::AbstractFlux,
        ::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _apply_bcs_active!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        bcs::Tuple,
        pdatas::AbstractVector{BoundaryPatchData{T}},
        idx::Int,
        α_bc::AbstractVector{Float64},
        offset::Int,
        ref::ReferenceScales,
        flux::AbstractFlux,
        gas::GasProperties,
        n_owned::Int,
        comm::MPI.Comm
) where {T}
    _, bc = first(bcs)
    (pdata_new, bc_new), next_off = _update_bc_with_params(
        bc, pdatas[idx], α_bc, offset, ref
    )
    _apply_bc!(R, W, pdata_new, bc_new, flux, gas, n_owned, comm)
    _apply_bcs_active!(
        R, W, Base.tail(bcs), pdatas, idx + 1, α_bc, next_off, ref, flux, gas, n_owned, comm
    )
    return nothing
end

@inline function _eval_surface_mass_flow_at_bc(
        mtype::String,
        field,
        mon_pdata::BoundaryPatchData{T},
        ::Tuple{},
        ::AbstractVector{BoundaryPatchData{T}},
        ::Int,
        ::Int,
        ::AbstractVector{Float64},
        ::Vector{Int},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
)::T where {T}
    return _evaluate_surface_mass_flow(
        mtype, field, mon_pdata, nothing, nothing, U, disc, comm
    )
end

@inline function _eval_surface_mass_flow_at_bc(
        mtype::String,
        field,
        mon_pdata::BoundaryPatchData{T},
        bcs::Tuple,
        bc_pdatas::AbstractVector{BoundaryPatchData{T}},
        idx::Int,
        target_idx::Int,
        α_bc::AbstractVector{Float64},
        bc_offsets::Vector{Int},
        U::AbstractMatrix{T},
        disc::SpatialDiscretization{T},
        comm::MPI.Comm
)::T where {T}
    if idx == target_idx
        _, bc = first(bcs)
        (bc_pd, bc_new), _ = _update_bc_with_params(
            bc, bc_pdatas[idx], α_bc, bc_offsets[idx], disc.ref
        )
        return _evaluate_surface_mass_flow(
            mtype, field, mon_pdata, bc_new, bc_pd, U, disc, comm
        )
    end
    return _eval_surface_mass_flow_at_bc(
        mtype, field, mon_pdata, Base.tail(bcs), bc_pdatas, idx + 1, target_idx,
        α_bc, bc_offsets, U, disc, comm
    )
end
