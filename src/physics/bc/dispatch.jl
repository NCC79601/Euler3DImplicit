@inline function _add_flux!(R::AbstractMatrix{T}, node::Int, f::SVector{5, T}) where {T}
    @inbounds begin
        R[1, node] += f[1]
        R[2, node] += f[2]
        R[3, node] += f[3]
        R[4, node] += f[4]
        R[5, node] += f[5]
    end
    return nothing
end

@inline function _freestream_primitive_state(
        mach::Float64,
        p::Float64,
        temp::Float64,
        dir::SVector{3, Float64},
        gas::GasProperties,
        ::Type{T}
)::SVector{5, T} where {T}
    p_t = T(p)
    T_t = T(temp)
    ρ = p_t / (T(gas.R) * T_t)
    a = sqrt(T(gas.γ * gas.R) * T_t)
    vel = (T(mach) * a) * SVector{3, T}(dir)
    return SVector{5, T}(ρ, vel[1], vel[2], vel[3], p_t)
end

function _nondim_bc(bc::AbstractBoundaryCondition, ::ReferenceScales)
    error("Boundary condition type $(typeof(bc)) is not implemented yet.")
end

"""
    build_boundary_conditions(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig,
        ref::ReferenceScales,
    ) -> Tuple

Construct concrete `(BoundaryPatchData, BC)` pairs with nondimensionalized physical
parameters for all configured boundary conditions in `cfg`.
"""
function build_boundary_conditions(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig,
        ref::ReferenceScales
) where {T}
    opp_map = _build_boundary_face_opposite_map(dmesh.raw_mesh)
    pairs = map(cfg.physics.boundary_conditions) do bc
        pdata = _build_patch_data(
            dmesh,
            geom_nd,
            opp_map,
            bc.name,
            bc.patch_names,
            ref.L_ref
        )
        (pdata, _nondim_bc(bc, ref))
    end
    return Tuple(pairs)
end

@inline function _apply_bcs!(
        ::AbstractMatrix{T},
        ::AbstractMatrix{T},
        ::Tuple{},
        ::AbstractFlux,
        ::GasProperties,
        ::Int,
        ::MPI.Comm
) where {T}
    return nothing
end

@inline function _apply_bcs!(
        R::AbstractMatrix{T},
        W::AbstractMatrix{T},
        bcs::Tuple,
        flux::AbstractFlux,
        gas::GasProperties,
        n_owned::Int,
        comm::MPI.Comm
) where {T}
    pdata, bc = first(bcs)
    _apply_bc!(R, W, pdata, bc, flux, gas, n_owned, comm)
    _apply_bcs!(R, W, Base.tail(bcs), flux, gas, n_owned, comm)
    return nothing
end

@inline function _bc_discrete_mass_flux(
        Wi::SVector{5, T},
        S_nd::SVector{3, T},
        ::SVector{3, T},
        ::Nothing,
        ::AbstractFlux,
        ::GasProperties,
        ::T
)::T where {T}
    return Wi[1] * (Wi[2] * S_nd[1] + Wi[3] * S_nd[2] + Wi[4] * S_nd[3])
end
