"""
    AdjointObjectiveResult

Solved discrete adjoint state and total derivative result for a single objective monitor
using the implicit-function formulation `(∂R/∂U)ᵀ ψ = (∂J/∂U)ᵀ` and
`dJ/dx = ∂J/∂x - ψᵀ ∂R/∂x`.
"""
Base.@kwdef struct AdjointObjectiveResult
    name::String
    value::Float64
    converged::Bool
    n_iters::Int
    rel_residual::Float64
    wall_time_s::Float64
    ψ::Matrix{Float64}
    dJ_dX::Matrix{Float64}
    bc_derivatives::Vector{Tuple{String, Float64, String}}
end

function Base.show(io::IO, r::AdjointObjectiveResult)
    print(
        io,
        "AdjointObjectiveResult(\"", r.name, "\", J=", @sprintf("%.6e", r.value),
        ", converged=", r.converged, ", iters=", r.n_iters,
        ", rel_res=", @sprintf("%.3e", r.rel_residual),
        ", wall=", @sprintf("%.2fs", r.wall_time_s), ")"
    )
    return nothing
end

"""
    PatchFaceDiff

Fixed integer orientation metadata for one boundary triangle contributing to
`DualGeometry.patch_normals`.
"""
struct PatchFaceDiff
    a::Int
    b::Int
    c::Int
    ka::Int
    kb::Int
    kc::Int
    sign::Int8
end

"""
    PatchDataDiff

Fixed integer mappings updating one `BoundaryPatchData` (`owned_normals` from
`DualGeometry.patch_normals` and `face_areas` from mesh triangle vertices).
"""
struct PatchDataDiff
    node_pid::Vector{Int}
    node_kp::Vector{Int}
    node_kbc::Vector{Int}
    face_signs::Vector{Int8}
end

"""
    GeometryDiffTopology

Pure integer/Int8 topological metadata precomputed once for reverse- and forward-mode
differentiation of median-dual geometry, boundary patches, and WLSQ gradient weights
with respect to volumetric mesh coordinates `X`.
"""
struct GeometryDiffTopology
    tet_v1::Vector{Int}
    tet_v2::Vector{Int}
    tet_v3::Vector{Int}
    tet_v4::Vector{Int}
    tet_edge_idx::Matrix{Int}
    tet_edge_sign::Matrix{Int8}
    patch_faces::Vector{Vector{PatchFaceDiff}}
    bc_diffs::Vector{PatchDataDiff}
    mon_diffs::Vector{Union{Nothing, PatchDataDiff}}
    max_deg::Int
end

"""
    BCParamMeta

Metadata describing one differentiable dimensional boundary condition parameter.
"""
struct BCParamMeta
    bc_index::Int
    bc_name::String
    param_name::String
    key::String
    unit::String
end

"""
    BCParamPack

Ordered vector of non-geometric scalar boundary-condition parameters (`values_dim`) and
their metadata (`meta`), used for evaluating `dJ/dα_bc = ∂J/∂α_bc - ψᵀ ∂R/∂α_bc`.
"""
struct BCParamPack
    values_dim::Vector{Float64}
    meta::Vector{BCParamMeta}
end

"""
    AdjointActiveBuffers{T<:AbstractFloat}

Mutable floating-point scratch buffers traced as `Duplicated(act, dact)` by `Enzyme`
during reverse derivative evaluation and forward-AD tangent verification.
"""
struct AdjointActiveBuffers{T <: AbstractFloat}
    geom_nd::DualGeometry{T}
    bc_pdatas::Vector{BoundaryPatchData{T}}
    mon_pdatas::Vector{BoundaryPatchData{T}}
    wlsq_coeffs::Matrix{T}
    q_buf::Matrix{T}
    w_buf::Vector{T}
    ws::ResidualWorkspace{T}
    R_buf::Matrix{T}
    topo_vals::Vector{T}
end

"""
    AdjointDerivativeContext{MT<:Tuple}

Constant topological and configuration metadata passed as `Const(ctx)` into active
residual and objective derivative kernels.
"""
struct AdjointDerivativeContext{MT <: Tuple}
    diff_topo::GeometryDiffTopology
    mons_tuple::MT
    mon_map_idx::Vector{Int}
    bc_match_idx::Vector{Int}
    bc_offsets::Vector{Int}
    obj_topo_idx::Int
    grad_cfg::WLSQGradientConfig
end

"""
    AdjointDiffWorkspace{T<:AbstractFloat, MT<:Tuple}

Bundled primal/shadow active buffers and constant metadata for derivative evaluation and
Forward-AD verification for a single objective monitor.
"""
struct AdjointDiffWorkspace{T <: AbstractFloat, MT <: Tuple}
    act::AdjointActiveBuffers{T}
    dact::AdjointActiveBuffers{T}
    ctx::AdjointDerivativeContext{MT}
end

function _clone_patch_data(
        pd::BoundaryPatchData{T};
        zero_arrays::Bool = false
)::BoundaryPatchData{T} where {T}
    owned_normals = zero_arrays ? zeros(T, size(pd.owned_normals)) : copy(pd.owned_normals)
    face_areas = zero_arrays ? zeros(T, size(pd.face_areas)) : copy(pd.face_areas)
    return BoundaryPatchData{T}(
        pd.name, pd.owned_nodes, owned_normals,
        pd.face_v1, pd.face_v2, pd.face_v3, face_areas
    )
end

function _zero_active_buffers!(buf::AdjointActiveBuffers{T}) where {T}
    fill!(buf.geom_nd.coords, zero(T))
    fill!(buf.geom_nd.volumes, zero(T))
    fill!(buf.geom_nd.edge_normals, zero(T))
    for pn in buf.geom_nd.patch_normals
        fill!(pn, zero(T))
    end
    for pd in buf.bc_pdatas
        fill!(pd.owned_normals, zero(T))
        fill!(pd.face_areas, zero(T))
    end
    for pd in buf.mon_pdatas
        fill!(pd.owned_normals, zero(T))
        fill!(pd.face_areas, zero(T))
    end
    fill!(buf.wlsq_coeffs, zero(T))
    fill!(buf.q_buf, zero(T))
    fill!(buf.w_buf, zero(T))
    _zero_workspace!(buf.ws)
    fill!(buf.R_buf, zero(T))
    fill!(buf.topo_vals, zero(T))
    return nothing
end
