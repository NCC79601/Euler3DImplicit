function _update_patch_data_normals!(
        pdata::BoundaryPatchData{T},
        pdiff::PatchDataDiff,
        patch_normals::Vector{Matrix{T}},
        coords_dim::AbstractMatrix{T},
        inv_L2::T
) where {T}
    fill!(pdata.owned_normals, zero(T))
    @inbounds for m in eachindex(pdiff.node_pid)
        pid = pdiff.node_pid[m]
        kp = pdiff.node_kp[m]
        kbc = pdiff.node_kbc[m]
        pn = patch_normals[pid]
        pdata.owned_normals[1, kbc] += pn[1, kp]
        pdata.owned_normals[2, kbc] += pn[2, kp]
        pdata.owned_normals[3, kbc] += pn[3, kp]
    end

    half_inv_L2 = T(0.5) * inv_L2
    @inbounds for f in eachindex(pdata.face_v1)
        a = pdata.face_v1[f]
        b = pdata.face_v2[f]
        c = pdata.face_v3[f]
        xa = SVector{3, T}(coords_dim[1, a], coords_dim[2, a], coords_dim[3, a])
        xb = SVector{3, T}(coords_dim[1, b], coords_dim[2, b], coords_dim[3, b])
        xc = SVector{3, T}(coords_dim[1, c], coords_dim[2, c], coords_dim[3, c])
        af = (half_inv_L2 * T(pdiff.face_signs[f])) * cross(xb - xa, xc - xa)
        pdata.face_areas[1, f] = af[1]
        pdata.face_areas[2, f] = af[2]
        pdata.face_areas[3, f] = af[3]
    end
    return nothing
end

"""
    recompute_geometry_and_wlsq!(
        geom_nd::DualGeometry{T},
        bc_pdatas::Vector{BoundaryPatchData{T}},
        mon_pdatas::Vector{BoundaryPatchData{T}},
        wlsq_coeffs::Matrix{T},
        coords_dim::Matrix{T},
        diff_topo::GeometryDiffTopology,
        wlsq_ops::WLSQOperators{T},
        grad_cfg::WLSQGradientConfig,
        ref::ReferenceScales,
        q_buf::Matrix{T},
        w_buf::Vector{T},
    )

Recompute nondimensional median-dual geometry (`geom_nd`), boundary/monitor patch normals
and face areas (`bc_pdatas`, `mon_pdatas`), and WLSQ gradient weights (`wlsq_coeffs`) from
dimensional coordinates `coords_dim` (`3 × n_local`) with zero heap allocations.
"""
function recompute_geometry_and_wlsq!(
        geom_nd::DualGeometry{T},
        bc_pdatas::Vector{BoundaryPatchData{T}},
        mon_pdatas::Vector{BoundaryPatchData{T}},
        wlsq_coeffs::Matrix{T},
        coords_dim::Matrix{T},
        diff_topo::GeometryDiffTopology,
        wlsq_ops::WLSQOperators{T},
        grad_cfg::WLSQGradientConfig,
        ref::ReferenceScales,
        q_buf::Matrix{T},
        w_buf::Vector{T}
) where {T}
    inv_L = one(T) / T(ref.L_ref)
    inv_L2 = inv_L * inv_L
    inv_L3 = inv_L2 * inv_L

    @inbounds for idx in eachindex(coords_dim)
        geom_nd.coords[idx] = coords_dim[idx] * inv_L
    end

    fill!(geom_nd.volumes, zero(T))
    fill!(geom_nd.edge_normals, zero(T))

    vol_scale = T(0.25) * inv_L3 / T(6)
    @inbounds for c in eachindex(diff_topo.tet_v1)
        v1 = diff_topo.tet_v1[c]
        v2 = diff_topo.tet_v2[c]
        v3 = diff_topo.tet_v3[c]
        v4 = diff_topo.tet_v4[c]
        x1 = SVector{3, T}(coords_dim[1, v1], coords_dim[2, v1], coords_dim[3, v1])
        x2 = SVector{3, T}(coords_dim[1, v2], coords_dim[2, v2], coords_dim[3, v2])
        x3 = SVector{3, T}(coords_dim[1, v3], coords_dim[2, v3], coords_dim[3, v3])
        x4 = SVector{3, T}(coords_dim[1, v4], coords_dim[2, v4], coords_dim[3, v4])

        vq = dot(x2 - x1, cross(x3 - x1, x4 - x1)) * vol_scale
        geom_nd.volumes[v1] += vq
        geom_nd.volumes[v2] += vq
        geom_nd.volumes[v3] += vq
        geom_nd.volumes[v4] += vq

        xe = T(0.25) * (x1 + x2 + x3 + x4)
        contrib = (
            _tet_dual_facet_contribution(x1, x2, x3, x4, xe),
            _tet_dual_facet_contribution(x1, x3, x4, x2, xe),
            _tet_dual_facet_contribution(x1, x4, x2, x3, xe),
            _tet_dual_facet_contribution(x2, x3, x1, x4, xe),
            _tet_dual_facet_contribution(x2, x4, x3, x1, xe),
            _tet_dual_facet_contribution(x3, x4, x1, x2, xe)
        )
        for p in 1:6
            eidx = diff_topo.tet_edge_idx[p, c]
            s = (T(diff_topo.tet_edge_sign[p, c]) * inv_L2) * contrib[p]
            geom_nd.edge_normals[1, eidx] += s[1]
            geom_nd.edge_normals[2, eidx] += s[2]
            geom_nd.edge_normals[3, eidx] += s[3]
        end
    end

    sixth_inv_L2 = inv_L2 / T(6)
    @inbounds for pid in eachindex(diff_topo.patch_faces)
        pnorm = geom_nd.patch_normals[pid]
        fill!(pnorm, zero(T))
        for pf in diff_topo.patch_faces[pid]
            xa = SVector{3, T}(coords_dim[1, pf.a], coords_dim[2, pf.a], coords_dim[3, pf.a])
            xb = SVector{3, T}(coords_dim[1, pf.b], coords_dim[2, pf.b], coords_dim[3, pf.b])
            xc = SVector{3, T}(coords_dim[1, pf.c], coords_dim[2, pf.c], coords_dim[3, pf.c])
            af3 = (T(pf.sign) * sixth_inv_L2) * cross(xb - xa, xc - xa)
            pnorm[1, pf.ka] += af3[1]
            pnorm[2, pf.ka] += af3[2]
            pnorm[3, pf.ka] += af3[3]
            pnorm[1, pf.kb] += af3[1]
            pnorm[2, pf.kb] += af3[2]
            pnorm[3, pf.kb] += af3[3]
            pnorm[1, pf.kc] += af3[1]
            pnorm[2, pf.kc] += af3[2]
            pnorm[3, pf.kc] += af3[3]
        end
    end

    for k in eachindex(diff_topo.bc_diffs)
        _update_patch_data_normals!(
            bc_pdatas[k], diff_topo.bc_diffs[k], geom_nd.patch_normals, coords_dim, inv_L2
        )
    end

    mon_idx = 0
    for md in diff_topo.mon_diffs
        md === nothing && continue
        mon_idx += 1
        _update_patch_data_normals!(
            mon_pdatas[mon_idx], md, geom_nd.patch_normals, coords_dim, inv_L2
        )
    end

    _compute_wlsq_qr_coeffs!(
        wlsq_coeffs, geom_nd.coords, wlsq_ops, grad_cfg, q_buf, w_buf
    )
    return nothing
end

function _clone_zero_active_buffers(act::AdjointActiveBuffers{T})::AdjointActiveBuffers{T} where {T}
    dgeom = DualGeometry{T}(
        zeros(T, size(act.geom_nd.coords)),
        zeros(T, length(act.geom_nd.volumes)),
        zeros(T, size(act.geom_nd.edge_normals)),
        [zeros(T, size(pn)) for pn in act.geom_nd.patch_normals]
    )
    dbc = BoundaryPatchData{T}[BoundaryPatchData{T}(
                                   pd.name, pd.owned_nodes, zeros(T, size(pd.owned_normals)),
                                   pd.face_v1, pd.face_v2, pd.face_v3,
                                   zeros(T, size(pd.face_areas))
                               )
                               for pd in act.bc_pdatas]
    dmon = BoundaryPatchData{T}[BoundaryPatchData{T}(
                                    pd.name, pd.owned_nodes,
                                    zeros(T, size(pd.owned_normals)),
                                    pd.face_v1, pd.face_v2, pd.face_v3,
                                    zeros(T, size(pd.face_areas))
                                )
                                for pd in act.mon_pdatas]
    dws = ResidualWorkspace{T}(size(act.ws.W, 2))
    _zero_workspace!(dws)
    return AdjointActiveBuffers{T}(
        dgeom,
        dbc,
        dmon,
        zeros(T, size(act.wlsq_coeffs)),
        zeros(T, size(act.q_buf)),
        zeros(T, length(act.w_buf)),
        dws,
        zeros(T, size(act.R_buf)),
        zeros(T, length(act.topo_vals))
    )
end
