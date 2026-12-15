"""
    WLSQOperators{T<:AbstractFloat}

Precomputed least-squares gradient reconstruction weights stored in CSR layout over
all `owned` vertices (`1:n_owned`).
"""
struct WLSQOperators{T <: AbstractFloat}
    n_owned::Int
    offsets::Vector{Int}
    neighbors::Vector{Int}
    coeffs::Matrix{T}
end

function _compute_wlsq_qr_coeffs!(
        coeffs::Matrix{T},
        coords::Matrix{T},
        offsets::Vector{Int},
        neighbors::Vector{Int},
        n_owned::Int,
        grad_cfg::WLSQGradientConfig,
        q_buf::Matrix{T},
        w_buf::Vector{T}
) where {T}
    p_exp = T(grad_cfg.weight_power)
    use_weights = grad_cfg.weighted && p_exp != zero(T)

    @inbounds for i in 1:n_owned
        r_start = offsets[i]
        r_end = offsets[i + 1] - 1
        m = r_end - r_start + 1
        xi1, xi2, xi3 = coords[1, i], coords[2, i], coords[3, i]

        for k in 1:m
            pos = r_start + k - 1
            j = neighbors[pos]
            dx1 = coords[1, j] - xi1
            dx2 = coords[2, j] - xi2
            dx3 = coords[3, j] - xi3
            dist = sqrt(dx1 * dx1 + dx2 * dx2 + dx3 * dx3)
            wk = use_weights ? dist^(-p_exp) : one(T)
            w_buf[k] = wk
            q_buf[1, k] = wk * dx1
            q_buf[2, k] = wk * dx2
            q_buf[3, k] = wk * dx3
        end

        # 3-column Modified Gram-Schmidt QR (zero LAPACK calls, exact reverse AD).
        s11 = zero(T)
        for k in 1:m
            s11 += q_buf[1, k]^2
        end
        r11 = sqrt(s11)
        inv_r11 = one(T) / r11
        for k in 1:m
            q_buf[1, k] *= inv_r11
        end

        r12 = zero(T)
        for k in 1:m
            r12 += q_buf[1, k] * q_buf[2, k]
        end
        s22 = zero(T)
        for k in 1:m
            v = q_buf[2, k] - r12 * q_buf[1, k]
            q_buf[2, k] = v
            s22 += v * v
        end
        r22 = sqrt(s22)
        inv_r22 = one(T) / r22
        for k in 1:m
            q_buf[2, k] *= inv_r22
        end

        r13 = zero(T)
        for k in 1:m
            r13 += q_buf[1, k] * q_buf[3, k]
        end
        for k in 1:m
            q_buf[3, k] -= r13 * q_buf[1, k]
        end
        r23 = zero(T)
        for k in 1:m
            r23 += q_buf[2, k] * q_buf[3, k]
        end
        s33 = zero(T)
        for k in 1:m
            v = q_buf[3, k] - r23 * q_buf[2, k]
            q_buf[3, k] = v
            s33 += v * v
        end
        r33 = sqrt(s33)
        inv_r33 = one(T) / r33
        for k in 1:m
            q_buf[3, k] *= inv_r33
        end

        # Back-substitute R⁻¹ * Qᵀ * diag(w) without temporary matrices.
        for k in 1:m
            c3 = q_buf[3, k] * inv_r33
            c2 = (q_buf[2, k] - r23 * c3) * inv_r22
            c1 = (q_buf[1, k] - r12 * c2 - r13 * c3) * inv_r11
            wk = w_buf[k]
            pos = r_start + k - 1
            coeffs[1, pos] = c1 * wk
            coeffs[2, pos] = c2 * wk
            coeffs[3, pos] = c3 * wk
        end
    end
    return nothing
end

@inline function _compute_wlsq_qr_coeffs!(
        coeffs::Matrix{T},
        coords::Matrix{T},
        wlsq::WLSQOperators{T},
        grad_cfg::WLSQGradientConfig,
        q_buf::Matrix{T},
        w_buf::Vector{T}
) where {T}
    return _compute_wlsq_qr_coeffs!(
        coeffs, coords, wlsq.offsets, wlsq.neighbors, wlsq.n_owned, grad_cfg, q_buf, w_buf
    )
end

function _build_wlsq_operators(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        grad_cfg::WLSQGradientConfig
)::WLSQOperators{T} where {T <: AbstractFloat}
    grad_cfg.solver == "qr" ||
        error("WLSQ solver \"$(grad_cfg.solver)\" is not implemented yet (use \"qr\").")

    n_owned = dmesh.n_owned
    topo = dmesh.topo
    coords = geom_nd.coords

    offsets = Vector{Int}(undef, n_owned + 1)
    offsets[1] = 1
    max_deg = 0
    @inbounds for i in 1:n_owned
        deg = topo.node_edge_offsets[i + 1] - topo.node_edge_offsets[i]
        offsets[i + 1] = offsets[i] + deg
        max_deg = max(max_deg, deg)
    end

    nnz = offsets[end] - 1
    neighbors = Vector{Int}(undef, nnz)
    coeffs = Matrix{T}(undef, 3, nnz)

    for i in 1:n_owned
        r_start = topo.node_edge_offsets[i]
        r_end = topo.node_edge_offsets[i + 1] - 1
        m = r_end - r_start + 1
        m >= 3 || error("Vertex $i has only $m neighbors; cannot fit 3D WLSQ gradient.")

        xi = SVector{3, T}(coords[1, i], coords[2, i], coords[3, i])
        out_start = offsets[i]
        @inbounds for k in 1:m
            j = topo.node_neighbors[r_start + k - 1]
            neighbors[out_start + k - 1] = j
            dx = SVector{3, T}(coords[1, j], coords[2, j], coords[3, j]) - xi
            norm(dx) > zero(T) || error("Zero-length edge ($i, $j) in WLSQ stencil.")
        end
    end

    q_buf = Matrix{T}(undef, 3, max(1, max_deg))
    w_buf = Vector{T}(undef, max(1, max_deg))
    _compute_wlsq_qr_coeffs!(
        coeffs, coords, offsets, neighbors, n_owned, grad_cfg, q_buf, w_buf
    )

    return WLSQOperators{T}(n_owned, offsets, neighbors, coeffs)
end

"""
    build_wlsq_operators(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig,
    ) -> WLSQOperators{T}

Precompute geometric least-squares gradient weights via 3-column Modified Gram-Schmidt QR
factorization for every `owned` vertex using its edge-connected 1-ring neighborhood.
"""
function build_wlsq_operators(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig
)::WLSQOperators{T} where {T <: AbstractFloat}
    grad = cfg.physics.gradient
    grad isa WLSQGradientConfig ||
        error("Gradient model $(typeof(grad)) is not implemented yet.")
    return _build_wlsq_operators(dmesh, geom_nd, grad)
end

"""
    compute_gradients!(∇W::Array{T, 3}, W::AbstractMatrix{T}, ops::WLSQOperators{T})

Evaluate the 3D gradient `∇W` (`3 × 5 × n_local`) of primitive variables `W` (`5 × n_local`)
on all `owned` nodes (`1:ops.n_owned`) using precomputed WLSQ operators `ops`.
"""
function compute_gradients!(
        ∇W::Array{T, 3},
        W::AbstractMatrix{T},
        ops::WLSQOperators{T}
) where {T}
    # Manually unrolled across the 5 primitive components so each neighbor index and
    # geometric weight triplet (cx, cy, cz) is loaded once per edge instead of 5×
    # (1.88× faster primal and 15% faster Enzyme Forward-AD than an outer `for q in 1:5` loop).
    @inbounds for i in 1:(ops.n_owned)
        w1i = W[1, i]
        w2i = W[2, i]
        w3i = W[3, i]
        w4i = W[4, i]
        w5i = W[5, i]

        g1x = g1y = g1z = zero(T)
        g2x = g2y = g2z = zero(T)
        g3x = g3y = g3z = zero(T)
        g4x = g4y = g4z = zero(T)
        g5x = g5y = g5z = zero(T)

        for pos in (ops.offsets[i]):(ops.offsets[i + 1] - 1)
            j = ops.neighbors[pos]
            cx = ops.coeffs[1, pos]
            cy = ops.coeffs[2, pos]
            cz = ops.coeffs[3, pos]

            d1 = W[1, j] - w1i
            d2 = W[2, j] - w2i
            d3 = W[3, j] - w3i
            d4 = W[4, j] - w4i
            d5 = W[5, j] - w5i

            g1x += cx * d1
            g1y += cy * d1
            g1z += cz * d1
            g2x += cx * d2
            g2y += cy * d2
            g2z += cz * d2
            g3x += cx * d3
            g3y += cy * d3
            g3z += cz * d3
            g4x += cx * d4
            g4y += cy * d4
            g4z += cz * d4
            g5x += cx * d5
            g5y += cy * d5
            g5z += cz * d5
        end

        ∇W[1, 1, i] = g1x
        ∇W[2, 1, i] = g1y
        ∇W[3, 1, i] = g1z
        ∇W[1, 2, i] = g2x
        ∇W[2, 2, i] = g2y
        ∇W[3, 2, i] = g2z
        ∇W[1, 3, i] = g3x
        ∇W[2, 3, i] = g3y
        ∇W[3, 3, i] = g3z
        ∇W[1, 4, i] = g4x
        ∇W[2, 4, i] = g4y
        ∇W[3, 4, i] = g4z
        ∇W[1, 5, i] = g5x
        ∇W[2, 5, i] = g5y
        ∇W[3, 5, i] = g5z
    end
    return ∇W
end
