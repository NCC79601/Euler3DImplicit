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

"""
    build_wlsq_operators(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        grad_cfg::WLSQGradientConfig,
    ) -> WLSQOperators{T}
    build_wlsq_operators(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig,
    ) -> WLSQOperators{T}

Precompute geometric least-squares gradient weights via Householder QR factorization for
every `owned` vertex using its edge-connected 1-ring neighborhood.
"""
function build_wlsq_operators(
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
    @inbounds for i in 1:n_owned
        deg = topo.node_edge_offsets[i + 1] - topo.node_edge_offsets[i]
        offsets[i + 1] = offsets[i] + deg
    end

    nnz = offsets[end] - 1
    neighbors = Vector{Int}(undef, nnz)
    coeffs = Matrix{T}(undef, 3, nnz)

    p_exp = T(grad_cfg.weight_power)
    use_weights = grad_cfg.weighted && p_exp != zero(T)

    for i in 1:n_owned
        r_start = topo.node_edge_offsets[i]
        r_end = topo.node_edge_offsets[i + 1] - 1
        m = r_end - r_start + 1
        m >= 3 || error("Vertex $i has only $m neighbors; cannot fit 3D WLSQ gradient.")

        xi = SVector{3, T}(coords[1, i], coords[2, i], coords[3, i])
        A = Matrix{T}(undef, m, 3)
        w = Vector{T}(undef, m)
        out_start = offsets[i]

        @inbounds for k in 1:m
            j = topo.node_neighbors[r_start + k - 1]
            neighbors[out_start + k - 1] = j
            dx = SVector{3, T}(coords[1, j], coords[2, j], coords[3, j]) - xi
            dist = norm(dx)
            dist > zero(T) || error("Zero-length edge ($i, $j) in WLSQ stencil.")
            wk = use_weights ? dist^(-p_exp) : one(T)
            w[k] = wk
            A[k, 1] = wk * dx[1]
            A[k, 2] = wk * dx[2]
            A[k, 3] = wk * dx[3]
        end

        F = qr(A)
        Q = Matrix(F.Q)
        R_tri = UpperTriangular(F.R)
        # C = R⁻¹ * Qᵀ gives g = C * (w .* ΔW); fold w[k] into column k of C.
        C = R_tri \ transpose(Q)
        @inbounds for k in 1:m
            wk = w[k]
            pos = out_start + k - 1
            coeffs[1, pos] = C[1, k] * wk
            coeffs[2, pos] = C[2, k] * wk
            coeffs[3, pos] = C[3, k] * wk
        end
    end

    return WLSQOperators{T}(n_owned, offsets, neighbors, coeffs)
end

function build_wlsq_operators(
        dmesh::DistributedMesh{T},
        geom_nd::DualGeometry{T},
        cfg::SimulationConfig
)::WLSQOperators{T} where {T <: AbstractFloat}
    grad = cfg.physics.gradient
    grad isa WLSQGradientConfig ||
        error("Gradient model $(typeof(grad)) is not implemented yet.")
    return build_wlsq_operators(dmesh, geom_nd, grad)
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
