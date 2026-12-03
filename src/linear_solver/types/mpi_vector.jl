"""
    MPIVector{T<:AbstractFloat} <: AbstractVector{T}

Lightweight distributed column-vector wrapper storing rank-local `owned` DOF entries
(`5 × n_owned`) alongside `MPI.Comm`, overloading `LinearAlgebra` and `Krylov.jl`
vector primitives for MPI-parallel Krylov solves.
"""
struct MPIVector{T <: AbstractFloat} <: AbstractVector{T}
    data::Vector{T}
    comm::MPI.Comm
end

Base.size(x::MPIVector) = size(x.data)
Base.length(x::MPIVector) = length(x.data)
Base.IndexStyle(::Type{<:MPIVector}) = IndexLinear()
@inline Base.getindex(x::MPIVector, i::Int) = @inbounds x.data[i]

@inline function Base.setindex!(x::MPIVector{T}, v, i::Int) where {T}
    @inbounds x.data[i] = T(v)
    return x
end

Base.similar(x::MPIVector) = MPIVector(similar(x.data), x.comm)
function Base.similar(x::MPIVector, ::Type{S}, dims::Dims) where {S}
    MPIVector(similar(x.data, S, dims), x.comm)
end
Base.copy(x::MPIVector) = MPIVector(copy(x.data), x.comm)

function Base.copyto!(y::MPIVector{T}, x::MPIVector{T}) where {T}
    copyto!(y.data, x.data)
    return y
end

function Base.copyto!(y::MPIVector{T}, x::AbstractVector) where {T}
    copyto!(y.data, x)
    return y
end

function Base.fill!(x::MPIVector{T}, val) where {T}
    fill!(x.data, T(val))
    return x
end

@inline function _mpi_local_dot(n::Integer, x::Vector{T}, y::Vector{T})::T where {T}
    s = zero(T)
    @inbounds @simd for i in 1:n
        s += x[i] * y[i]
    end
    return s
end

@inline function _mpi_dot(
        n::Integer,
        x::Vector{T},
        y::Vector{T},
        comm::MPI.Comm
)::T where {T}
    loc = _mpi_local_dot(n, x, y)
    return comm != MPI.COMM_NULL ? MPI.Allreduce(loc, +, comm) : loc
end

function LinearAlgebra.dot(x::MPIVector{T}, y::MPIVector{T})::T where {T}
    return _mpi_dot(length(x.data), x.data, y.data, x.comm)
end

function LinearAlgebra.norm(x::MPIVector{T})::T where {T}
    s2 = _mpi_dot(length(x.data), x.data, x.data, x.comm)
    return sqrt(s2)
end

function LinearAlgebra.rmul!(x::MPIVector{T}, s::Number) where {T}
    st = T(s)
    xd = x.data
    @inbounds @simd for i in eachindex(xd)
        xd[i] *= st
    end
    return x
end

function LinearAlgebra.axpy!(s::Number, x::MPIVector{T}, y::MPIVector{T}) where {T}
    st = T(s)
    xd = x.data
    yd = y.data
    @inbounds @simd for i in eachindex(yd)
        yd[i] += st * xd[i]
    end
    return y
end

function LinearAlgebra.axpby!(s::Number, x::MPIVector{T}, t::Number, y::MPIVector{T}) where {T}
    st = T(s)
    tt = T(t)
    xd = x.data
    yd = y.data
    @inbounds @simd for i in eachindex(yd)
        yd[i] = st * xd[i] + tt * yd[i]
    end
    return y
end

# Krylov.jl primitive overrides for distributed MPI inner products and zero-alloc SIMD kernels.
Krylov.ktypeof(v::MPIVector) = typeof(v)

@inline function Krylov.kdot(
        n::Integer,
        x::MPIVector{T},
        y::MPIVector{T}
)::T where {T <: AbstractFloat}
    return _mpi_dot(n, x.data, y.data, x.comm)
end

@inline function Krylov.knorm(n::Integer, x::MPIVector{T})::T where {T <: AbstractFloat}
    return sqrt(_mpi_dot(n, x.data, x.data, x.comm))
end

@inline function Krylov.kscal!(n::Integer, s::T, x::MPIVector{T}) where {T <: AbstractFloat}
    xd = x.data
    @inbounds @simd for i in 1:n
        xd[i] *= s
    end
    return x
end

@inline function Krylov.kdiv!(n::Integer, x::MPIVector{T}, s::T) where {T <: AbstractFloat}
    return Krylov.kscal!(n, one(T) / s, x)
end

@inline function Krylov.kcopy!(
        ::Integer,
        y::MPIVector{T},
        x::MPIVector{T}
) where {T <: AbstractFloat}
    copyto!(y.data, x.data)
    return y
end

@inline function Krylov.kscalcopy!(
        n::Integer,
        y::MPIVector{T},
        s::T,
        x::MPIVector{T}
) where {T <: AbstractFloat}
    yd = y.data
    xd = x.data
    @inbounds @simd for i in 1:n
        yd[i] = s * xd[i]
    end
    return y
end

@inline function Krylov.kdivcopy!(
        n::Integer,
        y::MPIVector{T},
        x::MPIVector{T},
        s::T
) where {T <: AbstractFloat}
    inv_s = one(T) / s
    yd = y.data
    xd = x.data
    @inbounds @simd for i in 1:n
        yd[i] = xd[i] * inv_s
    end
    return y
end

@inline function Krylov.kaxpy!(
        n::Integer,
        s::T,
        x::MPIVector{T},
        y::MPIVector{T}
) where {T <: AbstractFloat}
    xd = x.data
    yd = y.data
    @inbounds @simd for i in 1:n
        yd[i] += s * xd[i]
    end
    return y
end

@inline function Krylov.kaxpby!(
        n::Integer,
        s::T,
        x::MPIVector{T},
        t::T,
        y::MPIVector{T}
) where {T <: AbstractFloat}
    xd = x.data
    yd = y.data
    @inbounds @simd for i in 1:n
        yd[i] = s * xd[i] + t * yd[i]
    end
    return y
end

@inline function Krylov.kfill!(x::MPIVector{T}, val::T) where {T <: AbstractFloat}
    fill!(x.data, val)
    return x
end
