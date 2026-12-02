"""
CGNS standard element type codes used for unstructured cells and boundary faces.
"""
const CGNS_TRI_3 = UInt8(5)
const CGNS_QUAD_4 = UInt8(7)
const CGNS_TETRA_4 = UInt8(10)
const CGNS_PYRA_5 = UInt8(12)
const CGNS_PENTA_6 = UInt8(14)
const CGNS_HEXA_8 = UInt8(17)
const CGNS_MIXED = UInt8(20)

"""
    cgns_num_nodes(etype::UInt8) -> Int

Return the fixed vertex count for standard 2D/3D CGNS element code `etype`.
"""
@inline function cgns_num_nodes(etype::UInt8)::Int
    etype == CGNS_TRI_3 && return 3
    etype == CGNS_QUAD_4 && return 4
    etype == CGNS_TETRA_4 && return 4
    etype == CGNS_PYRA_5 && return 5
    etype == CGNS_PENTA_6 && return 6
    etype == CGNS_HEXA_8 && return 8
    throw(ArgumentError("Unsupported CGNS element type code: $(Int(etype))."))
end

"""
    BoundaryPatch

Flat CSR storage of surface faces belonging to a named boundary patch.
"""
struct BoundaryPatch
    name::String
    face_types::Vector{UInt8}
    face_nodes::Vector{Int}
    face_offsets::Vector{Int}
end

"""
    n_faces(patch::BoundaryPatch) -> Int

Return the number of surface faces in `patch`.
"""
@inline n_faces(patch::BoundaryPatch)::Int = length(patch.face_types)

"""
    patch_face_vertices(patch::BoundaryPatch, f::Int) -> SubArray

Return a zero-allocation view of the vertex indices forming face `f` of `patch`.
"""
@inline function patch_face_vertices(patch::BoundaryPatch, f::Int)
    return @view patch.face_nodes[patch.face_offsets[f]:(patch.face_offsets[f + 1] - 1)]
end

"""
    RawMesh{T<:AbstractFloat}

Unstructured global mesh with separated coordinates, CSR volume cell connectivity,
and named surface boundary patches.
"""
struct RawMesh{T <: AbstractFloat}
    coords::Matrix{T}
    cell_types::Vector{UInt8}
    cell_nodes::Vector{Int}
    cell_offsets::Vector{Int}
    patches::Dict{String, BoundaryPatch}
end

"""
    n_nodes(mesh::RawMesh) -> Int

Return the total number of mesh vertices.
"""
@inline n_nodes(mesh::RawMesh)::Int = size(mesh.coords, 2)

"""
    n_cells(mesh::RawMesh) -> Int

Return the total number of volume elements.
"""
@inline n_cells(mesh::RawMesh)::Int = length(mesh.cell_types)

"""
    node_coord(mesh::RawMesh{T}, i::Int) -> SVector{3, T}

Return the 3D coordinate vector of vertex `i` as a stack-allocated `SVector{3, T}`.
"""
@inline function node_coord(mesh::RawMesh{T}, i::Int) where {T}
    return SVector{3, T}(mesh.coords[1, i], mesh.coords[2, i], mesh.coords[3, i])
end

"""
    cell_vertices(mesh::RawMesh, c::Int) -> SubArray

Return a zero-allocation view of the vertex indices belonging to volume cell `c`.
"""
@inline function cell_vertices(mesh::RawMesh, c::Int)
    return @view mesh.cell_nodes[mesh.cell_offsets[c]:(mesh.cell_offsets[c + 1] - 1)]
end
