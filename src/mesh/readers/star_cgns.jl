@inline function _read_cgns_label(obj)::String
    haskey(attrs(obj), "label") || return ""
    val = read_attribute(obj, "label")
    if val isa AbstractVector{UInt8} || val isa AbstractVector{Int8}
        bytes = reinterpret(UInt8, val)
        nul = findfirst(==(0x00), bytes)
        return String(nul === nothing ? bytes : bytes[1:(nul - 1)])
    end
    return string(val)
end

@inline function _read_cgns_string_data(group)::String
    raw = read(group[" data"])
    if raw isa AbstractVector{UInt8} || raw isa AbstractVector{Int8}
        bytes = reinterpret(UInt8, raw)
        nul = findfirst(==(0x00), bytes)
        return String(nul === nothing ? bytes : bytes[1:(nul - 1)])
    end
    return string(raw)
end

@inline function _is_volume_element(etype::UInt8)::Bool
    return etype in (CGNS_TETRA_4, CGNS_PYRA_5, CGNS_PENTA_6, CGNS_HEXA_8)
end

@inline function _is_surface_element(etype::UInt8)::Bool
    return etype in (CGNS_TRI_3, CGNS_QUAD_4)
end

function _find_cgns_base_and_zone(file::HDF5.File)
    base_group = nothing
    for key in keys(file)
        child = file[key]
        if child isa HDF5.Group && _read_cgns_label(child) == "CGNSBase_t"
            base_group = child
            break
        end
    end
    base_group === nothing && error("No `CGNSBase_t` group found in CGNS file.")

    zone_group = nothing
    for key in keys(base_group)
        child = base_group[key]
        if child isa HDF5.Group && _read_cgns_label(child) == "Zone_t"
            zone_group = child
            break
        end
    end
    zone_group === nothing && error("No `Zone_t` group found in CGNS base.")
    return base_group, zone_group
end

function _parse_element_section!(
        cell_types::Vector{UInt8},
        cell_nodes::Vector{Int},
        cell_offsets::Vector{Int},
        face_map::Dict{Int, Tuple{UInt8, NTuple{4, Int}}},
        sec_group::HDF5.Group
)
    sec_meta = read(sec_group[" data"])
    etype = UInt8(sec_meta[1])
    erange = Int.(vec(read(sec_group["ElementRange"][" data"])))
    e_start, e_end = erange[1], erange[2]
    conn = Int.(vec(read(sec_group["ElementConnectivity"][" data"])))

    if etype == CGNS_MIXED
        idx = 1
        for eid in e_start:e_end
            elem_code = UInt8(conn[idx])
            idx += 1
            nv = cgns_num_nodes(elem_code)
            if _is_volume_element(elem_code)
                push!(cell_types, elem_code)
                for k in 0:(nv - 1)
                    push!(cell_nodes, conn[idx + k])
                end
                push!(cell_offsets, length(cell_nodes) + 1)
            elseif _is_surface_element(elem_code)
                v4 = nv == 4 ? conn[idx + 3] : 0
                face_map[eid] = (elem_code, (conn[idx], conn[idx + 1], conn[idx + 2], v4))
            else
                error("Unsupported element code $(Int(elem_code)) inside MIXED section.")
            end
            idx += nv
        end
    elseif _is_volume_element(etype)
        nv = cgns_num_nodes(etype)
        n_elems = e_end - e_start + 1
        length(conn) == n_elems * nv ||
            error("ElementConnectivity length mismatch for volume section.")
        sizehint!(cell_types, length(cell_types) + n_elems)
        sizehint!(cell_nodes, length(cell_nodes) + length(conn))
        sizehint!(cell_offsets, length(cell_offsets) + n_elems)
        idx = 1
        for _ in 1:n_elems
            push!(cell_types, etype)
            for k in 0:(nv - 1)
                push!(cell_nodes, conn[idx + k])
            end
            push!(cell_offsets, length(cell_nodes) + 1)
            idx += nv
        end
    elseif _is_surface_element(etype)
        nv = cgns_num_nodes(etype)
        n_elems = e_end - e_start + 1
        length(conn) == n_elems * nv ||
            error("ElementConnectivity length mismatch for surface section.")
        idx = 1
        for eid in e_start:e_end
            v4 = nv == 4 ? conn[idx + 3] : 0
            face_map[eid] = (etype, (conn[idx], conn[idx + 1], conn[idx + 2], v4))
            idx += nv
        end
    end
    return nothing
end

function _build_patch_from_eids(
        patch_name::String,
        eids::AbstractVector{Int},
        face_map::Dict{Int, Tuple{UInt8, NTuple{4, Int}}}
)::BoundaryPatch
    ftypes = Vector{UInt8}(undef, length(eids))
    fnodes = Int[]
    foffsets = Vector{Int}(undef, length(eids) + 1)
    sizehint!(fnodes, 3 * length(eids))
    foffsets[1] = 1
    for (i, eid) in enumerate(eids)
        haskey(face_map, eid) ||
            error("Boundary patch \"$patch_name\" references missing surface element $eid.")
        etype, verts = face_map[eid]
        nv = cgns_num_nodes(etype)
        ftypes[i] = etype
        for k in 1:nv
            push!(fnodes, verts[k])
        end
        foffsets[i + 1] = length(fnodes) + 1
    end
    return BoundaryPatch(patch_name, ftypes, fnodes, foffsets)
end

"""
    read_mesh(reader::StarCGNSReader, path::AbstractString; unit_scale::Float64=1.0) -> RawMesh{Float64}

Read an unstructured STAR-CCM+ HDF5 `.cgns` mesh from `path` and scale vertex
coordinates by `unit_scale`.
"""
function read_mesh(
        ::StarCGNSReader,
        path::AbstractString;
        unit_scale::Float64 = 1.0
)::RawMesh{Float64}
    isfile(path) || throw(SystemError("Mesh file not found: $path", 2))
    return h5open(path, "r") do file
        _, zone = _find_cgns_base_and_zone(file)
        zone_type = haskey(zone, "ZoneType") ? _read_cgns_string_data(zone["ZoneType"]) : ""
        if !isempty(zone_type) && zone_type != "Unstructured"
            error("Only Unstructured CGNS zones are supported, got \"$zone_type\".")
        end

        zone_dims = Int.(vec(read(zone[" data"])))
        n_verts = zone_dims[1]
        n_vol_expected = zone_dims[2]

        # Read GridCoordinates and pack into 3 × n_verts column-major matrix.
        gc = zone["GridCoordinates"]
        cx = Float64.(vec(read(gc["CoordinateX"][" data"])))
        cy = Float64.(vec(read(gc["CoordinateY"][" data"])))
        cz = Float64.(vec(read(gc["CoordinateZ"][" data"])))
        length(cx) == n_verts || error("CoordinateX length $(length(cx)) != $n_verts.")
        coords = Matrix{Float64}(undef, 3, n_verts)
        @inbounds for i in 1:n_verts
            coords[1, i] = cx[i] * unit_scale
            coords[2, i] = cy[i] * unit_scale
            coords[3, i] = cz[i] * unit_scale
        end

        # Parse all Elements_t sections (volume cells and boundary surface elements).
        cell_types = UInt8[]
        cell_nodes = Int[]
        cell_offsets = Int[1]
        face_map = Dict{Int, Tuple{UInt8, NTuple{4, Int}}}()
        surface_sections = Tuple{String, UnitRange{Int}}[]

        for key in keys(zone)
            child = zone[key]
            if child isa HDF5.Group && _read_cgns_label(child) == "Elements_t"
                _parse_element_section!(
                    cell_types, cell_nodes, cell_offsets, face_map, child)
                sec_meta = read(child[" data"])
                etype = UInt8(sec_meta[1])
                if _is_surface_element(etype)
                    er = Int.(vec(read(child["ElementRange"][" data"])))
                    push!(surface_sections, (String(key), er[1]:er[2]))
                end
            end
        end

        length(cell_types) == n_vol_expected || error(
            "Read $(length(cell_types)) volume cells, expected $n_vol_expected from Zone_t.",
        )

        # Prefer ZoneBC definitions (FaceCenter PointRange / PointList); fall back to surface sections.
        patches = Dict{String, BoundaryPatch}()
        if haskey(zone, "ZoneBC")
            zbc = zone["ZoneBC"]
            for key in keys(zbc)
                bc_grp = zbc[key]
                bc_grp isa HDF5.Group || continue
                _read_cgns_label(bc_grp) == "BC_t" || continue
                eids = if haskey(bc_grp, "PointRange")
                    pr = Int.(vec(read(bc_grp["PointRange"][" data"])))
                    collect(pr[1]:pr[2])
                elseif haskey(bc_grp, "ElementRange")
                    er = Int.(vec(read(bc_grp["ElementRange"][" data"])))
                    collect(er[1]:er[2])
                elseif haskey(bc_grp, "PointList")
                    Int.(vec(read(bc_grp["PointList"][" data"])))
                elseif haskey(bc_grp, "ElementList")
                    Int.(vec(read(bc_grp["ElementList"][" data"])))
                else
                    error("BC_t \"$key\" has no PointRange/ElementRange/PointList.")
                end
                pname = String(key)
                patches[pname] = _build_patch_from_eids(pname, eids, face_map)
            end
        else
            for (pname, erange) in surface_sections
                patches[pname] = _build_patch_from_eids(pname, collect(erange), face_map)
            end
        end

        return RawMesh{Float64}(coords, cell_types, cell_nodes, cell_offsets, patches)
    end
end
