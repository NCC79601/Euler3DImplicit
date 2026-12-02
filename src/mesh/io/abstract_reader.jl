"""
    read_mesh(reader::AbstractMeshReader, path::AbstractString; unit_scale::Float64=1.0) -> RawMesh{Float64}
    read_mesh(cfg::SimulationConfig; zone_index::Int=1) -> RawMesh{Float64}

Read an unstructured mesh using `reader` from `path` (scaling coordinates by `unit_scale`),
or read zone `zone_index` directly from a parsed `SimulationConfig`.
"""
function read_mesh end

function read_mesh(cfg::SimulationConfig; zone_index::Int = 1)::RawMesh{Float64}
    zone = cfg.mesh.zones[zone_index]
    return read_mesh(zone.reader, zone.mesh_file; unit_scale = zone.unit_scale)
end
