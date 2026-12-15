"""
    MetadataConfig

Simulation metadata block (`name` and `description`).
"""
struct MetadataConfig
    name::String
    description::String
end

function MetadataConfig(dict::AbstractDict)
    name = String(get(dict, "name", "unnamed_simulation"))
    desc = String(get(dict, "description", ""))
    return MetadataConfig(name, desc)
end

"""
    StarCGNSReader <: AbstractMeshReader

Mesh reader for Simcenter STAR-CCM+ HDF5-backed `.cgns` files.
"""
struct StarCGNSReader <: AbstractMeshReader end

config_name(::Type{StarCGNSReader}) = "StarCGNS"
from_config(::Type{StarCGNSReader}, ::AbstractDict) = StarCGNSReader()

"""
    MeshZoneConfig

Configuration for a single mesh zone and its reader settings.
"""
struct MeshZoneConfig{R <: AbstractMeshReader}
    name::String
    mesh_file::String
    reader::R
    unit::String
    unit_scale::Float64
end

function MeshZoneConfig(dict::AbstractDict; base_dir::AbstractString = pwd())
    name = String(require_key(dict, "name", "mesh.zones"))
    raw_file = String(require_key(dict, "mesh_file", "mesh.zones[$name]"))
    mesh_file = isabspath(raw_file) ? raw_file : normpath(joinpath(base_dir, raw_file))
    reader_name = String(require_key(dict, "mesh_reader", "mesh.zones[$name]"))
    reader = parse_component(
        AbstractMeshReader,
        reader_name,
        get(dict, "reader_properties", nothing);
        field = "mesh.zones[$name].mesh_reader"
    )
    unit = String(get(dict, "unit", "m"))
    unit_scale = unit_to_meters(unit)
    return MeshZoneConfig(name, mesh_file, reader, unit, unit_scale)
end

"""
    PatchSideConfig

One side of a mesh interface linking a `zone` to one or more `patch_names`.
"""
struct PatchSideConfig
    zone::String
    patch_names::Vector{String}
end

function PatchSideConfig(dict::AbstractDict, context::AbstractString)
    zone = String(require_key(dict, "zone", context))
    raw_patches = require_key(dict, "patch_name", context)
    patches = parse_string_vec(raw_patches, "$context.patch_name")
    return PatchSideConfig(zone, patches)
end

"""
    TranslationalPeriodicConfig <: AbstractInterfaceConfig

Translational periodic boundary pair configuration. When `pitch === nothing`,
the translation vector is inferred automatically from patch centroids.
"""
struct TranslationalPeriodicConfig <: AbstractInterfaceConfig
    name::String
    pitch::Union{Nothing, SVector{3, Float64}}
    side_a::PatchSideConfig
    side_b::PatchSideConfig
end

config_name(::Type{TranslationalPeriodicConfig}) = "translational_periodic"

function from_config(
        ::Type{TranslationalPeriodicConfig},
        dict::AbstractDict;
        name::AbstractString = "periodic"
)
    ctx = "mesh.interfaces[$name]"
    raw_pitch = get(dict, "pitch", "auto")
    pitch = if raw_pitch === nothing ||
               (raw_pitch isa AbstractString && lowercase(strip(raw_pitch)) == "auto")
        nothing
    else
        parse_vec3(raw_pitch, "$ctx.pitch")
    end

    pair = require_key(dict, "patch_pair", ctx)
    if !(pair isa AbstractVector) || length(pair) != 2
        throw(ConfigError("`$ctx.patch_pair` must contain exactly 2 patch sides."))
    end
    side_a = PatchSideConfig(pair[1], "$ctx.patch_pair[1]")
    side_b = PatchSideConfig(pair[2], "$ctx.patch_pair[2]")
    return TranslationalPeriodicConfig(String(name), pitch, side_a, side_b)
end

"""
    MeshConfig

Top-level mesh zones and interfaces configuration.
"""
struct MeshConfig
    zones::Vector{MeshZoneConfig}
    interfaces::Vector{AbstractInterfaceConfig}
end

function MeshConfig(dict::AbstractDict; base_dir::AbstractString = pwd())
    raw_zones = require_key(dict, "zones", "mesh")
    if !(raw_zones isa AbstractVector) || isempty(raw_zones)
        throw(ConfigError("`mesh.zones` must be a non-empty list."))
    end
    zones = MeshZoneConfig[MeshZoneConfig(z; base_dir = base_dir) for z in raw_zones]

    interfaces = AbstractInterfaceConfig[]
    raw_ifaces = get(dict, "interfaces", nothing)
    if raw_ifaces !== nothing
        if !(raw_ifaces isa AbstractVector)
            throw(ConfigError("`mesh.interfaces` must be a list."))
        end
        for item in raw_ifaces
            iname = String(get(item, "name", "interface"))
            itype = String(require_key(item, "type", "mesh.interfaces[$iname]"))
            push!(
                interfaces,
                parse_component(
                    AbstractInterfaceConfig,
                    itype,
                    item;
                    field = "mesh.interfaces[$iname].type",
                    name = iname
                )
            )
        end
    end
    return MeshConfig(zones, interfaces)
end

_validate_interface(::AbstractInterfaceConfig, ::AbstractSet{String}) = nothing

function _validate_interface(
        iface::TranslationalPeriodicConfig, zone_names::AbstractSet{String}
)
    if !(iface.side_a.zone in zone_names)
        throw(
            ConfigError(
            "Periodic interface \"$(iface.name)\" references unknown zone \"$(iface.side_a.zone)\".",
        ),
        )
    end
    if !(iface.side_b.zone in zone_names)
        throw(
            ConfigError(
            "Periodic interface \"$(iface.name)\" references unknown zone \"$(iface.side_b.zone)\".",
        ),
        )
    end
    if isempty(iface.side_a.patch_names) || isempty(iface.side_b.patch_names)
        throw(
            ConfigError(
            "Periodic interface \"$(iface.name)\" must specify non-empty patch lists on both sides.",
        ),
        )
    end
    return nothing
end

function validate_component(mesh::MeshConfig, ::AbstractString = "")
    zone_names = Set{String}()
    for z in mesh.zones
        if z.name in zone_names
            throw(ConfigError("Duplicate mesh zone name \"$(z.name)\"."))
        end
        push!(zone_names, z.name)
    end
    for iface in mesh.interfaces
        _validate_interface(iface, zone_names)
    end
    return nothing
end
