const _SURFACE_MONITOR_TYPES = (
    "surface_integral",
    "area_average",
    "mass_flow_average",
    "mass_flow",
    "force",
    "surface_min",
    "surface_max",
    "surface_ks_max",
    "surface_ks_min"
)

const _VOLUME_MONITOR_TYPES = (
    "volume_integral",
    "volume_average",
    "volume_min",
    "volume_max",
    "volume_ks_max",
    "volume_ks_min"
)

const _COMPOSITE_MONITOR_TYPES = (
    "linear_combination",
    "ratio",
    "product",
    "power",
    "abs"
)

const _NONSMOOTH_MONITOR_TYPES = (
    "surface_min",
    "surface_max",
    "volume_min",
    "volume_max"
)

"""
    SurfaceMonitorConfig <: AbstractMonitorConfig

Boundary-patch monitor configuration (`surface_integral`, `area_average`,
`mass_flow_average`, `mass_flow`, `force`, `surface_min`, `surface_max`,
`surface_ks_max`, `surface_ks_min`).
"""
struct SurfaceMonitorConfig <: AbstractMonitorConfig
    name::String
    monitor_type::String
    field::Union{Nothing, AbstractFieldQuantity}
    patch_names::Vector{String}
    direction::SVector{3, Float64}
    ks_rho::Float64
    adjoint::Bool
    output::Bool
end

function SurfaceMonitorConfig(
        name::String,
        monitor_type::String,
        field::Union{Nothing, AbstractFieldQuantity},
        patch_names::Vector{String},
        direction::SVector{3, Float64},
        ks_rho::Float64,
        adjoint::Bool
)
    return SurfaceMonitorConfig(
        name, monitor_type, field, patch_names, direction, ks_rho, adjoint, true
    )
end

"""
    VolumeMonitorConfig <: AbstractMonitorConfig

Domain-wide volumetric monitor configuration (`volume_integral`, `volume_average`,
`volume_min`, `volume_max`, `volume_ks_max`, `volume_ks_min`).
"""
struct VolumeMonitorConfig <: AbstractMonitorConfig
    name::String
    monitor_type::String
    field::AbstractFieldQuantity
    ks_rho::Float64
    adjoint::Bool
    output::Bool
end

function VolumeMonitorConfig(
        name::String,
        monitor_type::String,
        field::AbstractFieldQuantity,
        ks_rho::Float64,
        adjoint::Bool
)
    return VolumeMonitorConfig(name, monitor_type, field, ks_rho, adjoint, true)
end

"""
    CompositeMonitorConfig <: AbstractMonitorConfig

Scalar algebraic combination over existing monitors (`linear_combination`, `ratio`,
`product`, `power`, `abs`).
"""
struct CompositeMonitorConfig <: AbstractMonitorConfig
    name::String
    monitor_type::String
    operands::Vector{String}
    weights::Vector{Float64}
    offset::Float64
    exponent::Float64
    adjoint::Bool
    output::Bool
end

function CompositeMonitorConfig(
        name::String,
        monitor_type::String,
        operands::Vector{String},
        weights::Vector{Float64},
        offset::Float64,
        exponent::Float64,
        adjoint::Bool
)
    return CompositeMonitorConfig(
        name, monitor_type, operands, weights, offset, exponent, adjoint, true
    )
end

function _parse_field_quantity(raw_field, ctx::AbstractString)::AbstractFieldQuantity
    if raw_field isa AbstractString
        return parse_component(AbstractFieldQuantity, strip(raw_field), nothing; field = ctx)
    elseif raw_field isa AbstractDict
        ftype = String(require_key(raw_field, "type", ctx))
        return parse_component(AbstractFieldQuantity, ftype, raw_field; field = "$ctx.type")
    end
    throw(ConfigError("Expected a field name string or mapping for `$ctx`, got $(repr(raw_field))."))
end

function _parse_float_vec(val, field::AbstractString)::Vector{Float64}
    if !(val isa AbstractVector)
        throw(ConfigError("Expected a sequence of numbers for `$field`, got $(repr(val))."))
    end
    return Float64[parse_float(v, "$field[$k]") for (k, v) in enumerate(val)]
end

function _parse_surface_monitor(
        name::String,
        mtype::String,
        dict::AbstractDict,
        ctx::String
)::SurfaceMonitorConfig
    patch_names = parse_string_vec(require_key(dict, "patch_name", ctx), "$ctx.patch_name")
    field = if mtype in ("mass_flow", "force")
        raw_f = get(dict, "field", nothing)
        raw_f === nothing ? nothing : _parse_field_quantity(raw_f, "$ctx.field")
    else
        _parse_field_quantity(require_key(dict, "field", ctx), "$ctx.field")
    end
    dir = if mtype == "force"
        d = parse_vec3(require_key(dict, "direction", ctx), "$ctx.direction")
        nrm = norm(d)
        nrm > 0.0 ? d / nrm : d
    elseif haskey(dict, "direction") && dict["direction"] !== nothing
        d = parse_vec3(dict["direction"], "$ctx.direction")
        nrm = norm(d)
        nrm > 0.0 ? d / nrm : d
    else
        SVector{3, Float64}(0.0, 0.0, 1.0)
    end
    ks_rho = parse_float(get(dict, "ks_rho", 50.0), "$ctx.ks_rho")
    adj = parse_bool(get(dict, "adjoint", false), "$ctx.adjoint")
    out_flag = parse_bool(get(dict, "output", true), "$ctx.output")
    return SurfaceMonitorConfig(name, mtype, field, patch_names, dir, ks_rho, adj, out_flag)
end

function _parse_volume_monitor(
        name::String,
        mtype::String,
        dict::AbstractDict,
        ctx::String
)::VolumeMonitorConfig
    field = _parse_field_quantity(require_key(dict, "field", ctx), "$ctx.field")
    ks_rho = parse_float(get(dict, "ks_rho", 50.0), "$ctx.ks_rho")
    adj = parse_bool(get(dict, "adjoint", false), "$ctx.adjoint")
    out_flag = parse_bool(get(dict, "output", true), "$ctx.output")
    return VolumeMonitorConfig(name, mtype, field, ks_rho, adj, out_flag)
end

function _parse_composite_monitor(
        name::String,
        mtype::String,
        dict::AbstractDict,
        ctx::String
)::CompositeMonitorConfig
    operands = if mtype == "ratio" && haskey(dict, "numerator") &&
                  haskey(dict, "denominator")
        String[
            String(require_key(dict, "numerator", ctx)),
            String(require_key(dict, "denominator", ctx))
        ]
    elseif mtype in ("power", "abs") && haskey(dict, "operand") &&
           dict["operand"] !== nothing
        String[String(dict["operand"])]
    else
        parse_string_vec(require_key(dict, "operands", ctx), "$ctx.operands")
    end

    weights = if haskey(dict, "weights") && dict["weights"] !== nothing
        _parse_float_vec(dict["weights"], "$ctx.weights")
    elseif mtype == "linear_combination"
        ones(Float64, length(operands))
    else
        Float64[]
    end
    offset = parse_float(get(dict, "offset", 0.0), "$ctx.offset")
    exponent = if mtype == "power"
        parse_float(require_key(dict, "exponent", ctx), "$ctx.exponent")
    else
        parse_float(get(dict, "exponent", 1.0), "$ctx.exponent")
    end
    adj = parse_bool(get(dict, "adjoint", false), "$ctx.adjoint")
    out_flag = parse_bool(get(dict, "output", true), "$ctx.output")
    return CompositeMonitorConfig(
        name, mtype, operands, weights, offset, exponent, adj, out_flag
    )
end

"""
    parse_monitors(raw_val) -> Vector{AbstractMonitorConfig}

Parse the optional top-level YAML `monitors:` sequence into typed monitor configurations.
"""
function parse_monitors(raw_val)::Vector{AbstractMonitorConfig}
    raw_val === nothing && return AbstractMonitorConfig[]
    if !(raw_val isa AbstractVector)
        throw(ConfigError("`monitors` must be a list of monitor definitions."))
    end

    out = AbstractMonitorConfig[]
    for (idx, item) in enumerate(raw_val)
        ctx = "monitors[$idx]"
        if !(item isa AbstractDict)
            throw(ConfigError("`$ctx` must be a mapping."))
        end
        name = String(strip(String(require_key(item, "name", ctx))))
        isempty(name) && throw(ConfigError("`$ctx.name` must be non-empty."))
        mtype = String(strip(String(require_key(item, "type", ctx))))
        if mtype in _SURFACE_MONITOR_TYPES
            push!(out, _parse_surface_monitor(name, mtype, item, ctx))
        elseif mtype in _VOLUME_MONITOR_TYPES
            push!(out, _parse_volume_monitor(name, mtype, item, ctx))
        elseif mtype in _COMPOSITE_MONITOR_TYPES
            push!(out, _parse_composite_monitor(name, mtype, item, ctx))
        else
            supported = vcat(
                collect(_SURFACE_MONITOR_TYPES),
                collect(_VOLUME_MONITOR_TYPES),
                collect(_COMPOSITE_MONITOR_TYPES)
            )
            throw(
                ConfigError(
                "Unknown monitor type \"$mtype\" in `$ctx`. Supported types: [$(join(supported, ", "))].",
            ),
            )
        end
    end
    return out
end
