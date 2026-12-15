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
    ks_rho = optional_float(dict, "ks_rho", 50.0, "$ctx.ks_rho")
    adj = optional_bool(dict, "adjoint", false, "$ctx.adjoint")
    out_flag = optional_bool(dict, "output", true, "$ctx.output")
    return SurfaceMonitorConfig(name, mtype, field, patch_names, dir, ks_rho, adj, out_flag)
end

function _parse_volume_monitor(
        name::String,
        mtype::String,
        dict::AbstractDict,
        ctx::String
)::VolumeMonitorConfig
    field = _parse_field_quantity(require_key(dict, "field", ctx), "$ctx.field")
    ks_rho = optional_float(dict, "ks_rho", 50.0, "$ctx.ks_rho")
    adj = optional_bool(dict, "adjoint", false, "$ctx.adjoint")
    out_flag = optional_bool(dict, "output", true, "$ctx.output")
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
    offset = optional_float(dict, "offset", 0.0, "$ctx.offset")
    exponent = if mtype == "power"
        parse_float(require_key(dict, "exponent", ctx), "$ctx.exponent")
    else
        optional_float(dict, "exponent", 1.0, "$ctx.exponent")
    end
    adj = optional_bool(dict, "adjoint", false, "$ctx.adjoint")
    out_flag = optional_bool(dict, "output", true, "$ctx.output")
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

function validate_component(m::SurfaceMonitorConfig, ::AbstractString = "")
    isempty(m.patch_names) &&
        throw(ConfigError("Surface monitor \"$(m.name)\" requires non-empty `patch_name`."))
    if !(m.monitor_type in ("mass_flow", "force")) && m.field === nothing
        throw(ConfigError("Monitor \"$(m.name)\" of type \"$(m.monitor_type)\" requires `field`."))
    end
    if m.monitor_type == "force" && norm(m.direction) <= 0.0
        throw(ConfigError("Force monitor \"$(m.name)\" requires a non-zero `direction` vector."))
    end
    m.ks_rho > 0.0 ||
        throw(ConfigError("Monitor \"$(m.name)\" `ks_rho` must be > 0."))
    if m.adjoint && (m.monitor_type in _NONSMOOTH_MONITOR_TYPES)
        throw(
            ConfigError(
            "Monitor \"$(m.name)\" uses non-smooth reduction \"$(m.monitor_type)\" which does not support `adjoint: true` (use `surface_ks_min` or `surface_ks_max` instead).",
        ),
        )
    end
    return nothing
end

function validate_component(m::VolumeMonitorConfig, ::AbstractString = "")
    m.ks_rho > 0.0 ||
        throw(ConfigError("Monitor \"$(m.name)\" `ks_rho` must be > 0."))
    if m.adjoint && (m.monitor_type in _NONSMOOTH_MONITOR_TYPES)
        throw(
            ConfigError(
            "Monitor \"$(m.name)\" uses non-smooth reduction \"$(m.monitor_type)\" which does not support `adjoint: true` (use `volume_ks_min` or `volume_ks_max` instead).",
        ),
        )
    end
    return nothing
end

function validate_component(m::CompositeMonitorConfig, ::AbstractString = "")
    if m.monitor_type == "linear_combination"
        isempty(m.operands) &&
            throw(ConfigError("Composite monitor \"$(m.name)\" requires at least 1 operand."))
        length(m.weights) == length(m.operands) ||
            throw(ConfigError("Composite monitor \"$(m.name)\" `weights` length must match `operands`."))
    elseif m.monitor_type == "ratio"
        length(m.operands) == 2 ||
            throw(ConfigError("Ratio monitor \"$(m.name)\" requires exactly 2 operands (numerator, denominator)."))
    elseif m.monitor_type == "product"
        length(m.operands) >= 2 ||
            throw(ConfigError("Product monitor \"$(m.name)\" requires at least 2 operands."))
    elseif m.monitor_type == "power"
        length(m.operands) == 1 ||
            throw(ConfigError("Power monitor \"$(m.name)\" requires exactly 1 operand."))
        isfinite(m.exponent) ||
            throw(ConfigError("Power monitor \"$(m.name)\" `exponent` must be finite."))
    elseif m.monitor_type == "abs"
        length(m.operands) == 1 ||
            throw(ConfigError("Abs monitor \"$(m.name)\" requires exactly 1 operand."))
    end
    return nothing
end

function _has_nonsmooth_dependency(
        name::String,
        by_name::Dict{String, AbstractMonitorConfig},
        cache::Dict{String, Bool},
        visiting::Set{String}
)::Bool
    haskey(cache, name) && return cache[name]
    if name in visiting
        throw(ConfigError("Circular dependency detected among composite monitors involving \"$name\"."))
    end
    m = by_name[name]
    res = if m isa CompositeMonitorConfig
        push!(visiting, name)
        any_ns = false
        for op in m.operands
            haskey(by_name, op) ||
                throw(ConfigError("Composite monitor \"$name\" references unknown monitor \"$op\"."))
            if _has_nonsmooth_dependency(op, by_name, cache, visiting)
                any_ns = true
            end
        end
        delete!(visiting, name)
        any_ns
    else
        m.monitor_type in _NONSMOOTH_MONITOR_TYPES
    end
    cache[name] = res
    return res
end

function _validate_monitors(monitors::Vector{AbstractMonitorConfig})
    by_name = Dict{String, AbstractMonitorConfig}()
    for m in monitors
        isempty(strip(m.name)) && throw(ConfigError("Monitor name must be non-empty."))
        if haskey(by_name, m.name)
            throw(ConfigError("Duplicate monitor name \"$(m.name)\"."))
        end
        by_name[m.name] = m
        validate_component(m, "monitors[$(m.name)]")
    end

    # Verify acyclic DAG and reject adjoint=true if any transitive dependency is non-smooth.
    ns_cache = Dict{String, Bool}()
    visiting = Set{String}()
    for m in monitors
        is_ns = _has_nonsmooth_dependency(m.name, by_name, ns_cache, visiting)
        if m isa CompositeMonitorConfig && m.adjoint && is_ns
            throw(
                ConfigError(
                "Composite monitor \"$(m.name)\" enables `adjoint: true` while depending on a non-smooth min/max monitor (replace min/max dependencies with KS variants).",
            ),
            )
        end
    end
    return nothing
end
