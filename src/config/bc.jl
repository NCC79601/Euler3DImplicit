"""
    InletBC <: AbstractBoundaryCondition

Subsonic total-pressure / total-temperature inflow boundary condition.
"""
struct InletBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    total_pressure::Float64
    total_temperature::Float64
    direction_method::String
    direction_vector::SVector{3, Float64}
end

function InletBC(
        name::String,
        patch_names::Vector{String},
        p0::Float64,
        T0::Float64,
        dir_method::String
)
    return InletBC(name, patch_names, p0, T0, dir_method, SVector(0.0, 0.0, 0.0))
end

config_name(::Type{InletBC}) = "inlet"

function from_config(
        ::Type{InletBC},
        dict::AbstractDict;
        name::AbstractString = "inlet",
        patch_names::Vector{String} = String[]
)
    ctx = "boundary_conditions[$name]"
    props = get(dict, "properties", dict)
    props = props === nothing ? Dict{String, Any}() : props
    p0 = parse_float(
        require_key(props, "total_pressure", "$ctx.properties"),
        "$ctx.total_pressure"
    )
    T0 = parse_float(
        require_key(props, "total_temperature", "$ctx.properties"),
        "$ctx.total_temperature"
    )

    vel_dir = get(props, "velocity_direction", nothing)
    dir_method = "normal_to_patch"
    dir_vec = SVector(0.0, 0.0, 0.0)
    if vel_dir isa AbstractDict
        dir_method = optional_string(vel_dir, "method", dir_method)
        if haskey(vel_dir, "vector") && vel_dir["vector"] !== nothing
            dir_vec = parse_vec3(vel_dir["vector"], "$ctx.velocity_direction.vector")
        end
    end
    return InletBC(String(name), patch_names, p0, T0, dir_method, dir_vec)
end

function validate_component(bc::InletBC, ::AbstractString = "")
    bc.total_pressure > 0.0 ||
        throw(ConfigError("Inlet `$(bc.name)` total_pressure must be > 0."))
    bc.total_temperature > 0.0 ||
        throw(ConfigError("Inlet `$(bc.name)` total_temperature must be > 0."))
    if !(bc.direction_method in ("normal_to_patch", "vector"))
        throw(
            ConfigError(
            "Inlet `$(bc.name)` direction method \"$(bc.direction_method)\" is unsupported (use \"normal_to_patch\" or \"vector\").",
        ),
        )
    end
    if bc.direction_method == "vector" && norm(bc.direction_vector) == 0.0
        throw(
            ConfigError(
            "Inlet `$(bc.name)` with `method: vector` requires a non-zero `vector`.",
        ),
        )
    end
    return nothing
end

"""
    SupersonicInletBC <: AbstractBoundaryCondition

Supersonic inflow boundary condition prescribing all 5 primitive state quantities
(`mach`, `pressure`, `temperature`, `direction`).
"""
struct SupersonicInletBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    mach::Float64
    pressure::Float64
    temperature::Float64
    direction::SVector{3, Float64}
end

config_name(::Type{SupersonicInletBC}) = "supersonic_inlet"

function from_config(
        ::Type{SupersonicInletBC},
        dict::AbstractDict;
        name::AbstractString = "supersonic_inlet",
        patch_names::Vector{String} = String[]
)
    ctx = "boundary_conditions[$name]"
    props = get(dict, "properties", dict)
    props = props === nothing ? Dict{String, Any}() : props
    mach = parse_float(require_key(props, "mach", "$ctx.properties"), "$ctx.mach")
    p = parse_float(require_key(props, "pressure", "$ctx.properties"), "$ctx.pressure")
    T = parse_float(
        require_key(props, "temperature", "$ctx.properties"),
        "$ctx.temperature"
    )
    dir = parse_vec3(require_key(props, "direction", "$ctx.properties"), "$ctx.direction")
    return SupersonicInletBC(String(name), patch_names, mach, p, T, dir)
end

function validate_component(bc::SupersonicInletBC, ::AbstractString = "")
    bc.mach > 0.0 ||
        throw(ConfigError("SupersonicInlet `$(bc.name)` mach must be > 0."))
    bc.pressure > 0.0 ||
        throw(ConfigError("SupersonicInlet `$(bc.name)` pressure must be > 0."))
    bc.temperature > 0.0 ||
        throw(ConfigError("SupersonicInlet `$(bc.name)` temperature must be > 0."))
    norm(bc.direction) > 0.0 ||
        throw(ConfigError("SupersonicInlet `$(bc.name)` direction must be non-zero."))
    return nothing
end

"""
    OutletBC <: AbstractBoundaryCondition

Static-pressure outflow boundary condition supporting pointwise (`"uniform"`) and
area-weighted average (`"average"`) static pressure specification, plus automatic
subsonic/supersonic outflow and normal total-condition backflow handling.
"""
struct OutletBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    static_pressure::Float64
    backflow_temperature::Float64
    pressure_mode::String
end

config_name(::Type{OutletBC}) = "outlet"

function from_config(
        ::Type{OutletBC},
        dict::AbstractDict;
        name::AbstractString = "outlet",
        patch_names::Vector{String} = String[]
)
    ctx = "boundary_conditions[$name]"
    props = get(dict, "properties", dict)
    props = props === nothing ? Dict{String, Any}() : props
    p_static = parse_float(
        require_key(props, "static_pressure", "$ctx.properties"),
        "$ctx.static_pressure"
    )
    T_back = optional_float(
        props, "backflow_temperature", 300.0, "$ctx.backflow_temperature"
    )
    pmode = lowercase(optional_string(props, "pressure_mode", "uniform"))
    return OutletBC(String(name), patch_names, p_static, T_back, pmode)
end

function validate_component(bc::OutletBC, ::AbstractString = "")
    bc.static_pressure > 0.0 ||
        throw(ConfigError("Outlet `$(bc.name)` static_pressure must be > 0."))
    bc.backflow_temperature > 0.0 ||
        throw(ConfigError("Outlet `$(bc.name)` backflow_temperature must be > 0."))
    if !(bc.pressure_mode in ("uniform", "average"))
        throw(
            ConfigError(
            "Outlet `$(bc.name)` pressure_mode must be \"uniform\" or \"average\", got \"$(bc.pressure_mode)\".",
        ),
        )
    end
    return nothing
end

"""
    SlipWallBC <: AbstractBoundaryCondition

Inviscid no-penetration slip-wall boundary condition.
"""
struct SlipWallBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
end

config_name(::Type{SlipWallBC}) = "slip_wall"

function from_config(
        ::Type{SlipWallBC},
        ::AbstractDict;
        name::AbstractString = "slip_wall",
        patch_names::Vector{String} = String[]
)
    return SlipWallBC(String(name), patch_names)
end

"""
    FarfieldBC <: AbstractBoundaryCondition

Characteristic far-field boundary condition (`method`: `"riemann"` or reserved `"nrbc_1d"`).
"""
struct FarfieldBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    mach::Float64
    pressure::Float64
    temperature::Float64
    direction::SVector{3, Float64}
    method::String
end

config_name(::Type{FarfieldBC}) = "farfield"

function from_config(
        ::Type{FarfieldBC},
        dict::AbstractDict;
        name::AbstractString = "farfield",
        patch_names::Vector{String} = String[]
)
    ctx = "boundary_conditions[$name]"
    props = get(dict, "properties", dict)
    props = props === nothing ? Dict{String, Any}() : props
    mach = parse_float(require_key(props, "mach", "$ctx.properties"), "$ctx.mach")
    p = parse_float(require_key(props, "pressure", "$ctx.properties"), "$ctx.pressure")
    T = parse_float(
        require_key(props, "temperature", "$ctx.properties"),
        "$ctx.temperature"
    )
    dir = parse_vec3(require_key(props, "direction", "$ctx.properties"), "$ctx.direction")
    method = lowercase(optional_string(props, "method", "riemann"))
    return FarfieldBC(String(name), patch_names, mach, p, T, dir, method)
end

function validate_component(bc::FarfieldBC, ::AbstractString = "")
    bc.pressure > 0.0 ||
        throw(ConfigError("Farfield `$(bc.name)` pressure must be > 0."))
    bc.temperature > 0.0 ||
        throw(ConfigError("Farfield `$(bc.name)` temperature must be > 0."))
    norm(bc.direction) > 0.0 ||
        throw(ConfigError("Farfield `$(bc.name)` direction must be non-zero."))
    if !(bc.method in ("riemann", "nrbc_1d"))
        throw(
            ConfigError(
            "Farfield `$(bc.name)` method must be \"riemann\" or \"nrbc_1d\", got \"$(bc.method)\".",
        ),
        )
    end
    return nothing
end
