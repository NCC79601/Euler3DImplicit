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
        m = get(vel_dir, "method", nothing)
        if m !== nothing
            dir_method = String(m)
        end
        if haskey(vel_dir, "vector") && vel_dir["vector"] !== nothing
            dir_vec = parse_vec3(vel_dir["vector"], "$ctx.velocity_direction.vector")
        end
    end
    return InletBC(String(name), patch_names, p0, T0, dir_method, dir_vec)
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

"""
    OutletBC <: AbstractBoundaryCondition

Static-pressure outflow boundary condition supporting pointwise (`"uniform"`) and
area-weighted average (`"average"`) static pressure specification, plus automatic
subsonic/supersonic/backflow handling.
"""
struct OutletBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    static_pressure::Float64
    backflow_temperature::Float64
    pressure_mode::String
    profile_blend::Float64
end

function OutletBC(
        name::String,
        patch_names::Vector{String},
        static_pressure::Float64,
        backflow_temperature::Float64,
        pressure_mode::String
)
    return OutletBC(
        name, patch_names, static_pressure, backflow_temperature, pressure_mode, 0.1)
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
    T_back = if haskey(props, "backflow_temperature") &&
                props["backflow_temperature"] !== nothing
        parse_float(props["backflow_temperature"], "$ctx.backflow_temperature")
    else
        300.0
    end
    pmode = if haskey(props, "pressure_mode") && props["pressure_mode"] !== nothing
        lowercase(strip(String(props["pressure_mode"])))
    else
        "uniform"
    end
    blend = if haskey(props, "profile_blend") && props["profile_blend"] !== nothing
        parse_float(props["profile_blend"], "$ctx.profile_blend")
    else
        0.1
    end
    return OutletBC(String(name), patch_names, p_static, T_back, pmode, blend)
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
    method = if haskey(props, "method") && props["method"] !== nothing
        lowercase(strip(String(props["method"])))
    else
        "riemann"
    end
    return FarfieldBC(String(name), patch_names, mach, p, T, dir, method)
end
