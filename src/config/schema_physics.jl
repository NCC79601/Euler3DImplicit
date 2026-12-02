"""
    EulerEquation <: AbstractEquationModel

3D compressible inviscid Euler equations.
"""
struct EulerEquation <: AbstractEquationModel end

config_name(::Type{EulerEquation}) = "Euler"
from_config(::Type{EulerEquation}, ::AbstractDict) = EulerEquation()

"""
    IdealAir <: AbstractFluidModel

Calorically perfect ideal air (`γ = 1.4`, `R = 287.058 J/(kg⋅K)` by default).
"""
struct IdealAir <: AbstractFluidModel
    γ::Float64
    R::Float64
end

config_name(::Type{IdealAir}) = "air_ideal"

function from_config(::Type{IdealAir}, dict::AbstractDict)
    γ = haskey(dict, "gamma") ? parse_float(dict["gamma"], "fluid.gamma") : 1.4
    R = haskey(dict, "R") ? parse_float(dict["R"], "fluid.R") : 287.058
    return IdealAir(γ, R)
end

"""
    NishikawaR3Limiter <: AbstractLimiter

Smooth cubic Nishikawa R3 limiter for unstructured finite-volume reconstruction.
"""
struct NishikawaR3Limiter <: AbstractLimiter
    K::Float64
    ϵ_floor::Float64
end

config_name(::Type{NishikawaR3Limiter}) = "Nishikawa_R3"

function from_config(::Type{NishikawaR3Limiter}, dict::AbstractDict)
    K = haskey(dict, "K") && dict["K"] !== nothing ? parse_float(dict["K"], "limiter.K") :
        1.0
    ϵ_floor = haskey(dict, "epsilon_floor") && dict["epsilon_floor"] !== nothing ?
              parse_float(dict["epsilon_floor"], "limiter.epsilon_floor") : 1.0e-12
    return NishikawaR3Limiter(K, ϵ_floor)
end

"""
    NoLimiter <: AbstractLimiter

Unconstrained 2nd-order reconstruction (`Ψ = 1`).
"""
struct NoLimiter <: AbstractLimiter end

config_name(::Type{NoLimiter}) = "none"
from_config(::Type{NoLimiter}, ::AbstractDict) = NoLimiter()

"""
    InletBC <: AbstractBoundaryCondition

Total-pressure / total-temperature inflow boundary condition.
"""
struct InletBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    total_pressure::Float64
    total_temperature::Float64
    direction_method::String
    direction_vector::Union{Nothing, SVector{3, Float64}}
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
    dir_vec = nothing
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
    OutletBC <: AbstractBoundaryCondition

Static-pressure outflow boundary condition with backflow total temperature fallback.
"""
struct OutletBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    static_pressure::Float64
    backflow_temperature::Float64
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
    return OutletBC(String(name), patch_names, p_static, T_back)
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

Characteristic far-field boundary condition based on Riemann invariants.
"""
struct FarfieldBC <: AbstractBoundaryCondition
    name::String
    patch_names::Vector{String}
    mach::Float64
    pressure::Float64
    temperature::Float64
    direction::SVector{3, Float64}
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
    return FarfieldBC(String(name), patch_names, mach, p, T, dir)
end

"""
    UniformIC <: AbstractInitialCondition

Uniform primitive-state flow field initialization (`velocity`, `pressure`, `temperature`).
"""
struct UniformIC <: AbstractInitialCondition
    velocity::SVector{3, Float64}
    pressure::Float64
    temperature::Float64
end

config_name(::Type{UniformIC}) = "uniform"

function from_config(::Type{UniformIC}, dict::AbstractDict)
    props = get(dict, "properties", dict)
    props = props === nothing ? Dict{String, Any}() : props
    vel = parse_vec3(
        require_key(props, "velocity", "initial_conditions.properties"),
        "initial_conditions.velocity"
    )
    p = parse_float(
        require_key(props, "pressure", "initial_conditions.properties"),
        "initial_conditions.pressure"
    )
    T = parse_float(
        require_key(props, "temperature", "initial_conditions.properties"),
        "initial_conditions.temperature"
    )
    return UniformIC(vel, p, T)
end

"""
    PhysicsConfig

Physical models, discretization order, limiter, boundary conditions, and initial condition.
"""
struct PhysicsConfig{
    E <: AbstractEquationModel,
    F <: AbstractFluidModel,
    L <: AbstractLimiter,
    IC <: AbstractInitialCondition
}
    equation::E
    fluid::F
    accuracy_order::Int
    limiter::L
    boundary_conditions::Vector{AbstractBoundaryCondition}
    initial_conditions::IC
end

function PhysicsConfig(dict::AbstractDict)
    eq_name = String(require_key(dict, "equation_type", "physics"))
    equation = parse_component(
        AbstractEquationModel,
        eq_name,
        nothing;
        field = "physics.equation_type"
    )

    raw_fluid = require_key(dict, "fluid", "physics")
    fluid = if raw_fluid isa AbstractString
        parse_component(AbstractFluidModel, raw_fluid, nothing; field = "physics.fluid")
    elseif raw_fluid isa AbstractDict
        fname = String(require_key(raw_fluid, "type", "physics.fluid"))
        parse_component(AbstractFluidModel, fname, raw_fluid; field = "physics.fluid.type")
    else
        throw(ConfigError("`physics.fluid` must be a string or mapping."))
    end

    order = parse_int(get(dict, "accuracy_order", 2), "physics.accuracy_order")

    raw_lim = get(dict, "limiter", nothing)
    limiter = if raw_lim === nothing
        NoLimiter()
    else
        ltype = String(require_key(raw_lim, "type", "physics.limiter"))
        lprops = get(raw_lim, "properties", nothing)
        parse_component(AbstractLimiter, ltype, lprops; field = "physics.limiter.type")
    end

    raw_bcs = require_key(dict, "boundary_conditions", "physics")
    if !(raw_bcs isa AbstractVector) || isempty(raw_bcs)
        throw(ConfigError("`physics.boundary_conditions` must be a non-empty list."))
    end
    bcs = AbstractBoundaryCondition[]
    for item in raw_bcs
        bname = String(get(item, "name", "bc"))
        btype = String(require_key(item, "type", "physics.boundary_conditions[$bname]"))
        pnames = parse_string_vec(
            require_key(item, "patch_name", "physics.boundary_conditions[$bname]"),
            "physics.boundary_conditions[$bname].patch_name"
        )
        push!(
            bcs,
            parse_component(
                AbstractBoundaryCondition,
                btype,
                item;
                field = "physics.boundary_conditions[$bname].type",
                name = bname,
                patch_names = pnames
            )
        )
    end

    raw_ic = require_key(dict, "initial_conditions", "physics")
    ic_method = String(require_key(raw_ic, "method", "physics.initial_conditions"))
    ic = parse_component(
        AbstractInitialCondition,
        ic_method,
        raw_ic;
        field = "physics.initial_conditions.method"
    )

    return PhysicsConfig(equation, fluid, order, limiter, bcs, ic)
end
