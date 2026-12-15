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
    γ = optional_float(dict, "gamma", 1.4, "fluid.gamma")
    R = optional_float(dict, "R", 287.058, "fluid.R")
    return IdealAir(γ, R)
end

function validate_component(fluid::IdealAir, ::AbstractString = "")
    fluid.γ > 1.0 || throw(ConfigError("Ideal gas γ must be > 1."))
    fluid.R > 0.0 || throw(ConfigError("Gas constant R must be > 0."))
    return nothing
end

"""
    ReferenceStateConfig

Reference scaling configuration for nondimensionalization (`"auto"` or `"manual"`).
"""
struct ReferenceStateConfig
    method::String
    pressure::Union{Nothing, Float64}
    temperature::Union{Nothing, Float64}
    length::Union{Nothing, Float64}
end

function ReferenceStateConfig(dict::AbstractDict)
    method = lowercase(strip(String(get(dict, "method", "auto"))))
    p = haskey(dict, "pressure") && dict["pressure"] !== nothing ?
        parse_float(dict["pressure"], "physics.reference_state.pressure") : nothing
    T = haskey(dict, "temperature") && dict["temperature"] !== nothing ?
        parse_float(dict["temperature"], "physics.reference_state.temperature") : nothing
    L = haskey(dict, "length") && dict["length"] !== nothing ?
        parse_float(dict["length"], "physics.reference_state.length") : nothing
    return ReferenceStateConfig(method, p, T, L)
end

ReferenceStateConfig() = ReferenceStateConfig("auto", nothing, nothing, nothing)

function validate_component(ref::ReferenceStateConfig, ::AbstractString = "")
    if !(ref.method in ("auto", "manual"))
        throw(
            ConfigError(
            "`physics.reference_state.method` must be \"auto\" or \"manual\", got \"$(ref.method)\".",
        ),
        )
    end
    if ref.method == "manual"
        (ref.pressure !== nothing && ref.pressure > 0.0) ||
            throw(ConfigError("Manual reference_state requires positive `pressure`."))
        (ref.temperature !== nothing && ref.temperature > 0.0) ||
            throw(ConfigError("Manual reference_state requires positive `temperature`."))
    end
    if ref.length !== nothing && ref.length <= 0.0
        throw(ConfigError("`physics.reference_state.length` must be > 0."))
    end
    return nothing
end

"""
    WLSQGradientConfig <: AbstractGradientConfig

Weighted/unweighted least-squares gradient reconstruction configuration (`solver = "qr"`).
"""
struct WLSQGradientConfig <: AbstractGradientConfig
    weighted::Bool
    weight_power::Float64
    solver::String
end

config_name(::Type{WLSQGradientConfig}) = "wlsq"

function from_config(::Type{WLSQGradientConfig}, dict::AbstractDict)
    weighted = optional_bool(dict, "weighted", true, "physics.gradient.weighted")
    default_p = weighted ? 1.0 : 0.0
    p = optional_float(dict, "weight_power", default_p, "physics.gradient.weight_power")
    solver = lowercase(optional_string(dict, "solver", "qr"))
    return WLSQGradientConfig(weighted, p, solver)
end

function validate_component(grad::WLSQGradientConfig, ::AbstractString = "")
    grad.weight_power >= 0.0 ||
        throw(ConfigError("`physics.gradient.weight_power` must be >= 0."))
    return nothing
end

"""
    HLLCFlux <: AbstractFlux

HLLC approximate Riemann solver configuration.
"""
struct HLLCFlux <: AbstractFlux end

config_name(::Type{HLLCFlux}) = "HLLC"
from_config(::Type{HLLCFlux}, ::AbstractDict) = HLLCFlux()

"""
    NishikawaR3Limiter <: AbstractLimiter

Smooth cubic Nishikawa R3 limiter (Nishikawa 2022, Eq. 5.5-5.7, `p = 3`).
"""
struct NishikawaR3Limiter <: AbstractLimiter
    K::Float64
    ϵ_floor::Float64
end

config_name(::Type{NishikawaR3Limiter}) = "Nishikawa_R3"

function from_config(::Type{NishikawaR3Limiter}, dict::AbstractDict)
    K = optional_float(dict, "K", 1.0, "limiter.K")
    ϵ_floor = optional_float(dict, "epsilon_floor", 1.0e-30, "limiter.epsilon_floor")
    return NishikawaR3Limiter(K, ϵ_floor)
end

"""
    VenkatakrishnanLimiter <: AbstractLimiter

Classic smooth Venkatakrishnan limiter for comparison against `NishikawaR3Limiter`.
"""
struct VenkatakrishnanLimiter <: AbstractLimiter
    K::Float64
    ϵ_floor::Float64
end

config_name(::Type{VenkatakrishnanLimiter}) = "Venkatakrishnan"

function from_config(::Type{VenkatakrishnanLimiter}, dict::AbstractDict)
    K = optional_float(dict, "K", 1.0, "limiter.K")
    ϵ_floor = optional_float(dict, "epsilon_floor", 1.0e-30, "limiter.epsilon_floor")
    return VenkatakrishnanLimiter(K, ϵ_floor)
end

"""
    NoLimiter <: AbstractLimiter

Unconstrained 2nd-order reconstruction (`Ψ = 1`).
"""
struct NoLimiter <: AbstractLimiter end

config_name(::Type{NoLimiter}) = "none"
from_config(::Type{NoLimiter}, ::AbstractDict) = NoLimiter()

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

function validate_component(ic::UniformIC, ::AbstractString = "")
    ic.pressure > 0.0 || throw(ConfigError("Initial condition pressure must be > 0."))
    ic.temperature > 0.0 ||
        throw(ConfigError("Initial condition temperature must be > 0."))
    return nothing
end

"""
    PhysicsConfig

Physical models, reference scales, gradient/flux schemes, limiter, BCs, and ICs.
"""
struct PhysicsConfig{
    E <: AbstractEquationModel,
    F <: AbstractFluidModel,
    G <: AbstractGradientConfig,
    FL <: AbstractFlux,
    L <: AbstractLimiter,
    IC <: AbstractInitialCondition
}
    equation::E
    fluid::F
    reference_state::ReferenceStateConfig
    accuracy_order::Int
    gradient::G
    flux::FL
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

    raw_ref = get(dict, "reference_state", nothing)
    ref_cfg = raw_ref === nothing ? ReferenceStateConfig() : ReferenceStateConfig(raw_ref)

    order = parse_int(get(dict, "accuracy_order", 2), "physics.accuracy_order")

    raw_grad = get(dict, "gradient", nothing)
    gradient = if raw_grad === nothing
        WLSQGradientConfig(true, 1.0, "qr")
    elseif raw_grad isa AbstractDict
        gtype = String(get(raw_grad, "type", "wlsq"))
        parse_component(
            AbstractGradientConfig,
            gtype,
            raw_grad;
            field = "physics.gradient.type"
        )
    else
        throw(ConfigError("`physics.gradient` must be a mapping."))
    end

    raw_flux = get(dict, "flux", nothing)
    flux = if raw_flux === nothing
        HLLCFlux()
    elseif raw_flux isa AbstractString
        parse_component(AbstractFlux, raw_flux, nothing; field = "physics.flux")
    elseif raw_flux isa AbstractDict
        fltype = String(require_key(raw_flux, "type", "physics.flux"))
        parse_component(AbstractFlux, fltype, raw_flux; field = "physics.flux.type")
    else
        throw(ConfigError("`physics.flux` must be a string or mapping."))
    end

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

    return PhysicsConfig(equation, fluid, ref_cfg, order, gradient, flux, limiter, bcs, ic)
end

function validate_component(phys::PhysicsConfig, ::AbstractString = "")
    if !(phys.accuracy_order in (1, 2))
        throw(
            ConfigError(
            "`physics.accuracy_order` must be 1 or 2, got $(phys.accuracy_order).",
        ),
        )
    end
    validate_component(phys.fluid, "physics.fluid")
    validate_component(phys.reference_state, "physics.reference_state")
    validate_component(phys.gradient, "physics.gradient")
    validate_component(phys.flux, "physics.flux")
    validate_component(phys.limiter, "physics.limiter")
    for bc in phys.boundary_conditions
        validate_component(bc, "physics.boundary_conditions")
    end
    validate_component(phys.initial_conditions, "physics.initial_conditions")
    return nothing
end
