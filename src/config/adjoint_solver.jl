"""
    AdjointSolverConfig{PTC <: Union{Nothing, AbstractPTCConfig}}

Linear solver, optional Adjoint-PTC continuation, and output settings for discrete adjoint
solves (triggered automatically whenever one or more configured monitors specify
`adjoint: true`).
"""
Base.@kwdef struct AdjointSolverConfig{PTC <: Union{Nothing, AbstractPTCConfig}}
    solver::String = "GMRES"
    restart::Int = 100
    max_iterations::Int = 500
    tolerance::Float64 = 1.0e-10
    export_vtk::Bool = true
    vtk_prefix::String = ""
    derivative_file::String = "adjoint_derivatives"
    ptc::PTC = nothing
    ptc_max_steps::Int = 50
    ptc_inner_rtol::Float64 = 1.0e-2
end

function _adjoint_ptc_from_cfl(cfl::Float64)
    isfinite(cfl) || return nothing
    return SwitchedEvolutionRelaxationConfig(;
        cfl_init = cfl,
        cfl_min = min(1.0, cfl),
        cfl_max = 1.0e12
    )
end

function AdjointSolverConfig(dict::AbstractDict)
    solver = optional_string(dict, "solver", "GMRES")
    restart = optional_int(dict, "restart", 100, "solver.adjoint.restart")
    max_iter = optional_int(dict, "max_iterations", 500, "solver.adjoint.max_iterations")
    tol = optional_float(dict, "tolerance", 1.0e-10, "solver.adjoint.tolerance")
    export_vtk = optional_bool(dict, "export_vtk", true, "solver.adjoint.export_vtk")
    vtk_prefix = optional_string(dict, "vtk_prefix", "")
    deriv_file = optional_string(dict, "derivative_file", "adjoint_derivatives")
    ptc_max_steps = optional_int(
        dict, "ptc_max_steps", 50, "solver.adjoint.ptc_max_steps"
    )
    ptc_inner_rtol = optional_float(
        dict, "ptc_inner_rtol", 1.0e-2, "solver.adjoint.ptc_inner_rtol"
    )

    raw_ptc = get(dict, "ptc", nothing)
    ptc = if raw_ptc !== nothing
        raw_ptc isa AbstractDict ||
            throw(ConfigError("`solver.adjoint.ptc` must be a mapping."))
        pmethod = optional_string(raw_ptc, "method", "switched_evolution_relaxation")
        parse_component(
            AbstractPTCConfig,
            pmethod,
            raw_ptc;
            field = "solver.adjoint.ptc.method",
            ctx = "solver.adjoint.ptc"
        )
    elseif haskey(dict, "ptc_cfl")
        raw_cfl = dict["ptc_cfl"]
        raw_cfl === nothing ? nothing :
        _adjoint_ptc_from_cfl(parse_float(raw_cfl, "solver.adjoint.ptc_cfl"))
    else
        nothing
    end

    return AdjointSolverConfig(
        solver,
        restart,
        max_iter,
        tol,
        export_vtk,
        vtk_prefix,
        deriv_file,
        ptc,
        ptc_max_steps,
        ptc_inner_rtol
    )
end

function validate_component(adj::AdjointSolverConfig, ::AbstractString = "")
    uppercase(adj.solver) in ("GMRES", "BICGSTAB") ||
        throw(
            ConfigError(
            "`solver.adjoint.solver` must be \"GMRES\" or \"BiCGSTAB\", got \"$(adj.solver)\".",
        ),
        )
    adj.restart >= 1 || throw(ConfigError("`solver.adjoint.restart` must be >= 1."))
    adj.max_iterations >= 1 ||
        throw(ConfigError("`solver.adjoint.max_iterations` must be >= 1."))
    adj.tolerance > 0.0 || throw(ConfigError("`solver.adjoint.tolerance` must be > 0."))
    adj.ptc_max_steps >= 1 ||
        throw(ConfigError("`solver.adjoint.ptc_max_steps` must be >= 1."))
    0.0 < adj.ptc_inner_rtol < 1.0 ||
        throw(ConfigError("`solver.adjoint.ptc_inner_rtol` must be in (0, 1)."))
    if adj.ptc !== nothing
        validate_component(adj.ptc, "solver.adjoint.ptc")
    end
    return nothing
end
