"""
    AdjointSolverConfig{PTC <: Union{Nothing, AbstractPTCConfig}}

Linear solver, optional Adjoint-PTC continuation, and output settings for discrete adjoint
solves (triggered automatically whenever one or more configured monitors specify
`adjoint: true`).
"""
struct AdjointSolverConfig{PTC <: Union{Nothing, AbstractPTCConfig}}
    solver::String
    restart::Int
    max_iterations::Int
    tolerance::Float64
    export_vtk::Bool
    vtk_prefix::String
    derivative_file::String
    ptc::PTC
    ptc_max_steps::Int
    ptc_inner_rtol::Float64
end

function _adjoint_ptc_from_cfl(cfl::Float64)
    isfinite(cfl) || return nothing
    return SwitchedEvolutionRelaxationConfig(
        cfl, min(1.0, cfl), 1.0e12, 1.0, 0.5, 10.0
    )
end

function AdjointSolverConfig()
    return AdjointSolverConfig(
        "GMRES", 100, 500, 1.0e-10, true, "", "adjoint_derivatives", nothing, 50, 1.0e-2
    )
end

function AdjointSolverConfig(
        restart::Int,
        max_iterations::Int,
        tolerance::Float64,
        export_vtk::Bool,
        vtk_prefix::String,
        derivative_file::String,
        ptc_cfl::Float64
)
    return AdjointSolverConfig(
        "GMRES",
        restart,
        max_iterations,
        tolerance,
        export_vtk,
        vtk_prefix,
        derivative_file,
        _adjoint_ptc_from_cfl(ptc_cfl),
        50,
        1.0e-2
    )
end

function AdjointSolverConfig(dict::AbstractDict)
    solver = String(strip(String(get(dict, "solver", "GMRES"))))
    restart = parse_int(get(dict, "restart", 100), "solver.adjoint.restart")
    max_iter = parse_int(get(dict, "max_iterations", 500), "solver.adjoint.max_iterations")
    tol = parse_float(get(dict, "tolerance", 1.0e-10), "solver.adjoint.tolerance")
    export_vtk = parse_bool(get(dict, "export_vtk", true), "solver.adjoint.export_vtk")
    vtk_prefix = String(strip(String(get(dict, "vtk_prefix", ""))))
    deriv_file = String(strip(String(get(dict, "derivative_file", "adjoint_derivatives"))))
    ptc_max_steps = parse_int(
        get(dict, "ptc_max_steps", 50), "solver.adjoint.ptc_max_steps"
    )
    ptc_inner_rtol = parse_float(
        get(dict, "ptc_inner_rtol", 1.0e-2), "solver.adjoint.ptc_inner_rtol"
    )

    raw_ptc = get(dict, "ptc", nothing)
    ptc = if raw_ptc !== nothing
        raw_ptc isa AbstractDict ||
            throw(ConfigError("`solver.adjoint.ptc` must be a mapping."))
        pmethod = String(get(raw_ptc, "method", "switched_evolution_relaxation"))
        parse_component(
            AbstractPTCConfig,
            pmethod,
            raw_ptc;
            field = "solver.adjoint.ptc.method"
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
