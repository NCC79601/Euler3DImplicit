"""
    AdjointSolverConfig

Linear solver and output settings for discrete adjoint solves (triggered automatically
whenever one or more configured monitors specify `adjoint: true`).
"""
struct AdjointSolverConfig
    restart::Int
    max_iterations::Int
    tolerance::Float64
    export_vtk::Bool
    vtk_prefix::String
    sensitivity_file::String
    ptc_cfl::Float64
end

function AdjointSolverConfig()
    return AdjointSolverConfig(100, 500, 1.0e-10, true, "", "adjoint_sensitivities", Inf)
end

function AdjointSolverConfig(dict::AbstractDict)
    restart = parse_int(get(dict, "restart", 100), "solver.adjoint.restart")
    max_iter = parse_int(get(dict, "max_iterations", 500), "solver.adjoint.max_iterations")
    tol = parse_float(get(dict, "tolerance", 1.0e-10), "solver.adjoint.tolerance")
    export_vtk = parse_bool(get(dict, "export_vtk", true), "solver.adjoint.export_vtk")
    vtk_prefix = String(strip(String(get(dict, "vtk_prefix", ""))))
    sens_file = String(strip(String(get(dict, "sensitivity_file", "adjoint_sensitivities"))))
    raw_cfl = get(dict, "ptc_cfl", Inf)
    ptc_cfl = raw_cfl === nothing ? Inf : parse_float(raw_cfl, "solver.adjoint.ptc_cfl")
    return AdjointSolverConfig(
        restart, max_iter, tol, export_vtk, vtk_prefix, sens_file, ptc_cfl
    )
end
