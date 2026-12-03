function _resolve_output_file(raw_val, dir::AbstractString, default_name::String)::String
    raw_val === nothing && return ""
    s = strip(String(raw_val))
    isempty(s) && return ""
    return isabspath(s) ? s : normpath(joinpath(dir, s))
end

function _parse_bool(val, field::AbstractString)::Bool
    val isa Bool && return val
    if val isa AbstractString
        low = lowercase(strip(val))
        low == "true" && return true
        low == "false" && return false
    end
    throw(ConfigError("Expected a boolean for `$field`, got $(repr(val))."))
end

"""
    OutputConfig

Solution export, convergence logging, and visualization configuration.
"""
struct OutputConfig
    directory::String
    vtk_prefix::String
    write_vtk::Bool
    log_file::String
    history_file::String
    write_html_report::Bool
    html_report::String
    print_interval::Int
    terminal_plot::Bool
end

function OutputConfig(
        dict::AbstractDict;
        base_dir::AbstractString = pwd(),
        case_name::AbstractString = "simulation"
)
    raw_dir = String(get(dict, "directory", "output"))
    dir = isabspath(raw_dir) ? raw_dir : normpath(joinpath(base_dir, raw_dir))
    vtk_prefix = String(get(dict, "vtk_prefix", case_name))
    write_vtk = _parse_bool(get(dict, "write_vtk", true), "output.write_vtk")
    log_file = _resolve_output_file(get(dict, "log_file", "solver.log"), dir, "solver.log")
    history_file = _resolve_output_file(
        get(dict, "history_file", "residuals.csv"), dir, "residuals.csv"
    )
    write_html_report = _parse_bool(
        get(dict, "write_html_report", true), "output.write_html_report"
    )
    html_report = _resolve_output_file(
        get(dict, "html_report", "convergence.html"), dir, "convergence.html"
    )
    print_interval = parse_int(get(dict, "print_interval", 1), "output.print_interval")
    terminal_plot = _parse_bool(get(dict, "terminal_plot", true), "output.terminal_plot")
    return OutputConfig(
        dir,
        vtk_prefix,
        write_vtk,
        log_file,
        history_file,
        write_html_report,
        html_report,
        print_interval,
        terminal_plot
    )
end

function OutputConfig(;
        base_dir::AbstractString = pwd(),
        case_name::AbstractString = "simulation"
)
    return OutputConfig(Dict{String, Any}(); base_dir = base_dir, case_name = case_name)
end
