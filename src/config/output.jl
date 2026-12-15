function _resolve_output_file(raw_val, dir::AbstractString)::String
    raw_val === nothing && return ""
    s = strip(String(raw_val))
    isempty(s) && return ""
    return isabspath(s) ? s : normpath(joinpath(dir, s))
end

"""
    OutputConfig

Solution export, convergence/monitor logging, and terminal visualization configuration.
"""
Base.@kwdef struct OutputConfig
    directory::String = normpath(joinpath(pwd(), "output"))
    vtk_prefix::String = "simulation"
    write_vtk::Bool = true
    log_file::String = _resolve_output_file("solver.log", directory)
    history_file::String = _resolve_output_file("solver_history.csv", directory)
    monitor_file::String = _resolve_output_file("monitor_history.csv", directory)
    print_interval::Int = 1
    monitor_interval::Int = 1
    header_interval::Int = 50
    terminal_plot::Bool = true
end

function OutputConfig(
        dict::AbstractDict;
        base_dir::AbstractString = pwd(),
        case_name::AbstractString = "simulation"
)
    raw_dir = optional_string(dict, "directory", "output")
    dir = isabspath(raw_dir) ? raw_dir : normpath(joinpath(base_dir, raw_dir))
    return OutputConfig(
        directory = dir,
        vtk_prefix = optional_string(dict, "vtk_prefix", case_name),
        write_vtk = optional_bool(dict, "write_vtk", true, "output.write_vtk"),
        log_file = _resolve_output_file(get(dict, "log_file", "solver.log"), dir),
        history_file = _resolve_output_file(
            get(dict, "history_file", "solver_history.csv"), dir
        ),
        monitor_file = _resolve_output_file(
            get(dict, "monitor_file", "monitor_history.csv"), dir
        ),
        print_interval = optional_int(dict, "print_interval", 1, "output.print_interval"),
        monitor_interval = optional_int(
            dict, "monitor_interval", 1, "output.monitor_interval"
        ),
        header_interval = optional_int(
            dict, "header_interval", 50, "output.header_interval"
        ),
        terminal_plot = optional_bool(dict, "terminal_plot", true, "output.terminal_plot")
    )
end

function validate_component(out::OutputConfig, ::AbstractString = "")
    out.print_interval >= 1 ||
        throw(ConfigError("`output.print_interval` must be >= 1."))
    out.monitor_interval >= 1 ||
        throw(ConfigError("`output.monitor_interval` must be >= 1."))
    out.header_interval >= 0 ||
        throw(ConfigError("`output.header_interval` must be >= 0."))
    return nothing
end
