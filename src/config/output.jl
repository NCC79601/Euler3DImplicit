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
struct OutputConfig
    directory::String
    vtk_prefix::String
    write_vtk::Bool
    log_file::String
    history_file::String
    monitor_file::String
    print_interval::Int
    monitor_interval::Int
    header_interval::Int
    terminal_plot::Bool
end

function OutputConfig(
        directory::String,
        vtk_prefix::String,
        write_vtk::Bool,
        log_file::String,
        history_file::String,
        print_interval::Int,
        header_interval::Int,
        terminal_plot::Bool
)
    mon_file = _resolve_output_file("monitor_history.csv", directory)
    return OutputConfig(
        directory,
        vtk_prefix,
        write_vtk,
        log_file,
        history_file,
        mon_file,
        print_interval,
        1,
        header_interval,
        terminal_plot
    )
end

function OutputConfig(
        dict::AbstractDict;
        base_dir::AbstractString = pwd(),
        case_name::AbstractString = "simulation"
)
    raw_dir = String(get(dict, "directory", "output"))
    dir = isabspath(raw_dir) ? raw_dir : normpath(joinpath(base_dir, raw_dir))
    vtk_prefix = String(get(dict, "vtk_prefix", case_name))
    write_vtk = parse_bool(get(dict, "write_vtk", true), "output.write_vtk")
    log_file = _resolve_output_file(get(dict, "log_file", "solver.log"), dir)
    history_file = _resolve_output_file(get(dict, "history_file", "solver_history.csv"), dir)
    monitor_file = _resolve_output_file(get(dict, "monitor_file", "monitor_history.csv"), dir)
    print_interval = parse_int(get(dict, "print_interval", 1), "output.print_interval")
    monitor_interval = parse_int(get(dict, "monitor_interval", 1), "output.monitor_interval")
    header_interval = parse_int(get(dict, "header_interval", 50), "output.header_interval")
    terminal_plot = parse_bool(get(dict, "terminal_plot", true), "output.terminal_plot")
    return OutputConfig(
        dir,
        vtk_prefix,
        write_vtk,
        log_file,
        history_file,
        monitor_file,
        print_interval,
        monitor_interval,
        header_interval,
        terminal_plot
    )
end

function OutputConfig(;
        base_dir::AbstractString = pwd(),
        case_name::AbstractString = "simulation"
)
    return OutputConfig(Dict{String, Any}(); base_dir = base_dir, case_name = case_name)
end
