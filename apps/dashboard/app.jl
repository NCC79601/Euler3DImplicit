using Dash
using Printf: @sprintf
using YAML

include("data.jl")
include("figures.jl")
include("layout.jl")

function _parse_dashboard_args(args::Vector{String})
    scan_root = "examples"
    port = 8050
    host = "127.0.0.1"
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--port"
            port = parse(Int, args[i + 1])
            i += 2
        elseif a == "--host"
            host = args[i + 1]
            i += 2
        elseif !startswith(a, "--")
            scan_root = a
            i += 1
        else
            error("Unknown flag: $a")
        end
    end
    return (scan_root = abspath(scan_root), host = host, port = port)
end

function build_dashboard_app(scan_root::AbstractString)
    app = dash()
    run_cache = Dict{String, _RunCacheEntry}()
    initial_runs = discover_runs(scan_root)
    initial_data = Dict(r => load_run_data(r; cache = run_cache) for r in initial_runs)
    initial_monitors = _discover_monitor_names(initial_runs, initial_data)

    app.layout = _build_dashboard_layout(scan_root, initial_runs, initial_monitors)

    callback!(
        app,
        Output("poll-timer", "disabled"),
        Output("poll-timer", "interval"),
        Input("live-poll", "value"),
        Input("poll-seconds", "value")
    ) do live_val, poll_sec
        disabled = !("on" in _as_string_vec(live_val))
        parsed = if poll_sec isa Number
            Float64(poll_sec)
        elseif poll_sec === nothing
            1.0
        else
            v = tryparse(Float64, strip(string(poll_sec)))
            v === nothing ? 1.0 : v
        end
        sec = clamp(isfinite(parsed) ? parsed : 1.0, 0.1, 3600.0)
        return disabled, round(Int, sec * 1000)
    end

    callback!(
        app,
        Output("run-select", "options"),
        Output("monitor-select", "options"),
        Output("res-graph", "figure"),
        Output("cfl-graph", "figure"),
        Output("gmres-graph", "figure"),
        Output("mem-graph", "figure"),
        Output("monitor-graph", "figure"),
        Output("adjoint-graph", "figure"),
        Output("summary-table", "data"),
        Output("adjoint-table", "data"),
        Input("poll-timer", "n_intervals"),
        Input("run-select", "value"),
        Input("series-select", "value"),
        Input("monitor-select", "value"),
        Input("scale-mode", "value"),
        Input("yaxis-mode", "value"),
        Input("skip-iter0", "value")
    ) do _, sel_runs, sel_series, sel_monitors, scale_mode, y_axis, skip_val
        runs = discover_runs(scan_root)
        run_set = Set(runs)
        for cached_dir in collect(keys(run_cache))
            cached_dir in run_set || delete!(run_cache, cached_dir)
        end
        run_opts = [(label = relpath(r, scan_root), value = r) for r in runs]
        run_labels = Dict(r => relpath(r, scan_root) for r in runs)
        sel_r = _as_string_vec(sel_runs)
        active = isempty(sel_r) ? runs : [r for r in sel_r if r in run_set]
        run_data = Dict(r => load_run_data(r; cache = run_cache) for r in active)
        all_mons = _discover_monitor_names(active, run_data)
        mon_opts = [(label = m, value = m) for m in all_mons]
        sel_s = _as_string_vec(sel_series)
        sel_m = _as_string_vec(sel_monitors)
        active_mons = isempty(sel_m) ? all_mons : [m for m in sel_m if m in all_mons]
        skip_iter0 = "skip" in _as_string_vec(skip_val)
        smode = scale_mode === nothing ? "norm" : string(scale_mode)
        ymode = y_axis === nothing ? "log" : string(y_axis)
        res_f, cfl_f, gmres_f, mem_f, mon_f, adj_f = _series_traces(
            active, run_data, run_labels, sel_s, smode, ymode, skip_iter0, active_mons
        )
        tbl = _summary_rows(active, run_data, run_labels)
        adj_tbl = _adjoint_summary_rows(active, run_data, run_labels)
        return run_opts, mon_opts, res_f, cfl_f, gmres_f, mem_f, mon_f, adj_f, tbl, adj_tbl
    end

    return app
end

function main()
    opts = _parse_dashboard_args(ARGS)
    app = build_dashboard_app(opts.scan_root)
    @info "Serving Euler3DImplicit Dash dashboard" url="http://$(opts.host):$(opts.port)" scan_root=opts.scan_root
    flush(stderr)
    run_server(app, opts.host, opts.port)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
