using Dash
using JSON
using Printf: @sprintf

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

"""
    discover_runs(scan_root::AbstractString) -> Vector{String}

Recursively discover run directories containing `residuals.csv` under `scan_root`.
"""
function discover_runs(scan_root::AbstractString)::Vector{String}
    runs = String[]
    isdir(scan_root) || return runs
    for (root, _, files) in walkdir(scan_root)
        if "residuals.csv" in files
            push!(runs, normpath(root))
        end
    end
    sort!(runs)
    return runs
end

function _safe_float(s::AbstractString, default::Float64 = NaN)::Float64
    v = tryparse(Float64, strip(s))
    return v === nothing ? default : v
end

function _parse_csv_columns(csv_path::AbstractString)
    lines = isfile(csv_path) ? readlines(csv_path) : String[]
    cols = Dict{String, Vector{Float64}}()
    headers = String[]
    if length(lines) >= 2
        headers = String[strip(h) for h in split(lines[1], ',')]
        for h in headers
            cols[h] = Float64[]
        end
        for row in @view lines[2:end]
            isempty(strip(row)) && continue
            vals = split(row, ',')
            length(vals) == length(headers) || continue
            for (k, h) in enumerate(headers)
                push!(cols[h], _safe_float(vals[k]))
            end
        end
    end
    return cols, headers
end

function _parse_adjoint_history(csv_path::AbstractString)
    objectives = String[]
    series = Dict{String, Dict{String, Vector{Float64}}}()
    isfile(csv_path) || return objectives, series
    lines = readlines(csv_path)
    length(lines) >= 2 || return objectives, series
    headers = String[strip(h) for h in split(lines[1], ',')]
    idx_map = Dict{String, Int}(h => k for (k, h) in enumerate(headers))
    haskey(idx_map, "objective") || return objectives, series

    obj_col = idx_map["objective"]
    num_cols = ("iter", "abs_residual", "rel_residual", "ptc_step", "cfl", "wall_time_s")
    for row in @view lines[2:end]
        isempty(strip(row)) && continue
        vals = split(row, ',')
        length(vals) == length(headers) || continue
        obj = String(strip(vals[obj_col]))
        isempty(obj) && continue
        if !haskey(series, obj)
            push!(objectives, obj)
            series[obj] = Dict{String, Vector{Float64}}(c => Float64[] for c in num_cols)
        end
        sdict = series[obj]
        for c in num_cols
            k = get(idx_map, c, 0)
            push!(sdict[c], k > 0 ? _safe_float(vals[k]) : NaN)
        end
    end
    return objectives, series
end

"""
    load_run_data(run_dir::AbstractString) -> NamedTuple

Load `residuals.csv`, optional `monitors.csv`, optional `adjoint_history.csv`, and optional
`run_meta.json` from `run_dir`, normalizing legacy runs dynamically if per-equation normalized
columns are absent.
"""
function load_run_data(run_dir::AbstractString)
    cols, _ = _parse_csv_columns(joinpath(run_dir, "residuals.csv"))
    mon_cols, mon_headers = _parse_csv_columns(joinpath(run_dir, "monitors.csv"))
    mon_names = String[h for h in mon_headers if h != "iter"]
    adj_objs, adj_series = _parse_adjoint_history(joinpath(run_dir, "adjoint_history.csv"))

    # Backfill normalized equation columns cleanly for legacy Sprint 5 baseline CSVs.
    if haskey(cols, "norm_rho") && !haskey(cols, "rel_rho") && !isempty(cols["norm_rho"])
        n0 = max(get(cols, "norm_R", [1.0])[1], 1.0e-30)
        mom0 = hypot(cols["norm_rhou"][1], cols["norm_rhov"][1], cols["norm_rhow"][1])
        fl = max(1.0e-2 * n0, 1.0e-30)
        scales = (
            ("norm_rho", "rel_rho", max(cols["norm_rho"][1], fl)),
            ("norm_rhou", "rel_rhou", max(mom0, fl)),
            ("norm_rhov", "rel_rhov", max(mom0, fl)),
            ("norm_rhow", "rel_rhow", max(mom0, fl)),
            ("norm_rhoE", "rel_rhoE", max(cols["norm_rhoE"][1], fl))
        )
        for (raw_k, rel_k, sc) in scales
            cols[rel_k] = cols[raw_k] ./ sc
        end
    end

    meta_path = joinpath(run_dir, "run_meta.json")
    meta = isfile(meta_path) ? JSON.parsefile(meta_path) : Dict{String, Any}()
    return (
        cols = cols,
        mon_cols = mon_cols,
        mon_names = mon_names,
        adj_hist = (objectives = adj_objs, series = adj_series),
        meta = meta
    )
end

function _discover_monitor_names(runs::AbstractVector)::Vector{String}
    names = String[]
    seen = Set{String}()
    for rdir in runs
        d = load_run_data(String(rdir))
        for m in d.mon_names
            if !(m in seen)
                push!(seen, m)
                push!(names, m)
            end
        end
    end
    return names
end

function _json_safe_values(
        vals::AbstractVector{Float64};
        positive_only::Bool = false
)::Vector{Union{Float64, Nothing}}
    out = Vector{Union{Float64, Nothing}}(undef, length(vals))
    @inbounds for k in eachindex(vals)
        v = vals[k]
        ok = isfinite(v) && (!positive_only || v > 0.0)
        out[k] = ok ? v : nothing
    end
    return out
end

function _as_string_vec(val)::Vector{String}
    val === nothing && return String[]
    return String[string(x) for x in val]
end

function _series_traces(
        selected_runs,
        run_labels,
        series_keys,
        scale_mode,
        y_axis,
        skip_iter0::Bool,
        selected_monitors::AbstractVector = String[]
)
    palette = ("#0ea5e9", "#f97316", "#22c55e", "#a855f7", "#ef4444", "#eab308")
    dash_styles = ("solid", "dash", "dot", "dashdot")
    res_traces = Any[]
    cfl_traces = Any[]
    gmres_traces = Any[]
    mem_traces = Any[]
    mon_traces = Any[]
    adj_traces = Any[]

    for (r_idx, rdir) in enumerate(selected_runs)
        d = load_run_data(rdir)
        cols = d.cols
        iters = get(cols, "iter", Float64[])
        isempty(iters) && continue
        rname = get(run_labels, rdir, basename(rdir))
        lstyle = dash_styles[mod1(r_idx, length(dash_styles))]

        res_idx = if skip_iter0
            pos_idx = findall(x -> x > 0.5, iters)
            isempty(pos_idx) ? collect(eachindex(iters)) : pos_idx
        else
            collect(eachindex(iters))
        end

        for (s_idx, skey) in enumerate(series_keys)
            col_name = if skey == "global"
                scale_mode == "raw" ? "norm_R" : "rel_R"
            else
                (scale_mode == "raw" ? "norm_" : "rel_") * skey
            end
            haskey(cols, col_name) || continue
            raw_y = cols[col_name][res_idx]
            y_vals = _json_safe_values(raw_y; positive_only = (y_axis == "log"))
            push!(
                res_traces,
                (
                    x = iters[res_idx],
                    y = y_vals,
                    type = "scatter",
                    mode = "lines",
                    name = "$(rname) | $(skey)",
                    line = (color = palette[mod1(s_idx, length(palette))],
                        dash = lstyle, width = skey == "global" ? 2.5 : 1.6)
                )
            )
        end

        c_col = palette[mod1(r_idx, length(palette))]
        haskey(cols, "cfl") && push!(
            cfl_traces,
            (x = iters, y = _json_safe_values(cols["cfl"]; positive_only = true),
                type = "scatter", mode = "lines",
                name = "$(rname) CFL", line = (color = c_col, width = 2))
        )
        haskey(cols, "alpha") && push!(
            cfl_traces,
            (x = iters, y = _json_safe_values(cols["alpha"]), type = "scatter",
                mode = "lines", yaxis = "y2", name = "$(rname) alpha",
                line = (color = c_col, dash = "dot", width = 1.6))
        )
        haskey(cols, "gmres_iters") && push!(
            gmres_traces,
            (x = iters, y = _json_safe_values(cols["gmres_iters"]), type = "scatter",
                mode = "lines+markers", marker = (size = 4,),
                name = "$(rname) GMRES", line = (color = c_col, width = 1.6))
        )
        haskey(cols, "rss_total_mib") && push!(
            mem_traces,
            (x = iters, y = _json_safe_values(cols["rss_total_mib"]),
                type = "scatter",
                mode = "lines",
                name = "$(rname) RSS Total (MiB)", line = (color = c_col, width = 2))
        )
        haskey(cols, "heap_total_mib") && push!(
            mem_traces,
            (x = iters, y = _json_safe_values(cols["heap_total_mib"]),
                type = "scatter",
                mode = "lines", name = "$(rname) Heap (MiB)",
                line = (color = c_col, dash = "dash", width = 1.6))
        )

        mon_cols = d.mon_cols
        mon_iters = get(mon_cols, "iter", Float64[])
        if !isempty(mon_iters)
            for (m_idx, mname) in enumerate(selected_monitors)
                haskey(mon_cols, mname) || continue
                push!(
                    mon_traces,
                    (
                        x = mon_iters,
                        y = _json_safe_values(mon_cols[mname]),
                        type = "scatter",
                        mode = "lines",
                        name = "$(rname) | $(mname)",
                        line = (color = palette[mod1(m_idx, length(palette))],
                            dash = lstyle, width = 2.0)
                    )
                )
            end
        end

        adj_h = d.adj_hist
        for (o_idx, obj_name) in enumerate(adj_h.objectives)
            s = adj_h.series[obj_name]
            a_iters = get(s, "iter", Float64[])
            a_rel = get(s, "rel_residual", Float64[])
            isempty(a_iters) && continue
            push!(
                adj_traces,
                (
                    x = a_iters,
                    y = _json_safe_values(a_rel; positive_only = (y_axis == "log")),
                    type = "scatter",
                    mode = "lines",
                    name = "$(rname) | $(obj_name)",
                    line = (color = palette[mod1(o_idx, length(palette))],
                        dash = lstyle, width = 2.0)
                )
            )
        end
    end

    res_fig = (
        data = res_traces,
        layout = (
            title = scale_mode == "raw" ? "Residual Norms (Raw L2)" : "Relative Residuals",
            xaxis = (title = "Nonlinear Iteration",),
            yaxis = (title = "Residual", type = y_axis, exponentformat = "e",
                autorange = true),
            hovermode = "x unified",
            margin = (l = 65, r = 20, t = 40, b = 40),
            uirevision = "$(scale_mode)-$(y_axis)-$(skip_iter0)"
        )
    )
    cfl_fig = (
        data = cfl_traces,
        layout = (
            title = "CFL Schedule & Line-Search Step alpha",
            xaxis = (title = "Nonlinear Iteration",),
            yaxis = (title = "CFL", type = "log", exponentformat = "e"),
            yaxis2 = (title = "alpha", overlaying = "y", side = "right", range = [0, 1.05]),
            hovermode = "x unified",
            margin = (l = 65, r = 55, t = 40, b = 40),
            uirevision = "keep"
        )
    )
    gmres_fig = (
        data = gmres_traces,
        layout = (
            title = "GMRES Iterations per Step",
            xaxis = (title = "Nonlinear Iteration",),
            yaxis = (title = "GMRES Iterations",),
            hovermode = "x unified",
            margin = (l = 75, r = 20, t = 40, b = 40),
            uirevision = "keep"
        )
    )
    mem_fig = (
        data = mem_traces,
        layout = (
            title = "Process RSS & Live Heap Memory (MiB)",
            xaxis = (title = "Nonlinear Iteration",),
            yaxis = (title = "Memory (MiB)",),
            hovermode = "x unified",
            margin = (l = 75, r = 20, t = 40, b = 40),
            uirevision = "keep"
        )
    )
    mon_fig = (
        data = mon_traces,
        layout = (
            title = isempty(mon_traces) ? "Monitors (no monitors.csv data)" :
                    "Monitor History",
            xaxis = (title = "Nonlinear Iteration",),
            yaxis = (title = "Monitor Value", exponentformat = "e"),
            hovermode = "x unified",
            margin = (l = 65, r = 20, t = 40, b = 40),
            uirevision = "keep"
        )
    )
    adj_fig = (
        data = adj_traces,
        layout = (
            title = isempty(adj_traces) ?
                    "Adjoint Convergence (no adjoint_history.csv data)" :
                    "Adjoint Convergence",
            xaxis = (title = "Adjoint GMRES Iteration",),
            yaxis = (title = "Relative Residual", type = y_axis, exponentformat = "e",
                autorange = true),
            hovermode = "x unified",
            margin = (l = 65, r = 20, t = 40, b = 40),
            uirevision = "$(y_axis)-adjoint"
        )
    )
    return res_fig, cfl_fig, gmres_fig, mem_fig, mon_fig, adj_fig
end

function _adjoint_summary_rows(selected_runs, run_labels)
    rows = Any[]
    for rdir in selected_runs
        d = load_run_data(rdir)
        adj_h = d.adj_hist
        isempty(adj_h.objectives) && continue
        rname = get(run_labels, rdir, rdir)
        for obj_name in adj_h.objectives
            s = adj_h.series[obj_name]
            iters = s["iter"]
            isempty(iters) && continue
            rel_vals = s["rel_residual"]
            wt_vals = s["wall_time_s"]
            push!(
                rows,
                Dict(
                    "run" => rname,
                    "objective" => obj_name,
                    "iter" => string(round(Int, iters[end])),
                    "rel_res" => @sprintf("%.3e", rel_vals[end]),
                    "wall_s" => @sprintf("%.2f", wt_vals[end])
                )
            )
        end
    end
    return rows
end

function _summary_rows(selected_runs, run_labels)
    rows = Any[]
    for rdir in selected_runs
        d = load_run_data(rdir)
        cols = d.cols
        iters = get(cols, "iter", Float64[])
        isempty(iters) && continue
        gm = get(cols, "gmres_iters", Float64[])
        wt = get(cols, "wall_time_s", Float64[0.0])
        rss = get(cols, "rss_total_mib", Float64[NaN])
        push!(
            rows,
            Dict(
                "run" => get(run_labels, rdir, rdir),
                "status" => string(get(d.meta, "status", "Done/CSV")),
                "ranks" => string(get(d.meta, "n_ranks", "-")),
                "iter" => string(Int(iters[end])),
                "rel_R" => @sprintf("%.3e", cols["rel_R"][end]),
                "cfl" => @sprintf("%.3e", cols["cfl"][end]),
                "total_gmres" => isempty(gm) ? "-" : string(round(Int, sum(gm))),
                "wall_s" => @sprintf("%.2f", wt[end]),
                "peak_rss_mib" =>
                    any(isfinite, rss) ? @sprintf("%.1f", maximum(filter(isfinite, rss))) :
                    "-"
            )
        )
    end
    return rows
end

function build_dashboard_app(scan_root::AbstractString)
    app = dash()
    initial_runs = discover_runs(scan_root)
    initial_monitors = _discover_monitor_names(initial_runs)

    app.layout = html_div(
        style = Dict("fontFamily" => "system-ui, sans-serif", "maxWidth" => "1500px",
            "margin" => "18px auto", "padding" => "0 16px"),
        [
            html_h2("Euler3DImplicit Live Convergence Dashboard"),
            html_p("Scanning directory: $(scan_root)"),
            html_div(
                style = Dict("display" => "flex", "flexWrap" => "wrap", "gap" => "24px",
                    "padding" => "12px", "background" => "#f8fafc",
                    "borderRadius" => "8px", "marginBottom" => "14px"),
                [
                    html_div([
                        html_b("Runs"),
                        dcc_checklist(
                            id = "run-select",
                            options = [(label = relpath(r, scan_root), value = r)
                                       for r in initial_runs],
                            value = initial_runs,
                            labelStyle = Dict("display" => "block")
                        )
                    ]),
                    html_div([
                        html_b("Equations"),
                        dcc_checklist(
                            id = "series-select",
                            options = [
                                (label = "Global ||R||", value = "global"),
                                (label = "rho", value = "rho"),
                                (label = "rho*u (x)", value = "rhou"),
                                (label = "rho*v (y)", value = "rhov"),
                                (label = "rho*w (z)", value = "rhow"),
                                (label = "rho*E", value = "rhoE")
                            ],
                            value = ["global", "rho", "rhou", "rhov", "rhow", "rhoE"],
                            labelStyle = Dict("display" => "inline-block", "marginRight" => "10px")
                        )
                    ]),
                    html_div([
                        html_b("Monitors"),
                        dcc_checklist(
                            id = "monitor-select",
                            options = [(label = m, value = m) for m in initial_monitors],
                            value = initial_monitors,
                            labelStyle = Dict("display" => "inline-block", "marginRight" => "10px")
                        )
                    ]),
                    html_div([
                        html_b("Scaling & Axis"),
                        dcc_radioitems(
                            id = "scale-mode",
                            options = [(label = "Normalized", value = "norm"),
                                (label = "Raw L2", value = "raw")],
                            value = "norm",
                            inline = true
                        ),
                        dcc_radioitems(
                            id = "yaxis-mode",
                            options = [(label = "Log", value = "log"),
                                (label = "Linear", value = "linear")],
                            value = "log",
                            inline = true
                        ),
                        dcc_checklist(
                            id = "skip-iter0",
                            options = [(
                                label = "Skip iter 0 (residual scaling)", value = "skip")],
                            value = ["skip"]
                        ),
                        html_div(
                            style = Dict("display" => "flex", "alignItems" => "center",
                                "marginTop" => "4px"),
                            [
                                dcc_checklist(
                                    id = "live-poll",
                                    options = [(label = "Auto-refresh (s):", value = "on")],
                                    value = ["on"]
                                ),
                                dcc_input(
                                    id = "poll-seconds",
                                    type = "number",
                                    value = 1.0,
                                    min = 0.1,
                                    step = 0.1,
                                    style = Dict("width" => "70px", "marginLeft" => "6px")
                                )
                            ]
                        )
                    ])
                ]
            ),
            dcc_interval(id = "poll-timer", interval = 1000, n_intervals = 0, disabled = false),
            html_div(
                style = Dict("display" => "flex", "flexDirection" => "column", "gap" => "18px"),
                [
                    dcc_graph(id = "res-graph", style = Dict("height" => "460px")),
                    dcc_graph(id = "cfl-graph", style = Dict("height" => "380px")),
                    dcc_graph(id = "gmres-graph", style = Dict("height" => "380px")),
                    dcc_graph(id = "mem-graph", style = Dict("height" => "380px")),
                    dcc_graph(id = "monitor-graph", style = Dict("height" => "380px")),
                    dcc_graph(id = "adjoint-graph", style = Dict("height" => "380px"))
                ]
            ),
            html_h4("Selected Runs Summary"),
            dash_datatable(
                id = "summary-table",
                columns = [Dict("name" => c, "id" => id)
                           for (c, id) in (
                    ("Run", "run"), ("Status", "status"), ("Ranks", "ranks"), (
                    "Iter", "iter"),
                    ("Rel ||R||", "rel_R"), ("CFL", "cfl"), ("Total GMRES", "total_gmres"),
                    ("Wall (s)", "wall_s"), ("Peak RSS (MiB)", "peak_rss_mib")
                )],
                data = Any[],
                style_table = Dict("overflowX" => "auto")
            ),
            html_h4("Adjoint Convergence Summary"),
            dash_datatable(
                id = "adjoint-table",
                columns = [Dict("name" => c, "id" => id)
                           for (c, id) in (
                    ("Run", "run"), ("Objective", "objective"), ("GMRES Iter", "iter"),
                    ("Rel Residual", "rel_res"), ("Wall (s)", "wall_s")
                )],
                data = Any[],
                style_table = Dict("overflowX" => "auto")
            )
        ]
    )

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
        run_opts = [(label = relpath(r, scan_root), value = r) for r in runs]
        run_labels = Dict(r => relpath(r, scan_root) for r in runs)
        sel_r = _as_string_vec(sel_runs)
        active = isempty(sel_r) ? runs : [r for r in sel_r if r in runs]
        all_mons = _discover_monitor_names(active)
        mon_opts = [(label = m, value = m) for m in all_mons]
        sel_s = _as_string_vec(sel_series)
        sel_m = _as_string_vec(sel_monitors)
        active_mons = isempty(sel_m) ? all_mons : [m for m in sel_m if m in all_mons]
        skip_iter0 = "skip" in _as_string_vec(skip_val)
        smode = scale_mode === nothing ? "norm" : string(scale_mode)
        ymode = y_axis === nothing ? "log" : string(y_axis)
        res_f, cfl_f, gmres_f, mem_f, mon_f, adj_f = _series_traces(
            active, run_labels, sel_s, smode, ymode, skip_iter0, active_mons)
        tbl = _summary_rows(active, run_labels)
        adj_tbl = _adjoint_summary_rows(active, run_labels)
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
