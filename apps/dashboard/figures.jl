function _series_traces(
        selected_runs,
        run_data,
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
        d = run_data[rdir]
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
            title = isempty(mon_traces) ? "Monitors (no monitor_history.csv data)" :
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
            xaxis = (title = "Adjoint Krylov Iteration",),
            yaxis = (title = "Relative Residual", type = y_axis, exponentformat = "e",
                autorange = true),
            hovermode = "x unified",
            margin = (l = 65, r = 20, t = 40, b = 40),
            uirevision = "$(y_axis)-adjoint"
        )
    )
    return res_fig, cfl_fig, gmres_fig, mem_fig, mon_fig, adj_fig
end

function _adjoint_summary_rows(selected_runs, run_data, run_labels)
    rows = Any[]
    for rdir in selected_runs
        d = run_data[rdir]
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

function _summary_rows(selected_runs, run_data, run_labels)
    rows = Any[]
    for rdir in selected_runs
        d = run_data[rdir]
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
