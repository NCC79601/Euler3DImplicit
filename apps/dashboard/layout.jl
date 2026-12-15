function _build_dashboard_layout(
        scan_root::AbstractString,
        initial_runs::Vector{String},
        initial_monitors::Vector{String}
)
    return html_div(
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
                    ("Run", "run"), ("Status", "status"), ("Ranks", "ranks"),
                    ("Iter", "iter"), ("Rel ||R||", "rel_R"), ("CFL", "cfl"),
                    ("Total GMRES", "total_gmres"), ("Wall (s)", "wall_s"),
                    ("Peak RSS (MiB)", "peak_rss_mib")
                )],
                data = Any[],
                style_table = Dict("overflowX" => "auto")
            ),
            html_h4("Adjoint Convergence Summary"),
            dash_datatable(
                id = "adjoint-table",
                columns = [Dict("name" => c, "id" => id)
                           for (c, id) in (
                    ("Run", "run"), ("Objective", "objective"), ("Krylov Iter", "iter"),
                    ("Rel Residual", "rel_res"), ("Wall (s)", "wall_s")
                )],
                data = Any[],
                style_table = Dict("overflowX" => "auto")
            )
        ]
    )
end
