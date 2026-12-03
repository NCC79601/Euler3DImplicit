const _BRAILLE_DOT_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80)
)

"""
    render_braille_residual_plot(
        history::AbstractVector{NonlinearHistoryEntry};
        width::Int = 60,
        height::Int = 12,
    ) -> String

Render a pure-Julia Unicode Braille terminal convergence chart of
`log10(||R||_2 / ||R0||_2)` across nonlinear iterations.
"""
function render_braille_residual_plot(
        history::AbstractVector{NonlinearHistoryEntry};
        width::Int = 60,
        height::Int = 12
)::String
    isempty(history) && return ""
    px_w = 2 * width
    px_h = 4 * height
    grid = zeros(UInt8, height, width)

    iters = Float64[e.iter for e in history]
    logs = Float64[log10(max(e.rel_R, 1.0e-18)) for e in history]
    x_min, x_max = first(iters), max(last(iters), first(iters) + 1.0)
    y_min_raw, y_max_raw = extrema(logs)
    y_min = floor(min(y_min_raw, y_max_raw - 1.0))
    y_max = ceil(max(y_max_raw, y_min + 1.0))

    _set_px!(col, row) = begin
        cx = clamp(div(col - 1, 2) + 1, 1, width)
        cy = clamp(div(row - 1, 4) + 1, 1, height)
        dx = mod(col - 1, 2) + 1
        dy = mod(row - 1, 4) + 1
        grid[cy, cx] |= _BRAILLE_DOT_BITS[dy][dx]
    end

    for k in eachindex(history)
        px = clamp(
            round(Int, (iters[k] - x_min) / (x_max - x_min) * (px_w - 1)) + 1, 1, px_w
        )
        py = clamp(
            round(Int, (y_max - logs[k]) / (y_max - y_min) * (px_h - 1)) + 1, 1, px_h
        )
        if k == 1
            _set_px!(px, py)
        else
            px0 = clamp(
                round(Int, (iters[k - 1] - x_min) / (x_max - x_min) * (px_w - 1)) + 1,
                1,
                px_w
            )
            py0 = clamp(
                round(Int, (y_max - logs[k - 1]) / (y_max - y_min) * (px_h - 1)) + 1,
                1,
                px_h
            )
            steps = max(abs(px - px0), abs(py - py0), 1)
            for s in 0:steps
                ix = round(Int, px0 + s * (px - px0) / steps)
                iy = round(Int, py0 + s * (py - py0) / steps)
                _set_px!(ix, iy)
            end
        end
    end

    lines = String["Convergence Curve: log10(||R||_2 / ||R0||_2)"]
    for r in 1:height
        lbl = if r == 1
            @sprintf("%6.1f |", y_max)
        elseif r == height
            @sprintf("%6.1f |", y_min)
        elseif r == div(height + 1, 2)
            @sprintf("%6.1f |", 0.5 * (y_min + y_max))
        else
            "       |"
        end
        chars = Vector{Char}(undef, width)
        for c in 1:width
            chars[c] = Char(0x2800 + UInt32(grid[r, c]))
        end
        push!(lines, lbl * String(chars))
    end
    push!(lines, "       +" * repeat("-", width))
    push!(
        lines,
        @sprintf("       %-10d%s%10d", Int(x_min), repeat(" ", max(width - 20, 1)),
            Int(last(iters)))
    )
    return join(lines, "\n")
end

function _svg_polyline(
        xs::Vector{Float64}, ys::Vector{Float64}, x0, y0, w, h, xmin, xmax, ymin, ymax
)
    pts = String[]
    dx = max(xmax - xmin, 1.0)
    dy = max(ymax - ymin, 1.0e-6)
    for k in eachindex(xs)
        px = x0 + (xs[k] - xmin) / dx * w
        py = y0 + h - (ys[k] - ymin) / dy * h
        push!(pts, @sprintf("%.2f,%.2f", px, py))
    end
    return join(pts, " ")
end

function _write_html_report(logger::ResidualLogger, status_label::String)
    (!logger.out_cfg.write_html_report || isempty(logger.out_cfg.html_report)) &&
        return nothing
    isempty(logger.history) && return nothing

    hist = logger.history
    xs = Float64[e.iter for e in hist]
    xmin, xmax = first(xs), max(last(xs), first(xs) + 1.0)

    rel_logs = Float64[log10(max(e.rel_R, 1.0e-18)) for e in hist]
    eq0 = max.(hist[1].eq_norms, 1.0e-30)
    eq_series = [Float64[log10(max(e.eq_norms[q] / eq0[q], 1.0e-18)) for e in hist]
                 for q in 1:5]
    rmin = floor(minimum(vcat(rel_logs, eq_series...)))
    rmax = max(ceil(maximum(vcat(rel_logs, eq_series...))), rmin + 1.0)

    cfl_logs = Float64[log10(max(e.cfl, 1.0e-12)) for e in hist]
    cmin = floor(minimum(cfl_logs))
    cmax = ceil(max(maximum(cfl_logs), cmin + 1.0))

    w, h, x0, y0 = 640.0, 220.0, 58.0, 20.0
    p_glob = _svg_polyline(xs, rel_logs, x0, y0, w, h, xmin, xmax, rmin, rmax)
    eq_colors = ("#0ea5e9", "#f97316", "#22c55e", "#a855f7", "#ef4444")
    eq_names = ("rho", "rho*u", "rho*v", "rho*w", "rho*E")
    eq_polys = [_svg_polyline(xs, eq_series[q], x0, y0, w, h, xmin, xmax, rmin, rmax)
                for q in 1:5]
    p_cfl = _svg_polyline(xs, cfl_logs, x0, y0, w, h, xmin, xmax, cmin, cmax)

    last_e = hist[end]
    total_gmres = sum(e.gmres_iters for e in hist)
    total_pc = count(e -> e.pc_rebuilt, hist)

    path = logger.out_cfg.html_report
    mkpath(dirname(path))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        println(io, "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>")
        println(io, "<title>Euler3DImplicit Convergence Dashboard</title>")
        println(
            io,
            "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;background:#0f172a;color:#e2e8f0}.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:16px 0}.card{background:#1e293b;padding:12px;border-radius:8px;border:1px solid #334155}.k{font-size:12px;color:#94a3b8}.v{font-size:18px;font-weight:700;margin-top:4px}svg{width:100%;height:auto;background:#1e293b;border-radius:8px;border:1px solid #334155;margin-bottom:16px}.leg{font-size:12px;margin:6px 0 12px}</style>"
        )
        println(io, "</head><body><h2>Euler3DImplicit Newton-PTC Dashboard — ", status_label, "</h2>")
        println(io,
            "<label style='font-size:13px;color:#94a3b8'><input type='checkbox' id='ar'> Auto-refresh (3s)</label><div class='cards'>")
        for (k, v) in (
            ("Iter", string(last_e.iter)),
            ("Rel ||R||", @sprintf("%.3e", last_e.rel_R)),
            ("CFL", @sprintf("%.3e", last_e.cfl)),
            ("GMRES / PC", "$(total_gmres) / $(total_pc)"),
            ("Wall (s)", @sprintf("%.2f", last_e.wall_time_s))
        )
            println(io, "<div class='card'><div class='k'>", k,
                "</div><div class='v'>", v, "</div></div>")
        end
        println(io, "</div><h3>log10(Relative Residual): Global & Per-Equation</h3><svg viewBox='0 0 720 265'>")
        println(io, "<rect x='$x0' y='$y0' width='$w' height='$h' fill='none' stroke='#475569'/>")
        println(io,
            "<text x='8' y='32' fill='#cbd5e1' font-size='11'>$(round(rmax; digits=1))</text><text x='8' y='240' fill='#cbd5e1' font-size='11'>$(round(rmin; digits=1))</text>")
        for q in 1:5
            println(io,
                "<polyline fill='none' stroke='$(eq_colors[q])' stroke-width='1.5' stroke-opacity='0.8' points='$(eq_polys[q])'/>")
        end
        println(io,
            "<polyline fill='none' stroke='#f8fafc' stroke-width='2.6' points='$p_glob'/></svg><div class='leg'><span style='color:#f8fafc'>■ Global</span> ")
        for q in 1:5
            print(io, "<span style='color:$(eq_colors[q]);margin-left:10px'>■ $(eq_names[q])</span>")
        end
        println(io, "</div><h3>log10(CFL) Schedule</h3><svg viewBox='0 0 720 265'>")
        println(io,
            "<rect x='$x0' y='$y0' width='$w' height='$h' fill='none' stroke='#475569'/><text x='8' y='32' fill='#cbd5e1' font-size='11'>$(round(cmax; digits=1))</text><text x='8' y='240' fill='#cbd5e1' font-size='11'>$(round(cmin; digits=1))</text>")
        println(io, "<polyline fill='none' stroke='#38bdf8' stroke-width='2.4' points='$p_cfl'/></svg>")
        println(io,
            "<script>const c=document.getElementById('ar');c.checked=localStorage.e3di_ar==='1';c.onchange=()=>{localStorage.e3di_ar=c.checked?'1':'0';if(c.checked)setTimeout(()=>location.reload(),3000)};if(c.checked)setTimeout(()=>location.reload(),3000);</script></body></html>")
    end
    mv(tmp, path; force = true)
    return nothing
end
