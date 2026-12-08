const _BRAILLE_DOT_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80)
)

"""
    render_braille_curve(
        iters::AbstractVector{Float64},
        rel_vals::AbstractVector{Float64};
        title::AbstractString = "Convergence Curve: log10(||R||_2 / ||R0||_2)",
        width::Int = 60,
        height::Int = 12,
    ) -> String

Render a pure-Julia Unicode Braille convergence chart of `log10(rel_vals)` over `iters`.
"""
function render_braille_curve(
        iters::AbstractVector{Float64},
        rel_vals::AbstractVector{Float64};
        title::AbstractString = "Convergence Curve: log10(||R||_2 / ||R0||_2)",
        width::Int = 60,
        height::Int = 12
)::String
    isempty(iters) && return ""
    length(iters) == length(rel_vals) ||
        error("`iters` and `rel_vals` must have identical lengths.")
    px_w = 2 * width
    px_h = 4 * height
    grid = zeros(UInt8, height, width)

    logs = Float64[log10(max(v, 1.0e-18)) for v in rel_vals]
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

    for k in eachindex(iters)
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

    lines = String[String(title)]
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
    iters = Float64[e.iter for e in history]
    rels = Float64[e.rel_R for e in history]
    return render_braille_curve(
        iters, rels;
        title = "Convergence Curve: log10(||R||_2 / ||R0||_2)",
        width = width, height = height
    )
end

"""
    render_braille_adjoint_plot(
        obj_name::AbstractString,
        iters::AbstractVector{Float64},
        rel_vals::AbstractVector{Float64};
        width::Int = 60,
        height::Int = 12,
    ) -> String

Render a pure-Julia Unicode Braille terminal convergence chart of
`log10(||r||_2 / ||r0||_2)` for discrete adjoint objective `obj_name`.
"""
function render_braille_adjoint_plot(
        obj_name::AbstractString,
        iters::AbstractVector{Float64},
        rel_vals::AbstractVector{Float64};
        width::Int = 60,
        height::Int = 12
)::String
    return render_braille_curve(
        iters, rel_vals;
        title = "Adjoint Convergence [$(obj_name)]: log10(||r||_2 / ||r0||_2)",
        width = width, height = height
    )
end
