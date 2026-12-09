using Documenter
using DocumenterCitations
using Euler3DImplicit

bib = CitationBibliography("src/refs.bib"; style = :numeric)

DocMeta.setdocmeta!(
    Euler3DImplicit,
    :DocTestSetup,
    :(using Euler3DImplicit);
    recursive = true
)

makedocs(
    sitename = "Euler3DImplicit.jl",
    authors = "NCC79601",
    modules = [Euler3DImplicit],
    checkdocs = :exports,
    warnonly = false,
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://NCC79601.github.io/Euler3DImplicit",
        edit_link = "main",
        mathengine = Documenter.KaTeX(),
        collapselevel = 2,
        size_threshold_warn = 200 * 1024,
        size_threshold = 400 * 1024
    ),
    pages = [
        "Home" => "index.md",
        "User Guide" => [
            "Getting Started" => "guide/getting_started.md",
            "Julia API & Extensions" => "guide/julia_api.md",
            "Outputs & Live Dashboard" => "guide/outputs_and_dashboard.md"
        ],
        "Configuration Reference" => "reference/configuration.md",
        "Theory & Algorithms" => [
            "Spatial Discretization" => "theory/spatial_discretization.md",
            "Boundary Conditions" => "theory/boundary_conditions.md",
            "Linear Solver & Parallelism" => "theory/linear_solver.md",
            "Nonlinear Solver & Globalization" => "theory/nonlinear_solver.md",
            "Monitors & Discrete Adjoint" => "theory/monitors_and_adjoint.md"
        ],
        "Public API" => "api/public_api.md",
        "Developer Guide" => [
            "Architecture & AD Invariants" => "dev/architecture.md",
            "Testing & Coverage" => "dev/testing_and_coverage.md"
        ],
        "References" => "references.md"
    ],
    plugins = [bib]
)

deploydocs(
    repo = "github.com/NCC79601/Euler3DImplicit.git",
    devbranch = "main",
    push_preview = true
)
