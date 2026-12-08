# [Architecture & AD Invariants](@id dev_architecture)

`Euler3DImplicit.jl` is designed both as a production 3D JFNK Euler solver and as a Enzyme-friendly testbed for discrete adjoint aerodynamics. Every subsystem obeys strict layering and automatic-differentiation invariants.

## Acyclic 12-Layer Module Hierarchy

`src/Euler3DImplicit.jl` includes source modules in a strict bottom-up directed acyclic graph (DAG):

1. **`abstract_types.jl`**: 17 abstract extension contracts (`AbstractMeshReader`, `AbstractFlux`, `AbstractBoundaryCondition`, `AbstractFieldQuantity`, etc.).
2. **`config/`**: Trait-based YAML self-discovery (`registry.jl`), symmetric module configs (`mesh.jl`, `bc.jl`, `physics.jl`, `monitors.jl`, `output.jl`, `linear_solver.jl`, `nonlinear_solver.jl`, `adjoint_solver.jl`, `solver.jl`), and `loader.jl`.
3. **`parallel/`**: Physics-agnostic MPI `HaloPlan` communication (`comm.jl`) and symmetric Forward/Reverse `enzyme_rules/{halo,reductions}.jl`.
4. **`mesh/`**: Topology data types (`types.jl`), CGNS readers (`readers/{abstract_reader,star_cgns}.jl`), KDTree periodic matching (`periodic.jl`), median-dual geometry & GCL (`geometry.jl`), and MPI partitioning (`partition/{metis_partition,halo,rcmk,distribute}.jl`).
5. **`physics/`**: Nondimensional EOS (`eos.jl`, `nondim.jl`), HLLC Riemann flux (`riemann/hllc.jl`), and weak Riemann boundary conditions (`bc/`).
6. **`discretization/`**: Shared 3-column MGS QR WLSQ operators (`wlsq.jl`), monotonicity limiters (`limiters/`), and residual kernels (`residual.jl`).
7. **`linear_solver/`**: `BlockCSRMatrix` & `MPIVector` (`types/`), edge-local `Enzyme` 1st-order block Jacobian (`jacobian/`), `5×5` `SMatrix` Point-Block ILU(0) (`preconditioners/block_ilu0.jl`), `JFNKLinearOperator` (`jvp_operator.jl`), and shared `Krylov.gmres!` driver (`backends/krylov_gmres.jl`).
8. **`monitors/`**: Resolved monitor structs (`types.jl`), 15 field quantities (`fields.jl`), topological DAG resolver (`resolve.jl`), evaluators (`evaluators/{common,surface,volume,composite}.jl`), boundary integrals (`integrals.jl`), and runtime CSV/YAML recorder (`manager.jl`).
9. **`logging/`**: Terminal Braille plots (`braille_plot.jl`) and `SolverLogger` (`logger.jl`, managing `solver.log`, exclusive `adjoint_solver.log`, `solver_history.csv`, and `solver_meta.yml`).
10. **`nonlinear_solver/`**: Symmetrically factored `types.jl`, `ptc.jl`, `globalization.jl`, `strategies.jl`, and `newton_ptc.jl`.
11. **`adjoint_solver/`**: Symmetric to `linear_solver/`/`nonlinear_solver/`—`types.jl`, `differentiation/{geometry_topo,geometry_eval,bc_params}.jl`, `vjp_operator.jl`, `linear_solve.jl`, `derivatives.jl`, `verify.jl`, and `solve.jl`.
12. **`io/` & `solve.jl`**: Shared VTK/PVTU piece infrastructure (`vtk_common.jl`, `mesh_vtk.jl`, `solution_vtk.jl`), `adjoint_export.jl` (`export_adjoint_derivatives`, `adjoint_meta.yml`), and top-level `solve`.

Standalone applications live outside the core package library:
- `scripts/`: CLI simulation runner (`scripts/run.jl`) and coverage tooling (`scripts/coverage.jl`).
- `apps/dashboard/`: Modular Plotly/Dash web monitor (`app.jl`, `data.jl`, `figures.jl`, `layout.jl`).

## Enzyme & High-Performance Design Invariants

1. **Zero Allocations & Type Stability in Hot Kernels**: Residual, WLSQ, limiter, HLLC, and block-CSR sweeps store all scratch arrays inside preallocated `ResidualWorkspace` or `AdjointActiveBuffers` structs passed as `Duplicated(...)`, avoiding heap allocations and runtime dispatch. Key kernels are continuously verified with `JET.@test_opt`.
2. **Strict Topology / Geometry Separation**: Integer connectivity (`DualTopology`, `GeometryDiffTopology`) lives separately from continuous floating-point geometry (`DualGeometry`). Shape differentiation marks only `DualGeometry` (and active buffers) as `Duplicated`, leaving integer index arrays as `Const`.
3. **Symmetric Reversible `HaloPlan`**: Forward communication (`halo_exchange!`) and reverse accumulation (`halo_accumulate!`) share the exact same send/recv/periodic index maps, ensuring primal-adjoint MPI consistency.
4. **Column-Major `5 × n_local` State Layout**: State `U[:, i]` occupies 5 contiguous `Float64` entries for direct `SVector{5, Float64}` loads, zero-copy MPI halo packing, and `Enzyme` shadow memory alignment, with halo/periodic-ghost columns always trailing `1:n_owned`.

## Coding Conventions & Documentation Policy

- Code formatting follows **`SciMLStyle`** (`JuliaFormatter.jl`, `.JuliaFormatter.toml`).
- Three-tier docstring hierarchy:
  1. **Public `export` APIs (128 symbols)**: Full `Documenter.jl` docstrings gated by `checkdocs = :exports` and an automated `test/qa/test_aqua_jet.jl` assertion.
  2. **Cross-file internal contracts**: Concise 3–5 line docstrings stating array sizes, nondimensional/dimensional conventions, and AD/MPI preconditions.
  3. **Single-file micro-helpers**: No docstrings; concise inline `#` comments explaining *why*.
- Vector notation strictly uses `\mathbf{}` for physical/state/geometry vectors and plain italics for linear-algebra vectors; discrete adjoint terminology uses the JRRA Martins implicit-function convention (`derivative` / `derivatives`).
