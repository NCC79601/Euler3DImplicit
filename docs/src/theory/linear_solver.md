# [Linear Solver & Parallelism](@id theory_linear)

## Reference-State Nondimensionalization

Before constructing operators or running nonlinear/linear iterations, all coordinates, areas, volumes, conservative/primitive states, and boundary conditions are scaled by reference scales derived in `ReferenceScales`:

```math
u_{\mathrm{ref}} = \sqrt{R_{\mathrm{dim}}\,T_{\mathrm{ref}}}, \qquad
\rho_{\mathrm{ref}} = \frac{p_{\mathrm{ref}}}{R_{\mathrm{dim}}\,T_{\mathrm{ref}}}, \qquad
t_{\mathrm{ref}} = \frac{L_{\mathrm{ref}}}{u_{\mathrm{ref}}}.
```

Selecting ``u_{\mathrm{ref}} = \sqrt{R_{\mathrm{dim}} T_{\mathrm{ref}}}`` gives nondimensional gas constant ``R^* = 1.0``, leaving the ideal-gas EOS and Euler flux form-invariant while balancing magnitudes across density, momentum, and total energy (`O(1)`) for GMRES and ILU(0). Solution outputs (VTK, monitors, derivatives) convert back to dimensional SI units.

## MPI Domain Decomposition & Reordering

1. **Periodic Vertex Contraction & `Metis.jl`**: Periodic master/slave pairs are contracted into single vertices in the dual graph prior to `Metis.jl` partitioning. Master and slave vertices are always co-located on the same rank, eliminating inter-rank periodic communication and keeping the block-ILU(0) coupling local.
2. **Element-Based 1-Ring Halo + Periodic Ghost `HaloPlan`**: After partitioning elements by vertex ownership, each rank builds an element-based 1-ring halo and appends periodic ghost columns at indices `n_owned + 1 : n_local`. [`HaloPlan`](@ref) stores symmetric send/recv tables and local periodic index mappings used for both forward `halo_exchange!` and reverse `halo_accumulate!`.
3. **`SymRCM.jl` Vertex Reordering**: Owned vertices `1:n_owned` are reordered via Reverse Cuthill-McKee (`SymRCM.jl`) to minimize sparse matrix bandwidth and ILU(0) fill-in error, while keeping halo/ghost slots contiguous at the tail of the `5 × n_local` array.

## Matrix-Free Jacobian-Vector Products (`Enzyme` Forward Mode)

At each Newton-PTC iteration, the linear system for ``\Delta\mathbf{U}`` is:

```math
\left(\operatorname{diag}\!\left(\frac{V_i}{\Delta\tau_i} I_5\right) + \frac{\partial\mathbf{R}_2}{\partial\mathbf{U}}\right) \Delta\mathbf{U} = -\mathbf{R}_2(\mathbf{U}),
```

where ``\mathbf{R}_2`` is the full 2nd-order spatial residual (WLSQ + Nishikawa R3/Venkatakrishnan + HLLC + BCs). Rather than finite-differencing the residual (which suffers from step-size cancellation and roundoff noise), `JFNKLinearOperator` computes exact matrix-vector products via forward-mode `Enzyme`:

```math
Jv = \left.\frac{\mathrm{d}}{\mathrm{d}\epsilon}\mathbf{R}_2(\mathbf{U} + \epsilon v)\right|_{\epsilon = 0} + \frac{V}{\Delta\tau} v,
```

passing `Duplicated(U, V)` through the exact `_residual_kernel!` with preallocated `Duplicated(ws, dws)` in [`ResidualWorkspace`](@ref). Parallel correctness is guaranteed by custom forward/reverse `EnzymeRules` on [`halo_exchange!`](@ref) and global MPI reductions (`_mpi_sum`, `_mpi_extrema`). Notice that the MPI area-weighted outlet pressure mean `_outlet_mean_pressure` calls `_mpi_sum` directly so `Enzyme` differentiates it automatically without boundary-specific rules.

## Exact 1st-Order Edge-Local Jacobian & Block ILU(0) Preconditioner

Preconditioning uses a **0-overlap Restricted Additive Schwarz (RAS)** block sparse matrix built from the **1st-order** spatial operator ``\mathbf{R}_1`` (which uses only immediate edge neighbors and matches the exact sparsity graph of ``\mathbf{W}`` without 2-ring WLSQ fill):

```math
M = \operatorname{diag}\!\left(\frac{V_i}{\Delta\tau_i} I_5\right) + \left.\frac{\partial\mathbf{R}_1}{\partial\mathbf{U}}\right|_{\text{local rank}}.
```

Instead of graph-colored finite differences or global AD passes, `assemble_jacobian_1st!` scans edges and boundary faces once, calling `Enzyme.autodiff(Forward, ..., BatchDuplicated(U_i, basis5), ...)` with 5 unit basis vectors in `SVector{5}` to obtain exact ``5\times 5`` flux Jacobian blocks ``B_L = \partial\mathbf{F}/\partial\mathbf{U}_i``, ``B_R = \partial\mathbf{F}/\partial\mathbf{U}_j`` in a single pass with zero allocations.

Each rank then performs an in-place **Point-Block ILU(0)** factorization over its owned `5×5` `SMatrix` blocks stored in `BlockCSRMatrix`:

```math
M = L U + E_{\mathrm{drop}},
```

where ``L`` has identity `5×5` diagonal blocks and ``U`` stores inverted diagonal blocks ``U_{ii}^{-1}`` directly during factorization (`factorize!`) so triangular forward/backward sweeps (`ldiv!`) execute using fast register-resident `SMatrix` multiplies with zero runtime divisions.

## Right-Preconditioned GMRES & Eisenstat-Walker

`solve_linear_system!` wraps local owned vectors in `MPIVector` (overloading `Krylov.kdot`, `Krylov.knorm`, `Krylov.kaxpy!`, etc.) and solves the right-preconditioned system using restarted `Krylov.gmres!`:

```math
\left(J P^{-1}\right) y = -\mathbf{R}(\mathbf{U}), \qquad \Delta\mathbf{U} = P^{-1} y,
```

preserving the true unpreconditioned residual norm ``\|\mathbf{R} + J\Delta\mathbf{U}\|_2`` in the stopping test and unrolling the final back-substitution ``\Delta\mathbf{U} = P^{-1} y`` automatically.

When `convergence_criteria.method = "eisenstat_walker"`, the inexact-Newton forcing term ``\eta_k`` is updated via Choice 2 with safeguarding and a line-search-clipping cap:

```math
\eta_{\mathrm{raw}} = \gamma_{\mathrm{ew}} \left(\frac{\|\mathbf{R}_k\|_2}{\|\mathbf{R}_{k-1}\|_2}\right)^{\alpha_{\mathrm{ew}}}, \qquad
\eta_{\mathrm{safe}} = \gamma_{\mathrm{ew}} \eta_{k-1}^{\alpha_{\mathrm{ew}}},
```

```math
\eta_k = \operatorname{clamp}\!\left(\eta_{\mathrm{safe}} > 0.1 ? \max(\eta_{\mathrm{raw}}, \eta_{\mathrm{safe}}) : \eta_{\mathrm{raw}},\; \eta_{\min},\; \eta_{\max}\right),
```

and if the previous line-search step was strongly damped (``\alpha_{k-1} < 0.5``), ``\eta_k`` is additionally capped at ``\operatorname{clamp}(\eta_{k-1}, \eta_{\min}, \eta_{\mathrm{init}})`` so inaccurate linear solves do not exacerbate globalization stalls.
