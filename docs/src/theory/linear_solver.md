# [Linear Solver](@id theory_linear)

## Reference-State Nondimensionalization

Before constructing operators or running nonlinear/linear iterations, all variables are scaled by reference scales derived in [`ReferenceScales`](@ref):

```math
\rho_{\mathrm{ref}} = \frac{p_{\mathrm{ref}}}{R_{\mathrm{dim}}\,T_{\mathrm{ref}}}, \qquad
u_{\mathrm{ref}} = \sqrt{R_{\mathrm{dim}}\,T_{\mathrm{ref}}}, \qquad
t_{\mathrm{ref}} = \frac{L_{\mathrm{ref}}}{u_{\mathrm{ref}}}.
```

where $p_\text{ref}, T_\text{ref}$ are either manually specified or automatically inferred (in priority order `farfield` $\to$ `inlet` $\to$ `supersonic_inlet` $\to$ `uniform` IC), $L_\text{ref}$ is the maximum edge length of the enclosing AABB (unless manually specified), and $R_\text{dim}$ is the dimensional gas constant. Selecting $\rho_{\mathrm{ref}} = \frac{p_{\mathrm{ref}}}{R_{\mathrm{dim}}\,T_{\mathrm{ref}}}$ and $u_{\mathrm{ref}} = \sqrt{R_{\mathrm{dim}}\,T_{\mathrm{ref}}}$ gives nondimensional gas constant $R^* = 1.0$ and $p_{\mathrm{ref}} = \rho_{\mathrm{ref}} u_{\mathrm{ref}}^2$, leaving the ideal-gas EOS and Euler flux form-invariant while balancing magnitudes across density, momentum, and total energy (all to the magnitude of $O(1)$, ideally speaking) for linear and nonlinear solvers. Solution outputs (VTK, monitors, derivatives) convert back to dimensional SI units.

## MPI Domain Decomposition & Reordering

1. **Periodic Vertex Contraction & `Metis.jl`**: Periodic master/slave pairs are contracted into single vertices in the dual graph prior to `Metis.jl` partitioning. Master and slave vertices are always co-located on the same rank, eliminating inter-rank periodic communication and keeping the block-ILU(0) coupling local.
2. **Element-Based 1-Ring Halo + Periodic Ghost `HaloPlan`**: After partitioning elements by vertex ownership, each rank builds an element-based 1-ring halo and appends periodic ghost columns at indices `n_owned + 1 : n_local`. [`HaloPlan`](@ref) stores symmetric send/recv tables and local periodic index mappings used for both forward `halo_exchange!` and reverse `halo_accumulate!`.
3. **`SymRCM.jl` Vertex Reordering**: Owned vertices `1:n_owned` are reordered using Reverse Cuthill-McKee via `SymRCM.jl` to minimize sparse matrix bandwidth and ILU(0) fill-in error, while keeping halo/ghost slots contiguous at the tail of the `5 × n_local` array.

## Matrix-Free Jacobian-Vector Products

At each Newton iteration, the linear system for Newton step $\Delta\mathbf{U}$ is:

```math
\left[\operatorname{diag}\!\left(\frac{V_i}{\Delta\tau_i} I_5\right) + \frac{\partial\mathbf{R}_2}{\partial\mathbf{U}}\right] \Delta\mathbf{U} = -\mathbf{R}_2(\mathbf{U}),
```

where $\mathbf{R}_2$ is the full 2nd-order spatial residual. In [`jvp_operator.jl`](https://github.com/NCC79601/Euler3DImplicit/blob/main/src/linear_solver/jvp_operator.jl#L78), exact matrix-vector product is computed via forward-mode `Enzyme`:

```math
Jv = \left.\frac{\mathrm{d}}{\mathrm{d}\epsilon}\mathbf{R}_2(\mathbf{U} + \epsilon v)\right|_{\epsilon = 0} + \frac{V}{\Delta\tau} v,
```

passing `Duplicated(U, V)` through the exact `_residual_kernel!` with preallocated `Duplicated(ws, dws)` in [`ResidualWorkspace`](@ref). Parallelization is handled by custom forward/reverse `EnzymeRules` on [`halo_exchange!`](@ref) and global MPI reductions (`_mpi_sum`, `_mpi_extrema`).

## Preconditioner

We use **0-overlap Restricted Additive Schwarz (RAS)** to parallelize the preconditioner. The preconditioning matrix is built from the **1st-order** spatial operator $\mathbf{R}_1$:

```math
M = \operatorname{diag}\!\left(\frac{V_i}{\Delta\tau_i} I_5\right) + \left.\frac{\partial\mathbf{R}_1}{\partial\mathbf{U}}\right|_{\text{local rank}}.
```

To explicitly build the Jacobian matrix, `assemble_jacobian_1st!` scans edges and boundary faces once, calling `Enzyme.autodiff(Forward, ..., BatchDuplicated(U_i, basis5), ...)` with 5 unit basis vectors in `SVector{5}` to obtain exact $5\times 5$ flux Jacobian blocks $B_L = \partial\mathbf{F}/\partial\mathbf{U}_i$, $B_R = \partial\mathbf{F}/\partial\mathbf{U}_j$ in a single pass.

Each rank then performs an in-place **Point-Block ILU(0)** factorization over its owned `5×5` `SMatrix` blocks stored in `BlockCSRMatrix`:

```math
M = \underbrace{L U}_{P} - R_{\mathrm{drop}},
```

where $L$ has identity `5×5` diagonal blocks and $U$ stores inverted diagonal blocks $U_{ii}^{-1}$ directly during factorization (`factorize!`) so triangular forward/backward sweeps (`ldiv!`) execute using fast register-resident `SMatrix` multiplies with zero runtime divisions.

For more details about ILU factorizations, see [saad2003; pp. 268-286](@cite).

## Right-Preconditioned GMRES

`solve_linear_system!` wraps local owned vectors in `MPIVector` (overloading `Krylov.kdot`, `Krylov.knorm`, `Krylov.kaxpy!`, etc.) and solves the right-preconditioned system using restarted `Krylov.gmres!`:

```math
\left(J P^{-1}\right) y = -\mathbf{R}(\mathbf{U}), \qquad \Delta\mathbf{U} = P^{-1} y,
```

thus preserving the true unpreconditioned residual norm $\|\mathbf{R} + J\Delta\mathbf{U}\|_2$ in the stopping test and unrolling the final back-substitution $\Delta\mathbf{U} = P^{-1} y$ automatically.

## Forcing Term in Inexact Newton Method

When `convergence_criteria.method = "eisenstat_walker"`, the inexact-Newton forcing term $\eta_k$ is updated via Choice 2 of the Eisenstat-Walker method [kelley2003; p. 63](@cite):

```math
\eta_{\mathrm{raw}} = \gamma_{\mathrm{ew}} \left(\frac{\|\mathbf{R}_k\|_2}{\|\mathbf{R}_{k-1}\|_2}\right)^{\alpha_{\mathrm{ew}}}, \qquad
\eta_{\mathrm{safe}} = \gamma_{\mathrm{ew}} \eta_{k-1}^{\alpha_{\mathrm{ew}}},
```

```math
\eta_k = \begin{cases}
\max\left\{ \eta_\text{raw}, \eta_\text{safe} \right\}, & \text{if }\eta_\text{safe}>0.1 \\
\eta_\text{raw}, & \text{if } \eta_\text{safe} \leqslant 0.1
\end{cases}, \qquad \eta_k\gets \operatorname{clamp}\!\left\{ \eta_k; \eta_{\min},\eta_{\max} \right\}
```

and if the previous line-search step was strongly damped ($\alpha_{k-1} < 0.5$), $\eta_k$ is additionally capped at $\operatorname{clamp}\{\eta_{k-1}, \eta_{\min}, \eta_{\mathrm{init}}\}$ so inaccurate linear solves do not exacerbate globalization stalls.
