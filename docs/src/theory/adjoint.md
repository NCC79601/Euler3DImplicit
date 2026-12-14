# [Discrete Adjoint](@id theory_adjoint)

## Adjoint Formulation

Following the implicit-function adjoint formulation [martins2021; pp. 252-258](@cite), when the primal solver is converged, the steady discrete Euler residual vanishes with respect to design variables $\mathbf{X} = (\mathbf{x}, \boldsymbol{\alpha}_{\mathrm{bc}})$ (dimensional volumetric vertex coordinates $\mathbf{x} \in \mathbb{R}^{3\times N_{\mathrm{nodes}}}$ and scalar boundary-condition parameters $\boldsymbol{\alpha}_{\mathrm{bc}}$):

```math
\mathbf{R}(\mathbf{U}(\mathbf{X}),\, \mathbf{X}) = \mathbf{0}.
```

Differentiating the steady state equation with respect to $\mathbf{X}$ gives:

```math
\frac{\partial\mathbf{R}}{\partial\mathbf{U}} \frac{\mathrm{d}\mathbf{U}}{\mathrm{d}\mathbf{X}} + \frac{\partial\mathbf{R}}{\partial \mathbf{X}} = \mathbf{0}
\quad\Longrightarrow\quad
\frac{\mathrm{d}\mathbf{U}}{\mathrm{d}\mathbf{X}} = -\left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{-1} \frac{\partial\mathbf{R}}{\partial \mathbf{X}}.
```

Applying the chain rule to any scalar objective monitor $J(\mathbf{U}(\mathbf{X}), \mathbf{X})$ and substituting $\mathrm{d}\mathbf{U}/\mathrm{d}\mathbf{X}$ eliminates the state derivative:

```math
\frac{\mathrm{d}J}{\mathrm{d}\mathbf{X}}
= \frac{\partial J}{\partial \mathbf{X}} + \frac{\partial J}{\partial\mathbf{U}} \frac{\mathrm{d}\mathbf{U}}{\mathrm{d}\mathbf{X}}
= \frac{\partial J}{\partial \mathbf{X}} - \underbrace{\frac{\partial J}{\partial\mathbf{U}} \left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{-1}}_{\boldsymbol{\psi}^{\mathsf{T}}} \frac{\partial\mathbf{R}}{\partial \mathbf{X}}.
```

Thus, solving for the discrete adjoint vector $\boldsymbol{\psi}$ requires one transposed linear system per objective $J$, independent of the number of shape or boundary design variables:

```math
\left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{\mathsf{T}} \boldsymbol{\psi} = \left(\frac{\partial J}{\partial\mathbf{U}}\right)^{\mathsf{T}},
\qquad
\frac{\mathrm{d}J}{\mathrm{d}\mathbf{X}} = \frac{\partial J}{\partial \mathbf{X}} - \boldsymbol{\psi}^{\mathsf{T}} \frac{\partial\mathbf{R}}{\partial \mathbf{X}}.
```

## Transpose VJP Operator

- **Matrix-Free Transpose Vector-Jacobian Product (`compute_vjp!`)**: `AdjointLinearOperator` evaluates $v \mapsto (\partial\mathbf{R}/\partial\mathbf{U})^{\mathsf{T}} v$ by applying `Enzyme.autodiff(Reverse, ...)` to the exact 2nd-order `_residual_kernel!`.
- **Symmetric Reversible MPI `EnzymeRules`**:
  - Forward `halo_exchange!` scatters owned columns to halo/periodic-ghost columns; its exact adjoint partner [`halo_accumulate!`](@ref) gathers halo/periodic-ghost adjoints back onto owning columns (`+=`) and zeroes the ghost slots, satisfying $\langle z, J v \rangle_{\Omega} = \langle v, J^{\mathsf{T}} z \rangle_{\Omega}$ to machine precision (`< 1e-13`) across MPI ranks.
  - Global scalar sums (`_mpi_sum`) are self-adjoint under reverse mode (`allreduce(+)` on inputs); parallel extrema (`_mpi_extrema`) use a zero-derivative `EnzymeRule`, which is exact for shift-invariant KS aggregation ($\partial \mathrm{KS}/\partial \tilde{q}_{\mathrm{ext}} \equiv 0$, while non-smooth raw `min`/`max` monitors are rejected for `adjoint: true` at config validation).
- **Right-Preconditioned Transpose Krylov & SER Adjoint-PTC**: The steady 1st-order Jacobian $M_1$ is assembled once and transposed into a preallocated steady buffer $M_1^{\mathsf{T}}$ via `transpose_block_csr!` (swapping $(i, j)$ 5×5 blocks with transpose $B^{\mathsf{T}}$), then factored into a transpose Point-Block ILU(0) preconditioner $P_1^{\mathsf{T}}$ for `GMRES` (default) or `BiCGSTAB` (`solver.adjoint.solver`). For stiff transonic cases where pure steady Krylov stagnates, configuring `solver.adjoint.ptc` (or the `ptc_cfl` shorthand) activates **Adjoint-PTC** defect correction:
  ```math
  \left[\operatorname{diag}\!\left(\frac{V_i}{\Delta\tau_{m,i}} I_5\right) + \left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{\mathsf{T}}\right]\Delta\boldsymbol{\psi}_m = r_m, \qquad
  r_m = \left(\frac{\partial J}{\partial\mathbf{U}}\right)^{\mathsf{T}} - \left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{\mathsf{T}} \boldsymbol{\psi}_m,
  ```
  where $r_m$ is the steady adjoint residual. At each outer step $m$, the transient preconditioner reuses the pre-assembled steady $M_1^{\mathsf{T}}$ base—adding only the diagonal mass blocks $(V_i / \Delta\tau_{m,i}) I_5$ before `factorize!` without re-running Enzyme assembly—and evolves $\mathrm{CFL}_m$ adaptively using the same `AbstractPTCConfig` / SER `update_cfl` & `shrink_cfl` logic as the primal solver until $\|r_m\|_2 / \|r_0\|_2 \le \text{tol}$.
- **Limiter-Freezing Consistency**: When the primal solve converged with `limiter_freezing` active, `solve` passes `freeze_limiter = result.limiter_frozen` into `solve_adjoints!` so both the transpose VJP (`AdjointLinearOperator`) and Lagrangian total-derivative evaluation differentiate the exact converged operator $\mathbf{R}_{\mathrm{frozen}}(\mathbf{U}^*; \boldsymbol{\Psi}_{\mathrm{frozen}}) = \mathbf{0}$.

## Coupled Shape & Boundary Derivative Evaluation

To compute $\mathrm{d}J/\mathrm{d}\mathbf{x}$ and $\mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}$ in one reverse-AD pass per objective:

1. `GeometryDiffTopology` precomputes pure-integer element-to-dual-face and boundary-triangle mappings.
2. At fixed converged $\mathbf{U}$, `_evaluate_lagrangian` recomputes nondimensional median-dual geometry (`coords`, `volumes`, `edge_normals`, `patch_normals`), boundary patch normals/areas, and the WLSQ weights `wlsq_coeffs` from active `(coords_dim, α_bc)` in zero-allocation buffers (`AdjointActiveBuffers`), evaluates `_compute_residual_active!` and `_eval_mon_tuple_active!`, and returns the scalar Lagrangian:
   ```math
   \mathcal{L}(\mathbf{x}, \boldsymbol{\alpha}_{\mathrm{bc}}) = J(\mathbf{U}, \mathbf{x}, \boldsymbol{\alpha}_{\mathrm{bc}}) - \boldsymbol{\psi}^{\mathsf{T}} \mathbf{R}(\mathbf{U}, \mathbf{x}, \boldsymbol{\alpha}_{\mathrm{bc}}).
   ```
    Note that $\mathcal{L}$ is the Lagrangian of the objective $J$ under constraint $\mathbf{R}(\mathbf{U},\mathbf{X})=\mathbf{0}$. If we treat $\boldsymbol{\psi}$ as fixed, then the total derivative $\mathrm{d}J/\mathrm{d}\mathbf{X}$ can simply be computed as $\partial \mathcal{L} / \partial \mathbf{X}$, which greatly reduces the complexity.

3. Reverse-mode `Enzyme` over $\mathcal{L}$ directly yields total shape derivatives `dJ/dx` (followed by `halo_accumulate!` across MPI partitions and periodic ghosts) and total boundary-condition parameter derivatives `dJ/dα_bc` (followed by `MPI.Allreduce(..., +)`).

## Derivative Verification

All three independent checks are automated in the test suite:
1. **Transpose Identity**: $\langle z, J v \rangle$ vs $\langle v, J^{\mathsf{T}} z \rangle$ matches to $< 10^{-13}$ in serial and 4-rank MPI.
2. **Forward-AD Tangent Check (`verify_adjoint_forward_ad`)**: Solves the forward tangent system $(\partial\mathbf{R}/\partial\mathbf{U})\,\dot{\mathbf{U}} = -\partial\mathbf{R}/\partial \mathbf{X} \cdot \dot{\mathbf{X}}$ and compares $\dot{J}_{\mathrm{fwd}}$ against $\langle \mathrm{d}J/\mathrm{d}\mathbf{x}, \dot{\mathbf{x}}\rangle + \langle \mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}, \dot{\boldsymbol{\alpha}}_{\mathrm{bc}}\rangle$ to $< 10^{-6}$.
3. **Central Finite Differences**: Perturbs nonlinear steady solves wrt $p_{\mathrm{out}}$ (`±1 Pa`) and matches $\mathrm{d}J/\mathrm{d}p_{\mathrm{out}}$ within $< 10^{-4}$.
