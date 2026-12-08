# [Monitors & Discrete Adjoint](@id theory_monitors_adjoint)

## Physical Monitors & Topological DAG Evaluation

`Euler3DImplicit.jl` evaluates all surface, volume, and composite monitors directly from the converged or intermediate nondimensional conservative state ``\mathbf{U}`` and scales results into SI physical units via [`field_reference_scale`](@ref). Because every monitor kernel is written in AD-safe generic Julia (`where {T}`), any configured monitor—including multi-level composite expressions—can be marked `adjoint: true` without hand-differentiation.

### Surface & Volume Reductions

- **Integral & Weighted Means**:
  ```math
  I_{\mathrm{surf}}(q) = \sum_{k \in \mathcal{P}} q_k A_k, \qquad
  \bar{q}_{\mathrm{area}} = \frac{\sum_{k \in \mathcal{P}} q_k A_k}{\sum_{k \in \mathcal{P}} A_k}, \qquad
  \bar{q}_{\mathrm{vol}} = \frac{\sum_{i=1}^{N_{\mathrm{owned}}} q_i V_i}{\sum_{i=1}^{N_{\mathrm{owned}}} V_i}.
  ```
- **Flux-Consistent Mass Flow & Mass-Flow Average**: Uses the exact boundary Riemann discrete mass flux ``\dot{m}_k = (\mathbf{F}_{\mathrm{num}}(\mathbf{W}_k, \mathbf{W}_{b,k}, \mathbf{S}_k))_1`` so `mass_flow` balances the discrete continuity residual across the mesh to machine precision:
  ```math
  \dot{m} = \sum_{k \in \mathcal{P}} \dot{m}_k, \qquad
  \bar{q}_{\dot{m}} = \frac{\sum_{k \in \mathcal{P}} |\dot{m}_k| q_k}{\sum_{k \in \mathcal{P}} |\dot{m}_k|}.
  ```
- **Force Projection (`force`)**: Integrates wall static pressure along unit vector ``\hat{\mathbf{d}}`` using the same Blazek Galerkin triangular quadrature ``p_{w,1} = \frac{1}{8}(6p_1 + p_2 + p_3)`` as `SlipWallBC`.
- **Shift-Stabilized Kreisselmeier-Steinhauser (KS) Aggregation**: Nondifferentiable pointwise `min`/`max` extrema cannot serve as adjoint objectives; `surface_ks_max`, `surface_ks_min`, `volume_ks_max`, and `volume_ks_min` evaluate smooth weighted KS bounds directly on nondimensional field values ``\tilde{q}_i`` shifted by the global extremum ``\tilde{q}_{\mathrm{ext}}`` to prevent exponential overflow:
  ```math
  \mathrm{KS}_{\max}(q) = s_q \left[ \tilde{q}_{\max} + \frac{1}{\rho_{\mathrm{KS}}} \ln\!\left( \frac{\sum_i w_i \exp\!\left(\rho_{\mathrm{KS}}(\tilde{q}_i - \tilde{q}_{\max})\right)}{\sum_i w_i} \right) \right],
  ```
  where ``w_i`` is dual face area ``A_i`` (surface) or cell volume ``V_i`` (volume), ``\rho_{\mathrm{KS}}`` is `ks_rho`, and ``s_q`` restores SI units. Performing the exponential in nondimensional units makes KS aggregation invariant to reference unit scaling.

### Composite Monitors (`linear_combination`, `ratio`, `product`, `power`, `abs`)

Composite monitors are ordered once by Kahn topological sorting in `resolve_monitors` (detecting missing operands or cycles at config load/resolve time) and evaluated over scalar intermediate values.

---

## Discrete Adjoint Formulation (Implicit Function Theorem)

Following the implicit-function formulation popularized in CFD shape optimization by Martins et al., let the steady discrete Euler residual vanish with respect to design variables ``x = (\mathbf{X}, \boldsymbol{\alpha}_{\mathrm{bc}})`` (dimensional volumetric vertex coordinates ``\mathbf{X} \in \mathbb{R}^{3\times N_{\mathrm{nodes}}}`` and scalar boundary-condition parameters ``\boldsymbol{\alpha}_{\mathrm{bc}}``):

```math
\mathbf{R}(\mathbf{U}(x),\, x) = \mathbf{0}.
```

Differentiating the steady state equation with respect to ``x`` gives:

```math
\frac{\partial\mathbf{R}}{\partial\mathbf{U}} \frac{\mathrm{d}\mathbf{U}}{\mathrm{d}x} + \frac{\partial\mathbf{R}}{\partial x} = \mathbf{0}
\quad\Longrightarrow\quad
\frac{\mathrm{d}\mathbf{U}}{\mathrm{d}x} = -\left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{-1} \frac{\partial\mathbf{R}}{\partial x}.
```

Applying the chain rule to any scalar objective monitor ``J(\mathbf{U}(x), x)`` and substituting ``\mathrm{d}\mathbf{U}/\mathrm{d}x`` eliminates the state derivative:

```math
\frac{\mathrm{d}J}{\mathrm{d}x}
= \frac{\partial J}{\partial x} + \frac{\partial J}{\partial\mathbf{U}} \frac{\mathrm{d}\mathbf{U}}{\mathrm{d}x}
= \frac{\partial J}{\partial x} - \underbrace{\frac{\partial J}{\partial\mathbf{U}} \left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{-1}}_{\psi^{\mathsf{T}}} \frac{\partial\mathbf{R}}{\partial x}.
```

Thus, solving for the discrete adjoint vector ``\psi`` requires one transposed linear system per objective ``J``, independent of the number of shape or boundary design variables:

```math
\left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{\mathsf{T}} \psi = \left(\frac{\partial J}{\partial\mathbf{U}}\right)^{\mathsf{T}},
\qquad
\frac{\mathrm{d}J}{\mathrm{d}x} = \frac{\partial J}{\partial x} - \psi^{\mathsf{T}} \frac{\partial\mathbf{R}}{\partial x}.
```

## Transpose VJP Operator, Reversible MPI Rules & Adjoint-PTC

- **Matrix-Free Transpose Vector-Jacobian Product (`compute_vjp!`)**: `AdjointLinearOperator` evaluates ``v \mapsto (\partial\mathbf{R}/\partial\mathbf{U})^{\mathsf{T}} v`` by applying `Enzyme.autodiff(Reverse, ...)` to the exact 2nd-order `_residual_kernel!`.
- **Symmetric Reversible MPI `EnzymeRules`**:
  - Forward `halo_exchange!` scatters owned columns to halo/periodic-ghost columns; its exact adjoint partner [`halo_accumulate!`](@ref) gathers halo/periodic-ghost adjoints back onto owning columns (`+=`) and zeroes the ghost slots, satisfying ``\langle z, J v \rangle_{\Omega} = \langle v, J^{\mathsf{T}} z \rangle_{\Omega}`` to machine precision (`< 1e-13`) across MPI ranks.
  - Global scalar sums (`_mpi_sum`) are self-adjoint under reverse mode (`allreduce(+)` on inputs); parallel extrema (`_mpi_extrema`) route the scalar seed strictly to the owning rank/element via an `Allreduce(MINLOC/MAXLOC)`-equivalent index tag.
- **Right-Preconditioned Transpose GMRES & Adjoint-PTC**: The assembled 1st-order Jacobian ``M_1`` is transposed in-place via `transpose_block_csr!` (swapping ``(i, j)`` 5×5 blocks with transpose ``B^{\mathsf{T}}``) and factored into a transpose Point-Block ILU(0) preconditioner ``P_1^{\mathsf{T}}``. For stiff transonic/average-outlet cases where pure steady GMRES stagnates, setting finite `solver.adjoint.ptc_cfl` activates **Adjoint-PTC** defect correction:
  ```math
  \left(\frac{V}{\Delta\tau_m} I_5 + \left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{\mathsf{T}}\right)\Delta\psi_m = r_m, \qquad
  r_m = \left(\frac{\partial J}{\partial\mathbf{U}}\right)^{\mathsf{T}} - \left(\frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)^{\mathsf{T}} \psi_m,
  ```
  ramping ``\mathrm{CFL}`` by ``4\times`` per outer defect-correction step until ``\|r_m\|_2 / \|r_0\|_2 \le \text{tol}``.

## Coupled Shape & Boundary Derivative Evaluation

To compute ``\mathrm{d}J/\mathrm{d}\mathbf{X}`` and ``\mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}`` in one reverse-AD pass per objective:

1. `GeometryDiffTopology` precomputes pure-integer element-to-dual-face and boundary-triangle mappings.
2. At fixed converged ``\mathbf{U}``, `_total_derivative_eval` recomputes nondimensional median-dual geometry (`coords`, `volumes`, `edge_normals`, `patch_normals`), boundary patch normals/areas, and the 3-column MGS QR WLSQ weights `wlsq_coeffs` from active `(coords_dim, α_bc)` in zero-allocation buffers (`AdjointActiveBuffers`), evaluates `_compute_residual_active!` and `_eval_mon_tuple_active!`, and returns the scalar functional:
   ```math
   \mathcal{F}(\mathbf{X}, \boldsymbol{\alpha}_{\mathrm{bc}}) = J(\mathbf{U}, \mathbf{X}, \boldsymbol{\alpha}_{\mathrm{bc}}) - \psi^{\mathsf{T}} \mathbf{R}(\mathbf{U}, \mathbf{X}, \boldsymbol{\alpha}_{\mathrm{bc}}).
   ```
3. Reverse-mode `Enzyme` over ``\mathcal{F}`` directly yields total shape derivatives `dJ/dX` (followed by `halo_accumulate!` across MPI partitions and periodic ghosts) and total boundary-condition parameter derivatives `dJ/dα_bc` (followed by `MPI.Allreduce(..., +)`).

## Multi-Level Derivative Verification

All three independent checks are automated in the test suite:
1. **Transpose Identity**: ``\langle z, J v \rangle`` vs ``\langle v, J^{\mathsf{T}} z \rangle`` matches to ``< 10^{-13}`` in serial and 4-rank MPI.
2. **Forward-AD Tangent Check (`verify_adjoint_forward_ad`)**: Solves the forward tangent system ``(\partial\mathbf{R}/\partial\mathbf{U})\,\dot{\mathbf{U}} = -\partial\mathbf{R}/\partial x \cdot \dot{x}`` and compares ``\dot{J}_{\mathrm{fwd}}`` against ``\langle \mathrm{d}J/\mathrm{d}\mathbf{X}, \dot{\mathbf{X}}\rangle + \langle \mathrm{d}J/\mathrm{d}\boldsymbol{\alpha}_{\mathrm{bc}}, \dot{\boldsymbol{\alpha}}_{\mathrm{bc}}\rangle`` to ``< 10^{-6}``.
3. **Central Finite Differences**: Perturbs nonlinear steady solves wrt ``p_{\mathrm{out}}`` (`±200 Pa`) and matches ``\mathrm{d}J/\mathrm{d}p_{\mathrm{out}}`` within ``< 10^{-4}``.
