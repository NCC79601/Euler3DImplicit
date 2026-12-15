# [Nonlinear Solver](@id theory_nonlinear)

Converging steady 2nd-order transonic Euler problems from a uniform initial guess requires combining implicit pseudo-transient continuation (PTC) with physically constrained globalization.

## Pseudo-Transient Continuation (PTC)

At nonlinear step $k$, the local pseudo-time step $\Delta\tau_{k,i}$ at owned vertex $i$ is computed using the formula in [blazek2015; p. 176](@cite):

```math
\lambda_i = (|u_i| + a_i)\Delta\hat{S}_i^x + (|v_i| + a_i)\Delta\hat{S}_i^y + (|w_i| + a_i)\Delta\hat{S}_i^z,
\qquad
\Delta\tau_{k,i} = \mathrm{CFL}_k \cdot \frac{V_i}{\max(\lambda_i, 10^{-30})},
```

where $\Delta\hat{S}_i^d = \frac{1}{2}\left(\sum_{e \ni i} |S_{e,d}| + \sum_{b \ni i} |S_{b,d}|\right)$ are precomputed projected control-volume areas.

The CFL number evolves by **Switched Evolution Relaxation (SER)** [kelley1998](@cite) with optional **Constrained-PTC / ANK multiplicative progression** (`min_growth_factor` $\gamma_{\mathrm{ramp}} \ge 1$; [ceze2015](@cite); [yildirim2019](@cite)), coupled with the accepted line-search step size $\alpha$ (compared against the nominal full step $\alpha_{\mathrm{init}}$, not the positivity-clipped starting step $\alpha_0$):

```math
\mathrm{CFL}_{k+1} =
\begin{cases}
\operatorname{clamp}\!\left(\mathrm{CFL}_k \cdot \min\!\left\{g_{\mathrm{eff}},\, g_{\max}\right\}; \, \mathrm{CFL}_{\min},\, \mathrm{CFL}_{\max}\right), & \alpha = \alpha_{\mathrm{init}}, \\
\operatorname{clamp}(\mathrm{CFL}_k;\, \mathrm{CFL}_{\min},\, \mathrm{CFL}_{\max}), & 0.25\,\alpha_{\mathrm{init}} \le \alpha < \alpha_{\mathrm{init}}, \\
\max\{ \mathrm{CFL}_{\min},\, s_{\mathrm{fail}}\,\mathrm{CFL}_k \}, & \alpha < 0.25\,\alpha_{\mathrm{init}} \text{ or linear solver failed to converge},
\end{cases}
```

where $g_{\mathrm{raw}} = (\|\mathbf{R}_{k-1}\|_2 / \|\mathbf{R}_k\|_2)^{\beta}$ and $g_{\mathrm{eff}} = \max\{g_{\mathrm{raw}},\, \gamma_{\mathrm{ramp}}\}$ when $\gamma_{\mathrm{ramp}} > 1$ (or $g_{\mathrm{eff}} = g_{\mathrm{raw}}$ for pure Kelley–Keyes SER when $\gamma_{\mathrm{ramp}} = 1$). When a full step is accepted on $\mathbf{G}_k(\mathbf{U})$ and the linear solver converged, $\gamma_{\mathrm{ramp}} > 1$ prevents low-CFL explicit crawling and allows rapid recovery after transient shock-motion backtracks. Mild single-step polynomial backtracks ($0.25\,\alpha_{\mathrm{init}} \le \alpha < \alpha_{\mathrm{init}}$, matching the safeguarded 2-point quadratic range $[0.1, 0.5]$) hold the CFL unchanged; only severe backtracking ($\alpha < 0.25\,\alpha_{\mathrm{init}}$) or linear-solver non-convergence shrinks CFL by $s_{\mathrm{fail}}$.

Separately from the post-step SER update above, if line search fails completely across `max_steps` within step $k$, `solve_steady!` shrinks the CFL in-step by $s_{\mathrm{fail}}$, marks the preconditioner dirty, and retries the same nonlinear iteration up to `max_cfl_retries = 8` times before declaring divergence.

## Globalization

1. **Analytical Positivity & Relative-Change Step Limit ($\alpha_{\max}$)**:
   Before evaluating any trial residual, `_compute_positivity_step_limit` computes the exact closed-form largest step $\alpha_{\mathrm{bound}}$ across all MPI ranks satisfying
   ```math
   \rho(\alpha) \ge (1 - \delta_{\max})\rho > 0, \qquad p(\alpha) \ge p_{\min} := (1 - \delta_{\max})p_0 > 0,
   ```
   at every owned node, where $\delta_{\max}$ is `max_rel_change` (default `0.5`) ([ceze2015](@cite); [yildirim2019](@cite)). Writing $\mathbf{U}_i(\alpha) = (\rho + \alpha\Delta\rho,\, \mathbf{m} + \alpha\Delta\mathbf{m},\, E + \alpha\Delta E)$ with $\mathbf{m} = \rho\mathbf{v}$ and $E = \rho E_{\mathrm{tot}}$:
   - Density gives the linear bound $\alpha_{\rho,i} = \delta_{\max}\rho / (-\Delta\rho)$ when $\Delta\rho < 0$ (else $+\infty$).
   - On $[0, \alpha_{\rho,i}]$ where $\rho(\alpha) > 0$, multiplying $p(\alpha) \ge p_{\min}$ by $\frac{2\rho(\alpha)}{\gamma - 1} > 0$ yields the exact quadratic inequality $Q(\alpha) = A\alpha^2 + B\alpha + C \ge 0$ with $s = \frac{p_{\min}}{\gamma - 1}$, $\tilde{E}_0 = E - s$:
     ```math
     A = 2\Delta\rho\,\Delta E - \|\Delta\mathbf{m}\|_2^2, \qquad
     B = 2\rho\,\Delta E + 2\Delta\rho\,\tilde{E}_0 - 2\mathbf{m}\cdot\Delta\mathbf{m}, \qquad
     C = \frac{2\rho\,\delta_{\max}\,p_0}{\gamma - 1} > 0.
     ```
     Its smallest positive root $\alpha_{p,i}$ is evaluated in cancellation-free form for all sign cases ($A < 0$, $A = 0$, and convex dips $A > 0, B < 0, B^2 - 4AC > 0$). Taking the global `MPI.Allreduce(min)` gives $\alpha_{\mathrm{bound}}$; if $\alpha_{\mathrm{bound}} < \alpha_{\mathrm{init}}$, line search starts at $\alpha_0 = 0.99\,\alpha_{\mathrm{bound}}$ (otherwise $\alpha_0 = \alpha_{\mathrm{init}}$), guaranteeing physical admissibility from the very first trial.

2. **Monotone Armijo Line Search on the PTC Nonlinear Residual $\mathbf{G}_k(\mathbf{U})$**:
   At fixed anchor state $\mathbf{U}_k$ and diagonal mass matrix $D_k = \operatorname{diag}(V_i / \Delta\tau_{k,i} I_5)$, define the backward-Euler step nonlinear residual and quadratic merit function ([ceze2015](@cite); [yildirim2019](@cite)):
   ```math
   \mathbf{G}_k(\mathbf{U}) := D_k(\mathbf{U} - \mathbf{U}_k) + \mathbf{R}(\mathbf{U}), \qquad
   \phi(\alpha) := \frac{1}{2}\,\|\mathbf{G}_k(\mathbf{U}_k + \alpha\Delta\mathbf{U})\|_2^2.
   ```
   Because $\Delta\mathbf{U}$ solves the exact linearized PTC system $(D_k + \frac{\partial\mathbf{R}}{\partial\mathbf{U}})\Delta\mathbf{U} = -\mathbf{R}_k + r_{\mathrm{lin}}$ with $\|r_{\mathrm{lin}}\|_2 \le \eta_k \|\mathbf{R}_k\|_2$ and $\mathbf{G}_k(\mathbf{U}_k) = \mathbf{R}_k$, the directional derivative at $\alpha = 0$ satisfies:
   ```math
   \phi(0) = \frac{1}{2}\|\mathbf{R}_k\|_2^2, \qquad
   \phi'(0) = \mathbf{R}_k^{\mathsf{T}}\!\left(D_k + \frac{\partial\mathbf{R}}{\partial\mathbf{U}}\right)\Delta\mathbf{U}
   = -\|\mathbf{R}_k\|_2^2 + \mathbf{R}_k^{\mathsf{T}} r_{\mathrm{lin}}
   \le -(1 - \eta_k)\|\mathbf{R}_k\|_2^2 < 0.
   ```
   Thus $\Delta\mathbf{U}$ is **strictly a descent direction of $\phi(\alpha)$ for every $\mathrm{CFL} > 0$** (for $\eta_k < 1$), requires zero extra JVP evaluations, naturally allows transient steady-residual $\|\mathbf{R}(\mathbf{U})\|_2$ growth during low-CFL shock formation, and smoothly recovers steady Newton Armijo descent as $\mathrm{CFL} \to \infty$ ($D_k \to 0$). A trial step $\alpha$ is accepted when it satisfies the Armijo condition:
   ```math
   \phi(\alpha) \le (1 - 2 c_1 \alpha)\,\phi(0)
   \quad\Longleftrightarrow\quad
   \|\mathbf{G}_k(\mathbf{U}_k + \alpha\Delta\mathbf{U})\|_2 \le \sqrt{1 - 2 c_1 \alpha}\,\|\mathbf{R}_k\|_2.
   ```

3. **Polynomial Backtracking (2-Point Quadratic & 3-Point Cubic)**:
   When Armijo fails at $\alpha_1$, `_polynomial_backtrack_step` uses $\phi(0)$, the free exact-Newton slope $\phi'(0) = -2\phi(0)$, and $\phi(\alpha_1)$ to compute the strictly convex 2-point quadratic minimizer ([dennis1996; §6.3.2](@cite); [kelley2003; §1.6.1](@cite)):
   ```math
   \alpha_q = \frac{-\phi'(0)\,\alpha_1^2}{2\big(\phi(\alpha_1) - \phi(0) - \phi'(0)\alpha_1\big)}
   = \frac{\phi(0)\,\alpha_1^2}{\phi(\alpha_1) - (1 - 2\alpha_1)\phi(0)}.
   ```
   On subsequent backtracks, a 3-point cubic model through $(0, \phi(0), \phi'(0))$, $(\alpha_{\mathrm{prev}}, \phi_{\mathrm{prev}})$, and $(\alpha_{\mathrm{curr}}, \phi_{\mathrm{curr}})$ is solved (falling back to 2-point quadratic if ill-conditioned), safeguarded to $[\sigma_{\min}\alpha_{\mathrm{curr}}, \sigma_{\max}\alpha_{\mathrm{curr}}]$.

## Optional Acceleration Techniques

- **First-Order Warm-Start (`first_order_startup`)**: Optionally runs 1st-order spatial iterations at capped CFL until `rel_R <= residual_threshold` or `max_iterations` is reached, establishing shock location and bulk flow features before switching seamlessly to 2nd-order WLSQ reconstruction, restoring the initial 2nd-order reference norm $\|\mathbf{R}_0\|_2$, and resetting CFL to `cfl_after_switch`.
- **Preconditioner Lagging (`preconditioner_lagging`)**: Reassembling the 1st-order block Jacobian and factoring ILU(0) can be lagged via `"none"`, `"fixed_interval"`, or `"adaptive"`. In `"fixed_interval"` mode, rebuild occurs every `interval` steps (or on `iter <= 1`, failed linear solve, or strong line-search backtracking). In `"adaptive"` mode, rebuild is triggered whenever:
  - iteration $\le 1$ or line search backtracked strongly ($\alpha < 0.25\alpha_{\mathrm{init}}$) or failed,
  - steps since rebuild $\ge$ `max_interval`,
  - current CFL changed relative to build-time CFL by factor $\ge$ `cfl_ratio_threshold`,
  - the previous linear solve failed to converge, or
  - previous linear iterations reached or exceeded $\max(\text{\texttt{gmres\_abs\_threshold}},\, \lceil \text{\texttt{gmres\_ratio\_threshold}} \times \max(\text{baseline\_iters}, 1) \rceil)$.
- **Limiter Freezing (`limiter_freezing`)**: For stiff transonic shocks where 1-ring min/max limiter switching causes late-stage limit cycles, enabling `limiter_freezing` locks $\boldsymbol{\Psi}$ once `iter >= min_iterations` and `rel_R <= residual_threshold`, restoring exact $C^\infty$ smoothness for rapid quadratic Newton convergence. The frozen state is also propagated to the discrete adjoint solver so adjoint differentiation matches the converged frozen-limiter operator.
