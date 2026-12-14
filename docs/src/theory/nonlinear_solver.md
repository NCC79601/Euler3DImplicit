# [Nonlinear Solver](@id theory_nonlinear)

Converging steady 2nd-order transonic Euler problems from a uniform initial guess requires combining implicit pseudo-time stepping with non-monotone globalization strategies.

## Pseudo-Transient Continuation (PTC)

At nonlinear step $k$, the local pseudo-time step $\Delta\tau_i$ at owned vertex $i$ is computed using the formula in [blazek2015; p. 176](@cite):

```math
\lambda_i = (|u_i| + a_i)\Delta\hat{S}_i^x + (|v_i| + a_i)\Delta\hat{S}_i^y + (|w_i| + a_i)\Delta\hat{S}_i^z,
\qquad
\Delta\tau_i = \mathrm{CFL} \cdot \frac{V_i}{\max(\lambda_i, 10^{-30})},
```

where $\Delta\hat{S}_i^d = \frac{1}{2}\left(\sum_{e \ni i} |S_{e,d}| + \sum_{b \ni i} |S_{b,d}|\right)$ are precomputed projected control-volume areas.

The CFL number evolves by **Switched Evolution Relaxation (SER)** [kelley1998](@cite) coupled with the accepted line-search step size $\alpha$:

```math
\mathrm{CFL}_{k+1} =
\begin{cases}
\operatorname{clamp}\!\left(\mathrm{CFL}_k \cdot \min\!\left\{\left(\frac{\|\mathbf{R}_{k-1}\|_2}{\|\mathbf{R}_k\|_2}\right)^{\beta},\, g_{\max}\right\}; \, \mathrm{CFL}_{\min},\, \mathrm{CFL}_{\max}\right), & \alpha = \alpha_{\mathrm{init}}, \\
\operatorname{clamp}(\mathrm{CFL}_k;\, \mathrm{CFL}_{\min},\, \mathrm{CFL}_{\max}), & 0.5\,\alpha_{\mathrm{init}} \le \alpha < \alpha_{\mathrm{init}}, \\
\max\{ \mathrm{CFL}_{\min},\, s_{\mathrm{fail}}\,\mathrm{CFL}_k \}, & \alpha < 0.5\,\alpha_{\mathrm{init}} \text{ or solver failed}.
\end{cases}
```

When full Newton step is accepted, we increase the CFL number according to the relative residual drop factor, and limit the maximum CFL increase factor to be no greater than $g_{\max}$. When line-search is heavily backtracked, we use factor $s_\text{fail}$ to decrease CFL for the next step. Otherwise, when line-search is only slightly backtracked, we keep the CFL unchanged.

If line search fails completely across `max_steps`, then `solve_steady!` backs off the CFL inside the step, marks the preconditioner dirty, and retries up to `max_cfl_retries = 8` times before declaring divergence. <!-- TODO: the explanation for the CFL back off mechanism is not clear, is this counted as "solver failed?" -->

## Globalization

1. **Positivity & Relative-Change Safeguard**: Every trial state $\mathbf{U}_{\mathrm{try}} = \mathbf{U} + \alpha\Delta\mathbf{U}$ is screened across all MPI ranks (`check_state_update`) before calling `compute_residual!`, enforcing:
   ```math
   \rho_{\mathrm{try}} \ge (1 - \delta_{\max}) \rho > 0, \qquad p_{\mathrm{try}} \ge (1 - \delta_{\max}) p > 0,
   ```
   where $\delta_{\max}$ is `max_rel_change` (default `0.5`). Unphysical trial steps immediately halve/shrink $\alpha$ and reset the quadratic model history.

<!-- TODO: analytic maximum allowable step computation? -->

2. **Zhang-Hager Non-Monotone Reference + Gaussian Low-CFL Rise Envelope**:
   To let strong discontinuities form cleanly at small initial CFLs without overly restrictive Armijo rejection, `solve_steady!` maintains a Zhang-Hager [zhang2004](@cite) running convex combination $C_k$ (`nonmonotone_window` $\approx M$ via $\eta_{\mathrm{zh}} = (M - 1)/(M + 1)$):
   ```math
   Q_{k+1} = \eta_{\mathrm{zh}} Q_k + 1, \qquad
   C_{k+1} = \frac{\eta_{\mathrm{zh}} Q_k C_k + \|\mathbf{R}_k\|_2}{Q_{k+1}}.
   ```
   A Gaussian rise factor decays smoothly as CFL grows above `cfl_ref`:
   ```math
   \mu_{\mathrm{eff}}(\mathrm{CFL}) = 1 + (\mu_{\mathrm{rise}} - 1)\exp\!\left(-\left(\frac{\mathrm{CFL}}{\mathrm{CFL}_{\mathrm{ref}}}\right)^2\right).
   ```
   **Key stability invariant**: $\mu_{\mathrm{eff}}$ is applied *only* to the current residual norm $\|\mathbf{R}_k\|_2$ and never inflates the Zhang-Hager reference $C_k$:
   ```math
   \|\mathbf{R}(\mathbf{U}_{\mathrm{try}})\|_2 \le \max\!\Big((1 - c_1 \alpha)\, C_k,\; (\mu_{\mathrm{eff}} - 1 > c_1 ? \mu_{\mathrm{eff}}\|\mathbf{R}_k\|_2 : 0)\Big).
   ```
   Once $\mathrm{CFL} \gg \mathrm{CFL}_{\mathrm{ref}}$, $\mu_{\mathrm{eff}} \to 1$ and strict Lyapunov non-monotone descent governs late-stage Newton convergence.

!!! warning "Warning"
    The so-called "Gaussian low-CFL rise envelope" is skeptical of AI hallucination, and shall be seriously re-considered. <!--TODO-->
    
    A better choice may be to reduce the NONLINEAR residual during line search? Another choice: When CFL is lower than a specified threshold, line search is disabled and the flow is allowed to develop freely; after the CFL increases to be larger than threshold, then nonmonotone line search is activated. Need to compare and choose.

3. **3-Point Quadratic Step Prediction**: When two trial points $(\alpha_1, \phi_1)$ and $(\alpha_2, \phi_2)$ with $\phi(\alpha) = \|\mathbf{R}(\mathbf{U} + \alpha\Delta\mathbf{U})\|_2^2$ are valid alongside $\phi_0 = \|\mathbf{R}_k\|_2^2$, `_kelley_quadratic_step` fits a parabola $\phi(\alpha) \approx \phi_0 + b\alpha + a\alpha^2$ and takes its minimizer $\alpha_q = -b/(2a)$ when convex ($a > 0, b < 0$), safeguarded to $[\sigma_{\min}\alpha_2, \sigma_{\max}\alpha_2]$.

<!-- TODO: remove _kelley from the function name? Also, if nonlinear residual is used, a better choice is to use directional derivative at \alpha = 0 (which is free) so 2-point quadratic step is viable -->

## Optional Acceleration Techniques

- **First-Order Warm-Start (`first_order_startup`)**: Optionally runs 1st-order spatial iterations at capped CFL until `rel_R <= residual_threshold` or `max_iterations` is reached, establishing shock location and boundary layers before switching seamlessly to 2nd-order WLSQ reconstruction, re-baselining $\|\mathbf{R}_0\|_2$ and $C_k$, and resetting CFL to `cfl_after_switch`.
- **Preconditioner Lagging (`preconditioner_lagging`)**: Reassembling the 1st-order block Jacobian and factoring ILU(0) can be lagged via `"none"`, `"fixed_interval"`, or `"adaptive"`. In `"adaptive"` mode, rebuild is triggered whenever:
  - iteration $\le 1$ or line search backtracked strongly ($\alpha < 0.5\alpha_{\mathrm{init}}$) or failed,
  - steps since rebuild $\ge$ `max_interval`,
  - current CFL changed relative to build-time CFL by factor $\ge$ `cfl_ratio_threshold`, or
  - previous GMRES iterations exceeded `gmres_abs_threshold` or `gmres_ratio_threshold × baseline_gmres`.
- **Limiter Freezing (`limiter_freezing`)**: For stiff transonic shocks where 1-ring min/max limiter switching causes late-stage limit cycles, enabling `limiter_freezing` locks $\boldsymbol{\Psi}$ once `iter >= min_iterations` and `rel_R <= residual_threshold`, restoring exact $C^\infty$ smoothness for rapid quadratic Newton convergence.
