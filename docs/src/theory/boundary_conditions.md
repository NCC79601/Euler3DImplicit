# [Boundary Conditions](@id theory_bc)

All boundary conditions in `Euler3DImplicit.jl` are imposed **weakly through boundary fluxes** rather than strong Dirichlet overwriting of owned vertex DOFs. Weak enforcement preserves discrete conservation, couples naturally into both the 1st-order `Enzyme` Jacobian and discrete adjoint transpose, and ensures exact consistency between residual assembly and discrete mass-flow monitors.

Let $\mathbf{W}_i = (\rho_i, u_i, v_i, w_i, p_i)^{\mathsf{T}}$ denote the interior primitive state at boundary node $i$ with outward boundary area vector $\mathbf{S}_b = A_b \mathbf{n}$ ($\mathbf{n}$ pointing *out* of the fluid domain). Except for `slip_wall`, each boundary constructs a boundary primitive state $\mathbf{W}_b$ and adds numerical flux $\mathbf{F}_{\mathrm{num}}(\mathbf{W}_i, \mathbf{W}_b, \mathbf{S}_b)$ to residual $\mathbf{R}_i$.

## Slip Wall (`slip_wall`)

Zero normal convective mass/energy flux is enforced identically, leaving pure static pressure acting on the wall faces. Following the linearly-exact median-dual boundary pressure quadrature for unstructured tetrahedral grids ([blazek2015; p. 260, eq. (8.13)](@cite); proven uniquely 2nd-order accurate on edge-based tetrahedral schemes in [nishikawa2015](@cite)), each boundary triangle $(v_1, v_2, v_3)$ with face area vector $\mathbf{A}_f$ distributes weighted pressure loads to its owned vertices:

```math
p_{w,1} = \frac{6 p_1 + p_2 + p_3}{8}, \qquad
\mathbf{R}^{\mathrm{mom}}_{v_1} \mathrel{+}= p_{w,1} \frac{\mathbf{A}_f}{3},
```

and cyclically for $v_2, v_3$. An identical quadrature weight is used by the `force` monitor so integrated drag matches the discrete residual momentum balance.

## Subsonic Total Condition Inlet (`inlet`)

Prescribes total pressure $p_0$, total temperature $T_0$, and inflow unit direction vector $\mathbf{d}$ ($-\mathbf{n}$ for `"normal_to_patch"`, or normalized user vector for `"vector"`).

Here we treat vector $\mathbf{n}$ as the $+x$ direction for the localized 1D Riemann problem, so the left state is the interior state, and the right state is the boundary state to be constructed. One outgoing acoustic Riemann invariant $\mathcal{R}^+$ propagates from the interior to the boundary:

```math
\mathcal{R}^+ = q_{n,i} + \frac{2}{\gamma - 1} a_i, \qquad q_{n,i} = \mathbf{v}_i \cdot \mathbf{n}, \qquad \cos\theta = \max\{-\mathbf{d}\cdot\mathbf{n},\, 10^{-6}\}.
```

Using constant total enthalpy $(\gamma - 1) c_p T_0 = \gamma R T_0 = a_0^2 = a_b^2 + \frac{\gamma - 1}{2} \|\mathbf{v}_b\|_2^2$ with $\mathbf{v}_b = u_b \mathbf{d}$ and $q_{n,b} = -u_b \cos\theta$, eliminating $u_b$ yields a quadratic equation whose physical root for the boundary sound speed is:

```math
a_b = \min\!\left\{\frac{(\gamma - 1)\mathcal{R}^+ + \cos\theta \sqrt{\max\!\left\{(\gamma - 1)\left[\left((\gamma - 1)\cos^2\theta + 2\right)a_0^2 - \frac{(\gamma - 1)^2}{2}(\mathcal{R}^+)^2\right],\, 10^{-12} a_0^2\right\}}}{(\gamma - 1)\cos^2\theta + 2},\, a_0\right\}.
```

See [blazek2015; pp. 268-269](@cite) for more detailed discussions. Here the $\max$ operator within the square root is used for two reasons:
 - Prevent singularity when the radicand (discriminant) is approaching zero;
 - Avoid the radicand to become negative (which can happen during line search where $\mathcal{R}^+$ might become large).

Also, we limit $a_b$ to be no greater than $a_0$. Otherwise, if the discriminant is truncated to $10^{-12}a_0^2$, then the result for $a_b$ will increase linearly with $\mathcal{R}^+$ and might exceed $a_0$, which is certainly not a physical result.

### AD-Safe Velocity Recovery

Instead of recovering speed via $\sqrt{2 c_p (T_0 - T_b)}$ (whose derivative blows up as $\|\mathbf{v}_b\| \to 0$ at stagnation or initial rest) which is suggested in [blazek2015; p. 269, eq. (8.36)](@cite), we recover velocity magnitude linearly from $\mathcal{R}^+$:



```math
u_b = \max\!\left\{\frac{\frac{2}{\gamma - 1} a_b - \mathcal{R}^+}{\cos\theta},\, 0\right\},
\qquad
T_b = T_0 \left(\frac{a_b}{a_0}\right)^2,
\qquad
p_b = p_0 \left(\frac{a_b}{a_0}\right)^{\frac{2\gamma}{\gamma - 1}},
\qquad
\rho_b = \frac{p_b}{R T_b}.
```

!!! note "Note"
    It should be noted that in [blazek2015; pp. 268-269](@cite), the author stated that the "outgoing" Riemann invariant is calculated as $\mathcal{R}^{-}=q_{n,i}-\frac{2}{\gamma-1}a_i$, and that is incorrect. However, if we substitute $-\mathcal{R}^{-}$ with $\mathcal{R}^+$ in [blazek2015; p. 268, eq. (8.33)](@cite), then we recover the correct expression shown above.

## Supersonic Inlet (`supersonic_inlet`)

All five characteristics enter the domain. All primitive variables are prescribed directly from user-specified `(mach, pressure, temperature, direction)`:

```math
\rho_b = \frac{p_{\mathrm{spec}}}{R T_{\mathrm{spec}}}, \qquad
\mathbf{v}_b = M_{\mathrm{spec}} \sqrt{\gamma R T_{\mathrm{spec}}}\,\hat{\mathbf{d}}, \qquad
p_b = p_{\mathrm{spec}}.
```

## Static Pressure Outlet (`outlet`)

Handles supersonic outflow, subsonic outflow, and accidental local backflow smoothly according to the normal Mach number $M_n = q_{n,i} / a_i$:

1. **Supersonic outflow** ($M_n \ge 1$): all characteristics leave the domain, so $\mathbf{W}_b = \mathbf{W}_i$.
2. **Subsonic outflow** ($0 \le M_n < 1$): linearized acoustic characteristic relations (see [blazek2015; p. 264, eq. (8.23)](@cite)) update density and normal velocity toward the target pressure $p_t$ (which will be discussed later in this section):
   ```math
   \Delta p = p_t - p_i, \qquad
   \rho_b = \max\!\left\{\rho_i + \frac{\Delta p}{a_i^2},\, 10^{-8}\rho_i\right\}, \qquad
   \mathbf{v}_b = \mathbf{v}_i - \frac{\Delta p}{\rho_i a_i}\mathbf{n}, \qquad
   p_b = p_t.
   ```
3. **Backflow** ($M_n < 0$): local reversed flow is treated as a normal subsonic total-condition inflow reusing the AD-safe inlet characteristic state (`_inlet_boundary_state`) with total pressure $p_{0,\mathrm{back}} = p_t$, total temperature $T_{0,\mathrm{back}} = T_{\mathrm{back}}$ (`backflow_temperature`), and inward unit direction $\mathbf{d} = -\mathbf{n}$. This enforces all four incoming subsonic characteristics consistently and matches continuously at stagnation ($\mathbf{v}_i = \mathbf{0},\, p_i = p_t,\, T_i = T_{\mathrm{back}}$).

There are two modes to specify the target outlet pressure $p_t$:

- **`"uniform"`** *(default, recommended)*: sets $p_t = p_{\mathrm{spec}}$ identically at every outlet node. Pointwise specification provides one incoming acoustic boundary condition per transverse wavenumber and is well-posed for both primal and discrete adjoint solves.
- **`"average"`** *(opt-in)*: computes the area-weighted mean outlet static pressure $\bar{p} = \sum_k p_k A_k / \sum_k A_k$ and shifts the local profile uniformly to match $p_{\mathrm{spec}}$:
  ```math
  p_t(i) = \max\!\left\{p_{\mathrm{spec}} + (p_i - \bar{p}),\; 10^{-6} p_{\mathrm{spec}}\right\}.
  ```
  Because only the $k = 0$ mean mode is constrained while all zero-mean transverse modes ($k \ne 0$) receive no incoming acoustic boundary condition, `"average"` is weakly ill-posed on transverse modes (closed only by $O(h)$ interior numerical dissipation) and can severely degrade adjoint conditioning and smoothness near the outlet. Accordingly, [`validate_config`](@ref) emits a `@warn` whenever `"average"` is combined with `adjoint: true` objectives. For swirling or closely coupled turbomachinery flows, well-posed alternatives such as Simple Radial Equilibrium (SRE) or Giles 2D/quasi-3D Fourier NRBC should be used instead.

## Characteristic Farfield (`farfield`)

For external aerodynamics, `method = "riemann"` computes the freestream primitive state $\mathbf{W}_\infty$ from `(mach, pressure, temperature, direction)` and forms local 1D normal Riemann invariants $\mathcal{R}^+ = q_{n,i} + \frac{2}{\gamma - 1}a_i$ and $\mathcal{R}^- = q_{n,\infty} - \frac{2}{\gamma - 1}a_\infty$:

- Supersonic inflow ($M_n \le -1$): $\mathbf{W}_b = \mathbf{W}_\infty$.
- Supersonic outflow ($M_n \ge 1$): $\mathbf{W}_b = \mathbf{W}_i$.
- Subsonic ($|M_n| < 1$): $q_b = \frac{1}{2}(\mathcal{R}^+ + \mathcal{R}^-)$, $a_b = \frac{\gamma - 1}{4}(\mathcal{R}^+ - \mathcal{R}^-)$, selecting entropy $s_{\mathrm{ref}} = p/\rho^\gamma$ and tangential velocity from $\mathbf{W}_\infty$ on inflow ($q_b < 0$) or from $\mathbf{W}_i$ on outflow ($q_b \ge 0$), yielding $\rho_b = \left(\frac{a_b^2}{\gamma s_{\mathrm{ref}}}\right)^{1/(\gamma - 1)}$ and $p_b = \rho_b a_b^2 / \gamma$.
