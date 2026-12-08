# [Boundary Conditions](@id theory_bc)

All boundary conditions in `Euler3DImplicit.jl` are imposed **weakly through boundary fluxes** rather than strong Dirichlet overwriting of owned vertex DOFs. Weak enforcement preserves discrete conservation, couples naturally into both the 1st-order `Enzyme` Jacobian and discrete adjoint transpose, and ensures exact consistency between residual assembly and discrete mass-flow monitors.

Let ``\mathbf{W}_i = (\rho_i, u_i, v_i, w_i, p_i)^{\mathsf{T}}`` denote the interior primitive state at boundary node ``i`` with outward boundary area vector ``\mathbf{S}_b = A_b \mathbf{n}`` (``\mathbf{n}`` pointing *out* of the fluid domain). Except for `slip_wall`, each boundary constructs a boundary primitive state ``\mathbf{W}_b`` and adds ``\mathbf{F}_{\mathrm{num}}(\mathbf{W}_i, \mathbf{W}_b, \mathbf{S}_b)`` to residual ``\mathbf{R}_i``.

## Slip Wall (`slip_wall`)

Zero normal convective mass/energy flux is enforced identically, leaving pure static pressure acting on the wall faces. Following Blazek's Galerkin triangular boundary integration, each boundary triangle ``(v_1, v_2, v_3)`` with face area vector ``\mathbf{A}_f`` distributes weighted pressure loads to its owned vertices:

```math
p_{w,1} = \frac{6 p_1 + p_2 + p_3}{8}, \qquad
\mathbf{R}^{\mathrm{mom}}_{v_1} \mathrel{+}= p_{w,1} \frac{\mathbf{A}_f}{3},
```

and cyclically for ``v_2, v_3``. An identical quadrature weight is used by the `force` monitor so integrated drag matches the discrete residual momentum balance.

## Subsonic Total-Condition Inlet (`inlet`)

Prescribes total pressure ``p_0``, total temperature ``T_0``, and inflow unit direction vector ``\mathbf{d}`` (`-\mathbf{n}` for `"normal_to_patch"`, or normalized user vector for `"vector"`).

One outgoing acoustic Riemann invariant ``R^+`` propagates from the interior to the boundary:

```math
R^+ = q_{n,i} + \frac{2}{\gamma - 1} a_i, \qquad q_{n,i} = \mathbf{u}_i \cdot \mathbf{n}, \qquad \cos\theta = \max(-\mathbf{d}\cdot\mathbf{n},\, 10^{-6}).
```

Using constant total enthalpy ``a_0^2 = \gamma R T_0 = a_b^2 + \frac{\gamma - 1}{2} \|\mathbf{u}_b\|_2^2`` with ``\mathbf{u}_b = u_b \mathbf{d}`` and ``u_{n,b} = -u_b \cos\theta``, eliminating ``u_b`` yields a quadratic equation whose physical root for the boundary sound speed is:

```math
a_b = \min\!\left(\frac{(\gamma - 1)R^+ + \cos\theta \sqrt{\max\!\left((\gamma - 1)\left[\left((\gamma - 1)\cos^2\theta + 2\right)a_0^2 - \frac{(\gamma - 1)^2}{2}(R^+)^2\right],\, 10^{-12} a_0^2\right)}}{(\gamma - 1)\cos^2\theta + 2},\, a_0\right).
```

### Algorithmic Trick: AD-Safe Velocity Recovery

Instead of recovering speed via ``\sqrt{2 c_p (T_0 - T_b)}``—whose derivative blows up as ``\|\mathbf{u}_b\| \to 0`` at stagnation or initial rest—`Euler3DImplicit.jl` recovers velocity magnitude linearly from ``R^+``:

```math
u_b = \max\!\left(\frac{\frac{2}{\gamma - 1} a_b - R^+}{\cos\theta},\, 0\right),
\qquad
T_b = T_0 \left(\frac{a_b}{a_0}\right)^2,
\qquad
p_b = p_0 \left(\frac{a_b}{a_0}\right)^{\frac{2\gamma}{\gamma - 1}},
\qquad
\rho_b = \frac{p_b}{R T_b}.
```

## Supersonic Inlet (`supersonic_inlet`)

All five characteristics enter the domain. All primitive variables are prescribed directly from user-specified `(mach, pressure, temperature, direction)`:

```math
\rho_b = \frac{p_{\mathrm{spec}}}{R T_{\mathrm{spec}}}, \qquad
\mathbf{u}_b = M_{\mathrm{spec}} \sqrt{\gamma R T_{\mathrm{spec}}}\,\hat{\mathbf{d}}, \qquad
p_b = p_{\mathrm{spec}}.
```

## Static-Pressure Outlet (`outlet`)

Handles supersonic outflow, subsonic outflow, and accidental local backflow smoothly according to the normal Mach number ``M_n = q_{n,i} / a_i``:

1. **Supersonic outflow** (``M_n \ge 1``): all characteristics leave the domain, so ``\mathbf{W}_b = \mathbf{W}_i``.
2. **Subsonic outflow** (``0 \le M_n < 1``): linearized acoustic characteristic relations update density and normal velocity toward the target pressure ``p_t``:
   ```math
   \Delta p = p_t - p_i, \qquad
   \rho_b = \max\!\left(\rho_i + \frac{\Delta p}{a_i^2},\, 10^{-8}\rho_i\right), \qquad
   \mathbf{u}_b = \mathbf{u}_i - \frac{\Delta p}{\rho_i a_i}\mathbf{n}, \qquad
   p_b = p_t.
   ```
3. **Backflow** (``M_n < 0``): interior tangential/normal velocity is retained while static temperature is pinned to `backflow_temperature` ``T_{\mathrm{back}}`` with clamped static pressure:
   ```math
   p_{\mathrm{bf}} = \min(p_t, p_{\mathrm{spec}}), \qquad
   \rho_b = \frac{p_{\mathrm{bf}}}{R T_{\mathrm{back}}}, \qquad
   \mathbf{u}_b = \mathbf{u}_i, \qquad
   p_b = p_{\mathrm{bf}}.
   ```
   Clamping ``p_{\mathrm{bf}}`` prevents local high-pressure backflow pockets from destabilizing the `"average"` outlet mode.

### `pressure_mode`: `"uniform"` vs `"average"` & `profile_blend`

- **`"uniform"`**: sets ``p_t = p_{\mathrm{spec}}`` identically at every outlet node.
- **`"average"`**: computes the MPI-global area-weighted mean outlet static pressure ``\bar{p} = \sum_k p_k A_k / \sum_k A_k`` via `_mpi_sum` (automatically differentiated by `Enzyme` without special-case rules) and applies radial-equilibrium-compatible profile blending:
  ```math
  p_t(i) = \max\!\left(p_{\mathrm{spec}} + (1 - \beta_{\mathrm{blend}})\,(p_i - \bar{p}),\; 10^{-6} p_{\mathrm{spec}}\right),
  ```
  where ``\beta_{\mathrm{blend}}`` is `profile_blend` (default `0.1`). When ``\beta_{\mathrm{blend}} = 0``, the zero-mean pressure shape is preserved unconstrained (zero null-mode damping along the outlet); small positive ``\beta_{\mathrm{blend}} \in [0.1, 0.3]`` smoothly anchors high-wavenumber outlet pressure noise while preserving physical cross-channel pressure gradients (such as radial equilibrium in turbomachinery or curved-wall channels).

## Characteristic Farfield (`farfield`)

For external aerodynamics, `method = "riemann"` computes the freestream primitive state ``\mathbf{W}_\infty`` from `(mach, pressure, temperature, direction)` and forms local 1D normal Riemann invariants ``R^+ = q_{n,i} + \frac{2}{\gamma - 1}a_i`` and ``R^- = q_{n,\infty} - \frac{2}{\gamma - 1}a_\infty``:

- Supersonic inflow (``M_n \le -1``): ``\mathbf{W}_b = \mathbf{W}_\infty``.
- Supersonic outflow (``M_n \ge 1``): ``\mathbf{W}_b = \mathbf{W}_i``.
- Subsonic (``|M_n| < 1``): ``q_b = \frac{1}{2}(R^+ + R^-)``, ``a_b = \frac{\gamma - 1}{4}(R^+ - R^-)``, selecting entropy ``s_{\mathrm{ref}} = p/\rho^\gamma`` and tangential velocity from ``\mathbf{W}_\infty`` on inflow (``q_b < 0``) or from ``\mathbf{W}_i`` on outflow (``q_b \ge 0``), yielding ``\rho_b = (a_b^2 / (\gamma s_{\mathrm{ref}}))^{1/(\gamma - 1)}`` and ``p_b = \rho_b a_b^2 / \gamma``.
