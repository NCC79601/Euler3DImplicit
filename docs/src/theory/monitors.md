# [Monitors](@id theory_monitors)

Surface, volume, and composite monitors are evaluated from the nondimensional conservative state $\mathbf{U}$ and scale results into SI physical units via [`field_reference_scale`](@ref). All monitor kernels are written in AD-friendly generic Julia, so any configured monitor can be marked `adjoint: true`.

### Surface & Volume Reductions

Let $q$ represent the quantity we are interested in.

- **Integral & Weighted Means**:
  ```math
  I_{\mathrm{surf}}(q) = \sum_{k \in \mathcal{P}} q_k A_k, \qquad
  \bar{q}_{\mathrm{area}} = \frac{\sum_{k \in \mathcal{P}} q_k A_k}{\sum_{k \in \mathcal{P}} A_k}, \qquad
  \bar{q}_{\mathrm{vol}} = \frac{\sum_{i=1}^{N_{\mathrm{owned}}} q_i V_i}{\sum_{i=1}^{N_{\mathrm{owned}}} V_i}.
  ```
  where $I_\text{surf}$ is the surface integral, $\bar{q}_\text{area}$ is the surface area average, $\bar{q}_\text{vol}$ is the volumetric average. $\mathcal{P}$ is the set of the surfaces on the specified patch to be evaluated.
- **Flux-Consistent Mass Flow & Mass-Flow Average**: Uses the exact boundary Riemann discrete mass flux $\dot{m}_k = [\mathbf{F}_{\mathrm{num}}(\mathbf{W}_k, \mathbf{W}_{b,k}, \mathbf{S}_k)]_1$ so `mass_flow` balances the discrete continuity residual across the mesh to machine precision. Following [cumpsty2006](@cite), `mass_flow_average` uses signed mass-flux weighting, remaining $C^\infty$-smooth across $\dot{m}_k = 0$ for reverse-mode AD and preserving exact flux conservation under partial backflow:
  ```math
  \dot{m} = \sum_{k \in \mathcal{P}} \dot{m}_k, \qquad
  \bar{q}_{\dot{m}} = \frac{\sum_{k \in \mathcal{P}} \dot{m}_k\, q_k}{\sum_{k \in \mathcal{P}} \dot{m}_k}.
  ```
- **Force Projection (`force`)**: Integrates wall static pressure along unit vector $\hat{\mathbf{d}}$ using the same linearly-exact median-dual boundary pressure quadrature $p_{w,1} = \frac{1}{8}(6p_1 + p_2 + p_3)$ ([blazek2015; p. 260, eq. (8.13)](@cite); [nishikawa2015](@cite)) as `SlipWallBC`.
- **Shift-Stabilized Kreisselmeier-Steinhauser (KS) Aggregation**: Nondifferentiable pointwise `min`/`max` extrema cannot serve as adjoint objectives; `surface_ks_max`, `surface_ks_min`, `volume_ks_max`, and `volume_ks_min` evaluate smooth weighted KS bounds directly on nondimensional field values $\tilde{q}_i$ shifted by the global extremum $\tilde{q}_{\mathrm{ext}}$ to prevent exponential overflow:
  ```math
  \mathrm{KS}_{\max}(q) = s_q \left[ \tilde{q}_{\max} + \frac{1}{\rho_{\mathrm{KS}}} \ln\!\left( \frac{\sum_i w_i \exp\!\left(\rho_{\mathrm{KS}}(\tilde{q}_i - \tilde{q}_{\max})\right)}{\sum_i w_i} \right) \right],
  ```
  where $w_i$ is dual face area $A_i$ (surface) or cell volume $V_i$ (volume), $\rho_{\mathrm{KS}}$ is `ks_rho`, and $s_q$ restores SI units. Performing the exponential in nondimensional units makes KS aggregation invariant to reference unit scaling.

### Composite Monitors (`linear_combination`, `ratio`, `product`, `power`, `abs`)

Composite monitors are ordered once by Kahn topological sorting in `resolve_monitors` (detecting missing operands or cycles at config load/resolve time) and evaluated over scalar intermediate values.
