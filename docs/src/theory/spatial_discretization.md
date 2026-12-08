# [Spatial Discretization](@id theory_spatial)

`Euler3DImplicit.jl` solves the steady 3D compressible inviscid Euler equations on unstructured tetrahedral meshes using a vertex-centered **median-dual finite-volume** formulation.

## Governing Equations & Thermodynamics

In conservative form over a stationary control volume ``\Omega_i`` with boundary ``\partial\Omega_i``, the conservation laws read:

```math
\mathbf{R}_i(\mathbf{U}) = \oint_{\partial\Omega_i} \mathbf{F}(\mathbf{W}) \cdot \mathbf{n} \, \mathrm{d}A = \mathbf{0},
```

where the conservative and primitive state vectors follow the Toro convention:

```math
\mathbf{U} = \begin{pmatrix} \rho \\ \rho u \\ \rho v \\ \rho w \\ \rho E \end{pmatrix},
\qquad
\mathbf{W} = \begin{pmatrix} \rho \\ u \\ v \\ w \\ p \end{pmatrix},
\qquad
\mathbf{F}(\mathbf{W}) \cdot \mathbf{S} =
\begin{pmatrix}
\rho q_n \\
\rho u q_n + p S_x \\
\rho v q_n + p S_y \\
\rho w q_n + p S_z \\
\rho H q_n
\end{pmatrix},
```

with directed area vector ``\mathbf{S} = (S_x, S_y, S_z)^{\mathsf{T}} = A\,\mathbf{n}`` and projected velocity ``q_n = \mathbf{u} \cdot \mathbf{S} = u S_x + v S_y + w S_z``. For a calorically perfect ideal gas (`IdealAir`):

```math
p = (\gamma - 1)\left(\rho E - \frac{1}{2}\rho\|\mathbf{u}\|_2^2\right),
\qquad
\rho H = \rho E + p = \frac{\gamma}{\gamma - 1} p + \frac{1}{2}\rho\|\mathbf{u}\|_2^2,
\qquad
a = \sqrt{\frac{\gamma p}{\rho}}.
```

## Median-Dual Control Volumes & Geometric Conservation Law

On each tetrahedral element ``e = (v_1, v_2, v_3, v_4)``, the median-dual partition connects edge midpoints, face centroids, and the element centroid ``\mathbf{x}_c``:

- Each vertex receives a quarter of the tetrahedron's volume: ``V_i^{(e)} = \frac{1}{4} V_e``.
- Every interior edge ``(i, j)`` accumulates a closed dual face vector ``\mathbf{S}_{ij}`` (oriented from ``i`` to ``j``) summed from all incident tetrahedra.
- Boundary triangles contribute outward boundary face area vectors ``\mathbf{S}_b`` split equally across their three vertices.

Every discrete control volume satisfies two exact geometric invariants verified in the test suite:

```math
\sum_{j \in \mathcal{N}(i)} \mathbf{S}_{ij} + \sum_{b \in \mathcal{B}(i)} \mathbf{S}_{b,i} = \mathbf{0} \quad (\text{Closed-Surface GCL}),
\qquad
\sum_{i=1}^{N_{\mathrm{owned}}} V_i = \sum_{e=1}^{N_{\mathrm{cells}}} V_e.
```

## Master-Owned + Periodic Ghost 1-Ring Halo

For translational periodic boundaries (`TranslationalPeriodicConfig`) with pitch vector ``\mathbf{p}_{\mathrm{per}}``:

1. KDTree spatial matching pairs every slave periodic node ``s`` with a unique master node ``m`` via ``\mathbf{x}_s - \mathbf{x}_m \approx \pm\mathbf{p}_{\mathrm{per}}``.
2. During partitioning and local topology construction, master vertices own all physical DOFs, while periodic slave nodes and their 1-ring volumetric neighbors are mapped into trailing periodic-ghost slots (`n_owned + 1 : n_local`) inside [`HaloPlan`](@ref).
3. Forward halo communication (`halo_exchange!`) updates flow variables ``\mathbf{U}`` gradients ``\nabla\mathbf{W}``, and limiters ``\boldsymbol{\Psi}`` identically across MPI ranks and periodic ghosts. Consequently, **WLSQ gradients, limiters, flux assembly, 1st-order Jacobians, and ILU(0) kernels contain zero periodic branches**.

## Weighted Least-Squares (WLSQ) Primitive Gradients

Second-order reconstruction computes spatial gradients ``\nabla W_q`` for each primitive variable ``W_q \in \{\rho, u, v, w, p\}`` using the edge-connected 1-ring neighborhood ``j \in \mathcal{N}(i)``:

```math
\min_{\nabla W_{q,i} \in \mathbb{R}^3} \sum_{j \in \mathcal{N}(i)} w_{ij}^2 \left[ \nabla W_{q,i} \cdot (\mathbf{x}_j - \mathbf{x}_i) - (W_{q,j} - W_{q,i}) \right]^2,
\qquad
w_{ij} = \|\mathbf{x}_j - \mathbf{x}_i\|_2^{-p},
```

where ``p`` is `physics.gradient.weight_power` (default `1.0`). Rather than solving normal equations (whose condition number squares) or calling LAPACK (which allocates and cannot be differentiated cleanly by `Enzyme`), `Euler3DImplicit.jl` precomputes the linear stencil weights ``\mathbf{c}_{ij} \in \mathbb{R}^3`` via a zero-allocation **3-column Modified Gram-Schmidt QR** factorization ``\mathbf{A}_w = \mathbf{Q}_w \mathbf{R}_w`` (`wlsq.jl`), yielding:

```math
\nabla W_{q,i} = \sum_{j \in \mathcal{N}(i)} \mathbf{c}_{ij} (W_{q,j} - W_{q,i}),
\qquad
\mathbf{c}_{ij} = w_{ij} \mathbf{R}_w^{-1} \mathbf{q}_{w,j}.
```

The identical MGS QR routine is shared between initial preprocessing and discrete adjoint geometry differentiation.

## Monotonicity Limiters & MUSCL Reconstruction

Left and right primitive states at the edge midpoint ``\mathbf{x}_{ij} = \frac{1}{2}(\mathbf{x}_i + \mathbf{x}_j)`` are reconstructed as:

```math
\mathbf{W}_L = \mathbf{W}_i + \boldsymbol{\Psi}_i \odot \left(\nabla\mathbf{W}_i \cdot \frac{\mathbf{x}_j - \mathbf{x}_i}{2}\right),
\qquad
\mathbf{W}_R = \mathbf{W}_j + \boldsymbol{\Psi}_j \odot \left(\nabla\mathbf{W}_j \cdot \frac{\mathbf{x}_i - \mathbf{x}_j}{2}\right),
```

with component-wise positivity guard falling back to 1st-order ``\mathbf{W}_i`` (or ``\mathbf{W}_j``) if reconstructed density or pressure becomes non-positive.

Let ``\Delta_{+,q} = \max_{k \in \mathcal{N}(i)} W_{q,k} - W_{q,i}``, ``\Delta_{-,q} = \min_{k \in \mathcal{N}(i)} W_{q,k} - W_{q,i}``, and the unconstrained edge projection be ``\Delta_j = \nabla W_{q,i} \cdot (\mathbf{x}_j - \mathbf{x}_i) / 2``. Setting ``\Delta_p`` to the active upper/lower bound and ``\Delta_m = \Delta_j``, let ``a = |\Delta_p|``, ``b = |\Delta_m|``. If ``a \ge 2b``, then ``\phi = 1``; otherwise:

- **Nishikawa R3 Limiter** (`"Nishikawa_R3"`, default, ``C^1``-smooth cubic transition preserving differentiability for JFNK/adjoint):

```math
\phi_{\mathrm{R3}}(a, b; \epsilon_3) = \frac{a^3 + \epsilon_3 + 4 a b^2}{a^3 + \epsilon_3 + b (a^2 + 4 b^2)},
\qquad
\epsilon_3 = \max\!\left((K \Delta x_i)^4,\, \epsilon_{\mathrm{floor}}\right),
```

- **Venkatakrishnan Limiter** (`"Venkatakrishnan"`):

```math
\phi_{\mathrm{Venk}}(a, b; \epsilon_2) = \frac{a^2 + \epsilon_2 + 2 a b}{a^2 + \epsilon_2 + 2 b^2 + a b},
\qquad
\epsilon_2 = \max\!\left((K \Delta x_i)^3,\, \epsilon_{\mathrm{floor}}\right),
```

where ``\Delta x_i = V_i^{1/3}`` and ``\Psi_{q,i} = \min_{j \in \mathcal{N}(i)} \phi(\Delta_p, \Delta_m; \epsilon)``. Both ``\nabla\mathbf{W}`` and ``\boldsymbol{\Psi}`` are halo-exchanged across MPI partitions prior to flux integration.

## HLLC Approximate Riemann Solver

Across each directed dual face ``\mathbf{S}_{ij} = A \mathbf{n}``, let ``q_{L,R} = \mathbf{u}_{L,R}\cdot\mathbf{n}``. Using Roe-averaged quantities ``(\tilde{u}, \tilde{v}, \tilde{w}, \tilde{H}, \tilde{a})`` with weights ``r_L = \sqrt{\rho_L}``, ``r_R = \sqrt{\rho_R}``, the Einfeldt-Batten acoustic wave speed bounds are:

```math
S_L = \min(q_L - a_L,\, \tilde{q}_n - \tilde{a}),
\qquad
S_R = \max(q_R + a_R,\, \tilde{q}_n + \tilde{a}),
```

and the intermediate contact wave speed is:

```math
S_* = \frac{p_R - p_L + \rho_L q_L (S_L - q_L) - \rho_R q_R (S_R - q_R)}{\rho_L (S_L - q_L) - \rho_R (S_R - q_R)}.
```

With star-state vectors ``\mathbf{U}_{*k}`` for ``k \in \{L, R\}`` satisfying Rankine-Hugoniot jumps across ``S_k``, the HLLC flux is:

```math
\mathbf{F}_{\mathrm{HLLC}} =
\begin{cases}
A\,\mathbf{F}(\mathbf{W}_L)\cdot\mathbf{n}, & S_L \ge 0, \\
A\left[\mathbf{F}(\mathbf{W}_L)\cdot\mathbf{n} + S_L(\mathbf{U}_{*L} - \mathbf{U}_L)\right], & S_L < 0 \le S_*, \\
A\left[\mathbf{F}(\mathbf{W}_R)\cdot\mathbf{n} + S_R(\mathbf{U}_{*R} - \mathbf{U}_R)\right], & S_* < 0 < S_R, \\
A\,\mathbf{F}(\mathbf{W}_R)\cdot\mathbf{n}, & S_R \le 0.
\end{cases}
```

Edge fluxes add ``+\mathbf{F}_{\mathrm{HLLC}}`` to node ``i`` and ``-\mathbf{F}_{\mathrm{HLLC}}`` to node ``j`` whenever the respective node is partition-owned (`<= n_owned`), guaranteeing discrete conservation across MPI boundaries.
