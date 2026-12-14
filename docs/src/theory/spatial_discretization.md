# [Spatial Discretization](@id theory_spatial)

`Euler3DImplicit.jl` solves the steady 3D compressible inviscid Euler equations on unstructured tetrahedral meshes using a vertex-centered **median-dual finite-volume** formulation.

## Governing Equations

!!! note "Note"
    Throughout this documentation, we use $\mathbf{U}$ to represent the vector of **conservative variables**, and $\mathbf{W}$ to represent the vector of **primitive variables**, which is consistent with [toro2013](@cite).

Here we discuss the basic formulations of the Euler equations, which can be skipped if you're familiar with fluid dynamics. In conservative form over a stationary control volume $\Omega_i$ with boundary $\partial\Omega_i$, the conservation laws read:

```math
\mathbf{R}_i(\mathbf{U}) = \oint_{\partial\Omega_i} \mathbf{F}(\mathbf{W}) \cdot \mathbf{n} \, \mathrm{d}S = \mathbf{0},
```

where the conservative and primitive state vectors follow the Blazek convention [blazek2015; pp. 17-19, 25](@cite):

```math
\mathbf{U} = \begin{bmatrix} \rho \\ \rho u \\ \rho v \\ \rho w \\ \rho E \end{bmatrix},
\qquad
\mathbf{W} = \begin{bmatrix} \rho \\ u \\ v \\ w \\ p \end{bmatrix},
\qquad
\mathbf{F}(\mathbf{W}) \cdot \mathbf{S} =
\begin{bmatrix}
\rho q_n \\
\rho u q_n + p S_x \\
\rho v q_n + p S_y \\
\rho w q_n + p S_z \\
\rho H q_n
\end{bmatrix},
```

with directed area vector $\mathbf{S} = (S_x, S_y, S_z)^{\mathsf{T}} = A\mathbf{n}$ and volume flux $q_n = \mathbf{v} \cdot \mathbf{S} = VA = u S_x + v S_y + w S_z$, where $V=\mathbf{v}\cdot\mathbf{n}$ is defined as contravariant velocity (see [blazek2015; p. 17, eq. (2.21)](@cite)).

The closure of the equation requires the Equation of States (EOS). For a calorically perfect ideal gas, we have:

```math
p=\rho RT, 
\qquad
p = (\gamma - 1)\left[ \rho E - \frac{1}{2}\rho\|\mathbf{v}\|_2^2 \right],
\qquad
\rho H = \rho E + p = \frac{\gamma p}{\gamma - 1} + \frac{1}{2}\rho\|\mathbf{v}\|_2^2,
\qquad
a = \sqrt{\frac{\gamma p}{\rho}}.
```

In which $E=e+\frac{1}{2}\|\mathbf{v}\|^2$ is the specific total energy, $H=E+p/\rho$ is the specific total enthalpy, and according to thermodynamics we have:

```math
e=c_vT,
\qquad
c_p/c_v = \gamma,
\qquad
R = c_p-c_v
```

Typically for air we use $\gamma = 1.4$, $R = 287.058 \, \mathrm{J/(kg⋅K)}$. See [`IdealAir`](@ref).

## Median-Dual Scheme

On each tetrahedral element $e = (v_1, v_2, v_3, v_4)$, the median-dual partition connects edge midpoints, face centroids, and the element centroid $\mathbf{x}_c$:

- Each vertex receives a quarter of the tetrahedron's volume: $V_i^{(e)} = \frac{1}{4} V_e$.
- Every interior edge $(i, j)$ accumulates a closed dual face vector $\mathbf{S}_{ij}$ (oriented from $i$ to $j$) summed from all incident tetrahedra.
- Boundary triangles contribute outward boundary face area vectors $\mathbf{S}_b$ split equally across their three vertices.

Every discrete control volume shall satisfy two exact geometric invariants (which are verified in the test suite):

```math
\sum_{j \in \mathcal{N}(i)} \mathbf{S}_{ij} + \sum_{b \in \mathcal{B}(i)} \mathbf{S}_{b,i} = \mathbf{0} \quad (\text{closed-surface GCL}),
\qquad
\sum_{i=1}^{N_{\mathrm{owned}}} V_i = \sum_{e=1}^{N_{\mathrm{cells}}} V_e.
```

In which $\mathcal{N}(i)$ stands for the edge-connected neighbors of node $i$, and $\mathcal{B}(i)$ stands for the boundary partial faces associated with node $i$.

## Treatment of Periodic Boundaries

!!! note "Note"
    In the current implementation, only **translational periodic boundary** is supported. The extension to rotational periodic boundaries should be very straightforward.

For translational periodic boundaries (`TranslationalPeriodicConfig`) with pitch vector $\mathbf{p}_{\mathrm{per}}$:

1. KDTree spatial matching pairs every slave periodic node $s$ with a unique master node $m$ via $\mathbf{x}_s - \mathbf{x}_m \approx \pm\mathbf{p}_{\mathrm{per}}$.
2. During partitioning and local topology construction, master vertices own all physical DOFs, while periodic slave nodes and their 1-ring volumetric neighbors are mapped into trailing periodic-ghost slots (`n_owned + 1 : n_local`) inside [`HaloPlan`](@ref).
3. Forward halo communication ([`halo_exchange!`](@ref)) updates flow variables $\mathbf{U}$, gradients $\nabla\mathbf{W}$, and limiters $\boldsymbol{\Psi}$ identically across MPI ranks and periodic ghosts. Consequently, **WLSQ gradients, limiters, flux assembly, 1st-order Jacobians, and ILU(0) kernels contain zero periodic branches**.

## Weighted Least-Squares (WLSQ) Gradient Reconstruction

Second-order reconstruction computes spatial gradients $\nabla W_q$ for each primitive variable $W_q \in \{\rho, u, v, w, p\}$ using the edge-connected 1-ring neighborhood $j \in \mathcal{N}(i)$:

```math
\min_{\nabla W_{q,i} \in \mathbb{R}^3} \sum_{j \in \mathcal{N}(i)} w_{ij}^2 \left[ \nabla W_{q,i} \cdot (\mathbf{x}_j - \mathbf{x}_i) - (W_{q,j} - W_{q,i}) \right]^2,
\qquad
w_{ij} = \|\mathbf{x}_j - \mathbf{x}_i\|_2^{-p},
```

where $p$ is `physics.gradient.weight_power` (default `1.0`, which is the classical inverse distance weighting). Equivalently, we can express this as an over-constrained system:

```math
\underbrace{
\begin{bmatrix}
\vdots & \vdots & \vdots \\
w_{ij}\Delta x_{ij} & w_{ij}\Delta y_{ij} & w_{ij}\Delta z_{ij} \\
\vdots & \vdots & \vdots
\end{bmatrix} }_{\mathbf{A}_w} \nabla W_{q,i} = \underbrace{\begin{bmatrix}
\vdots \\
w_{ij}\cdot(W_{q,j} - W_{q,i}) \\
\vdots
\end{bmatrix}}_{\mathbf{b}_w}
```

To circumvent the solution of the normal equation (which squares the condition number and may cause numerical problems), we perform QR factorization (by Modified Gram-Schmidt orthogonalization, see [`wlsq.jl`](https://github.com/NCC79601/Euler3DImplicit/blob/main/src/discretization/wlsq.jl#L14) for more details) of $\mathbf{A}_w$:

```math
[\mathbf{A}_w]_{ |\mathcal{N}(i)| \times 3 } = [\mathbf{Q}_w]_{ |\mathcal{N}(i)| \times 3 } [\mathbf{R}_w]_{ 3 \times 3 }
```

The expressions for elements of matrix $\mathbf{Q}_w$ and $\mathbf{R}_w$ can be found in [blazek2015; pp. 152-154](@cite). After some algebra, it can be shown that the least-square solution of the over-constrained system is:

```math
\begin{aligned}
\nabla W_{q,i} &= \mathbf{R}_w^{-1} \mathbf{Q}_w^\mathsf{T} \mathbf{b}_w \\
&= \mathbf{R}_w^{-1} \begin{bmatrix}
 & | \\
\cdots & \mathbf{q}_{w,j} & \cdots \\
 & |
\end{bmatrix} \begin{bmatrix}
\vdots \\
w_{ij}\cdot(W_{q,j} - W_{q,i}) \\
\vdots
\end{bmatrix} \\
&= \sum_{j\in\mathcal{N}(i)} \underbrace{w_{ij} \mathbf{R}_w^{-1} \mathbf{q}_{w,j}}_{\mathbf{c}_{ij}} (W_{q,j}-W_{q,i})
\end{aligned}
```

where $\mathbf{q}_{w,j}$ represents the $j$-th column vector of $\mathbf{Q}_w^\mathsf{T}$. Note that the underbraced part is only associated with the coordinates of the nodes, and is identical for all primitive variables. Therefore, a wise choice is to precompute the linear stencil weights $\mathbf{c}_{ij} \in \mathbb{R}^3$ via Modified Gram-Schmidt QR factorization and reuse it for all reconstruction operations at node $i$, yielding:

```math
\nabla W_{q,i} = \sum_{j \in \mathcal{N}(i)} \mathbf{c}_{ij} (W_{q,j} - W_{q,i}),
\qquad
\mathbf{c}_{ij} = w_{ij} \mathbf{R}_w^{-1} \mathbf{q}_{w,j}.
```

## State Reconstruction and Limiters

Left and right primitive states at the edge midpoint $\mathbf{x}_{ij} = \frac{1}{2}(\mathbf{x}_i + \mathbf{x}_j)$ are reconstructed as:

```math
\mathbf{W}_L = \mathbf{W}_i + \boldsymbol{\Psi}_i \odot \left(\nabla\mathbf{W}_i \cdot \frac{\mathbf{x}_j - \mathbf{x}_i}{2}\right),
\qquad
\mathbf{W}_R = \mathbf{W}_j + \boldsymbol{\Psi}_j \odot \left(\nabla\mathbf{W}_j \cdot \frac{\mathbf{x}_i - \mathbf{x}_j}{2}\right),
```

with a positivity guard falling back to 1st-order $\mathbf{W}_i$ (or $\mathbf{W}_j$) if reconstructed density or pressure becomes non-positive.

Following the convention of multidimensional limiters, we let

```math
\Delta_{+,q} = \max_{k \in \mathcal{N}(i) \cup \{i\}} \{W_{q,k} - W_{q,i} \},
\qquad
\Delta_{-,q} = \min_{k \in \mathcal{N}(i) \cup \{i\}} \{ W_{q,k} - W_{q,i} \}
```

and the unconstrained edge projection for edge $(i,j)$ be $\Delta_j = \nabla W_{q,i} \cdot (\mathbf{x}_j - \mathbf{x}_i) / 2$. Setting $\Delta_p$ to the active upper/lower bound (decided by the sign of $\Delta_j$) and $\Delta_m = \Delta_j$, let $a = |\Delta_p|$, $b = |\Delta_m|$. If $a \ge 2b$, then $\phi = 1$; otherwise:

- **Nishikawa R3 Limiter** (`"Nishikawa_R3"`, default and recommended, $C^1$-smooth cubic transition preserving differentiability for JFNK/adjoint):

```math
\phi_{\mathrm{R3}}(a, b; \epsilon_3) = \frac{a^3 + \epsilon_3 + 4 a b^2}{a^3 + \epsilon_3 + b (a^2 + 4 b^2)},
\qquad
\epsilon_3 = \max\!\left\{(K \Delta x_i)^4,\, \epsilon_{\mathrm{floor}}\right\},
```

- **Venkatakrishnan Limiter** (`"Venkatakrishnan"`):

```math
\phi_{\mathrm{Venk}}(a, b; \epsilon_2) = \frac{a^2 + \epsilon_2 + 2 a b}{a^2 + \epsilon_2 + 2 b^2 + a b},
\qquad
\epsilon_2 = \max\!\left\{(K \Delta x_i)^3,\, \epsilon_{\mathrm{floor}}\right\},
```

where $\Delta x_i = (6 V_i / \pi)^{1/3}$ and $\Psi_{q,i} = \min_{j \in \mathcal{N}(i)} \phi(\Delta_p, \Delta_m; \epsilon)$. Both $\nabla\mathbf{W}$ and $\boldsymbol{\Psi}$ are halo-exchanged across MPI partitions prior to flux integration.

For more information about Nishikawa limiters, see [nishikawa2022new](@cite); Venkatakrishnan limiters, see [venkatakrishnan1993accuracy](@cite).

## HLLC Approximate Riemann Solver

Across each directed dual face $\mathbf{S}_{ij} = \mathbf{n}A$, let $q_{L,R} = \mathbf{v}_{L,R}\cdot\mathbf{n}$ be the projected normal velocities. Using Roe-averaged quantities $(\tilde{u}, \tilde{v}, \tilde{w}, \tilde{H}, \tilde{a})$ with weights $r_L = \sqrt{\rho_L}$, $r_R = \sqrt{\rho_R}$, the Einfeldt-Batten acoustic wave speed bounds are (see [toro2013; p. 328](@cite)):

```math
S_L = \min(q_L - a_L,\, \tilde{q}_n - \tilde{a}),
\qquad
S_R = \max(q_R + a_R,\, \tilde{q}_n + \tilde{a}),
```

and the intermediate contact wave speed is (see [toro2013; p. 325, eq. (10.37)](@cite)):

```math
S_* = \frac{p_R - p_L + \rho_L q_L (S_L - q_L) - \rho_R q_R (S_R - q_R)}{\rho_L (S_L - q_L) - \rho_R (S_R - q_R)}.
```

The star-state vectors $\mathbf{U}_{*K}$ can be expressed as (see [toro2013; p. 325, eq. (10.39)](@cite), with some modifications to handle state rotations):

```math
\mathbf{U}_{*K} = \rho_K \left( \frac{S_K - q_K}{S_K - S_*} \right) \begin{bmatrix}
1 \\
u_K+(S_*-q_K)n_x \\
v_K+(S_*-q_K)n_y \\
w_K+(S_*-q_K)n_z \\
E_K+(S_*-q_K)\left[S_*+\frac{p_K}{\rho_K(S_K-q_K)}\right]
\end{bmatrix}.
```


The HLLC flux is finally computed by branch selection:

```math
\mathbf{F}_{\mathrm{HLLC}} =
\begin{cases}
A\,\mathbf{F}(\mathbf{W}_L)\cdot\mathbf{n}, & S_L \ge 0, \\
A\left[\mathbf{F}(\mathbf{W}_L)\cdot\mathbf{n} + S_L(\mathbf{U}_{*L} - \mathbf{U}_L)\right], & S_L < 0 \le S_*, \\
A\left[\mathbf{F}(\mathbf{W}_R)\cdot\mathbf{n} + S_R(\mathbf{U}_{*R} - \mathbf{U}_R)\right], & S_* < 0 < S_R, \\
A\,\mathbf{F}(\mathbf{W}_R)\cdot\mathbf{n}, & S_R \le 0.
\end{cases}
```

Edge fluxes add $+\mathbf{F}_{\mathrm{HLLC}}$ to node $i$ and $-\mathbf{F}_{\mathrm{HLLC}}$ to node $j$ whenever the respective node is partition-owned (`<= n_owned`), guaranteeing discrete conservation across MPI boundaries.
