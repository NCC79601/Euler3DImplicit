"""
Abstract extension points for `Euler3DImplicit`.

Concrete implementations can be added anywhere inside the package or by downstream
extensions; the configuration system discovers concrete subtypes dynamically via
`InteractiveUtils.subtypes` and the `config_name` / `from_config` trait interface.
"""

"""
    AbstractMeshReader

Abstract base type for mesh file readers (e.g., `StarCGNSReader`).
"""
abstract type AbstractMeshReader end

"""
    AbstractInterfaceConfig

Abstract base type for mesh interface specifications (e.g., `TranslationalPeriodicConfig`).
"""
abstract type AbstractInterfaceConfig end

"""
    AbstractEquationModel

Abstract base type for governing PDE models (e.g., `EulerEquation`).
"""
abstract type AbstractEquationModel end

"""
    AbstractFluidModel

Abstract base type for thermodynamic fluid models (e.g., `IdealAir`).
"""
abstract type AbstractFluidModel end

"""
    AbstractGradientConfig

Abstract base type for spatial gradient reconstruction strategies (e.g., `WLSQGradientConfig`).
"""
abstract type AbstractGradientConfig end

"""
    AbstractLimiter

Abstract base type for slope/gradient limiters (e.g., `NishikawaR3Limiter`, `VenkatakrishnanLimiter`, `NoLimiter`).
"""
abstract type AbstractLimiter end

"""
    AbstractFlux

Abstract base type for numerical Riemann flux schemes (e.g., `HLLCFlux`).
"""
abstract type AbstractFlux end

"""
    AbstractBoundaryCondition

Abstract base type for boundary conditions (e.g., `InletBC`, `SupersonicInletBC`, `OutletBC`, `SlipWallBC`, `FarfieldBC`).
"""
abstract type AbstractBoundaryCondition end

"""
    AbstractInitialCondition

Abstract base type for flow initialization strategies (e.g., `UniformIC`).
"""
abstract type AbstractInitialCondition end

"""
    AbstractLinearSolverBackend

Abstract base type for linear solver backends (e.g., `JuliaNativeBackend`).
"""
abstract type AbstractLinearSolverBackend end

"""
    AbstractPreconditionerConfig

Abstract base type for preconditioner configurations (e.g., `ILUPreconditionerConfig`).
"""
abstract type AbstractPreconditionerConfig end

"""
    AbstractConvergenceCriterion

Abstract base type for linear and nonlinear convergence criteria.
"""
abstract type AbstractConvergenceCriterion end

"""
    AbstractLineSearchConfig

Abstract base type for nonlinear globalization / line-search configurations.
"""
abstract type AbstractLineSearchConfig end

"""
    AbstractPreconditionerLagging

Abstract base type for preconditioner refresh / lagging strategies.
"""
abstract type AbstractPreconditionerLagging end

"""
    AbstractPTCConfig

Abstract base type for pseudo-transient continuation (CFL evolution) strategies.
"""
abstract type AbstractPTCConfig end

"""
    AbstractFieldQuantity

Abstract base type for pointwise scalar physical field quantities evaluated by monitors
(e.g., `PressureField`, `TotalPressureField`, `MachField`). Users can define custom
subtypes implementing `config_name`, `from_config`, `evaluate_field`,
`field_reference_scale`, and `field_unit`.
"""
abstract type AbstractFieldQuantity end

"""
    AbstractMonitorConfig

Abstract base type for monitor configurations (`SurfaceMonitorConfig`,
`VolumeMonitorConfig`, `CompositeMonitorConfig`).
"""
abstract type AbstractMonitorConfig end
