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
    AbstractLimiter

Abstract base type for slope/gradient limiters (e.g., `NishikawaR3Limiter`, `NoLimiter`).
"""
abstract type AbstractLimiter end

"""
    AbstractBoundaryCondition

Abstract base type for boundary conditions (e.g., `InletBC`, `OutletBC`, `SlipWallBC`, `FarfieldBC`).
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
