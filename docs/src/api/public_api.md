# [Public API](@id public_api)

All 131 exported symbols of `Euler3DImplicit` (plus the module docstring) are documented below and verified against `checkdocs = :exports`.

## Module Overview

```@docs
Euler3DImplicit
```

## Abstract Extension Interfaces

```@docs
AbstractMeshReader
AbstractInterfaceConfig
AbstractEquationModel
AbstractFluidModel
AbstractGradientConfig
AbstractLimiter
AbstractFlux
AbstractBoundaryCondition
AbstractInitialCondition
AbstractLinearSolverBackend
AbstractPreconditionerConfig
AbstractConvergenceCriterion
AbstractLineSearchConfig
AbstractPreconditionerLagging
AbstractPTCConfig
AbstractFieldQuantity
AbstractMonitorConfig
```

## Configuration & Self-Discovery Registry

```@docs
ConfigError
SimulationConfig
MetadataConfig
MeshConfig
MeshZoneConfig
PatchSideConfig
TranslationalPeriodicConfig
StarCGNSReader
ReferenceStateConfig
WLSQGradientConfig
HLLCFlux
PhysicsConfig
EulerEquation
IdealAir
NishikawaR3Limiter
VenkatakrishnanLimiter
NoLimiter
InletBC
SupersonicInletBC
OutletBC
SlipWallBC
FarfieldBC
UniformIC
OutputConfig
SolverConfig
ParallelConfig
LinearSolverConfig
NonlinearSolverConfig
AdjointSolverConfig
JuliaNativeBackend
ILUPreconditionerConfig
ConstRelativeResidualDrop
EisenstatWalkerCriterion
SwitchedEvolutionRelaxationConfig
BacktrackingLineSearchConfig
NoLagging
FixedIntervalLagging
AdaptiveLagging
LimiterFreezingConfig
FirstOrderStartupConfig
SurfaceMonitorConfig
VolumeMonitorConfig
CompositeMonitorConfig
has_adjoint_monitors
config_name
from_config
available_types
available_names
load_config
validate_config
validate_component
```

## Monitors & Built-in Field Quantities

```@docs
DensityField
PressureField
TemperatureField
MachField
TotalPressureField
TotalTemperatureField
EntropyField
EnthalpyField
TotalEnthalpyField
DynamicPressureField
VelocityXField
VelocityYField
VelocityZField
VelocityMagField
NormalVelocityField
AbstractResolvedMonitor
MonitorManager
evaluate_field
field_reference_scale
field_unit
latest_monitor_values
close_monitors!
```

## Mesh, Parallel & Discretization Types

```@docs
RawMesh
BoundaryPatch
PeriodicMapping
DualTopology
DualGeometry
HaloPlan
DistributedMesh
GasProperties
ReferenceScales
SpatialDiscretization
ResidualWorkspace
read_mesh
distribute_mesh
gather_owned_field
halo_exchange!
halo_accumulate!
build_spatial_discretization
initialize_flow!
```

## Physics & Spatial Operators

```@docs
pressure
sound_speed
conservative_to_primitive
primitive_to_conservative
compute_flux
limiter_phi
compute_residual!
```

## Solvers, Logging & Postprocessing IO

```@docs
SolverLogger
close_logger!
LinearSolveResult
NonlinearHistoryEntry
NonlinearSolveResult
AdjointObjectiveResult
solve_steady!
solve_adjoints!
verify_adjoint_forward_ad
compute_boundary_integrals
export_mesh_vtk
export_patches_vtk
export_solution_vtk
export_adjoint_vtk
export_adjoint_derivatives
solve
```
