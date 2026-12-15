"""
    Euler3DImplicit

Pure-Julia 3D unstructured median-dual Euler JFNK implicit solver with MPI parallelism,
physical monitor aggregation, and `Enzyme.jl` discrete adjoint differentiation.
"""
module Euler3DImplicit

using Enzyme: Enzyme, EnzymeRules, Active, BatchDuplicated, Const, Duplicated,
              Forward, Reverse
using HDF5: HDF5, attrs, h5open, read_attribute
using InteractiveUtils: subtypes
using Krylov: Krylov
using LinearAlgebra: LinearAlgebra, I, cross, dot, ldiv!, norm, normalize
using Metis: Metis
using MPI: MPI
using NearestNeighbors: KDTree, nn
using Printf: @printf, @sprintf
using SparseArrays: SparseMatrixCSC, nzrange, rowvals, sparse
using StaticArrays: SMatrix, SVector
using SymRCM: symrcm
using WriteVTK: MeshCell, VTKCellTypes, pvtk_grid, vtk_grid
using YAML: YAML

# 1. Abstract extension interfaces
include("abstract_types.jl")

# 2. Configuration schema, self-discovery registry, and YAML loader
include("config/registry.jl")
include("config/mesh.jl")
include("config/bc.jl")
include("config/physics.jl")
include("config/monitors.jl")
include("config/output.jl")
include("config/linear_solver.jl")
include("config/nonlinear_solver.jl")
include("config/adjoint_solver.jl")
include("config/solver.jl")
include("config/loader.jl")

# 3. Unstructured mesh types, readers, periodic matching, geometry, and partitioning
include("mesh/types.jl")
include("mesh/readers/abstract_reader.jl")
include("mesh/readers/star_cgns.jl")
include("mesh/periodic.jl")
include("mesh/geometry.jl")
include("mesh/partition/metis_partition.jl")
include("mesh/partition/halo.jl")
include("mesh/partition/rcmk.jl")
include("mesh/partition/distribute.jl")

# 4. MPI halo communication and AD EnzymeRules
include("parallel/comm.jl")
include("parallel/enzyme_rules/halo.jl")
include("parallel/enzyme_rules/reductions.jl")

# 5. Ideal gas physics, nondimensionalization, Riemann fluxes, and boundary conditions
include("physics/eos.jl")
include("physics/nondim.jl")
include("physics/riemann/hllc.jl")
include("physics/bc/boundary_patch.jl")
include("physics/bc/dispatch.jl")
include("physics/bc/inlet.jl")
include("physics/bc/supersonic_inlet.jl")
include("physics/bc/outlet.jl")
include("physics/bc/slip_wall.jl")
include("physics/bc/farfield.jl")

# 6. Spatial discretization: WLSQ gradients, slope limiters, and residual kernels
include("discretization/wlsq.jl")
include("discretization/limiters/interface.jl")
include("discretization/limiters/nishikawa_r3.jl")
include("discretization/limiters/venkatakrishnan.jl")
include("discretization/types.jl")
include("discretization/residual.jl")

# 7. Linear solver: block sparse operators, Block-ILU(0), Enzyme JVP, and Krylov GMRES
include("linear_solver/types/block_csr.jl")
include("linear_solver/types/mpi_vector.jl")
include("linear_solver/jacobian/assemble.jl")
include("linear_solver/jacobian/bc/dispatch.jl")
include("linear_solver/jacobian/bc/inlet.jl")
include("linear_solver/jacobian/bc/supersonic_inlet.jl")
include("linear_solver/jacobian/bc/outlet.jl")
include("linear_solver/jacobian/bc/farfield.jl")
include("linear_solver/jacobian/bc/slip_wall.jl")
include("linear_solver/preconditioners/block_ilu0.jl")
include("linear_solver/jvp_operator.jl")
include("linear_solver/backends/forcing_term.jl")
include("linear_solver/backends/krylov_backend.jl")

# 8. Physical monitors and boundary integral post-processing
include("monitors/types.jl")
include("monitors/fields.jl")
include("monitors/resolve.jl")
include("monitors/evaluators/common.jl")
include("monitors/evaluators/surface.jl")
include("monitors/evaluators/volume.jl")
include("monitors/evaluators/composite.jl")
include("monitors/integrals.jl")
include("monitors/manager.jl")

# 9. Nonlinear solver types, terminal/file logging, and Newton-PTC solver
include("nonlinear_solver/types.jl")
include("logging/braille_plot.jl")
include("logging/logger.jl")
include("nonlinear_solver/ptc.jl")
include("nonlinear_solver/positivity.jl")
include("nonlinear_solver/line_search.jl")
include("nonlinear_solver/strategies.jl")
include("nonlinear_solver/newton_ptc.jl")

# 10. Discrete adjoint solver (JRRA Martins implicit-function formulation)
include("adjoint_solver/types.jl")
include("adjoint_solver/differentiation/geometry_topo.jl")
include("adjoint_solver/differentiation/geometry_eval.jl")
include("adjoint_solver/differentiation/bc_params.jl")
include("adjoint_solver/vjp_operator.jl")
include("adjoint_solver/linear_solve.jl")
include("adjoint_solver/derivatives.jl")
include("adjoint_solver/verify.jl")
include("adjoint_solver/solve.jl")

# 11. VTK, PVTU, and derivative export
include("io/vtk_common.jl")
include("io/mesh_vtk.jl")
include("io/solution_vtk.jl")
include("io/adjoint_export.jl")

# 12. Top-level end-to-end solver driver
include("solve.jl")

# Abstract extension interfaces
export AbstractMeshReader,
       AbstractInterfaceConfig,
       AbstractEquationModel,
       AbstractFluidModel,
       AbstractGradientConfig,
       AbstractLimiter,
       AbstractFlux,
       AbstractBoundaryCondition,
       AbstractInitialCondition,
       AbstractLinearSolverBackend,
       AbstractPreconditionerConfig,
       AbstractConvergenceCriterion,
       AbstractLineSearchConfig,
       AbstractPreconditionerLagging,
       AbstractPTCConfig,
       AbstractFieldQuantity,
       AbstractMonitorConfig

# Configuration API and self-discovery traits
export ConfigError,
       SimulationConfig,
       MetadataConfig,
       MeshConfig,
       MeshZoneConfig,
       PatchSideConfig,
       TranslationalPeriodicConfig,
       StarCGNSReader,
       ReferenceStateConfig,
       WLSQGradientConfig,
       HLLCFlux,
       PhysicsConfig,
       EulerEquation,
       IdealAir,
       NishikawaR3Limiter,
       VenkatakrishnanLimiter,
       NoLimiter,
       InletBC,
       SupersonicInletBC,
       OutletBC,
       SlipWallBC,
       FarfieldBC,
       UniformIC,
       OutputConfig,
       SolverConfig,
       ParallelConfig,
       LinearSolverConfig,
       NonlinearSolverConfig,
       AdjointSolverConfig,
       JuliaNativeBackend,
       ILUPreconditionerConfig,
       ConstRelativeResidualDrop,
       EisenstatWalkerCriterion,
       SwitchedEvolutionRelaxationConfig,
       BacktrackingLineSearchConfig,
       NoLagging,
       FixedIntervalLagging,
       AdaptiveLagging,
       LimiterFreezingConfig,
       FirstOrderStartupConfig,
       SurfaceMonitorConfig,
       VolumeMonitorConfig,
       CompositeMonitorConfig,
       has_adjoint_monitors,
       config_name,
       from_config,
       available_types,
       available_names,
       load_config,
       validate_config,
       validate_component

# Monitor field quantities and manager
export DensityField,
       PressureField,
       TemperatureField,
       MachField,
       TotalPressureField,
       TotalTemperatureField,
       EntropyField,
       EnthalpyField,
       TotalEnthalpyField,
       DynamicPressureField,
       VelocityXField,
       VelocityYField,
       VelocityZField,
       VelocityMagField,
       NormalVelocityField,
       MonitorManager,
       AbstractResolvedMonitor,
       evaluate_field,
       field_reference_scale,
       field_unit,
       latest_monitor_values,
       close_monitors!

# Core mesh, parallel, physics, discretization, solver, and IO public API
export RawMesh,
       BoundaryPatch,
       PeriodicMapping,
       DualTopology,
       DualGeometry,
       HaloPlan,
       DistributedMesh,
       GasProperties,
       ReferenceScales,
       SpatialDiscretization,
       ResidualWorkspace,
       SolverLogger,
       LinearSolveResult,
       NonlinearHistoryEntry,
       NonlinearSolveResult,
       AdjointObjectiveResult,
       read_mesh,
       distribute_mesh,
       gather_owned_field,
       halo_exchange!,
       halo_accumulate!,
       build_spatial_discretization,
       initialize_flow!,
       pressure,
       sound_speed,
       conservative_to_primitive,
       primitive_to_conservative,
       compute_flux,
       limiter_phi,
       compute_residual!,
       close_logger!,
       solve_steady!,
       solve_adjoints!,
       verify_adjoint_forward_ad,
       compute_boundary_integrals,
       export_mesh_vtk,
       export_patches_vtk,
       export_solution_vtk,
       export_adjoint_vtk,
       export_adjoint_derivatives,
       solve

end # module Euler3DImplicit
