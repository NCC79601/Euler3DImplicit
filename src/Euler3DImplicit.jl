"""
    Euler3DImplicit

Pure-Julia 3D unstructured median-dual Euler JFNK implicit solver with MPI parallelism
and Enzyme.jl automatic differentiation readiness.
"""
module Euler3DImplicit

using Enzyme: Enzyme, EnzymeRules, Active, BatchDuplicated, Const, Duplicated,
              DuplicatedNoNeed, Forward, Reverse
using HDF5: HDF5, attrs, h5open, read_attribute
using InteractiveUtils: subtypes
using Krylov: Krylov
using LinearAlgebra: LinearAlgebra, I, axpby!, axpy!, cross, dot, ldiv!,
                     mul!, norm, normalize, rmul!
using Metis: Metis
using MPI: MPI
using NearestNeighbors: KDTree, nn
using Printf: @printf, @sprintf
using SparseArrays: SparseMatrixCSC, nzrange, rowvals, sparse
using StaticArrays: SMatrix, SVector
using SymRCM: symrcm
using WriteVTK: MeshCell, VTKCellTypes, pvtk_grid, vtk_grid
using YAML: YAML

include("abstract_types.jl")
include("config/registry.jl")
include("config/mesh.jl")
include("config/bc.jl")
include("config/physics.jl")
include("config/monitors.jl")
include("config/output.jl")
include("config/nonlinear_solver.jl")
include("config/solver.jl")
include("config/loader.jl")
include("mesh/types.jl")
include("mesh/io/abstract_reader.jl")
include("mesh/io/star_cgns.jl")
include("mesh/periodic.jl")
include("mesh/geometry.jl")
include("mesh/io/vtk_writer.jl")
include("mesh/partition/metis_partition.jl")
include("mesh/partition/halo.jl")
include("mesh/partition/rcmk.jl")
include("parallel/comm.jl")
include("mesh/partition/distribute.jl")
include("physics/eos.jl")
include("physics/nondim.jl")
include("physics/riemann/hllc.jl")
include("physics/bc/boundary_patch.jl")
include("physics/bc/dispatch.jl")
include("physics/bc/slip_wall.jl")
include("physics/bc/inlet.jl")
include("physics/bc/supersonic_inlet.jl")
include("physics/bc/outlet.jl")
include("physics/bc/farfield.jl")
include("discretization/wlsq.jl")
include("discretization/limiters/interface.jl")
include("discretization/limiters/nishikawa_r3.jl")
include("discretization/limiters/venkatakrishnan.jl")
include("discretization/residual.jl")
include("mesh/io/solution_vtk.jl")
include("nonlinear_solver/ptc.jl")
include("nonlinear_solver/cfl.jl")
include("nonlinear_solver/globalization.jl")
include("parallel/enzyme_rules.jl")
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
include("linear_solver/backends/krylov_gmres.jl")
include("monitors/fields.jl")
include("monitors/resolve.jl")
include("monitors/surface.jl")
include("monitors/volume.jl")
include("monitors/manager.jl")
include("utils/logger.jl")
include("utils/braille_plot.jl")
include("nonlinear_solver/newton_ptc.jl")
include("adjoint_solver/types.jl")
include("adjoint_solver/differentiation/geometry_topo.jl")
include("adjoint_solver/differentiation/geometry_eval.jl")
include("adjoint_solver/differentiation/bc_params.jl")
include("adjoint_solver/vjp_operator.jl")
include("adjoint_solver/linear_solve.jl")
include("adjoint_solver/sensitivity.jl")
include("adjoint_solver/verify.jl")
include("adjoint_solver/solve.jl")
include("adjoint_solver/export.jl")
include("nonlinear_solver/driver.jl")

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

# Configuration API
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
       JuliaNativeBackend,
       ILUPreconditionerConfig,
       ConstRelativeResidualDrop,
       EisenstatWalkerCriterion,
       AdaptiveLagging,
       LimiterFreezingConfig,
       FirstOrderStartupConfig,
       SwitchedEvolutionRelaxationConfig,
       BacktrackingLineSearchConfig,
       NoLagging,
       FixedIntervalLagging,
       config_name,
       from_config,
       available_types,
       available_names,
       load_config,
       validate_config

# Mesh types, readers, periodic matching, median-dual geometry, and VTK export
export CGNS_TRI_3,
       CGNS_QUAD_4,
       CGNS_TETRA_4,
       CGNS_PYRA_5,
       CGNS_PENTA_6,
       CGNS_HEXA_8,
       CGNS_MIXED,
       BoundaryPatch,
       RawMesh,
       PeriodicMapping,
       DualTopology,
       DualGeometry,
       n_nodes,
       n_cells,
       n_faces,
       n_edges,
       node_coord,
       cell_vertices,
       patch_face_vertices,
       patch_unique_vertices,
       read_mesh,
       match_translational_periodic,
       match_periodic_interfaces,
       compute_median_dual,
       compute_gcl_residuals,
       export_mesh_vtk,
       export_patches_vtk

# Partitioning, halo plan, RCMK reordering, and MPI distribution
export PeriodicReduction,
       HaloPlan,
       PartitionSubmesh,
       DistributedMesh,
       build_periodic_reduction,
       build_contracted_adjacency,
       partition_mesh,
       extract_partition_submeshes,
       matrix_bandwidth,
       reorder_local_rcmk,
       build_local_distributed_mesh,
       distribute_mesh,
       gather_owned_field,
       halo_exchange!,
       halo_accumulate!

# Physics, nondimensionalization, discretization, and residual kernels
export GasProperties,
       ReferenceScales,
       BoundaryPatchData,
       WLSQOperators,
       ResidualWorkspace,
       SpatialDiscretization,
       AdjointSolverConfig,
       SurfaceMonitorConfig,
       VolumeMonitorConfig,
       CompositeMonitorConfig,
       DensityField,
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
       ResolvedSurfaceMonitor,
       ResolvedVolumeMonitor,
       ResolvedCompositeMonitor,
       MonitorManager,
       has_adjoint_monitors,
       parse_monitors,
       evaluate_field,
       field_reference_scale,
       field_unit,
       resolve_monitors,
       evaluate_monitor,
       evaluate_monitors,
       record_monitors!,
       latest_monitor_values,
       pressure,
       sound_speed,
       total_energy,
       total_enthalpy,
       conservative_to_primitive,
       primitive_to_conservative,
       conservative_to_primitive!,
       primitive_to_conservative!,
       nondim_gas,
       compute_reference_scales,
       nondimensionalize_geometry,
       nondim_primitive,
       redim_primitive,
       nondim_conservative,
       redim_conservative,
       initialize_flow!,
       convective_flux,
       compute_flux,
       build_boundary_conditions,
       build_wlsq_operators,
       compute_gradients!,
       limiter_phi,
       compute_limiters!,
       build_spatial_discretization,
       compute_residual_1st!,
       compute_residual_2nd!,
       compute_residual!,
       compute_local_timestep!,
       BlockCSRMatrix,
       BlockILU0Preconditioner,
       MPIVector,
       KrylovGmresWorkspace,
       JFNKLinearOperator,
       LinearSolveResult,
       build_block_csr_pattern,
       zero_blocks!,
       block_matvec!,
       transpose_block_csr!,
       transpose_block_csr,
       assemble_jacobian_1st!,
       factorize!,
       compute_jvp!,
       compute_forcing_term,
       solve_linear_system!,
       initial_cfl,
       update_cfl,
       shrink_cfl,
       LineSearchResult,
       compute_residual_norms,
       check_state_positivity,
       check_state_update,
       line_search!,
       NonlinearHistoryEntry,
       NonlinearSolveResult,
       ResidualLogger,
       close_logger!,
       compute_eq_ref_scales,
       query_memory_mib,
       render_braille_residual_plot,
       solve_steady!,
       GeometryDiffTopology,
       BCParamMeta,
       BCParamPack,
       AdjointLinearOperator,
       AdjointObjectiveResult,
       build_geometry_diff_topology,
       recompute_geometry_and_wlsq!,
       extract_bc_params,
       compute_vjp!,
       solve_adjoints!,
       verify_adjoint_forward_ad,
       export_adjoint_vtk,
       export_adjoint_sensitivities,
       compute_boundary_integrals,
       run_simulation,
       export_solution_vtk

end # module Euler3DImplicit
