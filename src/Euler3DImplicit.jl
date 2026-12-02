"""
    Euler3DImplicit

Pure-Julia 3D unstructured median-dual Euler JFNK implicit solver with MPI parallelism
and Enzyme.jl automatic differentiation readiness.
"""
module Euler3DImplicit

using HDF5: HDF5, attrs, h5open, read_attribute
using InteractiveUtils: subtypes
using LinearAlgebra: cross, dot, norm
using NearestNeighbors: KDTree, nn
using StaticArrays: SVector
using WriteVTK: MeshCell, VTKCellTypes, vtk_grid
using YAML: YAML

include("abstract_types.jl")
include("config/registry.jl")
include("config/schema_mesh.jl")
include("config/schema_physics.jl")
include("config/schema_solver.jl")
include("config/loader.jl")
include("mesh/types.jl")
include("mesh/io/abstract_reader.jl")
include("mesh/io/star_cgns.jl")
include("mesh/periodic.jl")
include("mesh/geometry.jl")
include("mesh/io/vtk_writer.jl")

# Abstract extension interfaces
export AbstractMeshReader,
       AbstractInterfaceConfig,
       AbstractEquationModel,
       AbstractFluidModel,
       AbstractLimiter,
       AbstractBoundaryCondition,
       AbstractInitialCondition,
       AbstractLinearSolverBackend,
       AbstractPreconditionerConfig,
       AbstractConvergenceCriterion,
       AbstractLineSearchConfig,
       AbstractPreconditionerLagging

# Configuration API
export ConfigError,
       SimulationConfig,
       MetadataConfig,
       MeshConfig,
       MeshZoneConfig,
       PatchSideConfig,
       TranslationalPeriodicConfig,
       StarCGNSReader,
       PhysicsConfig,
       EulerEquation,
       IdealAir,
       NishikawaR3Limiter,
       NoLimiter,
       InletBC,
       OutletBC,
       SlipWallBC,
       FarfieldBC,
       UniformIC,
       SolverConfig,
       ParallelConfig,
       LinearSolverConfig,
       NonlinearSolverConfig,
       JuliaNativeBackend,
       ILUPreconditionerConfig,
       ConstRelativeResidualDrop,
       EisenstatWalkerCriterion,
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

end # module Euler3DImplicit
