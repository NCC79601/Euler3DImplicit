"""
    Euler3DImplicit

Pure-Julia 3D unstructured median-dual Euler JFNK implicit solver with MPI parallelism
and Enzyme.jl automatic differentiation readiness.
"""
module Euler3DImplicit

using HDF5: HDF5, attrs, h5open, read_attribute
using InteractiveUtils: subtypes
using LinearAlgebra: cross, dot, norm
using StaticArrays: SVector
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

# Mesh types & readers
export CGNS_TRI_3,
       CGNS_QUAD_4,
       CGNS_TETRA_4,
       CGNS_PYRA_5,
       CGNS_PENTA_6,
       CGNS_HEXA_8,
       CGNS_MIXED,
       BoundaryPatch,
       RawMesh,
       n_nodes,
       n_cells,
       n_faces,
       node_coord,
       cell_vertices,
       patch_face_vertices,
       read_mesh

end # module Euler3DImplicit
