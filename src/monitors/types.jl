"""
    AbstractResolvedMonitor

Abstract supertype for pre-resolved monitor evaluators stored in [`MonitorManager`](@ref).
"""
abstract type AbstractResolvedMonitor end

"""
    ResolvedSurfaceMonitor{T, F, BC, PB} <: AbstractResolvedMonitor

Pre-resolved boundary patch geometry, field evaluator, and optional matching boundary
condition for fast, type-stable surface monitor evaluation.
"""
struct ResolvedSurfaceMonitor{T <: AbstractFloat, F, BC, PB} <: AbstractResolvedMonitor
    cfg::SurfaceMonitorConfig
    pdata::BoundaryPatchData{T}
    field::F
    bc::BC
    bc_pdata::PB
end

"""
    ResolvedVolumeMonitor{F} <: AbstractResolvedMonitor

Pre-resolved volumetric monitor holding its configuration and concrete field evaluator.
"""
struct ResolvedVolumeMonitor{F} <: AbstractResolvedMonitor
    cfg::VolumeMonitorConfig
    field::F
end

"""
    ResolvedCompositeMonitor <: AbstractResolvedMonitor

Pre-resolved scalar composite monitor storing topological operand indices.
"""
struct ResolvedCompositeMonitor <: AbstractResolvedMonitor
    cfg::CompositeMonitorConfig
    operand_indices::Vector{Int}
end
