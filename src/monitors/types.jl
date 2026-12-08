"""
    ResolvedSurfaceMonitor{T, F, BC, PB}

Pre-resolved boundary patch geometry, field evaluator, and optional matching boundary
condition for fast, type-stable surface monitor evaluation.
"""
struct ResolvedSurfaceMonitor{T <: AbstractFloat, F, BC, PB}
    cfg::SurfaceMonitorConfig
    pdata::BoundaryPatchData{T}
    field::F
    bc::BC
    bc_pdata::PB
end

"""
    ResolvedVolumeMonitor{F}

Pre-resolved volumetric monitor holding its configuration and concrete field evaluator.
"""
struct ResolvedVolumeMonitor{F}
    cfg::VolumeMonitorConfig
    field::F
end

"""
    ResolvedCompositeMonitor

Pre-resolved scalar composite monitor storing topological operand indices.
"""
struct ResolvedCompositeMonitor
    cfg::CompositeMonitorConfig
    operand_indices::Vector{Int}
end
