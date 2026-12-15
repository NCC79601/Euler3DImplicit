const TEST_RESOURCES_DIR = joinpath(@__DIR__, "resources")

test_resource(parts::AbstractString...) = joinpath(TEST_RESOURCES_DIR, parts...)

const BUMP_FLOW_DIR = test_resource("bump_channel_flow")
const BUMP_FLOW_CONFIG = test_resource("bump_channel_flow", "bump_channel_flow_config.yml")
const BUMP_FLOW_MESH = test_resource("bump_channel_flow", "bump_channel_flow_mesh.cgns")
const EXAMPLES_DIR = normpath(joinpath(@__DIR__, "..", "examples"))
