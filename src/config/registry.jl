"""
    ConfigError(msg::String)

Exception thrown when configuration loading, type resolution, or validation fails.
"""
struct ConfigError <: Exception
    msg::String
end

Base.showerror(io::IO, e::ConfigError) = print(io, "ConfigError: ", e.msg)

"""
    config_name(::Type{T}) -> String

Return the YAML identifier string associated with concrete component type `T`.
Every extensible subtype participating in YAML auto-discovery must implement this method.
"""
function config_name end

"""
    from_config(::Type{T}, dict::AbstractDict; kwargs...) -> T

Construct an instance of concrete component type `T` from a parsed YAML mapping `dict`.
"""
function from_config end

"""
    validate_component(component, context::AbstractString = "")

Validate a concrete configuration component, throwing `ConfigError` on invalid values.
Components without extra constraints inherit the no-op fallback.
"""
validate_component(::Any, ::AbstractString = "") = nothing

"""
    available_types(::Type{A}) -> Vector{Type}

Recursively discover all non-abstract subtypes of `A` that implement `config_name`.
"""
function available_types(::Type{A}) where {A}
    discovered = Type[]
    stack = Any[A]
    while !isempty(stack)
        curr = pop!(stack)
        for sub in subtypes(curr)
            if isabstracttype(sub)
                push!(stack, sub)
            elseif hasmethod(config_name, Tuple{Type{sub}})
                push!(discovered, sub)
            end
        end
    end
    return discovered
end

"""
    available_names(::Type{A}) -> Vector{String}

Return a sorted list of all valid YAML configuration names registered under abstract type `A`.
"""
function available_names(::Type{A}) where {A}
    names = String[config_name(T) for T in available_types(A)]
    sort!(names)
    return names
end

"""
    resolve_type(::Type{A}, name::AbstractString; field::AbstractString="") -> Type

Look up the concrete subtype of `A` whose `config_name` matches `name`.
Throws a `ConfigError` listing all supported names if no match is found.
"""
function resolve_type(::Type{A}, name::AbstractString; field::AbstractString = "") where {A}
    matches = Type[T for T in available_types(A) if config_name(T) == name]
    if isempty(matches)
        supported = available_names(A)
        ctx = isempty(field) ? string(A) : "`$field` ($A)"
        supported_str = isempty(supported) ? "<none registered>" : join(supported, ", ")
        throw(
            ConfigError(
            "Unknown value \"$name\" for $ctx. Supported options: [$supported_str].",
        ),
        )
    elseif length(matches) > 1
        throw(
            ConfigError(
            "Ambiguous configuration name \"$name\" for $A: matched $(matches).",
        ),
        )
    end
    return first(matches)
end

"""
    parse_component(::Type{A}, name::AbstractString, dict; field::AbstractString="", kwargs...)

Resolve the concrete subtype of `A` identified by `name` and instantiate it via `from_config`.
"""
function parse_component(
        ::Type{A},
        name::AbstractString,
        dict;
        field::AbstractString = "",
        kwargs...
) where {A}
    T = resolve_type(A, name; field = field)
    mapping = dict === nothing ? Dict{String, Any}() : dict
    if !(mapping isa AbstractDict)
        throw(ConfigError("Expected a YAML mapping for `$field`, got $(typeof(mapping))."))
    end
    return from_config(T, mapping; kwargs...)
end

"""
    require_key(dict::AbstractDict, key::AbstractString, context::AbstractString)

Fetch `key` from `dict`, throwing a descriptive `ConfigError` if missing or `nothing`.
"""
function require_key(dict::AbstractDict, key::AbstractString, context::AbstractString)
    if !haskey(dict, key) || dict[key] === nothing
        throw(ConfigError("Missing required key `$key` in $context."))
    end
    return dict[key]
end

"""
    parse_float(val, field::AbstractString) -> Float64

Convert a numeric value or scientific-notation string from YAML into `Float64`.
"""
function parse_float(val, field::AbstractString)::Float64
    val isa Real && return Float64(val)
    if val isa AbstractString
        parsed = tryparse(Float64, strip(val))
        parsed !== nothing && return parsed
    end
    throw(ConfigError("Expected a floating-point number for `$field`, got $(repr(val))."))
end

"""
    parse_int(val, field::AbstractString) -> Int

Convert an integer value or integer string from YAML into `Int`.
"""
function parse_int(val, field::AbstractString)::Int
    val isa Integer && return Int(val)
    if val isa AbstractString
        parsed = tryparse(Int, strip(val))
        parsed !== nothing && return parsed
    end
    throw(ConfigError("Expected an integer for `$field`, got $(repr(val))."))
end

"""
    parse_bool(val, field::AbstractString) -> Bool

Convert a boolean value or string (`"true"`/`"false"`) from YAML into `Bool`.
"""
function parse_bool(val, field::AbstractString)::Bool
    val isa Bool && return val
    if val isa AbstractString
        low = lowercase(strip(val))
        low == "true" && return true
        low == "false" && return false
    end
    throw(ConfigError("Expected a boolean for `$field`, got $(repr(val))."))
end

"""
    optional_float(dict::AbstractDict, key::AbstractString, default::Float64, field::AbstractString) -> Float64

Fetch optional `key` from `dict`, parsing it as `Float64` if present and non-`nothing`,
otherwise returning `default`.
"""
function optional_float(
        dict::AbstractDict,
        key::AbstractString,
        default::Float64,
        field::AbstractString
)::Float64
    val = get(dict, key, nothing)
    return val === nothing ? default : parse_float(val, field)
end

"""
    optional_int(dict::AbstractDict, key::AbstractString, default::Int, field::AbstractString) -> Int

Fetch optional `key` from `dict`, parsing it as `Int` if present and non-`nothing`,
otherwise returning `default`.
"""
function optional_int(
        dict::AbstractDict,
        key::AbstractString,
        default::Int,
        field::AbstractString
)::Int
    val = get(dict, key, nothing)
    return val === nothing ? default : parse_int(val, field)
end

"""
    optional_bool(dict::AbstractDict, key::AbstractString, default::Bool, field::AbstractString) -> Bool

Fetch optional `key` from `dict`, parsing it as `Bool` if present and non-`nothing`,
otherwise returning `default`.
"""
function optional_bool(
        dict::AbstractDict,
        key::AbstractString,
        default::Bool,
        field::AbstractString
)::Bool
    val = get(dict, key, nothing)
    return val === nothing ? default : parse_bool(val, field)
end

"""
    optional_string(dict::AbstractDict, key::AbstractString, default::AbstractString) -> String

Fetch optional `key` from `dict` as a stripped `String` if present and non-`nothing`,
otherwise returning `String(default)`.
"""
function optional_string(
        dict::AbstractDict,
        key::AbstractString,
        default::AbstractString
)::String
    val = get(dict, key, nothing)
    return val === nothing ? String(default) : String(strip(String(val)))
end

"""
    parse_vec3(val, field::AbstractString) -> SVector{3, Float64}

Parse a 3-element YAML sequence into an `SVector{3, Float64}`.
"""
function parse_vec3(val, field::AbstractString)::SVector{3, Float64}
    if !(val isa AbstractVector) || length(val) != 3
        throw(ConfigError("Expected a 3-element vector for `$field`, got $(repr(val))."))
    end
    return SVector{3, Float64}(
        parse_float(val[1], "$field[1]"),
        parse_float(val[2], "$field[2]"),
        parse_float(val[3], "$field[3]")
    )
end

"""
    parse_string_vec(val, field::AbstractString) -> Vector{String}

Parse a YAML string or sequence of strings into a `Vector{String}`.
"""
function parse_string_vec(val, field::AbstractString)::Vector{String}
    val isa AbstractString && return String[String(val)]
    if val isa AbstractVector
        return String[String(item) for item in val]
    end
    throw(ConfigError("Expected a string or list of strings for `$field`, got $(repr(val))."))
end

const _UNIT_FACTORS = Dict{String, Float64}(
    "m" => 1.0,
    "meter" => 1.0,
    "meters" => 1.0,
    "cm" => 1.0e-2,
    "mm" => 1.0e-3,
    "in" => 0.0254,
    "inch" => 0.0254,
    "inches" => 0.0254
)

"""
    unit_to_meters(unit::AbstractString) -> Float64

Return the multiplicative scale factor converting coordinates in `unit` to meters.
"""
function unit_to_meters(unit::AbstractString)::Float64
    key = lowercase(strip(unit))
    if !haskey(_UNIT_FACTORS, key)
        supported = sort!(collect(keys(_UNIT_FACTORS)))
        throw(
            ConfigError(
            "Unknown length unit \"$unit\". Supported units: [$(join(supported, ", "))].",
        ),
        )
    end
    return _UNIT_FACTORS[key]
end
