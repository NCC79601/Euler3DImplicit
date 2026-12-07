"""
    evaluate_field(
        q::AbstractFieldQuantity,
        W::SVector{5, T},
        n::SVector{3, T},
        gas::GasProperties,
    ) -> T

Evaluate the nondimensional scalar quantity `q` at primitive state `W = (ρ, u, v, w, p)ᵀ`
and unit outward normal `n` (set to zero for volume evaluations). Must remain AD-safe
(type-stable and allocation-free).
"""
function evaluate_field end

"""
    field_reference_scale(q::AbstractFieldQuantity, ref::ReferenceScales) -> Float64

Return the multiplicative scale factor converting the nondimensional output of
[`evaluate_field`](@ref) for `q` into SI physical units.
"""
function field_reference_scale end

"""
    field_unit(q::AbstractFieldQuantity) -> String

Return the SI physical unit string of `q`.
"""
function field_unit end

@inline function _mach_squared(W::SVector{5, T}, gas::GasProperties)::T where {T}
    ρ, u, v, w, p = W[1], W[2], W[3], W[4], W[5]
    q2 = u * u + v * v + w * w
    return q2 * ρ / (T(gas.γ) * p)
end

for (TName, yname, scale_expr, unit_str, body) in (
    (:DensityField, "density", :(ref.ρ_ref), "kg/m^3", :(W[1])),
    (:PressureField, "pressure", :(ref.p_ref), "Pa", :(W[5])),
    (:TemperatureField, "temperature", :(ref.T_ref), "K", :(W[5] / (T(gas.R) * W[1]))),
    (:MachField, "mach", :(1.0), "-", :(
begin
    M2 = _mach_squared(W, gas)
    M2 > zero(T) ? sqrt(M2) : zero(T)
end
)),
    (:TotalPressureField, "total_pressure", :(ref.p_ref),
    "Pa", :(
    begin
        M2 = _mach_squared(W, gas)
        isen = one(T) + T(0.5) * T(gas.γm1) * M2
        W[5] * isen^T(gas.γ * gas.inv_γm1)
    end
    )),
    (:TotalTemperatureField, "total_temperature", :(ref.T_ref),
    "K", :(
    begin
        M2 = _mach_squared(W, gas)
        isen = one(T) + T(0.5) * T(gas.γm1) * M2
        (W[5] / (T(gas.R) * W[1])) * isen
    end
    )),
    (:EntropyField, "entropy", :(ref.R_dim), "J/(kg*K)",
    :(
        T(gas.inv_γm1) * log(W[5] / (W[1]^T(gas.γ)))
    )),
    (:EnthalpyField, "enthalpy", :(ref.u_ref^2), "J/kg",
    :(
        T(gas.γ * gas.inv_γm1) * (W[5] / W[1])
    )),
    (:TotalEnthalpyField, "total_enthalpy", :(ref.u_ref^2), "J/kg",
    :(
        T(gas.γ * gas.inv_γm1) * (W[5] / W[1]) + T(0.5) * (W[2]^2 + W[3]^2 + W[4]^2)
    )),
    (:DynamicPressureField, "dynamic_pressure", :(ref.p_ref),
    "Pa", :(
        T(0.5) * W[1] * (W[2]^2 + W[3]^2 + W[4]^2)
    )),
    (:VelocityXField, "velocity_x", :(ref.u_ref), "m/s", :(W[2])),
    (:VelocityYField, "velocity_y", :(ref.u_ref), "m/s", :(W[3])),
    (:VelocityZField, "velocity_z", :(ref.u_ref), "m/s", :(W[4])),
    (:VelocityMagField, "velocity_mag", :(ref.u_ref),
    "m/s", :(
    begin
        q2 = W[2]^2 + W[3]^2 + W[4]^2
        q2 > zero(T) ? sqrt(q2) : zero(T)
    end
    )),
    (:NormalVelocityField, "normal_velocity", :(ref.u_ref),
    "m/s", :(
        W[2] * n[1] + W[3] * n[2] + W[4] * n[3]
    ))
)
    @eval begin
        """
            $($TName) <: AbstractFieldQuantity

        Built-in monitor field quantity `"$($yname)"` (SI unit: `"$($unit_str)"`).
        """
        struct $TName <: AbstractFieldQuantity end

        config_name(::Type{$TName}) = $yname
        from_config(::Type{$TName}, ::AbstractDict) = $TName()

        @inline function evaluate_field(
                ::$TName,
                W::SVector{5, T},
                n::SVector{3, T},
                gas::GasProperties
        )::T where {T}
            return $body
        end

        @inline field_reference_scale(::$TName, ref::ReferenceScales)::Float64 = Float64($scale_expr)
        @inline field_unit(::$TName)::String = $unit_str
    end
end
