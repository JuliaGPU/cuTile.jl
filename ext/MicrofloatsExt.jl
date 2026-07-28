module MicrofloatsExt

import cuTile as ct
import Microfloats

using Microfloats: Float8_E4M3FN, Float8_E5M2, Float8_E8M0FNU, Float4_E2M1FN, Float8_E5M3FNU

# Microfloats spells the Tile-IR-mapped types as: Float8_E4M3FN (NanOnlyAllOnes),
# Float8_E5M2 (IEEE), Float8_E8M0FNU (since v13.2), Float4_E2M1FN (since v13.3),
# Float8_E5M3FNU (since v13.4).
# Other Microfloats variants (Float8_E4M3 IEEE, Float8_E3M4, Float6_*) have no
# Tile IR equivalent and intentionally fall through to the unsupported-type error.

ct.julia_to_tile_dtype!(table::ct.TypeTable, ::Type{Float8_E4M3FN}) = ct.F8E4M3FN(table)
ct.julia_to_tile_dtype!(table::ct.TypeTable, ::Type{Float8_E5M2})   = ct.F8E5M2(table)
ct.julia_to_tile_dtype!(table::ct.TypeTable, ::Type{Float8_E8M0FNU}) = ct.F8E8M0FNU(table)
ct.julia_to_tile_dtype!(table::ct.TypeTable, ::Type{Float4_E2M1FN})  = ct.F4E2M1FN(table)
ct.julia_to_tile_dtype!(table::ct.TypeTable, ::Type{Float8_E5M3FNU}) = ct.F8E5M3FNU(table)

# Microfloats are byte-storage primitives, so cuTile's default
# `bitwidth` (8 * sizeof) over-counts the sub-byte formats.
ct.bitwidth(::Type{T}) where {T<:Microfloats.Microfloat} = Microfloats.bitwidth(T)

# E8M0FNU has no sign bit and represents a power of two; tileiras rejects
# nearest-even on f32→E8M0FNU (only `zero` and `positive_inf` are valid).
ct.ftof_rounding_mode(::Type{Float8_E8M0FNU}) = ct.RoundingMode.Zero

# Non-scaled `mma`/`matmul` (`cuda_tile.mmaf`) accepts f8e4m3fn and f8e5m2
# operands with an f16 or f32 accumulator — f16 first/preferred, mirroring
# cuda-tile's mmaf type table and cutile-python's `_mma_supported_dtypes`.
ct.mma_allowed_acc_dtypes(::Type{Float8_E4M3FN}) = (Float16, Float32)
ct.mma_allowed_acc_dtypes(::Type{Float8_E5M2})   = (Float16, Float32)

# `fast_acc` (lower-precision MMA accumulation) is an FP8-only throughput hint.
ct.mma_supports_fast_acc(::Type{Float8_E4M3FN}) = true
ct.mma_supports_fast_acc(::Type{Float8_E5M2})   = true

# Float ↔ microfloat scalar constructor overlays (for map/convert dispatch).
# Mirrors DLFP8TypesExt: route to `Intrinsics.ftof` so kernel-side conversions
# lower to the FToFOp Tile IR intrinsic instead of Microfloats' Float32-fallback
# software path.
const MicrofloatTypes = (Float8_E4M3FN, Float8_E5M2, Float8_E8M0FNU, Float4_E2M1FN, Float8_E5M3FNU)
const StandardFloats = (Float16, ct.BFloat16, Float32, ct.TFloat32, Float64)

for MF in MicrofloatTypes
    # standard float → microfloat
    for F in StandardFloats
        @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable Base.@assume_effects :foldable $MF(x::$F) = ct.Intrinsics.ftof(x, $MF)
        @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable $MF(x::$F, r::Base.Rounding.RoundingMode) = ct.Intrinsics.ftof(x, $MF, r)
    end
    # microfloat → standard float
    for F in StandardFloats
        @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable Base.@assume_effects :foldable $F(x::$MF) = ct.Intrinsics.ftof(x, $F)
        @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable $F(x::$MF, r::Base.Rounding.RoundingMode) = ct.Intrinsics.ftof(x, $F, r)
    end
    # microfloat → microfloat
    for MFb in MicrofloatTypes
        MF === MFb && continue
        @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable Base.@assume_effects :foldable $MF(x::$MFb) = ct.Intrinsics.ftof(x, $MF)
        @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable $MF(x::$MFb, r::Base.Rounding.RoundingMode) = ct.Intrinsics.ftof(x, $MF, r)
    end
    @eval Base.Experimental.@consistent_overlay ct.cuTileMethodTable $MF(x::$MF, ::Base.Rounding.RoundingMode) = x
end

# Microfloats are storage / tensor-core operand formats, not arithmetic types:
# the Tile IR elementwise float ops only accept f16/bf16/f32/f64. Registered for
# every `Microfloat`, not just the four with a Tile IR dtype, so the blocking
# overlays below cover exactly the methods Microfloats defines.
ct.is_restricted_float(::Type{<:Microfloats.Microfloat}) = true

# Microfloats implements scalar arithmetic as a Float32 round-trip
# (`T(op(Float32(a), Float32(b)))`, src/ops.jl). Combined with our `ftof`
# constructor overlays above, a kernel-side `f8_tile .+ f8_tile` would compile
# silently into ftof → addf → ftof: an implicit upcast with an extra rounding
# per operation, and no hint that a cast happened. Shadow those methods so the
# broadcast path reports the same error as the tile-level operators.
#
# Plain `@overlay`, not `@consistent_overlay`: throwing is deliberately
# inconsistent with the shadowed method. Host-side microfloat arithmetic is
# untouched. Comparisons (`< <= == isless`) are left alone — they upcast to
# Float32 too, but losslessly, and cuTile Python allows them as well.
for op in (:+, :-, :*, :/, :\, :^)
    @eval Base.Experimental.@overlay ct.cuTileMethodTable Base.$op(a::T, b::T) where {T<:Microfloats.Microfloat} =
        ct.check_arithmetic(Base.$op, T)
end
Base.Experimental.@overlay ct.cuTileMethodTable Base.:^(a::T, b::Integer) where {T<:Microfloats.Microfloat} =
    ct.check_arithmetic(Base.:^, T)
for op in (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh,
           :acosh, :atanh, :exp, :exp2, :exp10, :expm1, :log, :log2, :log10,
           :sqrt, :cbrt, :log1p, :modf, :mod2pi)
    @eval Base.Experimental.@overlay ct.cuTileMethodTable Base.$op(a::T) where {T<:Microfloats.Microfloat} =
        ct.check_arithmetic(Base.$op, T)
end
for op in (:atan, :hypot)
    @eval Base.Experimental.@overlay ct.cuTileMethodTable Base.$op(a::T, b::T) where {T<:Microfloats.Microfloat} =
        ct.check_arithmetic(Base.$op, T)
end
for op in (:frexp, :ldexp)
    @eval Base.Experimental.@overlay ct.cuTileMethodTable Base.$op(a::T, b::Int) where {T<:Microfloats.Microfloat} =
        ct.check_arithmetic(Base.$op, T)
end
# Unary negation is an exact sign-bit flip upstream, so it would compile — but
# the tile-level `-(::Tile{T})` is blocked (it lowers to `negf`), and `-x` and
# `(-).(x)` disagreeing on the same tile is worse than rejecting both.
Base.Experimental.@overlay ct.cuTileMethodTable Base.:(-)(a::T) where {T<:Microfloats.Microfloat} =
    ct.check_arithmetic(Base.:(-), T)

end
