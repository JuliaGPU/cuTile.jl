# Arithmetic operations


## scalar arithmetic

# Most scalar arithmetic operations are NOT overlaid — Julia's type inference
# inlines Base functions down to Core.Intrinsics (e.g., Base.:-(x::Int32, y::Int32)
# → Core.Intrinsics.sub_int(x, y)), and the normalize pass converts those to
# cuTile Intrinsics after structurization.
#
# Overlays are only needed for operations where Julia's implementation is complex
# (expands to many intrinsics, branches, or function calls) and we need to replace
# the entire tree with a single cuTile Intrinsic.

# integer division (checked_sdiv_int / checked_srem_int in Julia — complex)
@overlay Base.div(x::T, y::T) where {T <: Signed} = Intrinsics.divi(x, y, Signedness.Signed)
@overlay Base.div(x::T, y::T) where {T <: Unsigned} = Intrinsics.divi(x, y, Signedness.Unsigned)
@overlay Base.div(x::T, y::T, ::typeof(RoundToZero)) where {T <: Signed} = Intrinsics.divi(x, y, Signedness.Signed)
@overlay Base.div(x::T, y::T, ::typeof(RoundToZero)) where {T <: Unsigned} = Intrinsics.divi(x, y, Signedness.Unsigned)
@overlay Base.div(x::T, y::T, ::typeof(RoundDown)) where {T <: Signed} = Intrinsics.fldi(x, y, Signedness.Signed)
@overlay Base.div(x::T, y::T, ::typeof(RoundDown)) where {T <: Unsigned} = Intrinsics.divi(x, y, Signedness.Unsigned)
@overlay Base.div(x::T, y::T, ::typeof(RoundUp)) where {T <: Signed} = Intrinsics.cldi(x, y, Signedness.Signed)
@overlay Base.div(x::T, y::T, ::typeof(RoundUp)) where {T <: Unsigned} = Intrinsics.cldi(x, y, Signedness.Unsigned)
@overlay Base.rem(x::T, y::T) where {T <: Signed} = Intrinsics.remi(x, y, Signedness.Signed)
@overlay Base.rem(x::T, y::T) where {T <: Unsigned} = Intrinsics.remi(x, y, Signedness.Unsigned)

for T in (:ScalarInt, :ScalarFloat)
    @eval @overlay function Base.mod(x::$T, y::$T)
        value = rem(x, y)
        zero_value = zero(x)
        needs_fix = ((value < zero_value) != (y < zero_value)) & (value != zero_value)
        ifelse(needs_fix, value + y, value)
    end
end

# floor division on floats — `fld(x, y)` and `div(x, y, RoundDown)`
@overlay Base.div(x::T, y::T, ::typeof(RoundDown)) where {T <: ScalarFloat} = Intrinsics.floor(Intrinsics.divf(x, y))

# float power (expands to dozens of intrinsics in Julia — complex)
@overlay Base.:^(x::T, y::T) where {T <: ScalarFloat} = Intrinsics.pow(x, y)

# Use `pow` for accuracy and restore the sign from the integer exponent.
@overlay function Base.:^(x::T, y::ScalarInt) where {T <: ScalarFloat}
    magnitude = Intrinsics.pow(abs(x), T(y))
    odd = (y & one(y)) != zero(y)
    ifelse(signbit(x) & odd, -magnitude, magnitude)
end

# integer != (Julia expands to not_int(===) — 2 ops; overlay gives 1 op)
@overlay Base.:(!=)(x::T, y::T) where {T <: ScalarInt} = Intrinsics.cmpi(x, y, ComparisonPredicate.NotEqual, Signedness.Signed)

# float != with NaN-correct semantics: Julia's `!=` on IEEEFloats lowers via
# `ne_float` (canonicalized to `cmpf(NotEqual, Unordered)`), but non-IEEEFloat
# scalars (BFloat16, TFloat32) take detours that can lose `Unordered`. Force
# the unordered predicate uniformly so `NaN != NaN` returns `true`.
@overlay Base.:(!=)(x::T, y::T) where {T <: ScalarFloat} = Intrinsics.cmpf(x, y, ComparisonPredicate.NotEqual, ComparisonOrdering.Unordered)

# shifts. Julia's take a count of any integer type: one at or past the width
# shifts every bit out, and a negative one shifts the other way. Tile IR's take
# a count of the shifted value's type that lies below its width, so each
# instruction is given such a count and the other cases are selected around
# it. These are overlays rather than a lowering of `shl_int` and friends so
# that Julia folds the selects for a constant count, leaving at most one
# instruction.
const ScalarSigned = Union{SignedInts...}
const ScalarUnsigned = Union{UnsignedInts...}

# A count below the width fits every integer type.
shift_count(x::Signed, count::Unsigned) = signed(count) % typeof(x)
shift_count(x::Unsigned, count::Unsigned) = count % typeof(x)

@overlay function Base.:<<(x::ScalarInt, count::ScalarUnsigned)
    width = oftype(count, 8 * sizeof(x))
    shifted = Intrinsics.shli(x, shift_count(x, count & (width - one(count))))
    ifelse(count < width, shifted, zero(x))
end
@overlay function Base.:>>>(x::ScalarInt, count::ScalarUnsigned)
    width = oftype(count, 8 * sizeof(x))
    shifted = Intrinsics.shri(x, shift_count(x, count & (width - one(count))), Signedness.Unsigned)
    ifelse(count < width, shifted, zero(x))
end
@overlay Base.:>>(x::ScalarUnsigned, count::ScalarUnsigned) = x >>> count
# An arithmetic shift is already all sign bits at the width less one.
@overlay function Base.:>>(x::ScalarSigned, count::ScalarUnsigned)
    last = oftype(count, 8 * sizeof(x) - 1)
    Intrinsics.shri(x, shift_count(x, min(count, last)), Signedness.Signed)
end

# Base defines these for an `Int` count only; other signed counts take a generic
# method that widens them to `Int` and branches on the range.
@overlay Base.:<<(x::ScalarInt, count::ScalarSigned) =
    ifelse(count >= zero(count), x << unsigned(count), x >> unsigned(-count))
@overlay Base.:>>(x::ScalarInt, count::ScalarSigned) =
    ifelse(count >= zero(count), x >> unsigned(count), x << unsigned(-count))
@overlay Base.:>>>(x::ScalarInt, count::ScalarSigned) =
    ifelse(count >= zero(count), x >>> unsigned(count), x << unsigned(-count))
# Base's generic method branches on a `Bool` count too.
@overlay Base.:<<(x::ScalarInt, count::Bool) = x << UInt8(count)
@overlay Base.:>>(x::ScalarInt, count::Bool) = x >> UInt8(count)
@overlay Base.:>>>(x::ScalarInt, count::Bool) = x >>> UInt8(count)


## tile arithmetic

public divmod

"""
    divmod(x, y) -> (q, r)

Floored quotient and remainder, i.e. `(fld(x, y), mod(x, y))`. Accepts integer
scalars or integer tiles of matching shape, and follows Julia's sign
conventions: the remainder takes the sign of the divisor.
"""
@inline divmod(x::T, y::T) where {T<:Integer} = (div(x, y, RoundDown), mod(x, y))
@inline divmod(x::Tile{T,S}, y::Tile{T,S}) where {T<:Integer, S} =
    (div.(x, y, RoundDown), mod.(x, y))

"""
    check_arithmetic(T)

Reject arithmetic on a restricted float element type `T` (`TFloat32`, and the
FP8/FP4 types registered by the package extensions): the elementwise float
intrinsics only accept f16/bf16/f32/f64, so an unguarded operation produces an
opaque tileiras verifier failure. Fail early with an actionable error instead;
the collected diagnostic's stacktrace names the offending operator. The check
folds away for arithmetic floats.

This guards the direct tile operators below; the broadcast and `map` paths are
gated in `_apply_broadcast` (language/broadcast.jl), which shares the message.
"""
function check_arithmetic(::Type{T}) where {T}
    if is_restricted_float(T)
        throw(ArgumentError(RESTRICTED_ARITHMETIC_MESSAGE))
    end
    return nothing
end

# The message must stay a compile-time constant (see `throw_constant` in
# transform/throws.jl): one assembled at run time from `T` degrades to
# "ArgumentError was thrown". The stacktrace names the offending operation.
const RESTRICTED_ARITHMETIC_MESSAGE =
    "operations on a restricted float element type are not supported; " *
    "perform an explicit cast instead, e.g. convert(Tile{Float32}, x)"

# direct operators (same shape required)
@inline Base.:(+)(a::Tile{T, S}, b::Tile{T, S}) where {T <: AbstractFloat, S} =
    (check_arithmetic(T); Intrinsics.addf(a, b))
@inline Base.:(+)(a::Tile{T, S}, b::Tile{T, S}) where {T <: Integer, S} = Intrinsics.addi(a, b)
@inline Base.:(-)(a::Tile{T, S}, b::Tile{T, S}) where {T <: AbstractFloat, S} =
    (check_arithmetic(T); Intrinsics.subf(a, b))
@inline Base.:(-)(a::Tile{T, S}, b::Tile{T, S}) where {T <: Integer, S} = Intrinsics.subi(a, b)

@inline Base.:(-)(a::Tile{T}) where {T <: AbstractFloat} =
    (check_arithmetic(T); Intrinsics.negf(a))
@inline Base.:(-)(a::Tile{T}) where {T <: Integer} = Intrinsics.negi(a)

# All other tile arithmetic (*, -, /, ^, comparisons, ifelse, etc.) is handled
# by the generic Broadcast.copy → map path: scalar @overlay methods or Julia's
# native implementations provide the element-wise logic, and map handles
# broadcasting + to_scalar/from_scalar wrapping.

# mul_hi (high bits of integer multiply — no Core.Intrinsic equivalent).
# Tile IR's `mulhii` is unsigned-only; signed inputs are rejected at codegen.
@static if VERSION >= v"1.13-"
    using Base: mul_hi
    @overlay Base.mul_hi(x::T, y::T) where {T <: Integer} = Intrinsics.mulhii(x, y)
else
    @inline mul_hi(x::T, y::T) where {T <: Integer} = Intrinsics.mulhii(x, y)
end


## mixed arithmetic

# direct operators (tile * scalar, tile / scalar)
@inline Base.:(*)(a::Tile{T}, b::Number) where {T <: AbstractFloat} =
    (check_arithmetic(T); Intrinsics.mulf(a, broadcast_to(Tile(T(b)), size(a))))
@inline Base.:(*)(a::Number, b::Tile{T}) where {T <: AbstractFloat} =
    (check_arithmetic(T); Intrinsics.mulf(broadcast_to(Tile(T(a)), size(b)), b))
@inline Base.:(/)(a::Tile{T}, b::Number) where {T <: AbstractFloat} =
    (check_arithmetic(T); Intrinsics.divf(a, broadcast_to(Tile(T(b)), size(a))))
