# Mathematical intrinsics

## Floating-point math

"""
    Intrinsics.ceil(x::Tile{<:AbstractFloat}) -> Tile

Element-wise floor toward positive infinity (ceiling); lowers to
`cuda_tile.ceil`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic ceil(x::AbstractFloat)
@intrinsic ceil(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.ceil), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.ceil), args)
    emit_unop!(ctx, args, encode_CeilOp!)
end

"""
    Intrinsics.cos(x::Tile{<:AbstractFloat}) -> Tile

Element-wise cosine; lowers to `cuda_tile.cos`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic cos(x::AbstractFloat)
@intrinsic cos(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.cos), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.cos), args)
    emit_unop!(ctx, args, encode_CosOp!)
end

"""
    Intrinsics.cosh(x::Tile{<:AbstractFloat}) -> Tile

Element-wise hyperbolic cosine; lowers to `cuda_tile.cosh`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic cosh(x::AbstractFloat)
@intrinsic cosh(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.cosh), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.cosh), args)
    emit_unop!(ctx, args, encode_CosHOp!)
end

"""
    Intrinsics.exp2(x::Tile{<:AbstractFloat}) -> Tile

Element-wise base-2 exponential (`2^x`); lowers to `cuda_tile.exp2`.

Also invocable with a scalar, promoted to a 0-D tile before codegen. The
active `@fpmode` scope supplies `flush_to_zero`.
"""
@intrinsic exp2(x::AbstractFloat)
@intrinsic exp2(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.exp2), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.exp2), args)
    flush_to_zero = fpmode_operand(args).flush_to_zero
    emit_unop!(ctx, args, encode_Exp2Op!; flush_to_zero)
end

"""
    Intrinsics.exp(x::Tile{<:AbstractFloat}) -> Tile

Element-wise natural exponential (`e^x`); lowers to `cuda_tile.exp`.

Also invocable with a scalar, promoted to a 0-D tile before codegen. An
`@fpmode` scope with `rounding_mode=Rounding.Approx` selects the approximate
`exp` for `Float32` on Tile IR v13.3+; other rounding modes, element types and
bytecode versions use the full-precision one.
"""
@intrinsic exp(x::AbstractFloat)
@intrinsic exp(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.exp), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.exp), args)
    cb = ctx.cb

    source = emit_value!(ctx, args[1])
    source === nothing && throw(IRError("Cannot resolve operand for exp()"))

    # `exp` only computes in full precision or approximately, so other modes,
    # like an unavailable approximation, fall back to full precision.
    approx = fpmode_operand(args).rounding_mode === RoundingMode.Approx &&
             eltype(CC.widenconst(source.jltype)) === Float32 &&
             bytecode_version(ctx) >= v"13.3"
    result = encode_ExpOp!(cb, source.type_id, source.v;
                           rounding_mode=approx ? RoundingMode.Approx : RoundingMode.Full)

    CGVal(result, source.type_id, source.jltype)
end

"""
    Intrinsics.floor(x::Tile{<:AbstractFloat}) -> Tile

Element-wise floor toward negative infinity; lowers to `cuda_tile.floor`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic floor(x::AbstractFloat)
@intrinsic floor(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.floor), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.floor), args)
    emit_unop!(ctx, args, encode_FloorOp!)
end

"""
    Intrinsics.fma(x::Tile{T}, y::Tile{T}, z::Tile{T}) -> Tile{T}    where {T<:AbstractFloat}

Element-wise fused multiply-add `x*y + z` performed as a single rounded
operation; lowers to `cuda_tile.fma`.

Also invocable with only scalars, promoted to 0-D tiles before codegen. The
active `@fpmode` scope supplies the `rounding_mode` and `flush_to_zero`
attributes.
"""
@intrinsic fma(x::T, y::T, z::T) where {T<:AbstractFloat}
@intrinsic fma(x::Tile{T}, y::Tile{T}, z::Tile{T}) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.fma), @nospecialize(x), @nospecialize(y), @nospecialize(z)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.fma), args)
    cb = ctx.cb

    a = emit_value!(ctx, args[1])
    b = emit_value!(ctx, args[2])
    c = emit_value!(ctx, args[3])

    (a === nothing || b === nothing || c === nothing) && throw(IRError("Cannot resolve operands for fma"))

    # Broadcast mismatched shapes (e.g., FMA fusion of `1 + 3v * v` inside a
    # broadcast function, where the literal addend is 0-D)
    a, b, c = broadcast_match_shapes!(cb, ctx.tt, a, b, c)

    result_v = encode_FmaOp!(cb, a.type_id, a.v, b.v, c.v; fpmode_kwargs(fpmode_operand(args))...)

    CGVal(result_v, a.type_id, a.jltype)
end

"""
    Intrinsics.log2(x::Tile{<:AbstractFloat}) -> Tile

Element-wise base-2 logarithm; lowers to `cuda_tile.log2`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic log2(x::AbstractFloat)
@intrinsic log2(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.log2), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.log2), args)
    cb = ctx.cb

    source = emit_value!(ctx, args[1])
    source === nothing && throw(IRError("Cannot resolve operand for log2()"))

    result = encode_Log2Op!(cb, source.type_id, source.v)

    CGVal(result, source.type_id, source.jltype)
end

"""
    Intrinsics.log(x::Tile{<:AbstractFloat}) -> Tile

Element-wise natural logarithm; lowers to `cuda_tile.log`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic log(x::AbstractFloat)
@intrinsic log(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.log), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.log), args)
    cb = ctx.cb

    source = emit_value!(ctx, args[1])
    source === nothing && throw(IRError("Cannot resolve operand for log()"))

    result = encode_LogOp!(cb, source.type_id, source.v)

    CGVal(result, source.type_id, source.jltype)
end

"""
    Intrinsics.maxf(x::Tile{T}, y::Tile{T}, propagate_nan::Bool) -> Tile{T}  where {T<:AbstractFloat}

Element-wise floating-point maximum; lowers to `cuda_tile.maxf`.

Also invocable with only scalars, promoted to 0-D tiles before codegen. The
active `@fpmode` scope supplies `flush_to_zero`. Mismatched-shape operands
are broadcast to a common shape.
"""
@intrinsic maxf(x::T, y::T, propagate_nan::Bool) where {T<:AbstractFloat}
@intrinsic maxf(x::Tile{T}, y::Tile{T}, propagate_nan::Bool) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.maxf), @nospecialize(x), @nospecialize(y),
      @nospecialize(propagate_nan)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.maxf), args)
    flush_to_zero = fpmode_operand(args).flush_to_zero
    propagate_nan = @something get_constant(ctx, args[3]) throw(IRError("maxf: propagate_nan must be a compile-time constant"))
    emit_binop!(ctx, args, encode_MaxFOp!; flush_to_zero, propagate_nan)
end

"""
    Intrinsics.minf(x::Tile{T}, y::Tile{T}, propagate_nan::Bool) -> Tile{T}  where {T<:AbstractFloat}

Element-wise floating-point minimum; lowers to `cuda_tile.minf`.

Also invocable with only scalars, promoted to 0-D tiles before codegen. The
active `@fpmode` scope supplies `flush_to_zero`. Mismatched-shape operands
are broadcast to a common shape.
"""
@intrinsic minf(x::T, y::T, propagate_nan::Bool) where {T<:AbstractFloat}
@intrinsic minf(x::Tile{T}, y::Tile{T}, propagate_nan::Bool) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.minf), @nospecialize(x), @nospecialize(y),
      @nospecialize(propagate_nan)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.minf), args)
    flush_to_zero = fpmode_operand(args).flush_to_zero
    propagate_nan = @something get_constant(ctx, args[3]) throw(IRError("minf: propagate_nan must be a compile-time constant"))
    emit_binop!(ctx, args, encode_MinFOp!; flush_to_zero, propagate_nan)
end

"""
    Intrinsics.pow(x::Tile{T}, y::Tile{T}) -> Tile{T}  where {T<:AbstractFloat}

Element-wise floating-point exponentiation (`x^y`); lowers to
`cuda_tile.pow`.

Also invocable with only scalars, promoted to 0-D tiles before codegen.
Mismatched-shape operands are broadcast to a common shape.
"""
@intrinsic pow(x::T, y::T) where {T<:AbstractFloat}
@intrinsic pow(x::Tile{T}, y::Tile{T}) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.pow), @nospecialize(x), @nospecialize(y)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.pow), args)
    emit_binop!(ctx, args, encode_PowOp!)
end

"""
    Intrinsics.powi(x::Tile{T}, n::Tile{I}) -> Tile{T}
        where {T<:AbstractFloat, I<:Union{Bool,Int8,UInt8,Int16,UInt16,Int32}}

Element-wise exponentiation by an integer power (`x^n`); lowers to
`cuda_tile.fpowi` (Tile IR v13.4+).

`UInt8` and `UInt16` exponents are widened to a signed type. Wider integer
types are not supported by Tile IR.

Also invocable with only scalars, promoted to 0-D tiles before codegen.
Mismatched-shape operands are broadcast to a common shape.
"""
@intrinsic powi(x::T, n::Integer) where {T<:AbstractFloat}
@intrinsic powi(x::Tile{T}, n::Tile{<:Integer}) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.powi), @nospecialize(x), @nospecialize(n)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.powi), args)
    cb, tt = ctx.cb, ctx.tt

    base = emit_value!(ctx, args[1])
    exponent = emit_value!(ctx, args[2])
    (base === nothing || exponent === nothing) && return missing

    exponent_type = eltype(CC.widenconst(exponent.jltype))
    if exponent_type === UInt8 || exponent_type === UInt16
        target_type = exponent_type === UInt8 ? Int16 : Int32
        result_type_id = tile_type!(tt, lookup_dtype!(tt, target_type), tile_shape(exponent))
        result_v = encode_ExtIOp!(cb, result_type_id, exponent.v;
                                 signedness=Signedness.Unsigned)
        jltype = similar_type(CC.widenconst(exponent.jltype), target_type)
        exponent = CGVal(result_v, result_type_id, jltype)
    elseif !(exponent_type <: Union{Bool,Int8,Int16,Int32})
        throw(IRError("cuda_tile.fpowi does not support $exponent_type exponents"))
    end

    base, exponent = broadcast_match_shapes!(cb, tt, base, exponent)

    elem_type = eltype(CC.widenconst(base.jltype))
    result_type_id = tile_type!(tt, lookup_dtype!(tt, elem_type), tile_shape(base))
    result_v = encode_FPowIOp!(cb, result_type_id, base.v, exponent.v)

    CGVal(result_v, result_type_id, base.jltype)
end

"""
    Intrinsics.atan2(x::Tile{T}, y::Tile{T}) -> Tile{T}  where {T<:AbstractFloat}

Element-wise principal-value `atan2(x, y)`; lowers to `cuda_tile.atan2`
(Tile IR v13.2+). Half-precision inputs are emulated in `f32`.

Also invocable with only scalars, promoted to 0-D tiles before codegen.
Mismatched-shape operands are broadcast to a common shape.
"""
@intrinsic atan2(x::T, y::T) where {T<:AbstractFloat}
@intrinsic atan2(x::Tile{T}, y::Tile{T}) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.atan2), @nospecialize(x), @nospecialize(y)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.atan2), args)
    emit_binop!(ctx, args, encode_Atan2Op!)
end

"""
    Intrinsics.remf(x::Tile{T}, y::Tile{T}) -> Tile{T}  where {T<:AbstractFloat}

Element-wise floating-point remainder using truncated division (sign of
dividend); lowers to `cuda_tile.remf`.

Also invocable with only scalars, promoted to 0-D tiles before codegen.
Mismatched-shape operands are broadcast to a common shape.
"""
@intrinsic remf(x::T, y::T) where {T<:AbstractFloat}
@intrinsic remf(x::Tile{T}, y::Tile{T}) where {T<:AbstractFloat}
tfunc(𝕃, ::typeof(Intrinsics.remf), @nospecialize(x), @nospecialize(y)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.remf), args)
    emit_binop!(ctx, args, encode_RemFOp!)
end

"""
    Intrinsics.rsqrt(x::Tile{<:AbstractFloat}) -> Tile

Element-wise reciprocal square root (`1/sqrt(x)`); lowers to
`cuda_tile.rsqrt`.

Also invocable with a scalar, promoted to a 0-D tile before codegen. The
active `@fpmode` scope supplies `flush_to_zero`.
"""
@intrinsic rsqrt(x::AbstractFloat)
@intrinsic rsqrt(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.rsqrt), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.rsqrt), args)
    flush_to_zero = fpmode_operand(args).flush_to_zero
    emit_unop!(ctx, args, encode_RSqrtOp!; flush_to_zero)
end

"""
    Intrinsics.sin(x::Tile{<:AbstractFloat}) -> Tile

Element-wise sine; lowers to `cuda_tile.sin`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic sin(x::AbstractFloat)
@intrinsic sin(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.sin), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.sin), args)
    emit_unop!(ctx, args, encode_SinOp!)
end

"""
    Intrinsics.sinh(x::Tile{<:AbstractFloat}) -> Tile

Element-wise hyperbolic sine; lowers to `cuda_tile.sinh`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic sinh(x::AbstractFloat)
@intrinsic sinh(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.sinh), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.sinh), args)
    emit_unop!(ctx, args, encode_SinHOp!)
end

"""
    Intrinsics.sqrt(x::Tile{<:AbstractFloat}) -> Tile

Element-wise floating-point square root; lowers to `cuda_tile.sqrt`.

Also invocable with a scalar, promoted to a 0-D tile before codegen. The
active `@fpmode` scope supplies the `rounding_mode` and `flush_to_zero`
attributes.
"""
@intrinsic sqrt(x::AbstractFloat)
@intrinsic sqrt(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.sqrt), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.sqrt), args)
    emit_unop!(ctx, args, encode_SqrtOp!; fpmode_kwargs(fpmode_operand(args))...)
end

"""
    Intrinsics.tan(x::Tile{<:AbstractFloat}) -> Tile

Element-wise tangent; lowers to `cuda_tile.tan`.

Also invocable with a scalar, promoted to a 0-D tile before codegen.
"""
@intrinsic tan(x::AbstractFloat)
@intrinsic tan(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.tan), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.tan), args)
    emit_unop!(ctx, args, encode_TanOp!)
end

"""
    Intrinsics.tanh(x::Tile{<:AbstractFloat}) -> Tile

Element-wise hyperbolic tangent; lowers to `cuda_tile.tanh`.

Also invocable with a scalar, promoted to a 0-D tile before codegen. On
Tile IR v13.2+ the active `@fpmode` scope's `rounding_mode` is forwarded
to `cuda_tile.tanh`; earlier bytecode versions ignore the attribute.
"""
@intrinsic tanh(x::AbstractFloat)
@intrinsic tanh(x::Tile{<:AbstractFloat})
tfunc(𝕃, ::typeof(Intrinsics.tanh), @nospecialize(x)) = CC.widenconst(x)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.tanh), args)
    emit_unop!(ctx, args, encode_TanHOp!; fpmode_kwargs(fpmode_operand(args))...)
end
