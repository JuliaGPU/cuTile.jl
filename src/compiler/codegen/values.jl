# value emission and tracking

"""
    emit_value!(ctx, ref) -> Union{CGVal, Nothing}

Emit/resolve a value reference to a CGVal using multiple dispatch.
"""
function emit_value!(ctx::CGCtx, v::IRValue)
    # Reading a poisoned result marks the current operation as a cascade, so its
    # (derived) failure is suppressed in favour of the root cause.
    d = defining_op(ctx.ir, v)
    d !== nothing && d in ctx.poisoned && (ctx.touched_poison = true)
    tv = ctx[v]
    tv !== nothing || throw(IRError("$v not found in context"))
    return tv
end

function emit_value!(ctx::CGCtx, val::Integer)
    jltype = typeof(val)
    type_id = tile_type_for_julia!(ctx, jltype)
    bytes = constant_to_bytes(val, jltype)
    v = encode_ConstantOp!(ctx.cb, type_id, bytes)
    CGVal(v, type_id, Tile{jltype, Tuple{}}, nothing, Some(val), nothing)
end

function emit_value!(ctx::CGCtx, val::AbstractFloat)
    jltype = typeof(val)
    type_id = tile_type_for_julia!(ctx, jltype)
    bytes = constant_to_bytes(val, jltype)
    v = encode_ConstantOp!(ctx.cb, type_id, bytes)
    CGVal(v, type_id, Tile{jltype, Tuple{}}, nothing, Some(val), nothing)
end

function emit_value!(ctx::CGCtx, node::QuoteNode)
    emit_value!(ctx, node.value)
end

# A literal operand: the object it holds.
emit_value!(ctx::CGCtx, l::Literal) = emit_value!(ctx, l.value)

# A `Core.tuple` call: its components and, where all are known, its constant.
function emit_tuple!(ctx::CGCtx, component_refs::Vector{Any})
    component_types = Type[]
    component_constants = Any[]
    for ref in component_refs
        tv = emit_value!(ctx, ref)
        tv === nothing && return nothing
        push!(component_types, tv.jltype)
        push!(component_constants, tv.constant === nothing ? nothing : something(tv.constant))
    end
    return tuple_value(Tuple{component_types...}, component_refs, component_constants)
end

# The value of a binding that is constant, or `nothing`.
global_constant(ref::GlobalRef) =
    isdefined(ref.mod, ref.name) && isconst(ref.mod, ref.name) ? Some(getglobal(ref.mod, ref.name)) :
    nothing

function emit_value!(ctx::CGCtx, ref::GlobalRef)
    val = @something(global_constant(ref),
                     throw(IRError("non-`const` global $ref is not supported in kernel IR " *
                                   "(kernels cannot dynamically read mutable host globals)")))
    T = typeof(val)
    if !is_ghost_type(T)
        type_id = tile_type_for_julia!(ctx, T; throw_error=false)
        if type_id !== nothing
            bytes = constant_to_bytes(val, T)
            v = encode_ConstantOp!(ctx.cb, type_id, bytes)
            return CGVal(v, type_id, boundary_jltype(T), nothing, Some(val), nothing)
        end
    end
    ghost_value(T, val)
end

emit_value!(ctx::CGCtx, ::Nothing) = ghost_value(Nothing, nothing)

# A value already emitted (a component of a tuple a subprogram receives)
emit_value!(ctx::CGCtx, tv::CGVal) = tv

"""
    get_constant(ctx, ref) -> Union{Some, Nothing}

Get the compile-time constant from an IR reference or direct value.
Returns `Some(value)` on success (even if the value is `nothing`),
or `nothing` when the constant cannot be extracted.

Use `@something get_constant(ctx, ref) throw(...)` to require a constant
and unwrap in one step.
"""
function get_constant(ctx::CGCtx, @nospecialize(ref))
    ref isa Literal && return R.known_constant(ctx.ir, ref)
    # Direct values (not IR references) - return as-is
    (ref isa IRValue || ref isa GlobalRef) || return Some(ref)
    # IR references - extract constant through emit_value!
    tv = emit_value!(ctx, ref)
    tv === nothing && return nothing
    if tv.constant !== nothing
        return tv.constant  # already a Some
    end
    # Any ghost singleton can be reconstructed from its type
    T = CC.widenconst(tv.jltype)
    is_ghost_type(T) && isdefined(T, :instance) && return Some(T.instance)
    return nothing
end

# Tile constructors fold to opaque handle constants. Empty tiles are compiler
# ghosts; a constant nonempty handle cannot name a Tile IR value.
function emit_value!(ctx::CGCtx, val::Tile)
    T = typeof(val)
    is_empty_tile_type(T) && return ghost_value(T, val)
    throw(IRError("constant tile handle without a Tile IR value: $T"))
end

# Symbols are compile-time only values
emit_value!(ctx::CGCtx, val::Symbol) = ghost_value(Symbol, val)

# Modules are compile-time only values (e.g. literal `cuTile.Intrinsics` left
# in IR by an unfolded `Base.getglobal(::Module, ::Symbol)` call).
emit_value!(ctx::CGCtx, val::Module) = ghost_value(Module, val)

# Tuples populate .tuple with elements so emit_value! can recurse uniformly
function emit_value!(ctx::CGCtx, val::Tuple)
    elements = collect(Any, val)
    tuple_value(typeof(val), elements, elements)
end

# Types are compile-time only values
emit_value!(ctx::CGCtx, @nospecialize(val::Type)) = ghost_value(Type{val}, val)

# An absent input (dead-code branches, unexported loop slots) of type `T`: a zero
function emit_undef!(ctx::CGCtx, @nospecialize(T))
    T = CC.widenconst(T)
    (is_ghost_type(T) || is_empty_tile_type(T)) && return ghost_value(T)
    type_id = tile_type_for_julia!(ctx, T)
    elem_type = T <: Tile ? eltype(T) : T
    # `invokelatest`: `zero` for extension scalar types is defined after the
    # world codegen runs in (see `lookup_dtype!`).
    bytes = constant_to_bytes(Base.invokelatest(zero, elem_type), elem_type)
    v = encode_ConstantOp!(ctx.cb, type_id, bytes)
    CGVal(v, type_id, T)
end

# Enum values: treat as compile-time integer constants (not emitted to Tile IR)
function emit_value!(ctx::CGCtx, val::Enum)
    ghost_value(typeof(val), val)
end

# Literal ranges are structural language values, not Tile IR values. Keep them
# available for `getfield` extraction so view helpers can lower their scalar
# endpoints without attempting to encode a range aggregate.
emit_value!(ctx::CGCtx, val::AbstractUnitRange) = ghost_value(typeof(val), val)

# Fallback for other types (constants embedded in IR)
function emit_value!(ctx::CGCtx, @nospecialize(val))
    T = typeof(val)
    is_ghost_type(T) && return ghost_value(T, val)
    throw(IRError("Unsupported value type in Tile IR codegen: $T"))
end


## constants

function emit_constant!(ctx::CGCtx, @nospecialize(value), @nospecialize(result_type))
    result_type_unwrapped = CC.widenconst(result_type)

    # Ghost types and empty tiles have no runtime representation
    if is_ghost_type(result_type_unwrapped) || is_empty_tile_type(result_type_unwrapped)
        return ghost_value(result_type_unwrapped)
    end

    # Extract element type: after scalar_elim, result_type may be Tile{T, Tuple{}}
    elem_type = result_type_unwrapped <: Tile ? eltype(result_type_unwrapped) :
                                                result_type_unwrapped

    # Skip non-primitive types
    elem_type <: Number || return nothing

    type_id = tile_type_for_julia!(ctx, result_type_unwrapped)
    bytes = constant_to_bytes(value, elem_type)
    v = encode_ConstantOp!(ctx.cb, type_id, bytes)

    CGVal(v, type_id, result_type_unwrapped)
end

function constant_to_bytes(@nospecialize(value), @nospecialize(T::Type))
    if T === Bool
        return UInt8[value ? 0xff : 0x00]
    elseif T <: Integer
        return collect(reinterpret(UInt8, [value % T]))
    elseif T === TFloat32
        # TF32: 19 bits packed into 3 little-endian bytes.
        bits = float_to_bits(Float64(value), TFloat32)
        return UInt8[bits & 0xff, (bits >> 8) & 0xff, (bits >> 16) & 0xff]
    elseif T <: AbstractFloat
        return collect(reinterpret(UInt8, [T(value)]))
    else
        throw(IRError("Cannot convert $T to constant bytes"))
    end
end

"""
    dense_constants_to_bytes(values, T) -> Vector{UInt8}

Serialize a non-splat `DenseElementsAttr`. Boolean elements are packed LSB
first; other elements are concatenated in order.
"""
function dense_constants_to_bytes(values, @nospecialize(T::Type))
    if T === Bool
        bytes = zeros(UInt8, cld(length(values), 8))
        for (i, v) in enumerate(values)
            v && (bytes[(i - 1) >> 3 + 1] |= 0x01 << ((i - 1) & 7))
        end
        return bytes
    end
    bytes = UInt8[]
    for v in values
        append!(bytes, constant_to_bytes(v, T))
    end
    return bytes
end
