# SIMT functions (cuda_tile.preview.call of a generated tile library)

"""
    Intrinsics.simt_call(F, R, captures..., args...) -> Tile or Tuple of Tiles

Call the Julia callable of type `F`, rebuilt from the scalars `captures` (see
`simt_captures`), once per element of the tiles `args`, with results of type
`R`. Lowers to `cuda_tile.preview.call` of a tile library that codegen
generates from CUDA.jl's code for `F` (see `simt_library!`). See
[`simt`](@ref cuTile.simt).

The callee only computes its results from its arguments, so the call is pure,
and subject to CSE and DCE; it is not ordered with memory operations.
"""
@intrinsic simt_call(F, R, args...)
function tfunc(𝕃, ::typeof(Intrinsics.simt_call), @nospecialize(F_lat), @nospecialize(R_lat),
               @nospecialize(args...))
    F = instanceof_tfunc(F_lat)
    R = instanceof_tfunc(R_lat)
    F isa DataType && R isa DataType || return nothing
    ncaptures = try
        length(simt_captures(F))
    catch
        return nothing
    end
    # An invalid call doesn't return, so that codegen reaches it and reports why.
    argtypes = map(CC.widenconst, args[ncaptures+1:end])
    shape = simt_call_shape(argtypes)
    shape === nothing && return Union{}
    # on scalars only, the call returns scalars
    any(T -> T <: Tile, argtypes) || return R
    return simt_result_type(R, shape)
end

# The shape (a `Tuple` type) of the tiles that a SIMT call on arguments of types
# `argtypes` maps over: that of its tiles with dimensions, or `Tuple{}` when there
# are none. `nothing` if these differ.
function simt_call_shape(argtypes)
    shape = Tuple{}
    for T in argtypes
        T isa DataType && T <: Tile || continue
        S = T.parameters[2]
        S isa DataType && S <: Tuple || return nothing
        S === Tuple{} && continue
        shape === Tuple{} || shape === S || return nothing
        shape = S
    end
    return shape
end

simt_result_type(@nospecialize(R), @nospecialize(S)) =
    R <: Tuple ? Tuple{(Tile{T, S} for T in R.parameters)...} : Tile{R, S}

function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.simt_call), args)
    is_simt_preview_version(bytecode_version(ctx)) || throw(IRError(
        "simt: SIMT functions require Tile IR bytecode v$SIMT_PREVIEW_VERSION, " *
        "got v$(bytecode_version(ctx))"))
    F = @something get_constant(ctx, args[1]) throw(IRError(
        "simt: the function type must be a compile-time constant"))
    R = @something get_constant(ctx, args[2]) throw(IRError(
        "simt: the result type must be a compile-time constant"))
    captures = simt_captures(F)
    ncaptures = length(captures)
    nargs = length(args) - 2 - ncaptures
    nargs >= 1 || throw(IRError("simt: a SIMT function must be called with arguments"))

    # Every operand is a tile: a capture or a scalar argument is a 0-dimensional one.
    operands = Value[]
    eltypes = Type[]
    shapes = Tuple[]
    for (i, arg) in enumerate(@view args[3:end])
        tv = emit_value!(ctx, arg)
        what = i <= ncaptures ? "captured value $i" : "argument $(i - ncaptures)"
        T = tv === nothing ? nothing : CC.widenconst(tv.jltype)
        T isa Type && T <: Tile && tv.v isa Value || throw(IRError(
            "simt: $what is not a tile or a scalar" * (T === nothing ? "" : " (got $T)")))
        eltype(T) <: SIMTScalar || throw(IRError(
            "simt: $what has element type $(eltype(T)), which SIMT functions do not support"))
        shape = Tuple(T.parameters[2].parameters)
        push!(operands, eltype(T) === Bool ? simt_bool_operand!(ctx, tv.v, shape) : tv.v)
        push!(eltypes, eltype(T))
        push!(shapes, shape)
    end

    # The tiles with dimensions are mapped over, the others are shared.
    mapped = [!isempty(s) for s in shapes]
    shape = ()
    for (i, s) in enumerate(shapes)
        mapped[i] || continue
        isempty(shape) && (shape = s)
        s == shape || throw(IRError(
            "simt: the tile arguments must have the same shape; got $(shape) and $(s)"))
    end
    call = SIMTCall(F, R, Tuple(eltypes), Tuple(mapped), shape, ctx.sm_arch)
    lib = simt_library!(ctx.simt, call)
    record_tilelibs!(ctx, (lib.tilelib,))

    # Results are returned in destination operands, whose values are irrelevant.
    S = Tuple{shape...}
    abi_types = TypeId[]
    destinations = Value[]
    for T in simt_result_types(R)
        tile_type = tile_type_for_julia!(ctx, Tile{simt_abi_type(T), S})
        push!(abi_types, tile_type)
        destination = encode_ConstantOp!(ctx.cb, tile_type, constant_to_bytes(0, simt_abi_type(T)))
        push!(destinations, destination)
        push!(operands, destination)
    end
    # The call needs no ordering, but `tileiras` 13.5 generates much worse code for
    # a call without tokens (spilling in a GEMM epilogue, 1.6x slower), so it gets
    # a token that orders it after nothing.
    token_type = Token(ctx.tt)
    push!(operands, encode_MakeTokenOp!(ctx.cb, token_type))
    values = encode_PreviewCallOp!(ctx.cb, [abi_types; token_type], operands,
                                   lib.declaration, ())
    pop!(values)

    result_types = TypeId[]
    for (i, T) in enumerate(simt_result_types(R))
        push!(result_types, tile_type_for_julia!(ctx, Tile{T, S}))
        T === Bool || continue
        values[i] = encode_CmpIOp!(ctx.cb, result_types[i], values[i], destinations[i];
                                   predicate=ComparisonPredicate.NotEqual,
                                   signedness=Signedness.Unsigned)
    end
    RT = simt_result_type(R, S)
    R <: Tuple && return CGVal(values, RT)
    return CGVal(only(values), only(result_types), RT)
end

# `tileiras` 13.5 miscompiles `i1` fragments of which a thread handles more than one
# element: only the first element of every thread is passed correctly. Bools
# therefore cross the boundary as bytes, which Julia stores them as too.
simt_abi_type(@nospecialize(T)) = T === Bool ? UInt8 : T

function simt_bool_operand!(ctx::CGCtx, v::Value, shape::Tuple)
    byte_type = tile_type_for_julia!(ctx, Tile{UInt8, Tuple{shape...}})
    return encode_ExtIOp!(ctx.cb, byte_type, v; signedness=Signedness.Unsigned)
end

simt_result_types(@nospecialize(R)) = R <: Tuple ? collect(Type, R.parameters) : Type[R]
