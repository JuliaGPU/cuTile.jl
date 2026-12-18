# foreign calls (cuda_tile.preview.call)

"""
    Intrinsics.foreign_call(libs, symbol, params, Results, inputs...) -> Results

Call the function `symbol` of the tile libraries `libs`; lowers to
`cuda_tile.preview.call`. See [`foreign_call`](@ref cuTile.foreign_call) for
the arguments. Records `libs` as dependencies of the kernel, which `tileiras`
links. The token argument is appended by `token_order_pass!` and is not part of
the user-visible signature.
"""
@intrinsic foreign_call(libs, symbol, params, results, inputs...)
function tfunc(𝕃, ::typeof(Intrinsics.foreign_call), @nospecialize(libs),
               @nospecialize(symbol), @nospecialize(params), @nospecialize(results),
               @nospecialize(inputs...))
    R = instanceof_tfunc(results)
    R isa DataType && R <: Tuple || return nothing
    return R
end
# The callee may access any memory, including memory the kernel cannot see.
efunc(::typeof(Intrinsics.foreign_call), effects::CC.Effects) =
    CC.Effects(effects; consistent=CC.ALWAYS_FALSE, effect_free=CC.ALWAYS_FALSE,
               inaccessiblememonly=CC.ALWAYS_FALSE)
function emit_intrinsic!(ctx::CGCtx, ::typeof(Intrinsics.foreign_call), args)
    input_token = extract_token_arg!(ctx, args)

    libs = @something get_constant(ctx, args[1]) throw(IRError(
        "foreign_call: the tile libraries must be a compile-time constant"))
    libs isa Tilelib && (libs = (libs,))
    libs isa Tuple && !isempty(libs) && all(lib -> lib isa Tilelib, libs) ||
        throw(IRError("foreign_call: expected a Tilelib or a non-empty tuple of them, got $(repr(libs))"))

    symbol = @something get_constant(ctx, args[2]) throw(IRError(
        "foreign_call: the function name must be a compile-time constant"))
    symbol isa Union{Symbol, String} && !isempty(string(symbol)) ||
        throw(IRError("foreign_call: expected a non-empty Symbol or String as function name, got $(repr(symbol))"))

    params = @something get_constant(ctx, args[3]) throw(IRError(
        "foreign_call: the parameters must be a compile-time constant tuple"))
    params isa Tuple || throw(IRError("foreign_call: expected a tuple of parameters, got $(repr(params))"))
    for p in params
        valid = p isa Integer && !(p isa Bool) && typemin(Int64) <= p <= typemax(Int64) ||
                p isa String || p isa Type && try_lookup_dtype!(ctx.tt, p) !== nothing
        valid || throw(IRError("foreign_call: parameter $(repr(p)) is not a 64-bit " *
                               "integer, a string or an element type"))
    end

    Results = @something get_constant(ctx, args[4]) throw(IRError(
        "foreign_call: the result types must be a compile-time constant"))
    Results isa DataType && Results <: Tuple && isconcretetype(Results) ||
        throw(IRError("foreign_call: expected a concrete Tuple type of results, got $(repr(Results))"))
    result_types = TypeId[]
    for T in Results.parameters
        T isa Type && T <: Tile && !is_empty_tile_type(T) || throw(IRError(
            "foreign_call: result type $T is not a tile with a nonzero size" *
            (T isa Type && isprimitivetype(T) ? "; write a scalar result as `Tile{$T, Tuple{}}`" : "")))
        eltype(T) <: Ptr && throw(IRError(
            "foreign_call: result type $T holds pointers, which foreign calls do not support yet"))
        push!(result_types, tile_type_for_julia!(ctx, T))
    end
    push!(result_types, Token(ctx.tt))

    operands = Value[]
    for (i, arg) in enumerate(@view args[5:end])
        tv = emit_value!(ctx, arg)
        T = tv === nothing ? nothing : CC.widenconst(tv.jltype)
        T isa Type && T <: Tile && tv.v isa Value || throw(IRError(
            "foreign_call: input $i is not a tile or a scalar with a nonzero size" *
            (T === nothing ? "" : " (got $T)")))
        eltype(T) <: Ptr && throw(IRError(
            "foreign_call: input $i is a pointer, which foreign calls do not support yet"))
        push!(operands, tv.v)
    end
    push!(operands, input_token)

    values = encode_PreviewCallOp!(ctx.cb, result_types, operands, string(symbol), params)
    record_tilelibs!(ctx, libs)
    ctx.result_tokens[ctx.current_ssa_idx] = pop!(values)
    isempty(values) && return ghost_value(Results, ())
    return CGVal(values, Results)
end

# Add `libs` to the libraries the kernel links. A path names one library.
function record_tilelibs!(ctx::CGCtx, libs)
    for lib in libs
        i = findfirst(known -> known.path == lib.path, ctx.tilelibs)
        if i === nothing
            push!(ctx.tilelibs, lib)
        elseif ctx.tilelibs[i].version != lib.version
            throw(IRError("foreign_call: tile library $(lib.path) is used with versions " *
                          "$(repr(ctx.tilelibs[i].version)) and $(repr(lib.version))"))
        end
    end
end
