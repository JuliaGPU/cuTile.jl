# kernel and argument handling

"""
    emit_kernel!(writer, func_buf, sci, rettype; name, sm_arch, hints=EntryHints(), const_argtypes=nothing,
                 debuginfo=true, tilelibs=Tilelib[])

Compile a StructuredIRCode to Tile IR bytecode. With `debuginfo=false`, no
source locations are recorded. The tile libraries of the emitted foreign calls
are added to `tilelibs`.

When `const_argtypes` is provided, arguments with `CC.Const` entries are treated
as compile-time constants: no kernel parameter is generated and a ConstantOp is
emitted instead. The `const_argtypes` vector is 1-indexed matching `sci.argtypes`
(index 1 = function itself, user args from index 2).
"""
Base.@nospecializeinfer function emit_kernel!(writer::BytecodeWriter, func_buf::Vector{UInt8},
                                              sci::StructuredIRCode, rettype::Type;
                                              name::String,
                                              sm_arch::VersionNumber,
                                              hints::EntryHints = EntryHints(),
                                              cache::CacheView,
                                              @nospecialize(const_argtypes::Union{Vector{Any}, Nothing} = nothing),
                                              @nospecialize(alias_groups::AliasGroups = ()),
                                              debuginfo::Bool = true,
                                              tilelibs::Vector{Tilelib} = Tilelib[])
    tt = writer.type_table
    cb = CodeBuilder(writer.string_table, writer.constant_table, tt)

    debug_emitter = debuginfo ? DebugInfoEmitter(writer.debug_attr_table) : nothing

    ctx = CGCtx(; cb, sci, sm_arch, cache, debug_emitter, linkage_name=name, tilelibs)

    # Determine which argument positions are const-seeded
    # const_argtypes is 1-indexed: [f, arg2, arg3, ...]
    # sci.argtypes is also 1-indexed: [f_type, arg2_type, arg3_type, ...]
    is_const_arg(i) = const_argtypes !== nothing && i <= length(const_argtypes) &&
                      const_argtypes[i] isa CC.Const

    # Validate non-ghost, non-const argument types are concrete
    for (i, argtype) in enumerate(sci.argtypes)
        argtype_unwrapped = CC.widenconst(argtype)
        is_empty_tile_type(argtype_unwrapped) &&
            throw(IRError("kernel argument $i has no Tile IR representation (inferred `$argtype_unwrapped`)"))
        is_ghost_type(argtype_unwrapped) && continue
        is_const_arg(i) && continue
        require_concrete_type(argtype, "kernel argument $i")
    end

    # Build parameter list, handling ghost types, const args, and struct
    # destructuring. The implicit `KernelState` slot lives at the trailing
    # codegen arg_idx (`length(sci.argtypes) + 1`) — one past the last Julia
    # arg — and is destructured *after* the user args so its flat params
    # occupy the trailing slots in the bytecode kernel signature.
    param_types = TypeId[]
    param_mapping = Tuple{Int, Vector{Int}}[]

    for (i, argtype) in enumerate(sci.argtypes)
        argtype_unwrapped = CC.widenconst(argtype)
        if is_ghost_type(argtype_unwrapped)
            # No kernel parameter, but register a ghost CGVal so codegen
            # can resolve the value (e.g. get_constant on function singletons)
            tv = ghost_value(argtype_unwrapped,
                             Base.issingletontype(argtype_unwrapped) ?
                                 argtype_unwrapped.instance : nothing)
            ctx[Argument(i)] = tv
            continue
        elseif is_const_arg(i)
            continue  # const arg: no kernel parameter
        elseif isprimitivetype(argtype_unwrapped)
            push!(param_types, tile_type_for_julia!(ctx, argtype_unwrapped))
            push!(param_mapping, (i, Int[]))
        else
            flatten_struct_params!(ctx, param_types, param_mapping, i, argtype_unwrapped, Int[])
            ctx.arg_types[i] = argtype_unwrapped
        end
    end

    state_arg_idx = length(sci.argtypes) + 1
    ctx.arg_types[state_arg_idx] = KernelState
    flatten_struct_params!(ctx, param_types, param_mapping,
                           state_arg_idx, KernelState, Int[])

    # Return types
    result_types = TypeId[]
    return_type_ok = true
    if rettype !== Nothing && rettype !== Union{}
        # Emit the body before diagnosing an unsupported return so a more
        # specific intrinsic error can surface first.
        result_type = tile_type_for_julia!(ctx, rettype; throw_error=false)
        if result_type === nothing
            return_type_ok = false
        else
            push!(result_types, result_type)
        end
    end

    # Create entry hints if provided
    entry_hints = encode_entry_hints(writer, sm_arch, hints)

    func_debug_attr = debug_emitter === nothing ? DebugAttrId(0) :
                      make_func_debug_attr(debug_emitter, sci; linkage_name=name)

    # Create function
    cb = add_function!(writer, func_buf, name, param_types, result_types;
                       is_entry=true, entry_hints, func_debug_attr)
    ctx.cb = cb

    # Set function-level debug attr as default so setup operations
    # (tensor views, constants, etc.) get the kernel's source location
    cb.cur_debug_attr = func_debug_attr

    # Set up argument values
    arg_values = make_block_args!(cb, length(param_types))

    # Run the pass pipeline (normalize, optimize, token ordering, DCE).
    # Returns the dataflow results consumed at consumer codegen sites.
    ctx.divby_info, ctx.bounds_info = run_passes!(sci; alias_groups, const_argtypes,
                                                         world=ctx.cache.world)

    # Wrap each TileArray-derived flat kernel-arg `Value` with the
    # `AssumeOp` chain its `ArraySpec` justifies, *before* any consumer
    # reads it. This puts the spec.alignment proof on the base pointer
    # at kernel entry — gather/scatter offset chains downstream
    # inherit it, which is what tileiras's vectorizer needs to lower
    # to `STG.E.128` / `LDG.E.128` (the post-offset operand alone gives
    # only the lane-stride alignment, not the base alignment).
    apply_arg_assume_predicates!(ctx, arg_values, param_mapping, param_types, sci)

    # Build arg_flat_values map. User args and the trailing KernelState
    # pieces land here — they go through the same `param_mapping`-keyed path.
    # `kernel_state()` resolves to a lazy arg_ref into this map.
    field_values = Dict{Tuple{Int, Vector{Int}}, Vector{Value}}()
    for (param_idx, val) in enumerate(arg_values)
        key = param_mapping[param_idx]
        if !haskey(field_values, key)
            field_values[key] = Value[]
        end
        push!(field_values[key], val)
    end

    # Store in context and set up slot/argument mappings
    for (key, values) in field_values
        arg_idx, path = key
        ctx.arg_flat_values[key] = values

        if isempty(path) && !is_destructured_arg(ctx, arg_idx)
            # Regular (non-destructured) argument - create concrete CGVal
            if length(values) != 1
                throw(IRError("Expected exactly one value for argument $arg_idx, got $(length(values))"))
            end
            val = values[1]
            argtype = CC.widenconst(sci.argtypes[arg_idx])
            type_id = tile_type_for_julia!(ctx, argtype)
            # Promote scalar kernel args to 0D tile jltype at the boundary.
            # sci.argtypes retains the Julia signature (Int32), but the IR
            # body is uniformly tile-typed after scalar_elim_pass!.
            jltype = boundary_jltype(argtype)
            tv = CGVal(val, type_id, jltype)
            ctx[Argument(arg_idx)] = tv
        end
    end

    # Emit ConstantOps for const-seeded arguments (no kernel parameter)
    if const_argtypes !== nothing
        for (i, cat) in enumerate(const_argtypes)
            cat isa CC.Const || continue
            i > length(sci.argtypes) && continue
            val = cat.val
            T = typeof(val)
            type_id = tile_type_for_julia!(ctx, T; throw_error=false)
            if type_id !== nothing
                # Primitive: emit ConstantOp (jltype promoted to 0D tile)
                bytes = constant_to_bytes(val, T)
                v = encode_ConstantOp!(ctx.cb, type_id, bytes)
                tv = CGVal(v, type_id, Tile{T, Tuple{}}, nothing, Some(val), nothing)
            else
                # Non-primitive (tuple etc.): ghost with constant
                tv = ghost_value(T, val)
            end
            ctx[Argument(i)] = tv
        end
    end

    # For destructured args, create lazy CGVals that track the argument index
    for (arg_idx, argtype) in enumerate(ctx.arg_types)
        argtype === nothing && continue
        tv = arg_ref_value(arg_idx, Int[], argtype)
        ctx[Argument(arg_idx)] = tv
    end

    # Cache the token bytecode type for codegen
    ctx.token_type = Token(tt)

    # Emit the structured IR (uses original Julia SSA indices everywhere)
    emit_block!(ctx, ctx.sci.entry)

    if !return_type_ok && isempty(ctx.errors)
        record_error!(ctx, "kernel return has no Tile IR representation (inferred `$(CC.widenconst(rettype))`)")
    end

    # Cover the function-definition line (Julia's codegen does this at the
    # prologue; the per-statement coverage effects only cover body lines).
    record_definition_coverage!(ctx)

    # Raise any deferred diagnostics accumulated during emission before we
    # commit a (necessarily incomplete) function body.
    report_errors!(ctx)

    finalize_function!(func_buf, cb, writer.debug_info)
end

"""
    apply_arg_assume_predicates!(ctx, arg_values, param_mapping, param_types, sci)

Wrap each `TileArray`-derived flat kernel-arg `Value` in `arg_values`
with the `AssumeOp` chain its `ArraySpec` implies. Mutates `arg_values`
in place. The slot path (`[1]` is `ptr`, `[2, i]` is `sizes[i]`,
`[3, i]` is `strides[i]`) maps to a chain via `arg_chain` (analysis/
assume.jl). Slots of a `TileArray` nested in a tuple or struct argument
are wrapped too, using the path relative to that array.

After wrapping, the `wrapped` `Value` is recorded as a fixed point in
`ctx.assume_wrapped`: a consumer-side `wrap_for(ctx, wrapped, ...)`
hits the cache and returns `wrapped` unchanged, so a kernel-arg ptr
consumed by both an MTV and a gather is wrapped *exactly once* across
the kernel. The entry block is recorded as the wrap's scope, which
encloses every region.
"""
function apply_arg_assume_predicates!(ctx::CGCtx, arg_values::Vector{Value},
                                       param_mapping::Vector{Tuple{Int, Vector{Int}}},
                                       param_types::Vector{TypeId},
                                       sci::StructuredIRCode)
    for param_idx in eachindex(arg_values)
        arg_idx, path = param_mapping[param_idx]
        # Trailing `KernelState` arg has no Julia argtype entry.
        arg_idx > length(sci.argtypes) && continue
        # Descend through tuple and struct fields to the TileArray that owns
        # this slot, so arrays passed inside a tuple are wrapped at entry
        # like top-level ones.
        argT = CC.widenconst(sci.argtypes[arg_idx])
        depth = 0
        while !(argT <: TileArray) && depth < length(path)
            depth += 1
            argT = fieldtype(argT, path[depth])
        end
        argT <: TileArray || continue
        chain = arg_chain(argT, path[depth+1:end])
        isempty(chain) && continue
        original = arg_values[param_idx]
        wrapped = original
        for p in chain
            wrapped = encode_AssumeOp!(ctx.cb, param_types[param_idx], wrapped, p)
        end
        arg_values[param_idx] = wrapped
        # Mark the wrapped `Value` as a fixed point so subsequent
        # consumer wraps don't re-emit the same predicates.
        ctx.assume_wrapped[wrapped] = (wrapped, sci.entry)
    end
end

"""
    flatten_struct_params!(ctx, param_types, param_mapping, arg_idx, T, path)

Recursively flatten a struct type into kernel parameters.
"""
function flatten_struct_params!(ctx, param_types, param_mapping, arg_idx, @nospecialize(T), path::Vector{Int})
    for fi in 1:fieldcount(T)
        ftype = fieldtype(T, fi)
        field_path = [path..., fi]
        if is_ghost_type(ftype)
            continue
        elseif isprimitivetype(ftype)
            # the launch passes every field, so none can be left out
            push!(param_types, tile_type_for_julia!(ctx, ftype))
            push!(param_mapping, (arg_idx, field_path))
        else
            flatten_struct_params!(ctx, param_types, param_mapping, arg_idx, ftype, field_path)
        end
    end
end

# getfield for destructured arguments (lazy chain extension)
function emit_getfield!(ctx::CGCtx, args, @nospecialize(result_type))
    length(args) >= 2 || return nothing

    # special case: multi-valued loops rely on getfield to extract values
    tv = emit_loop_getfield!(ctx, args)
    tv !== nothing && return tv

    obj_arg = args[1]
    field_arg = args[2]

    field = @something get_constant(ctx, field_arg) return nothing

    obj_tv = emit_value!(ctx, obj_arg)

    # Tuple indexing: extract component by integer index
    if obj_tv !== nothing && obj_tv.tuple !== nothing && field isa Integer
        return emit_value!(ctx, obj_tv.tuple[field])
    end

    # Immutable compile-time aggregates such as literal UnitRanges are ghost
    # values, but their scalar fields can still participate in kernel code.
    # Materialize the selected field rather than attempting to lower the
    # aggregate itself as a Tile IR value.
    if obj_tv !== nothing && obj_tv.constant !== nothing
        obj = something(obj_tv.constant)
        index = field isa Symbol ? Base.fieldindex(typeof(obj), field) : field
        index isa Integer && return emit_value!(ctx, getfield(obj, index))
    end

    # If obj is a lazy arg_ref, extend the chain
    if obj_tv !== nothing && is_arg_ref(obj_tv)
        arg_idx, chain = obj_tv.arg_ref

        # Convert field to integer index
        idx = if field isa Symbol
            obj_type = CC.widenconst(obj_tv.jltype)
            Base.fieldindex(obj_type, field)
        elseif field isa Integer
            Int(field)
        else
            nothing
        end
        idx === nothing && return nothing

        return resolve_arg_ref(ctx, arg_idx, chain, idx, CC.widenconst(result_type))
    end

    nothing
end

# getindex for tuple field access (lazy chain extension)
function emit_getindex!(ctx::CGCtx, args, @nospecialize(result_type))
    length(args) >= 2 || return nothing

    obj_arg = args[1]
    index_arg = args[2]

    index = @something get_constant(ctx, index_arg) return nothing
    index isa Integer || return nothing

    # Try to get the object as a CGVal
    obj_tv = emit_value!(ctx, obj_arg)
    obj_tv === nothing && return nothing

    # If obj is a lazy arg_ref, extend the chain with the index
    if is_arg_ref(obj_tv)
        arg_idx, chain = obj_tv.arg_ref
        return resolve_arg_ref(ctx, arg_idx, chain, Int(index), CC.widenconst(result_type))
    end

    # Not an arg_ref - not handled here
    nothing
end


#=============================================================================
 Subprogram compilation
=============================================================================#

# Tile IR allows only operations without memory effects in the body of a
# `reduce` or `scan`, so its verifier rejects an assertion (which is also what a
# throw lowers to), a print or a memory access in a combiner. Describe such a
# statement for the diagnostic, or return `nothing`.
function region_side_effect(sci::StructuredIRCode, block::Block, @nospecialize(stmt))
    stmt isa ThrowNode && return "a throw ($(stmt.message))"
    call = resolve_call(block, stmt)
    call === nothing && return nothing
    func, args = call
    if func === Intrinsics.assert
        # Codegen drops an assertion that holds trivially.
        IRStructurizer.const_value(sci, args[1]) === Some(true) && return nothing
        message = IRStructurizer.const_value(sci, args[2])
        return message === nothing ? "an assertion" : "an assertion ($(repr(something(message))))"
    elseif func === Intrinsics.print_tko
        return "printing"
    elseif classify_memory_op(func) !== MEM_NONE
        return "`$func`"
    end
    return nothing
end

"""
    check_region_body!(ctx, sci, op) -> Bool

Record a diagnostic for every statement of the subprogram `sci` that Tile IR
does not allow in the body of the region operation `op` (`"reduction"` or
`"scan"`), with the stack of the statement compiling the subprogram as its outer
frames. Returns whether there were any.
"""
function check_region_body!(ctx::CGCtx, sci::StructuredIRCode, op::String)
    outer = source_location(ctx.sci, ctx.current_ssa_idx)
    found = false
    for block in eachblock(sci), inst in instructions(block)
        stmt = inst[:stmt]
        if stmt isa Union{ForOp, WhileOp, LoopOp}
            # The verifier also rejects a loop with a pure body: its
            # `continue` and `break` terminators don't implement the
            # memory-effect interface, so it can't prove the loop effect-free.
            msg = "a loop is not supported in the combiner of a $op: Tile IR " *
                  "does not allow loops there"
        else
            what = region_side_effect(sci, block, stmt)
            what === nothing && continue
            msg = "$what is not supported in the combiner of a $op: Tile IR allows " *
                  "only operations without side effects there"
        end
        push!(ctx.errors, CodegenError(msg, [outer; source_location(sci, inst.ssa_idx)]))
        found = true
    end
    return found
end

"""
    emit_subprogram!(ctx, func, arg_types, block_args, block_type_ids; op, fpmode) -> Vector{Value}

Compile a Julia function into the current region body. Resolves `func` via the cuTile
pipeline (inference → StructuredIRCode → passes), creates a sub-context,
maps `block_args` to the function's positional arguments, emits the body, and returns
the yielded result values.

- `func`: the Julia function to compile (e.g., `+`, `max`, a lambda)
- `arg_types`: Julia types for each block arg (e.g., `[Tile{Float32, Tuple{}}]` repeated)
- `block_args`: IR `Value`s from the enclosing region (e.g., `[acc, elem]`)
- `block_type_ids`: `TypeId`s corresponding to each block arg
- `op`: the region operation the function is the body of (`"reduction"` or
  `"scan"`), for diagnostics
- `fpmode`: the `FPMode` of the operation the function is compiled for, which
  the function's own `@fpmode` scopes refine

A `YieldOp` is emitted with the return value(s).
"""
function emit_subprogram!(ctx::CGCtx, func, arg_types::Vector,
                          block_args::Vector{Value}, block_type_ids::Vector{TypeId};
                          op::String, fpmode::FPMode)
    F = typeof(func)
    if !is_ghost_type(F)
        throw(IRError("emit_subprogram!: function argument $(F) (sizeof=$(sizeof(F))) is not " *
                      "a zero-size type. All non-tile arguments must be zero-size."))
    end

    # 1. Resolve method instance
    argtuple = Tuple{arg_types...}
    world = ctx.cache.world
    mi = lookup_method_instance(func, argtuple; world)

    # 2. Compile through cuTile pipeline (cached)
    if !haskey(ctx.cache, mi)
        error("Expected $func($(join(arg_types, ", "))) to be cached already by inference.")
    end
    ir, rettype = emit_julia(ctx.cache, mi)

    # 2b. Structurize the subprogram. Diagnostics (an invalid `@fpmode`
    # setting) join the kernel's, and the statement compiling the subprogram is
    # poisoned without a diagnostic of its own.
    sci, _, _ = try
        emit_structured(merge_returns!(ir), rettype; fpmode)
    catch e
        e isa CodegenErrors || rethrow()
        append!(ctx.errors, e.errors)
        ctx.touched_poison = true
        throw(IRError("subprogram failed to compile"))
    end

    # 2c. Run the pass pipeline on subprogram IR
    sub_divby, sub_bounds = run_passes!(sci; world, region_body=true)
    if check_region_body!(ctx, sci, op)
        ctx.touched_poison = true
        throw(IRError("subprogram failed to compile"))
    end
    # `arg_types` has an accumulator and an element of the same type per operand.
    elem_types = arg_types[1:2:end]
    returns_type(R, T) = boundary_jltype(R) <: boundary_jltype(T)
    if length(elem_types) == 1
        expected = only(elem_types)
        matches = returns_type(rettype, expected)
    else
        expected = Tuple{elem_types...}
        matches = rettype isa DataType && rettype <: NTuple{length(elem_types), Any} &&
                  all(splat(returns_type), zip(rettype.parameters, elem_types))
    end
    matches ||
        throw(IRError("the combiner of a $op returns $rettype where the " *
                      "elements are $expected: Tile IR requires these to match, so convert " *
                      "the elements beforehand, or the result of the combiner"))

    # 3. Create sub-context
    sub_ctx = CGCtx(; cb=ctx.cb, sci,
                      ctx.token_type,
                      ctx.type_cache, ctx.sm_arch,
                      ctx.cache, ctx.tilelibs)
    # Diagnostics in the body (e.g. an unsupported op inside a reduce/scan
    # combiner) belong to the kernel, also when emission aborts midway.
    sub_ctx.errors = ctx.errors
    sub_ctx.divby_info = sub_divby
    sub_ctx.bounds_info = sub_bounds

    # Inherit kernel-state flat values from the parent. Subprograms compile
    # inline as nested regions, so the parent's SSA `Value`s for the state
    # fields remain in scope; copying them into `sub_ctx.arg_flat_values` makes
    # `kernel_state()` resolve identically inside subprograms (e.g. reduce
    # combiners, broadcast bodies) as in the entry kernel. Each ctx uses its
    # own trailing arg_idx (`length(sci.argtypes) + 1`), so we re-key on the
    # way in.
    parent_state_idx = length(ctx.sci.argtypes) + 1
    sub_state_idx    = length(sci.argtypes) + 1
    sub_ctx.arg_types[sub_state_idx] = KernelState
    for (k, v) in ctx.arg_flat_values
        k[1] == parent_state_idx && (sub_ctx.arg_flat_values[(sub_state_idx, k[2])] = v)
    end

    # 4. Map arguments dynamically: ghost args get ghost_value, non-ghost args
    #    consume block_args sequentially.
    n_argtypes = length(sci.argtypes)
    block_idx = 1  # cursor into block_args

    # Helper to promote scalar arg types to 0D tile at the boundary.
    # sci.argtypes retains the Julia signature; the IR body is tile-typed.
    _arg_jltype(T) = boundary_jltype(CC.widenconst(T))

    if mi.def.isva
        # Varargs: fixed argtypes are 1:n_argtypes-1, last is the varargs tuple.
        # Map fixed args (ghost or non-ghost), then pack remaining block_args
        # into a tuple CGVal for the varargs argument.
        for i in 1:(n_argtypes - 1)
            argtype = sci.argtypes[i]
            if is_ghost_type(CC.widenconst(argtype))
                sub_ctx[Argument(i)] = ghost_value(argtype)
            else
                sub_ctx[Argument(i)] = CGVal(block_args[block_idx], block_type_ids[block_idx], _arg_jltype(arg_types[block_idx]))
                block_idx += 1
            end
        end
        # Pack remaining block_args into a virtual tuple for the varargs argument
        va_offset = n_argtypes + length(block_args)  # high indices to avoid collision
        tuple_components = Any[]
        for j in block_idx:length(block_args)
            sub_ctx[Argument(va_offset + j - block_idx + 1)] = CGVal(block_args[j], block_type_ids[j], _arg_jltype(arg_types[j]))
            push!(tuple_components, Argument(va_offset + j - block_idx + 1))
        end
        constants = Vector{Any}(fill(nothing, length(tuple_components)))
        sub_ctx[Argument(n_argtypes)] = tuple_value(sci.argtypes[end], tuple_components, constants)
    else
        for i in 1:n_argtypes
            argtype = sci.argtypes[i]
            if is_ghost_type(CC.widenconst(argtype))
                sub_ctx[Argument(i)] = ghost_value(argtype)
            else
                sub_ctx[Argument(i)] = CGVal(block_args[block_idx], block_type_ids[block_idx], _arg_jltype(arg_types[block_idx]))
                block_idx += 1
            end
        end
    end

    # 5. Emit body (skip terminator — we yield manually)
    emit_block!(sub_ctx, sci.entry; skip_terminator=true)

    # 6. Extract return value and yield
    ret = terminator(sci.entry)::ReturnNode
    tv = emit_value!(sub_ctx, ret.val)
    if tv.tuple !== nothing
        # Tuple return: resolve each component to a concrete Value
        results = Value[]
        for ref in tv.tuple
            component = emit_value!(sub_ctx, ref)
            component === nothing && throw(IRError("Cannot resolve tuple component in subprogram return"))
            push!(results, component.v::Value)
        end
    else
        results = tv.v isa Vector ? tv.v : [tv.v]
    end
    encode_YieldOp!(ctx.cb, results)
    return results
end
