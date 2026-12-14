# Structured IR Emission

"""
    emit_region!(ctx, r::Region; skip_terminator=false)

Emit bytecode for the operations of region `r`, then its terminator. Every value an
operation defines gets its `CGVal` in `ctx.values`.
"""
function emit_region!(ctx::CGCtx, r::Region; skip_terminator::Bool=false)
    ir = ctx.ir
    # Track the current region, the scope in which a cached assume wrapper
    # (`wrap_for`) may be reused. Restored on exit so a caller still in an
    # outer region sees its own context.
    prev_region = ctx.current_region
    ctx.current_region = r
    try
        for op in R.ops(ir, r)
            k = R.kind(ir, op)
            if R.isterminator(k)
                skip_terminator || emit_terminator!(ctx, op, k)
                continue
            end
            if ctx.debug_emitter !== nothing
                ln = isempty(ctx.linkage_name) ? nothing : ctx.linkage_name
                ctx.cb.cur_debug_attr = resolve_debug_attr!(ctx.debug_emitter, ctx, op;
                                                            linkage_name=ln)
            end
            # Per-operation diagnostic boundary: an `IRError` from anywhere in
            # this operation's emission is recorded (with its kernel-side stack)
            # and its results poisoned, so emission continues and one compile can
            # report every problem. See compiler/codegen/errors.jl.
            ctx.current_op = op
            ctx.touched_poison = false
            try
                emit_op!(ctx, op, k)
                # A successful operation that read a poisoned input still
                # yields a poison-derived value: taint it so failures further
                # down the dataflow chain are suppressed as cascades even when
                # intermediate operations emit fine.
                if ctx.touched_poison || reads_poison(ctx, op)
                    push!(ctx.poisoned, op)
                end
            catch e
                if !(e isa IRError)
                    # Anything else escaping emission is a compiler bug, not a
                    # kernel diagnostic: abort immediately (the context may be
                    # inconsistent), but point the report at the offending
                    # kernel operation and ask for an issue.
                    e isa Union{InternalCompilerError, InterruptException} && rethrow()
                    throw(InternalCompilerError(source_location(ctx, op),
                                                CapturedException(e, catch_backtrace())))
                end
                ctx.current_op = op
                # Suppress errors derived purely from an already-poisoned input;
                # keep only root causes. The static operand check backs up the
                # dynamic flag for emitters that throw before reading arguments.
                if !(ctx.touched_poison || reads_poison(ctx, op))
                    record_error!(ctx, e.msg)
                end
                push!(ctx.poisoned, op)
                for v in R.results(ir, op)
                    ctx[v] = poison_value(ctx)
                end
            end
        end
    finally
        ctx.current_region = prev_region
    end
end

function emit_op!(ctx::CGCtx, op::Op, k::R.Kind)
    if k == k"core.if"
        emit_if_op!(ctx, op)
    elseif k == k"scf.for"
        emit_for_op!(ctx, op)
    elseif k == k"scf.while"
        emit_while_op!(ctx, op)
    elseif k == k"core.loop"
        emit_loop_op!(ctx, op)
    else
        emit_statement!(ctx, op, k)
    end
end

# Keep a slot for each RegionIR result. Ghost results consume no Tile IR value.
function set_results!(ctx::CGCtx, op::Op, values::Vector{Value}, poisoned::Bool)
    i = 0
    for v in R.results(ctx.ir, op)
        T = R.type(ctx.ir, v)
        if is_empty_tile_type(T)
            ctx[v] = ghost_value(T)
        else
            i += 1
            ctx[v] = CGVal(values[i], tile_type_for_julia!(ctx, T; throw_error=false), T)
        end
    end
    poisoned && push!(ctx.poisoned, op)
    return
end

representable(Ts) = (T for T in Ts if !is_empty_tile_type(T))

#=============================================================================
 if
=============================================================================#

function emit_if_op!(ctx::CGCtx, op::Op)
    ir = ctx.ir
    cb = ctx.cb
    then_region, else_region = R.region(ir, op, :then), R.region(ir, op, :else)

    cond_tv = emit_value!(ctx, R.operand(ir, op, :cond))
    cond_tv === nothing && throw(IRError("Cannot resolve condition for IfOp"))
    isempty(tile_shape(cond_tv)) || throw(IRError(
        "Cannot branch on a per-element condition (a Bool tile of size " *
        "$(Tuple(ColMajorShape(tile_shape(cond_tv)).dims))); a branch in a function lifted over " *
        "a tile must be free of loops and side effects in both arms, or throw in one"))

    # If inference left a result type unrepresentable, use a poison type
    # and keep emitting the arms. An error inside an arm (such as a dynamic
    # tile shape) can explain the bad result type. In that case suppress
    # the derived diagnostic and any further errors from its consumers.
    carry_mark = length(ctx.errors)
    result_types, result_poisoned = collect_result_types!(
        ctx, representable(R.type(ir, v) for v in R.results(ir, op));
        context="`if`/`else` result")
    carry_errors = carry_mark+1:length(ctx.errors)

    then_body = _ -> emit_region!(ctx, then_region)
    else_body = _ -> emit_region!(ctx, else_region)
    results = encode_IfOp!(then_body, else_body, cb, result_types, cond_tv.v)
    prune_derived_errors!(ctx, carry_errors)
    set_results!(ctx, op, results, result_poisoned)
end

#=============================================================================
 for
=============================================================================#

function emit_for_op!(ctx::CGCtx, op::Op)
    ir = ctx.ir
    cb = ctx.cb
    body = R.region(ir, op, :body)
    # `R.exclusive_loops!` must already have converted the upper bound.
    R.attributes(ir, op).inclusive &&
        throw(IRError("internal: a counted loop with an inclusive bound reached codegen"))
    lower_tv = emit_value!(ctx, R.operand(ir, op, :lower))
    upper_tv = emit_value!(ctx, R.operand(ir, op, :upper))
    step_tv = emit_value!(ctx, R.operand(ir, op, :step))
    (lower_tv === nothing || upper_tv === nothing || step_tv === nothing) &&
        throw(IRError("Cannot resolve ForOp bounds"))
    for tv in (lower_tv, upper_tv, step_tv)
        isempty(tile_shape(tv)) || throw(IRError(
            "Cannot loop over per-element bounds (a tile of size " *
            "$(Tuple(ColMajorShape(tile_shape(tv)).dims))); a loop in a function lifted over " *
            "a tile cannot depend on the element's value"))
    end
    eltype(CC.widenconst(lower_tv.jltype)) === eltype(CC.widenconst(upper_tv.jltype)) === eltype(CC.widenconst(step_tv.jltype)) ||
        throw(IRError("ForOp bounds must all have the same element type"))
    iv_jl_type = lower_tv.jltype
    eltype(CC.widenconst(iv_jl_type)) <: Signed ||
        throw(IRError("internal: a counted loop with an unsigned counter reached codegen"))
    iv_type = tile_type_for_julia!(ctx, iv_jl_type)

    init_values = Value[]
    for (o, a) in zip(R.operands(ir, op, :init), R.arguments(ir, body)[2:end])
        tv = emit_input!(ctx, o, a)
        (tv === nothing || tv.v === nothing) && throw(IRError("Cannot resolve ForOp init value"))
        push!(init_values, tv.v)
    end

    # Keep emitting after an invalid carry type to find errors in the body.
    iv_arg, carries... = R.arguments(ir, body)
    carry_mark = length(ctx.errors)
    result_types, result_poisoned =
        collect_result_types!(ctx, (R.type(ir, a) for a in carries); context="loop carry")
    carry_errors = carry_mark+1:length(ctx.errors)

    body_builder = function(block_args)
        # Tile IR block args layout: [iv, carries...]
        ctx[iv_arg] = CGVal(block_args[1], iv_type, iv_jl_type)
        for (i, a) in enumerate(carries)
            ctx[a] = CGVal(block_args[i + 1], result_types[i], R.type(ir, a))
        end
        emit_region!(ctx, body)
    end
    results = encode_ForOp!(body_builder, cb, result_types, iv_type,
                            lower_tv.v, upper_tv.v, step_tv.v, init_values)
    prune_derived_errors!(ctx, carry_errors)
    set_results!(ctx, op, results, result_poisoned)
end

#=============================================================================
 loop
=============================================================================#

# A break can return different values from the loop carries. Compute both
# sets of types and flag any that Tile IR cannot represent.
function loop_types!(ctx::CGCtx, op::Op, carries)
    carry_jl = [R.type(ctx.ir, a) for a in carries]
    result_jl = [R.type(ctx.ir, v) for v in R.results(ctx.ir, op)]
    carry_types, carry_poisoned = collect_result_types!(ctx, carry_jl; context="loop carry")
    result_jl == carry_jl && return carry_types, carry_types, carry_poisoned
    result_types, result_poisoned = collect_result_types!(ctx, result_jl; context="loop result")
    return carry_types, result_types, carry_poisoned || result_poisoned
end

function emit_loop_op!(ctx::CGCtx, op::Op)
    ir = ctx.ir
    cb = ctx.cb
    body = R.region(ir, op, :body)

    init_values = Value[]
    for (o, a) in zip(R.operands(ir, op, :init), R.arguments(ir, body))
        tv = emit_input!(ctx, o, a)
        (tv === nothing || tv.v === nothing) && throw(IRError("Cannot resolve LoopOp init value"))
        push!(init_values, tv.v)
    end

    carries = R.arguments(ir, body)
    carry_mark = length(ctx.errors)
    carry_types, result_types, result_poisoned = loop_types!(ctx, op, carries)
    carry_errors = carry_mark+1:length(ctx.errors)

    body_builder = function(block_args)
        for (i, a) in enumerate(carries)
            ctx[a] = CGVal(block_args[i], carry_types[i], R.type(ir, a))
        end
        emit_region!(ctx, body)
    end
    results = encode_LoopOp!(body_builder, cb, result_types, init_values, carry_types)
    prune_derived_errors!(ctx, carry_errors)
    set_results!(ctx, op, results, result_poisoned)
end

#=============================================================================
 while — emitted as a loop

 MLIR structure: before { stmts; condition(cond) args } do { stmts; yield vals }
 Emitted as: loop { before_stmts; if(cond) { yield } else { break args }; after_stmts; continue }
 This structure keeps the "after" statements at the loop body's level, avoiding
 nested region issues when "after" contains loops.
=============================================================================#

function emit_while_op!(ctx::CGCtx, op::Op)
    ir = ctx.ir
    cb = ctx.cb
    before, after = R.region(ir, op, :before), R.region(ir, op, :after)

    init_values = Value[]
    for (o, a) in zip(R.operands(ir, op, :init), R.arguments(ir, before))
        tv = emit_input!(ctx, o, a)
        (tv === nothing || tv.v === nothing) && throw(IRError("Cannot resolve WhileOp init value"))
        push!(init_values, tv.v)
    end

    carries = R.arguments(ir, before)
    carry_mark = length(ctx.errors)
    carry_types, result_types, result_poisoned = loop_types!(ctx, op, carries)
    carry_errors = carry_mark+1:length(ctx.errors)

    body_builder = function(block_args)
        for (i, a) in enumerate(carries)
            ctx[a] = CGVal(block_args[i], carry_types[i], R.type(ir, a))
        end

        emit_region!(ctx, before; skip_terminator=true)

        cond_op = R.terminator(ir, before)
        R.kind(ir, cond_op) == k"scf.condition" ||
            throw(IRError("WhileOp before region must end with a condition"))
        cond_tv = emit_value!(ctx, R.operand(ir, cond_op, :cond))
        (cond_tv === nothing || cond_tv.v === nothing) && throw(IRError("Cannot resolve WhileOp condition"))
        isempty(tile_shape(cond_tv)) || throw(IRError(
            "Cannot loop on a per-element condition (a Bool tile of size " *
            "$(Tuple(ColMajorShape(tile_shape(cond_tv)).dims))); a loop in a function lifted over " *
            "a tile cannot depend on the element's value"))
        payload_tvs = Any[emit_input!(ctx, o, a) for (o, a) in
                          zip(R.operands(ir, cond_op, :payload), R.arguments(ir, after))]

        # Break on the false path so nested loops in `after` remain directly
        # inside the outer loop body.
        then_body = (_) -> encode_YieldOp!(ctx.cb, Value[])
        else_body = (_) -> encode_BreakOp!(ctx.cb, Value[tv.v for tv in payload_tvs
                                                         if tv !== nothing && tv.v !== nothing])
        encode_IfOp!(then_body, else_body, cb, TypeId[], cond_tv.v)

        for (a, tv) in zip(R.arguments(ir, after), payload_tvs)
            tv === nothing || (ctx[a] = tv)
        end
        # the after region's `yield` continues the loop
        emit_region!(ctx, after)
    end
    results = encode_LoopOp!(body_builder, cb, result_types, init_values, carry_types)
    prune_derived_errors!(ctx, carry_errors)
    set_results!(ctx, op, results, result_poisoned)
end

#=============================================================================
 Terminators
=============================================================================#

function emit_terminator!(ctx::CGCtx, op::Op, k::R.Kind)
    ir = ctx.ir
    if k == k"core.return"
        return emit_return!(ctx, op)
    elseif k == k"core.unreachable"
        return emit_unreachable!(ctx, op)
    elseif k == k"scf.condition"     # (see `emit_while_op!`)
        return nothing
    end
    if k == k"core.yield"
        owner_kind = R.kind(ir, R.owner(ir, parent(ir, op)))
        encode! = owner_kind == k"core.if" ? encode_YieldOp! :
                  owner_kind in (k"scf.for", k"scf.while") ? encode_ContinueOp! :
                  owner_kind == k"core.loop" ? encode_BreakOp! :
                  throw(IRError("internal: a yield to a $owner_kind"))
    elseif k == k"core.continue" || k == k"core.break"
        encode! = k == k"core.continue" ? encode_ContinueOp! : encode_BreakOp!
    else
        throw(IRError("internal: unexpected terminator $k"))
    end
    # (an `scf.for`'s yield also completes the loop: the instruction continues it)
    es = R.edges(ir, op)
    e = length(es) == 1 ? only(es) : only(e for e in es if R.isentry(R.target(ir, e)))
    vals = Value[]
    for (v, u) in R.bindings(ir, R.transfer(ir, e))
        u === nothing && continue           # the counter, which the loop produces
        tv = emit_input!(ctx, R.operand(ir, u), v)
        tv !== nothing && tv.v !== nothing && push!(vals, tv.v)
    end
    encode!(ctx.cb, vals)
end

# An absent input in lifted Julia IR is never read along that path.
# Tile IR still needs a placeholder of the destination slot's type.
emit_input!(ctx::CGCtx, @nospecialize(o), v::IRValue) =
    o isa Absent ? emit_undef!(ctx, R.type(ctx.ir, v)) : emit_value!(ctx, o)

# Every Tile IR block needs a terminator. Where Julia uses `unreachable`,
# emit a valid transfer that can never execute. Return from the kernel,
# continue a loop with its carries or yield placeholders from an `if` arm.
function emit_unreachable!(ctx::CGCtx, op::Op)
    ir = ctx.ir
    r = parent(ir, op)
    o = R.owner(ir, r)
    o === nothing && return encode_ReturnOp!(ctx.cb, Value[])
    k = R.kind(ir, o)
    if k == k"core.loop"
        tvs = Any[emit_value!(ctx, a) for a in R.arguments(ir, r)]
        encode_ContinueOp!(ctx.cb, Value[tv.v for tv in tvs if tv !== nothing && tv.v !== nothing])
    elseif k == k"core.if"
        tvs = Any[emit_undef!(ctx, R.type(ir, v)) for v in R.results(ir, o)]
        encode_YieldOp!(ctx.cb, Value[tv.v for tv in tvs if tv !== nothing && tv.v !== nothing])
    end
    return nothing
end
