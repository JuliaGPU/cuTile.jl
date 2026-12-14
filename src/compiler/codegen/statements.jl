# statement emission

"""
    emit_statement!(ctx, op, k)

Emit bytecode for an operation that owns no regions, and store the value of its result.
"""
function emit_statement!(ctx::CGCtx, op::Op, k::R.Kind)
    ir = ctx.ir
    res = R.results(ir, op)
    result_type = isempty(res) ? Nothing : R.type(ir, res[1])
    tv = nothing
    # (the emitters take the arguments as a vector of their own: some consume it)
    if haskey(FUNC_OF, k)
        tv = emit_call!(ctx, FUNC_OF[k], collect(Any, R.operands(ir, op, :args)), result_type)
    elseif k == k"julia.call"
        func = callee(ir, op)
        func === nothing && throw(IRError("Cannot resolve called function"))
        tv = emit_call!(ctx, func, collect(Any, R.operands(ir, op, :args)), result_type)
    elseif k == k"julia.invoke"
        tv = emit_invoke!(ctx, op, result_type)
    elseif k == K_MAKE_TOKEN
        tv = emit_make_token!(ctx)
    elseif k == K_JOIN_TOKENS
        tv = emit_join_tokens!(ctx, op)
    elseif k == K_TOKEN_RESULT
        tv = emit_token_result!(ctx, op)
    elseif k == K_THROW
        tv = emit_throw!(ctx, op)
    elseif k == k"julia.value"
        # a value in statement position
        x = R.operand(ir, op, :value)
        if x isa Absent
            tv = emit_undef!(ctx, result_type)
        elseif x isa Union{IRValue, GlobalRef} || x === Literal(nothing)
            tv = emit_value!(ctx, x)
        elseif x.value isa QuoteNode
            tv = emit_constant!(ctx, x.value.value, result_type)
        else
            # a literal from constant folding or concrete evaluation
            tv = emit_constant!(ctx, x.value, result_type)
            tv === nothing && (tv = emit_value!(ctx, x))
        end
    elseif k == k"julia.pi"
        # A pi narrows the type. If the narrowed type is Type{T}, extract T
        T = R.attributes(ir, op).type
        tv = T isa Type{<:Type} ? ghost_value(T, T.parameters[1]) :
             emit_value!(ctx, R.operand(ir, op, :value))
    elseif k == k"julia.new"
        tv = emit_new!(ctx, op, result_type)
    elseif k == k"julia.foreigncall"
        throw(IRError("Foreign calls not supported in Tile IR"))
    elseif k == k"julia.boundscheck"
        # Keep the fallback consistent with the resolver pass.
        tv = emit_constant!(ctx, boundscheck_value(ir, op), Bool)
    elseif k == k"julia.static_parameter"
        # Static type parameter reference (e.g., V in `f(::T{V}) where {V}`).
        # Look up the concrete value from the method's sptypes.
        idx = R.operands(ir, op)[1].value::Int
        sp = ctx.julia.sptypes[idx]
        sptyp = sp isa CC.VarState ? sp.typ : sp
        tv = emit_value!(ctx, sptyp isa CC.Const ? sptyp.val : CC.widenconst(sptyp))
    elseif k == k"julia.code_coverage_effect"
        tv = record_coverage!(ctx)
    else
        @warn "Unhandled operation" k
    end
    tv === nothing || isempty(res) || (ctx[res[1]] = tv)
    return
end

function emit_throw!(ctx::CGCtx, op::Op)
    (; message, runtime) = R.attributes(ctx.ir, op)
    runtime || throw(IRError(message))
    cond = emit_value!(ctx, false)
    encode_AssertOp!(ctx.cb, cond.v, message)
    return nothing
end

"""
    emit_return!(ctx, op)

Emit a return operation.
"""
function emit_return!(ctx::CGCtx, op::Op)
    x = R.operand(ctx.ir, op, :value)
    if x === Literal(nothing) || (x isa GlobalRef && x.name === :nothing)
        encode_ReturnOp!(ctx.cb, Value[])
    else
        tv = emit_value!(ctx, x)
        if tv !== nothing && !is_ghost(tv)
            encode_ReturnOp!(ctx.cb, [tv.v])
        else
            encode_ReturnOp!(ctx.cb, Value[])
        end
    end
end

#=============================================================================
 Token emission
=============================================================================#

function emit_make_token!(ctx::CGCtx)
    token_type = ctx.token_type
    if token_type === nothing
        token_type = Token(ctx.tt)
        ctx.token_type = token_type
    end
    v = encode_MakeTokenOp!(ctx.cb, token_type)
    return CGVal(v, token_type, TokenType)
end

function emit_join_tokens!(ctx::CGCtx, op::Op)
    tokens = Value[]
    for o in R.operands(ctx.ir, op)
        tv = emit_value!(ctx, o)
        tv === nothing && throw(IRError("tile.join_tokens: cannot resolve token operand"))
        push!(tokens, tv.v)
    end
    # Deduplicate by identity (avoid join_tokens(%x, %x))
    unique_tokens = Value[]
    for t in tokens
        any(u -> u === t, unique_tokens) || push!(unique_tokens, t)
    end
    if length(unique_tokens) == 1
        return CGVal(unique_tokens[1], ctx.token_type, TokenType)
    end
    v = encode_JoinTokensOp!(ctx.cb, ctx.token_type, unique_tokens)
    return CGVal(v, ctx.token_type, TokenType)
end

function emit_token_result!(ctx::CGCtx, op::Op)
    # The memory operation named should have stored its result token
    producer = R.operand(ctx.ir, op, :producer).op
    v = get(ctx.result_tokens, producer, nothing)
    v === nothing && throw(IRError("tile.token_result: no result token for memory operation $producer"))
    return CGVal(v, ctx.token_type, TokenType)
end
