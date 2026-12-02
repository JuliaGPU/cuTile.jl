# Loop guard elimination
#
# Julia lowers `for i in start:stop` to a loop that tests its exit condition at
# the bottom, entered only if the first `iterate` found the range non-empty.
# After structurization:
#
#     %y = if stop < start { yield true, undef } else { yield false, start }
#     %r = if !%y[1] {
#         %f = for %i = %y[2]:1:stop+1 init(%x) { ... }
#         yield %f[1]
#     } else {
#         yield %x
#     }
#
# A Tile IR `for` does not execute when its lower bound is not below its upper
# bound, so the enclosing branch is redundant. It is also costly: tileiras
# optimizes a loop nested in a branch worse (12% on a block-scaled GEMM).
#
# `forward_if_projections!` reads the iterator's projections directly (`%y[1]`
# is the branch condition, and `%y[2]` is `start` on the only path where it is
# defined), and `eliminate_loop_guards!` then drops a branch whose skipped path
# would run the loop zero times and yield what the other arm yields.

"""
    forward_if_projections!(sci)

Replace extractions of `IfOp` results that do not need the branch: a result
that one arm leaves `undef` and the other arm yields from outside the branch,
and a result whose arms yield opposite `Bool` literals.
"""
function forward_if_projections!(sci::StructuredIRCode)
    r = Rewriter(sci)
    index = defs(sci)
    for block in eachblock(sci)
        for inst in collect(instructions(block))
            stmt = inst[:stmt]
            stmt isa Expr && stmt.head === :call && length(stmt.args) == 3 &&
                stmt.args[3] isa Int && stmt.args[2] isa SSAValue || continue
            is_getfield_of(stmt, stmt.args[2]) || continue
            if_inst = def(index, stmt.args[2])
            if_inst === nothing && continue
            op = if_inst[:stmt]
            op isa IfOp || continue
            forwarded = forwarded_projection(r, block, inst, op, stmt.args[3])
            forwarded === nothing && continue
            replace_uses!(r, ssavalue(inst), forwarded)
            erase!(r, block, ssavalue(inst))
        end
    end
    return sci
end

function forwarded_projection(r::Rewriter, block::Block, inst::Instruction, op::IfOp,
                              field::Int)
    then_term, else_term = terminator(op.then_region), terminator(op.else_region)
    then_term isa YieldOp && else_term isa YieldOp || return nothing
    1 <= field <= min(length(then_term.values), length(else_term.values)) || return nothing
    t, e = then_term.values[field], else_term.values[field]
    # The result may have been given the shape of a shaped condition.
    T = CC.widenconst(inst[:type])
    fits(v) = (V = tile_operand_type(block, v)) !== nothing &&
              boundary_jltype(V) === boundary_jltype(T)

    # The undefined arm may take any value, including the other arm's, as long
    # as that one is available at the extraction too.
    if xor(t isa Undef, e isa Undef)
        v = t isa Undef ? e : t
        is_defined_outside(v, op.then_region) && is_defined_outside(v, op.else_region) &&
            fits(v) || return nothing
        return v
    end

    if (t === true && e === false) || (t === false && e === true)
        cond = op.condition
        fits(cond) || return nothing
        t === true && return cond
        return ssavalue(insert_before!(r, block, inst, Expr(:call, Intrinsics.xori, cond, true),
                                       T; flag=inferred_flags(Intrinsics.xori)))
    end
    return nothing
end

"""
    eliminate_loop_guards!(sci)

Inline the then-arm of every `IfOp` that only guards a `ForOp`, when the loop
provably runs zero times whenever the condition is false and then yields what
the else-arm yields. Run `forward_if_projections!` first, so that the loop
bounds and the condition refer to the same values.
"""
function eliminate_loop_guards!(sci::StructuredIRCode)
    while eliminate_loop_guard!(sci) end
    return sci
end

function eliminate_loop_guard!(sci::StructuredIRCode)
    index = defs(sci)
    for block in eachblock(sci)
        for inst in instructions(block)
            op = inst[:stmt]
            op isa IfOp && is_loop_guard(index, op) || continue
            fold_constant_if!(sci, block, ssavalue(inst), true) && return true
        end
    end
    return false
end

function is_loop_guard(index, op::IfOp)
    all(inst -> inst[:stmt] === nothing, instructions(op.else_region)) &&
        plain_yield(op.else_region) || return false
    plain_yield(op.then_region) || return false

    loops = [inst for inst in instructions(op.then_region) if inst[:stmt] isa ForOp]
    length(loops) == 1 || return false
    loop = only(loops)
    for_op = loop[:stmt]::ForOp

    # The then-arm will run unconditionally, so apart from the loop it may only
    # contain operations that cannot fail or have effects.
    for inst in instructions(op.then_region)
        inst.ssa_idx == loop.ssa_idx || hoistable(op.then_region, inst[:stmt], loop) ||
            return false
    end

    # Tile IR requires a positive step, compared as a signed integer.
    step = const_value(nothing, for_op.step)
    step isa Signed && step > 0 || return false
    empty_unless(index, op.condition, for_op) || return false

    # When the loop runs zero times, its results are its initial values.
    then_vals, else_vals = yield_values(op.then_region), yield_values(op.else_region)
    length(then_vals) == length(else_vals) || return false
    for (t, e) in zip(then_vals, else_vals)
        if t isa SSAValue && (t_inst = def(index, t)) !== nothing &&
           is_getfield_of(t_inst[:stmt], ssavalue(loop))
            # `hoistable` checked the field.
            for_op.init_values[t_inst[:stmt].args[3]] === e || return false
        else
            t === e && is_defined_outside(t, op.then_region) || return false
        end
    end
    return true
end

function hoistable(block::Block, @nospecialize(stmt), loop::Instruction)
    (stmt === nothing || stmt isa Union{SSAValue, Argument, BlockArgument}) && return true
    # A result of the loop.
    if is_getfield_of(stmt, ssavalue(loop))
        return 1 <= stmt.args[3] <= length((loop[:stmt]::ForOp).init_values)
    end
    # Integer arithmetic wraps rather than fails (`no_wrap_pass!` runs later).
    call = resolve_call(block, stmt)
    call === nothing && return false
    func, ops = call
    return (func === Intrinsics.addi || func === Intrinsics.subi) && length(ops) == 2
end

# Whether `for_op` runs zero times whenever `cond` is false.
function empty_unless(index, @nospecialize(cond), for_op::ForOp)
    fact = negated_comparison(index, cond)
    fact === nothing && return false
    x, y, strict = fact
    lb, ub = for_op.lower, for_op.upper
    # ub <= lb, or ub < lb
    x === ub && y === lb && return true
    # s < lb with ub = s + 1: s + 1 cannot wrap, and is at most lb
    strict && y === lb && is_increment_of(index, ub, x) && return true
    return false
end

# What holds when `cond` is false, as `(x, y, strict)` for `x < y` (strict) or
# `x <= y`, or `nothing` if `cond` is not a signed integer comparison.
function negated_comparison(index, @nospecialize(cond))
    negated = true
    while true
        cond isa SSAValue || return nothing
        inst = def(index, cond)
        inst === nothing && return nothing
        call = resolve_call(inst.block, inst[:stmt])
        call === nothing && return nothing
        func, ops = call
        if func === Intrinsics.xori && length(ops) == 2 && ops[2] === true
            negated = !negated
            cond = ops[1]
        elseif func === Intrinsics.cmpi && length(ops) == 4 && ops[4] === Signedness.Signed
            a, b, pred = ops
            if pred === ComparisonPredicate.LessThan
                return negated ? (b, a, false) : (a, b, true)
            elseif pred === ComparisonPredicate.LessThanOrEqual
                return negated ? (b, a, true) : (a, b, false)
            end
            return nothing
        else
            return nothing
        end
    end
end

function is_increment_of(index, @nospecialize(val), @nospecialize(base))
    val isa SSAValue || return false
    inst = def(index, val)
    inst === nothing && return false
    call = resolve_call(inst.block, inst[:stmt])
    call === nothing && return false
    func, ops = call
    func === Intrinsics.addi && length(ops) == 2 || return false
    a, b = ops
    one(x) = (c = const_value(nothing, x); c isa Integer && c == 1)
    return (a === base && one(b)) || (b === base && one(a))
end
