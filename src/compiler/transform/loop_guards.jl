# Loop guard elimination
#
# Julia lowers `for i in start:stop` to a loop that tests its exit condition at
# the bottom, entered only if the first `iterate` found the range non-empty.
# After structurization and `R.exclusive_loops!`, for a signed unit range from
# a constant `start`:
#
#     %done, %i0 = core.if (stop < start) {
#         core.yield true, #undef
#     } {
#         core.yield false, start
#     }
#     %r = core.if (!%done) {
#         %f = scf.for start-1, stop, 1, %x { (%k, ...): %i = %k + 1; ... }
#         core.yield %f
#     } {
#         core.yield %x
#     }
#
# A Tile IR `for` skips its body when the lower bound is at least the
# upper bound. An extra branch can hinder tileiras optimization (a 12%
# slowdown on a block-scaled GEMM).
#
# `forward_if_projections!` replaces `%done` with the comparison and `%i0`
# with `start`, its only defined value. `eliminate_loop_guards!` removes
# the second branch if the loop would run zero times and return the same
# values as the skipped path.

"""
    forward_if_projections!(ir)

Replace an `if` result with its only defined input when that input comes
from outside the branch. For opposite Boolean literals, use the condition
or its negation.
"""
function forward_if_projections!(ir::R.IR)
    R.walk(ir) do op
        R.kind(ir, op) == k"core.if" || return
        for (i, v) in enumerate(R.results(ir, op))
            R.nuses(ir, v) == 0 && continue
            forwarded = forwarded_projection(ir, op, i)
            forwarded === nothing && continue
            R.replace_uses!(ir, v => forwarded)
        end
    end
    return ir
end

# Whether operand `x` is defined outside region `r`.
is_defined_outside(ir::R.IR, @nospecialize(x), r::Region) =
    !(x isa IRValue && R.encloses(ir, r, R.def_region(ir, x)))

function forwarded_projection(ir::R.IR, op::Op, field::Int)
    then_region, else_region = R.region(ir, op, :then), R.region(ir, op, :else)
    then_term, else_term = R.terminator(ir, then_region), R.terminator(ir, else_region)
    R.kind(ir, then_term) == R.kind(ir, else_term) == k"core.yield" || return nothing
    t = R.operands(ir, then_term)[field]
    e = R.operands(ir, else_term)[field]
    T = CC.widenconst(R.type(ir, R.results(ir, op)[field]))
    # Forwarding duplicates the operand at each use. Repeated reads
    # of a binding could produce different values.
    fits(v) = (V = tile_operand_type(ir, v)) !== nothing &&
              boundary_jltype(V) === boundary_jltype(T) && !R.evaluated(ir, v)
    if xor(t isa Absent, e isa Absent)
        v = t isa Absent ? e : t
        is_defined_outside(ir, v, then_region) && is_defined_outside(ir, v, else_region) &&
            fits(v) || return nothing
        return v
    end
    if t isa Literal && e isa Literal &&
       ((t.value === true && e.value === false) || (t.value === false && e.value === true))
        cond = R.operand(ir, op, :cond)
        fits(cond) || return nothing
        t.value === true && return cond
        x = insert_call!(ir, R.after(op), Intrinsics.xori, cond, Literal(true); type = T)
        return result(ir, x)
    end
    return nothing
end

"""
    eliminate_loop_guards!(ir)

Inline the then-arm of every `if` that only guards a counted loop, when the loop
provably runs zero times whenever the condition is false and then yields what
the else-arm yields. Run `forward_if_projections!` first, so that the loop
bounds and the condition refer to the same values.
"""
function eliminate_loop_guards!(ir::R.IR)
    while eliminate_loop_guard!(ir) end
    return ir
end

function eliminate_loop_guard!(ir::R.IR)
    folded = false
    R.walk(ir) do op
        !folded && R.kind(ir, op) == k"core.if" && is_loop_guard(ir, op) || return
        folded = fold_constant_if!(ir, op, true)
    end
    return folded
end

function is_loop_guard(ir::R.IR, op::Op)
    then_region, else_region = R.region(ir, op, :then), R.region(ir, op, :else)
    R.first_op(ir, else_region) == R.terminator(ir, else_region) && plain_yield(ir, else_region) ||
        return false
    plain_yield(ir, then_region) || return false
    loops = [x for x in R.ops(ir, then_region) if R.kind(ir, x) == k"scf.for"]
    length(loops) == 1 || return false
    loop = only(loops)
    for x in R.ops(ir, then_region)
        x == loop || R.isterminator(R.kind(ir, x)) || hoistable(ir, x) || return false
    end
    lower, upper, step = (R.operand(ir, loop, name) for name in (:lower, :upper, :step))
    inits = R.operands(ir, loop, :init)
    step = const_value(nothing, step)
    step isa Signed && step > 0 || return false
    empty_unless(ir, R.operand(ir, op, :cond), lower, upper) || return false
    then_vals = R.operands(ir, R.terminator(ir, then_region))
    else_vals = R.operands(ir, R.terminator(ir, else_region))
    length(then_vals) == length(else_vals) || return false
    loop_results = R.results(ir, loop)
    for (t, e) in zip(then_vals, else_vals)
        k = t isa IRValue ? findfirst(==(t), loop_results) : nothing
        if k !== nothing
            inits[k] === e || return false
        else
            t === e && is_defined_outside(ir, t, then_region) || return false
        end
    end
    return true
end

function hoistable(ir::R.IR, op::Op)
    R.kind(ir, op) == k"julia.value" &&
        (x = R.operand(ir, op, :value); x isa IRValue || x === Literal(nothing)) && return true
    func = callee(ir, op)
    func === nothing && return false
    ops = R.operands(ir, op, :args)
    return (func === Intrinsics.addi || func === Intrinsics.subi) && length(ops) == 2
end

function empty_unless(ir::R.IR, @nospecialize(cond), @nospecialize(lb), @nospecialize(ub))
    fact = negated_comparison(ir, cond)
    fact === nothing && return false
    x, y, strict = fact
    x === ub && y === lb && return true
    # `R.exclusive_loops!` counts a unit range `c:x` from `c - 1`.
    # When `x < c`, the upper bound `x` is at most the lower bound.
    strict && x === ub && is_predecessor(lb, y) && return true
    return false
end

# Whether constant `a` is constant `b` minus one, in one signed integer type.
function is_predecessor(@nospecialize(a), @nospecialize(b))
    a, b = const_value(nothing, a), const_value(nothing, b)
    a isa Signed && b isa Signed && typeof(a) === typeof(b) || return false
    return b != typemin(b) && a == b - one(b)
end

function negated_comparison(ir::R.IR, @nospecialize(cond))
    negated = true
    while true
        cond isa IRValue || return nothing
        op = defining_op(ir, cond)
        func = callee(ir, op)
        func === nothing && return nothing
        ops = R.operands(ir, op, :args)
        if func === Intrinsics.xori && length(ops) == 2 && constant_operand(ir, ops[2]) === true
            negated = !negated
            cond = ops[1]
        elseif func === Intrinsics.cmpi && length(ops) == 4 &&
               constant_operand(ir, ops[4]) === Signedness.Signed
            a, b = ops
            pred = constant_operand(ir, ops[3])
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
