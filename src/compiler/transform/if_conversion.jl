# If-conversion of branches on shaped conditions
#
# A scalar function lifted over a tile (`f.(tile)`, `map(f, tile)`) may branch
# on a value derived from its arguments: `x > 0 ? a : b`, or the special cases
# in Base's `asin` and `hypot`. After scalar elimination such a branch has a
# shaped `Tile{Bool}` condition, which Tile IR's `if` cannot take. Both arms
# are executed instead and their results combined lane-wise with `select`.
# Arms executed this way may only contain operations without side effects, and
# nested branches must have been flattened already. Integer divisions are
# made safe for the inputs they are undefined for, which lanes that do not
# take the arm may well have.
#
# A throw becomes an assertion that no lane takes its path. Julia ends a
# throwing arm in `unreachable`, so the arm yields nothing. Once the assertion
# holds, every lane takes the other arm, which therefore runs unchanged even if
# it has side effects. When nothing follows the branch, Julia places the rest
# of the enclosing block in that arm. A failed assertion may let the kernel
# keep running, though, so divisions are made safe in these arms too,
# including in control flow the continuing arm keeps.

function is_shaped_condition(ir::R.IR, @nospecialize(cond))
    T = tile_operand_type(ir, cond)
    T isa DataType && T <: Tile && !isempty(size(T))
end

"""
    if_convert!(ir)

Flatten every `if` whose condition is a shaped tile into its parent region,
innermost first. Branches that cannot be flattened are left in place.
"""
function if_convert!(ir::R.IR)
    if_convert_region!(ir, ROOT)
    return ir
end

function if_convert_region!(ir::R.IR, r::Region)
    for op in collect(R.ops(ir, r))
        R.isalive(ir, op) && R.ownsregions(R.kind(ir, op)) || continue
        foreach(sub -> if_convert_region!(ir, sub), R.regions(ir, op))
        R.kind(ir, op) == k"core.if" &&
            is_shaped_condition(ir, R.operand(ir, op, :cond)) || continue
        convert_if!(ir, op)
    end
end

# Whether an operation may also run for lanes that do not take its arm: a removable one
# that touches no memory (the lanes that do not take the arm may not be allowed to access
# it), or an assertion whose operands evaluate to nothing more than values, which is
# weakened for those lanes.
function speculatable(ir::R.IR, op::Op)
    e = R.effects(ir, op)
    e.memory === :none || return false
    return e.removable || callee(ir, op) === Intrinsics.assert
end

# `:pure` for an arm without side effects that yields, `:throw` for one that
# ends in a throw, `:other` for any other arm.
function arm_kind(ir::R.IR, region::Region)
    throws = false
    for op in R.ops(ir, region)
        k = R.kind(ir, op)
        if R.isterminator(k)
            # what it passes on is evaluated in the arm (a global it reads)
            R.effects(ir, op).memory === :none || return :other
        elseif k == K_THROW
            throws = true
        elseif R.ownsregions(k) || !speculatable(ir, op)
            return :other
        end
    end
    # Nothing after a throw executes, whatever the terminator (`unreachable`, or
    # a yield once `hoist_returns!` has rewritten it).
    throws && return :throw
    return plain_yield(ir, region) ? :pure : :other
end

# Integer division is undefined for a zero divisor, and signed division also
# for MIN / -1, even if the quotient is then discarded: tileiras assumes the
# divisor is valid and drops the select or assertion that guarded it. Divide
# by 1 instead for those inputs, which only changes results that were
# undefined anyway.
const INTEGER_DIVISIONS = (Intrinsics.divi, Intrinsics.fldi, Intrinsics.cldi, Intrinsics.remi)

function make_division_safe!(ir::R.IR, op::Op, func, ops)
    x, y, signedness = ops
    c = constant_operand(ir, y)
    c isa Integer && !iszero(c) && c != -1 && return
    T = eltype(tile_operand_type(ir, y))
    shaped(S, vals...) = Tile{S, Tuple{something(
        broadcast_tile_shape(Any[tile_operand_type(ir, v) for v in vals]), ())...}}
    insert(type, f, args...) =
        result(ir, insert_call!(ir, R.before(op), f, args...; type))
    cmp(a, b) = insert(shaped(Bool, a, b), Intrinsics.cmpi, a, b,
                       Literal(ComparisonPredicate.Equal), signedness)
    invalid = cmp(y, Literal(zero(T)))
    if constant_operand(ir, signedness) === Signedness.Signed && func !== Intrinsics.remi
        overflow = cmp(x, Literal(typemin(T)))
        minus_one = cmp(y, Literal(-one(T)))
        overflow = insert(shaped(Bool, x, y), Intrinsics.andi, overflow, minus_one)
        invalid = insert(shaped(Bool, x, y), Intrinsics.ori, invalid, overflow)
    end
    divisor = insert(shaped(T, invalid, y), Intrinsics.select, invalid, Literal(one(T)), y)
    replace_call!(ir, op, func, x, divisor, signedness)
end

function make_divisions_safe!(ir::R.IR, op::Op)
    for r in R.regions(ir, op)
        R.walk(ir, r) do x
            func = callee(ir, x)
            func in INTEGER_DIVISIONS &&
                make_division_safe!(ir, x, func, R.operands(ir, x, :args))
        end
    end
end

function convert_if!(ir::R.IR, op::Op)
    then_region, else_region = R.region(ir, op, :then), R.region(ir, op, :else)
    kinds = (arm_kind(ir, then_region), arm_kind(ir, else_region))
    # Either both arms are selected from, or one throws and the other continues.
    kinds === (:pure, :pure) || count(==(:throw), kinds) == 1 || return false
    selected = kinds === (:pure, :pure)
    result_types = Any[R.type(ir, v) for v in R.results(ir, op)]
    parent_r = parent(ir, op)
    # An arm that continues past the branch replaces the parent's terminator.
    continuing = selected ? nothing : kinds[1] === :throw ? else_region : then_region
    new_terminator = nothing
    if continuing !== nothing && !plain_yield(ir, continuing)
        isempty(result_types) || return false
        R.next_op(ir, op) == R.terminator(ir, parent_r) || return false
        new_terminator = R.terminator(ir, continuing)
    end
    yields(r) = collect(Any, R.operands(ir, R.terminator(ir, r)))
    then_vals = kinds[1] === :throw ? nothing : yields(then_region)
    else_vals = kinds[2] === :throw ? nothing : yields(else_region)
    if new_terminator === nothing
        for vals in (then_vals, else_vals)
            vals === nothing || length(vals) == length(result_types) || return false
        end
    end
    # Only tiles can be selected; any other result must be the same in both arms.
    if selected
        for (i, T) in enumerate(result_types)
            CC.widenconst(T) <: Tile || then_vals[i] === else_vals[i] || return false
        end
    end
    cond = R.operand(ir, op, :cond)
    cond_type = tile_operand_type(ir, cond)
    not_cond = result(ir, insert_call!(ir, R.before(op), Intrinsics.xori, cond, Literal(true);
                                       type = cond_type))
    # Move both arms into the parent. An assertion inside an arm (from a throw,
    # possibly in an already flattened nested branch) must only fail for the
    # lanes that take the arm.
    for (region, off_arm) in ((then_region, not_cond), (else_region, cond))
        for x in collect(R.ops(ir, region))
            k = R.kind(ir, x)
            R.isterminator(k) && continue
            if k == K_THROW
                replace_call!(ir, x, Intrinsics.assert, off_arm, Literal(R.attributes(ir, x).message);
                              types = (Nothing,))
                continue
            elseif R.ownsregions(k)
                make_divisions_safe!(ir, x)
                continue
            end
            func = callee(ir, x)
            func === nothing && continue
            ops = R.operands(ir, x, :args)
            if func === Intrinsics.assert
                ok = ops[1]
                ok_type = Tile{Bool, Tuple{broadcast_tile_shape(
                    (tile_operand_type(ir, ok), cond_type))...}}
                weakened = insert_call!(ir, R.before(x), Intrinsics.ori, ok, off_arm;
                                        type = ok_type)
                replace_call!(ir, x, Intrinsics.assert, result(ir, weakened), ops[2])
            elseif func in INTEGER_DIVISIONS
                make_division_safe!(ir, x, func, ops)
            end
        end
        R.move_body!(ir, region, R.before(op))
    end
    results = map(enumerate(result_types)) do (i, T)
        T = CC.widenconst(T)
        if selected
            a, b = then_vals[i], else_vals[i]
            a === b && return a
            # An arm that leaves the result undefined does not care what its lanes get.
            if !(a isa Absent || b isa Absent)
                return result(ir, insert_call!(ir, R.before(op), Intrinsics.select, cond,
                                               a, b; type = T))
            end
            val = a isa Absent ? b : a
        else
            val = something(then_vals, else_vals)[i]
        end
        # The surviving value may be narrower than the branch result, which
        # has the condition's shape.
        val isa Absent && return val
        T <: Tile && tile_operand_type(ir, val) !== T || return val
        result(ir, insert_call!(ir, R.before(op), Intrinsics.broadcast, val, Literal(size(T)); type = T))
    end
    if new_terminator !== nothing
        k = R.kind(ir, new_terminator)
        os = collect(R.operands(ir, new_terminator))
        es = [(R.target(ir, e), collect(R.arguments(ir, e))) for e in R.edges(ir, new_terminator)]
        R.batch!(ir) do
            R.replace!(ir, op => results)
            R.replace!(ir, R.terminator(ir, parent_r), k, os...; edges = Tuple(es))
        end
    else
        R.replace!(ir, op => results)
    end
    return true
end
