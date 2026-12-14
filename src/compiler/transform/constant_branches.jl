# Fold structured branches whose conditions are known at compile time.

plain_yield(ir::R.IR, r::Region) = R.kind(ir, R.terminator(ir, r)) == k"core.yield"

function constant_if_candidates(ir::R.IR, constants::ConstantInfo)
    candidates = Tuple{Op, Bool}[]
    R.walk(ir) do op
        R.kind(ir, op) == k"core.if" || return
        # A break or continue transfers control to an enclosing loop; splicing
        # those arms requires a separate loop-control rewrite.
        all(r -> plain_yield(ir, r), R.regions(ir, op)) || return
        condition = const_value(constants, R.operand(ir, op, :cond))
        condition isa Bool || return
        push!(candidates, (op, condition))
    end
    return candidates
end

# Replace the `if` by the operations of the arm it takes, and its results by what that
# arm yields. The operations keep their ids and source locations.
function fold_constant_if!(ir::R.IR, op::Op, condition::Bool)
    R.isalive(ir, op) || return false
    taken = R.region(ir, op, condition ? :then : :else)
    term = R.terminator(ir, taken)
    yielded = collect(R.operands(ir, term))
    length(yielded) == length(R.results(ir, op)) || return false
    R.move_body!(ir, taken, R.before(op))
    R.replace!(ir, op => yielded)
    return true
end

function fold_constant_branches!(ir::R.IR)
    while true
        constants = analyze_constants(ir)
        folded = false
        for (op, condition) in constant_if_candidates(ir, constants)
            if fold_constant_if!(ir, op, condition)
                folded = true
                break
            end
        end
        folded || break
    end
    return ir
end
