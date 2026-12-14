#=============================================================================
 Early return hoisting
=============================================================================#

"""
    hoist_returns!(ir)

Move returns outside branches because `tileiras` rejects a return inside
an `if`. Replace each return with a yield and return the `if` result from
the enclosing region. Process inner branches first so the same return can
move through several levels of nesting.

Only rewrite a resultless `if` whose arms all return or end in `unreachable`.
For a return value other than `nothing`, every arm must return. This pass
never moves a return across a loop boundary.
"""
function hoist_returns!(ir::R.IR)
    ifs = Op[]
    R.walk(op -> R.kind(ir, op) == k"core.if" && push!(ifs, op), ir)
    for op in Iterators.reverse(ifs)
        isempty(R.results(ir, op)) || continue
        terms = [R.terminator(ir, r) for r in R.regions(ir, op)]
        rets = filter(t -> R.kind(ir, t) == k"core.return", terms)
        isempty(rets) && continue
        all(t -> t in rets || R.kind(ir, t) == k"core.unreachable", terms) || continue
        vals = Dict(t => R.operand(ir, t, :value) for t in rets)
        T = Union{(CC.widenconst(R.operand_type(ir, x)) for x in values(vals))...}
        T === Nothing || length(rets) == length(terms) || continue
        R.batch!(ir) do
            foreach(t -> R.replace!(ir, t, k"core.yield"), terms)
            val = if T === Nothing
                # The original operand may be local to its arm.
                Literal(nothing)
            else
                R.add_input!(ir, R.completion(op), T; value = e -> vals[R.source_op(e)])
            end
            # The branch never falls through, so discard the rest of the region.
            dead = Op[]
            nxt = R.next_op(ir, op)
            while !R.isterminator(R.kind(ir, nxt))
                push!(dead, nxt)
                nxt = R.next_op(ir, nxt)
            end
            R.replace!(ir, nxt, k"core.return", val; edges = ((R.function_exit, ()),))
            isempty(dead) || R.erase!(ir, dead)
        end
    end
end
