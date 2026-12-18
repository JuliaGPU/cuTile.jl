#=============================================================================
 Single exit for subprograms

 Runs on Julia's IR, before structurization.
=============================================================================#

"""
    merge_returns!(ir::IRCode) -> IRCode

Make the returns of `ir` that return a value jump to one new block, which
returns a phi of their values. A reduce or scan body cannot return from inside
an `if`. With a single exit, structurization turns the paths that lead to it
into branch results, also where two of them join before returning, as after a
short-circuit condition (`if a || b; return x; end`).

Expects the IR of `emit_julia`, whose returns are typed `Any` and whose
`cfg.index` ends one past the last statement.
"""
function merge_returns!(ir::CC.IRCode)
    preds, values = Int[], Any[]
    for (b, bb) in enumerate(ir.cfg.blocks)
        term = ir[SSAValue(last(bb.stmts))][:stmt]
        term isa ReturnNode && isdefined(term, :val) || continue
        push!(preds, b)
        push!(values, term.val)
    end
    length(preds) > 1 || return ir

    T = Union{(CC.widenconst(CC.argextype(v, ir)) for v in values)...}
    last_return = ir[SSAValue(last(ir.cfg.blocks[preds[end]].stmts))]
    line, flag = last_return[:line], last_return[:flag]
    exit = length(ir.cfg.blocks) + 1
    n = length(ir.stmts)
    CC.resize!(ir.stmts, n + 2)
    for (idx, stmt, type, flag) in ((n + 1, PhiNode(Int32.(preds), values), T, TOTAL_FLAGS),
                                    (n + 2, ReturnNode(SSAValue(n + 1)), Any, flag))
        inst = ir[SSAValue(idx)]
        CC.setindex!(inst, stmt, :stmt)
        CC.setindex!(inst, type, :type)
        CC.setindex!(inst, CC.NoCallInfo(), :info)
        CC.setindex!(inst, line, :line)
        CC.setindex!(inst, flag, :flag)
    end
    for b in preds
        CC.setindex!(ir[SSAValue(last(ir.cfg.blocks[b].stmts))], GotoNode(exit), :stmt)
        push!(ir.cfg.blocks[b].succs, exit)
    end
    push!(ir.cfg.blocks, CC.BasicBlock(CC.StmtRange(n + 1, n + 2), preds, Int[]))
    push!(ir.cfg.index, n + 3)
    return ir
end
