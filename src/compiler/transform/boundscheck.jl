# Resolve Julia's bounds-check marker before the rest of the Tile IR pipeline.

function boundscheck_value(ir::R.IR, op::Op)
    opt = Base.JLOptions().check_bounds
    args = R.operands(ir, op)
    return opt == 1 ? true :
           opt == 2 ? false :
           isempty(args) ? true : args[1] !== Literal(false)
end

function resolve_boundscheck!(ir::R.IR)
    R.walk(ir) do op
        R.kind(ir, op) == k"julia.boundscheck" || return
        R.replace!(ir, op => (Literal(boundscheck_value(ir, op)),))
    end
    return ir
end
