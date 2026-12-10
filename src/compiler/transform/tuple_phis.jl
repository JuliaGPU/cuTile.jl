#=============================================================================
 Tuple-valued phis

 Runs on Julia's IR, before structurization turns phis into branch results
 and loop carries.
=============================================================================#

"""
    split_tuple_phis!(ir::IRCode) -> IRCode

Replace every phi whose type is a tuple by one phi per element, because the
`if` results and loop carries that structurization makes of phis can only be
tiles in Tile IR. A use of the whole tuple reads it rebuilt from the element
phis; Julia's SROA then forwards the projections of the rebuilt tuples to the
elements, and ADCE removes what is left unused.

Julia's own SROA already splits a tuple that only passes through a branch or
a loop. The phis left are of tuples used whole, such as the value a reduce
combiner returns from either arm, and of tuples Julia does not build, such as
a tuple argument of the kernel that a loop reassigns.
"""
function split_tuple_phis!(ir::CC.IRCode)
    split_tuple_phis_once!(ir) || return ir
    # Nested tuples are split one level per round.
    while true
        ir = CC.compact!(ir)
        split_tuple_phis_once!(ir) || break
    end
    ir = CC.sroa_pass!(ir)
    return first(CC.adce_pass!(ir))
end

is_split_tuple(@nospecialize(T)) =
    T isa DataType && T <: Tuple && !isempty(T.parameters) && !Base.isvatuple(T)

# Split the tuple phis among `ir`'s statements, returning whether there were any.
function split_tuple_phis_once!(ir::CC.IRCode)
    # The type and the element phis of each tuple phi.
    tuples = Dict{SSAValue, Tuple{Any, Vector{SSAValue}}}()
    # Each element phi, with the tuple phi, element index and type it stands for.
    elements = Tuple{PhiNode, PhiNode, Int, Any}[]
    for idx in 1:length(ir.stmts)
        phi = ir[SSAValue(idx)][:stmt]
        phi isa PhiNode || continue
        T = CC.widenconst(ir[SSAValue(idx)][:type])
        is_split_tuple(T) || continue
        tuples[SSAValue(idx)] = (T, map(1:fieldcount(T)) do i
            element = PhiNode(copy(phi.edges), similar(phi.values))
            push!(elements, (element, phi, i, fieldtype(T, i)))
            CC.insert_node!(ir, SSAValue(idx), CC.NewInstruction(element, fieldtype(T, i)))
        end)
    end
    isempty(tuples) && return false

    projections = Dict{Tuple{Any, Int, Any}, Any}()
    for (element, phi, i, P) in elements, k in eachindex(phi.values)
        isassigned(phi.values, k) || continue
        element.values[k] = tuple_element!(ir, tuples, projections, phi.values[k], i, P)
    end

    # A use of a whole tuple phi reads the tuple rebuilt from its elements.
    # (`CC.setindex!`, which on Julia 1.11 is not `Base.setindex!`.)
    for idx in 1:length(ir.stmts)
        inst = ir[SSAValue(idx)]
        stmt = inst[:stmt]
        if haskey(tuples, SSAValue(idx))
            CC.setindex!(inst, nothing, :stmt)
        elseif stmt isa PhiNode
            rebuild_incoming!(ir, tuples, stmt)
        else
            CC.setindex!(inst, CC.ssamap(stmt) do v
                haskey(tuples, v) ? rebuild_tuple!(ir, tuples, v, SSAValue(idx)) : v
            end, :stmt)
        end
    end
    # An element of a nested tuple can itself be a tuple phi split here.
    for (element, _, _, _) in elements
        rebuild_incoming!(ir, tuples, element)
    end
    return true
end

# Fresh flags for the tuples and projections the pass makes. IRStructurizer only
# hoists a statement out of a loop guard when it is removable, consistent and
# free of UB.
const TOTAL_FLAGS = CC.flags_for_effects(CC.EFFECTS_TOTAL)
total_instruction(stmt, @nospecialize(T)) =
    CC.NewInstruction(stmt, T, CC.NoCallInfo(), nothing, TOTAL_FLAGS)

# The tuple phi `v` rebuilt from its element phis, before the statement `at` or,
# with `after`, after it.
function rebuild_tuple!(ir::CC.IRCode, tuples, v::SSAValue, at::SSAValue, after::Bool=false)
    T, values = tuples[v]
    stmt = Expr(:call, GlobalRef(Core, :tuple), values...)
    return CC.insert_node!(ir, at, total_instruction(stmt, T), after)
end

# Make the incoming values of `phi` that are tuple phis read the tuple, rebuilt
# at the end of the block the value comes from.
function rebuild_incoming!(ir::CC.IRCode, tuples, phi::PhiNode)
    for k in eachindex(phi.values)
        isassigned(phi.values, k) || continue
        v = phi.values[k]
        v isa SSAValue && haskey(tuples, v) || continue
        at = last(ir.cfg.blocks[phi.edges[k]].stmts)
        phi.values[k] = rebuild_tuple!(ir, tuples, v, SSAValue(at),
                                       !CC.isterminator(ir[SSAValue(at)][:stmt]))
    end
end

# Element `i`, of type `P`, of the tuple `v` that flows into a tuple phi: a
# constant, the element phi of a tuple phi being split, the operand of the
# `Core.tuple` call that builds `v`, or a `getfield` made once, right after `v`
# is defined. Reading it once lets a loop's guard be removed: the values the
# guard passes on when it skips the loop must be the loop's initial values.
function tuple_element!(ir::CC.IRCode, tuples, projections, @nospecialize(v), i::Int,
                        @nospecialize(P))
    t = CC.argextype(v, ir)
    t isa CC.Const && return CC.quoted(getfield(t.val, i))
    if v isa SSAValue
        haskey(tuples, v) && return tuples[v][2][i]
        stmt = ir[v][:stmt]
        CC.is_known_call(stmt, Core.tuple, ir) && return stmt.args[i + 1]
    end
    # The field's type as `v`'s own type has it, which is the same for every
    # phi `v` flows into, or else as this phi has it.
    S = CC.widenconst(t)
    F = is_split_tuple(S) ? fieldtype(S, i) : P
    return get!(projections, (v, i, F)) do
        inst = total_instruction(Expr(:call, GlobalRef(Core, :getfield), v, i), F)
        v isa SSAValue || return CC.insert_node!(ir, SSAValue(1), inst)
        # After `v`, or after the last phi of its block if `v` is a phi.
        at = v.id
        if ir[v][:stmt] isa PhiNode
            for idx in ir.cfg.blocks[CC.block_for_inst(ir, v.id)].stmts
                ir[SSAValue(idx)][:stmt] isa PhiNode && (at = idx)
            end
        end
        return CC.insert_node!(ir, SSAValue(at), inst, #=after=# true)
    end
end
