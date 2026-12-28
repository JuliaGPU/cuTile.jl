# Canonicalization Passes
#
# Imperative passes that canonicalize the SCI before optimization.

function canonicalize!(sci::StructuredIRCode)
    scalar_elim_pass!(sci)
    lower_intr_pass!(sci)
end


#=============================================================================
 Intrinsics lowering
=============================================================================#

# Lowers Julia Core intrinsics and builtins to cuTile Intrinsics.

const INTRINSIC_RULES = RewriteRule[
    # Integer arithmetic
    @rewrite Core.Intrinsics.add_int(~x, ~y) => Intrinsics.addi(~x, ~y)
    @rewrite Core.Intrinsics.sub_int(~x, ~y) => Intrinsics.subi(~x, ~y)
    @rewrite Core.Intrinsics.mul_int(~x, ~y) => Intrinsics.muli(~x, ~y)
    @rewrite Core.Intrinsics.neg_int(~x)     => Intrinsics.negi(~x)

    # Integer comparison
    @rewrite Core.Intrinsics.slt_int(~x, ~y) =>
            Intrinsics.cmpi(~x, ~y, $(ComparisonPredicate.LessThan), $(Signedness.Signed))
    @rewrite Core.Intrinsics.sle_int(~x, ~y) =>
            Intrinsics.cmpi(~x, ~y, $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Signed))
    @rewrite Core.Intrinsics.ult_int(~x, ~y) =>
            Intrinsics.cmpi(~x, ~y, $(ComparisonPredicate.LessThan), $(Signedness.Unsigned))
    @rewrite Core.Intrinsics.ule_int(~x, ~y) =>
            Intrinsics.cmpi(~x, ~y, $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Unsigned))

    # Bitwise
    @rewrite Core.Intrinsics.and_int(~x, ~y) => Intrinsics.andi(~x, ~y)
    @rewrite Core.Intrinsics.or_int(~x, ~y)  => Intrinsics.ori(~x, ~y)
    @rewrite Core.Intrinsics.xor_int(~x, ~y) => Intrinsics.xori(~x, ~y)

    # not_int: xori with all-ones constant (type-dependent). Unlike the binary
    # bitwise ops above, the constant makes these rules type-directed, so each
    # one has to admit the scalar form too (`!` on a Bool, `~` on an integer).
    @rewrite Core.Intrinsics.not_int(~x::Union{Bool, Tile{Bool}})     => Intrinsics.xori(~x, $(true))
    @rewrite Core.Intrinsics.not_int(~x::Union{Int32, Tile{Int32}})   => Intrinsics.xori(~x, $(Int32(-1)))
    @rewrite Core.Intrinsics.not_int(~x::Union{Int64, Tile{Int64}})   => Intrinsics.xori(~x, $(Int64(-1)))
    @rewrite Core.Intrinsics.not_int(~x::Union{UInt32, Tile{UInt32}}) => Intrinsics.xori(~x, $(~UInt32(0)))
    @rewrite Core.Intrinsics.not_int(~x::Union{UInt64, Tile{UInt64}}) => Intrinsics.xori(~x, $(~UInt64(0)))

    # Float arithmetic. `~m` is the `FPMode` operand from `resolve_fpmodes!`.
    @rewrite Core.Intrinsics.add_float(~x, ~y, ~m) => Intrinsics.addf(~x, ~y, ~m)
    @rewrite Core.Intrinsics.sub_float(~x, ~y, ~m) => Intrinsics.subf(~x, ~y, ~m)
    @rewrite Core.Intrinsics.mul_float(~x, ~y, ~m) => Intrinsics.mulf(~x, ~y, ~m)
    @rewrite Core.Intrinsics.div_float(~x, ~y, ~m) => Intrinsics.divf(~x, ~y, ~m)
    @rewrite Core.Intrinsics.neg_float(~x)     => Intrinsics.negf(~x)
    # `muladd` may be computed fused (rounded once) or as a multiply and an add;
    # Tile IR has a native `fma`, so always fuse.
    @rewrite Core.Intrinsics.muladd_float(~x, ~y, ~z, ~m) => Intrinsics.fma(~x, ~y, ~z, ~m)
    # Base's `asin` and `acos` call `sqrt_llvm` directly.
    @rewrite Core.Intrinsics.sqrt_llvm(~x, ~m) => Intrinsics.sqrt(~x, ~m)

    # Float comparison
    @rewrite Core.Intrinsics.lt_float(~x, ~y) =>
            Intrinsics.cmpf(~x, ~y, $(ComparisonPredicate.LessThan))
    @rewrite Core.Intrinsics.le_float(~x, ~y) =>
            Intrinsics.cmpf(~x, ~y, $(ComparisonPredicate.LessThanOrEqual))
    @rewrite Core.Intrinsics.eq_float(~x, ~y) =>
            Intrinsics.cmpf(~x, ~y, $(ComparisonPredicate.Equal))
    @rewrite Core.Intrinsics.ne_float(~x, ~y) =>
            Intrinsics.cmpf(~x, ~y, $(ComparisonPredicate.NotEqual), $(ComparisonOrdering.Unordered))

    # Bitcast (reinterpret): Core.Intrinsics.bitcast(T, x) → Intrinsics.bitcast(x, T)
    @rewrite Core.Intrinsics.bitcast(~T, ~x) => Intrinsics.bitcast(~x, ~T)

    # Builtins
    @rewrite (===)(~x, ~y) => Intrinsics.egal(~x, ~y)
    @rewrite Core.ifelse(~c, ~x, ~y) => Intrinsics.select(~c, ~x, ~y)
]

lower_intr_pass!(sci::StructuredIRCode) = rewrite_patterns!(sci, INTRINSIC_RULES)


#=============================================================================
 Scalar Elimination
=============================================================================#

# Replaces scalar SSA values from the SCI, making the IR uniformly tile-typed.
# This also removes `to_scalar` and `from_scalar` intrinsics from the IR.
#
# For to_scalar(x): replaces all uses with x, updates types to x's tile type.
# For from_scalar(x, S): replaces all uses with x, updates types. Then deletes
# the instruction. An x that no tile entered is a scalar still, and fills a
# tile of shape S instead.
#
# This eliminates the scalar/tile duality that complicates codegen and pattern
# matching. Scalars now only can exist as literal values embedded in the IR.
#
# A scalar function lifted over a tile (`f.(tile)`, `map(f, tile)`) becomes
# scalar code operating on `to_scalar` results. Its control flow ends up in
# nested regions, so shapes are propagated over the whole tree in program
# order. A branch on a shaped condition is later flattened by `if_convert!`;
# a loop carry that takes a shaped value becomes a tile itself.

function scalar_elim_pass!(sci::StructuredIRCode)
    # Phase 1: Eliminate to_scalar (forward tile-typed operand). Uses may be
    # in nested regions, so this must happen before any shape propagation.
    eliminate_calls!(sci, Intrinsics.to_scalar)

    # Phase 2: Propagate tile types from operands to results.
    propagate_tile_types!(sci.entry)
    fill_unshaped_values!(sci)

    # Phase 3: Eliminate from_scalar (operand now has correct tile type, or
    # is made a tile of it)
    fill_unshaped_results!(sci)
    eliminate_calls!(sci, Intrinsics.from_scalar)

    for block in eachblock(sci)
        promote_scalar_types!(block)
    end
end

# Replace every call to `func` with its first operand.
function eliminate_calls!(sci::StructuredIRCode, func)
    for block in eachblock(sci)
        to_delete = Instruction[]
        for inst in instructions(block)
            call = resolve_call(block, inst[:stmt])
            call === nothing && continue
            call[1] === func || continue
            replace_uses!(block, ssavalue(inst), call[2][1])
            push!(to_delete, inst)
        end
        for inst in to_delete
            delete!(block, inst)
        end
    end
end

# A lifted function's result has the shape of the tiles it was computed from.
# One computed from none of them (`map(x -> 0f0, tile)`, or an `f` whose
# branch on a constant condition left a constant) is a scalar still, so
# `from_scalar(x, S)` becomes a tile of shape `S` filled with it.
function fill_unshaped_results!(sci::StructuredIRCode)
    for block in eachblock(sci), inst in instructions(block)
        call = resolve_call(block, inst[:stmt])
        call === nothing && continue
        func, ops = call
        func === Intrinsics.from_scalar || continue
        result_type = value_type(inst)
        result_type === nothing && continue
        result_type = CC.widenconst(result_type)
        result_type isa DataType && result_type <: Tile || continue
        isempty(size(result_type)) && continue
        operand_type = tile_operand_type(block, ops[1])
        operand_type isa DataType && operand_type <: Tile && !isempty(size(operand_type)) && continue
        inst[:stmt] = Expr(:call, Intrinsics.constant, size(result_type), ops[1], eltype(result_type))
        inst[:flag] = inferred_flags(Intrinsics.constant)
    end
end

# Broadcast shape of the shaped tiles among `types`, or `nothing` when none is
# shaped. Incompatible shapes keep the first one; codegen reports those.
#
# A value computed from 0-d tiles only stays a scalar until
# `promote_scalar_types!`: in a loop, an operand that is a scalar when the body
# is first typed may become shaped once a carry does, and the value must then
# take its shape.
function broadcast_tile_shape(types)
    shape = nothing
    for T in types
        is_shaped_tile_type(T) || continue
        s = size(T)
        shape = shape === nothing ? s :
                try Base.Broadcast.broadcast_shape(shape, s) catch; shape end
    end
    return shape
end

# Type of an operand, or `nothing` for tokens and unknown types.
function tile_operand_type(block::Block, @nospecialize(op))
    T = value_type(block, op)
    (T === nothing || is_token_type(T)) ? nothing : CC.widenconst(T)
end

# Instructions that consumed to_scalar results still have scalar type
# annotations but now receive tile-typed operands; give them the broadcast
# shape of those operands. Regions are visited in program order, so values
# defined outside a region are typed before the region uses them.
function propagate_tile_types!(block::Block)
    for inst in instructions(block)
        stmt = inst[:stmt]
        if stmt isa Union{ForOp, LoopOp, WhileOp}
            propagate_loop_types!(inst, stmt)
            continue
        elseif stmt isa ControlFlowOp
            foreach(propagate_tile_types!, IRStructurizer.blocks(stmt))
            stmt isa IfOp && propagate_if_type!(block, inst, stmt)
            continue
        end

        call = resolve_call(block, stmt)
        call === nothing && continue
        func, ops = call

        # isa is a scalar type check, not a tile operation — its result shape
        # should not inherit from operands. (On Julia nightly, InferenceCache
        # interactions can leave isa unresolved in the IR; see _combine_masks.)
        func === isa && continue

        current_type = value_type(inst)
        current_type === nothing && continue
        is_token_type(current_type) && continue
        T = CC.widenconst(current_type)
        T <: Tile && continue     # already tile-typed
        T <: Number || continue   # only promote scalar number types

        # A field of a control-flow result, which carries its own shape.
        if func === getfield && length(ops) >= 2 && ops[2] isa Int
            PT = tile_operand_type(block, ops[1])
            if PT isa DataType && PT <: Tuple && 1 <= ops[2] <= length(PT.parameters)
                FT = CC.widenconst(PT.parameters[ops[2]])
                FT <: Tile{T} && (inst[:type] = FT)
                continue
            end
        end

        shape = broadcast_tile_shape(tile_operand_type(block, op) for op in ops)
        shape === nothing && continue
        inst[:type] = Tile{T, Tuple{shape...}}
    end
end

# Give each scalar result of an `IfOp` the broadcast shape of the values its
# arms yield. A shaped condition will be flattened into selects, whose result
# also has the condition's shape.
function propagate_if_type!(block::Block, inst::Instruction, op::IfOp)
    RT = CC.widenconst(inst[:type])
    RT <: Tuple || return
    cond_type = tile_operand_type(block, op.condition)
    params = map(enumerate(RT.parameters)) do (i, P)
        P = CC.widenconst(P)
        P <: Number && !(P <: Tile) || return P
        types = Any[cond_type]
        for region in (op.then_region, op.else_region)
            term = terminator(region)
            term isa YieldOp && i <= length(term.values) &&
                push!(types, tile_operand_type(region, term.values[i]))
        end
        shape = broadcast_tile_shape(types)
        shape === nothing ? P : Tile{P, Tuple{shape...}}
    end
    inst[:type] = Tuple{params...}
end

# A carry of a loop in a lifted function may start as a scalar and take a
# shaped value in the body (`s = 0; for ...; s += x; end`), or start as one
# (`s = x`). Its block argument then gets that shape, and the body is typed
# again with it until no carry changes. All shaped values in a lifted function
# have one shape, so each carry changes at most once. The loop's results have
# the types of its carries; `fill_unshaped_values!` later makes the scalars
# that enter a shaped carry tiles.
#
# Tile IR loops take scalar bounds and conditions; codegen rejects a loop
# whose trip count depends on the element's value.
function propagate_loop_types!(inst::Instruction, op)
    while true
        foreach(propagate_tile_types!, IRStructurizer.blocks(op))
        widen_carries!(inst, op) || break
    end

    # The results are the leading carries.
    RT = CC.widenconst(inst[:type])
    RT isa DataType && RT <: Tuple && !any(Base.isvarargtype, RT.parameters) || return
    lc = carries(op)
    inst[:type] = Tuple{(i <= length(lc) && is_shaped_tile_type(body_arg(lc[i]).type) ?
                         body_arg(lc[i]).type : P for (i, P) in enumerate(RT.parameters))...}
end

loop_exits(op::Union{ForOp, LoopOp}) = IRStructurizer.reachable_exits(op.body)
loop_exits(op::WhileOp) = [IRStructurizer.reachable_exits(op.before);
                           IRStructurizer.reachable_exits(op.after)]

# Give each scalar carry of `op` the broadcast shape of the values it takes.
# Returns whether any carry changed.
function widen_carries!(inst::Instruction, op)
    exits = loop_exits(op)
    changed = false
    for c in carries(op)
        arg = body_arg(c)
        is_token_type(arg.type) && continue
        T = CC.widenconst(arg.type)
        T <: Number && !(T <: Tile) || continue
        types = Any[tile_operand_type(inst.block, init_value(c))]
        for (region, term) in exits
            c.index <= length(operands(term)) &&
                push!(types, tile_operand_type(region, term_value(c, term)))
        end
        shape = broadcast_tile_shape(types)
        shape === nothing && continue
        NT = Tile{T, Tuple{shape...}}
        retype_block_arg!(op, IRStructurizer.body_block(op), c.index, NT)
        op isa WhileOp && retype_block_arg!(op, op.after, c.index, NT)
        changed = true
    end
    return changed
end

function retype_block_arg!(op, region::Block, i::Int, @nospecialize(T))
    arg = region.args[i]
    new_arg = BlockArgument(arg.id, T)
    for b in IRStructurizer.blocks(op)
        replace_uses!(b, arg, new_arg)
    end
    region.args[i] = new_arg
end

# A shaped loop carry or branch result may still receive a value computed from
# no tile: a constant or one derived from the block index, as a carry's
# initial value, from the loop body (`s = pid`), or from a branch arm
# (`c ? x + 1 : 0`, or the guard Julia puts around a loop that may not run).
# Such a value fills a tile of the result's shape. A branch on a shaped
# condition is flattened into selects instead, which broadcast.
#
# This runs once all types are known: a value that is a scalar when its loop or
# branch is first typed may become a tile once an enclosing loop's carry does.
function fill_unshaped_values!(sci::StructuredIRCode)
    for block in eachblock(sci), inst in collect(instructions(block))
        op = inst[:stmt]
        if op isa IfOp
            fill_unshaped_yields!(block, inst, op)
        elseif op isa Union{ForOp, LoopOp, WhileOp}
            fill_unshaped_carries!(block, inst, op)
        end
    end
end

function fill_unshaped_yields!(block::Block, inst::Instruction, op::IfOp)
    is_shaped_condition(block, op.condition) && return
    RT = CC.widenconst(inst[:type])
    RT isa DataType && RT <: Tuple || return
    for region in (op.then_region, op.else_region)
        term = terminator(region)
        term isa YieldOp || continue
        for (i, P) in enumerate(RT.parameters)
            i <= length(term.values) || break
            term.values[i] = fill_unshaped!(region, term.values[i], P) do stmt, type, flag
                push!(region, stmt, type; flag)
            end
        end
    end
end

function fill_unshaped_carries!(block::Block, inst::Instruction, op)
    exits = loop_exits(op)
    for c in carries(op)
        T = body_arg(c).type
        init_value!(c, fill_unshaped!(block, init_value(c), T) do stmt, type, flag
            insert_before!(block, inst, stmt, type; flag)
        end)
        for (region, term) in exits
            c.index <= length(operands(term)) || continue
            term_value!(c, term, fill_unshaped!(region, term_value(c, term), T) do stmt, type, flag
                push!(region, stmt, type; flag)
            end)
        end
    end
end

# `val`, or, when no tile entered it, a tile of type `T` filled with it by an
# instruction that `insert(stmt, type, flag)` places in `block`. A shaped `val`
# has the shape of `T` already: `map` takes tiles of one shape, and
# broadcasting brings its arguments to one first.
function fill_unshaped!(insert, block::Block, @nospecialize(val), @nospecialize(T))
    is_shaped_tile_type(T) || return val
    val isa Undef && return Undef(T)
    is_shaped_tile_type(tile_operand_type(block, val)) && return val
    fill = insert(Expr(:call, Intrinsics.constant, size(T), val, eltype(T)), T,
                  inferred_flags(Intrinsics.constant))
    return ssavalue(fill)
end

is_shaped_tile_type(@nospecialize(T)) = T isa DataType && T <: Tile && !isempty(size(T))

function promote_scalar_types!(block::Block)
    # Phase 4: Promote any remaining scalar Number types to 0D tiles.
    # This catches intrinsics that natively return scalars (get_tile_block_id,
    # item, etc.) and any scalar arithmetic on them (addi of two block IDs).
    # Tuple types (from IfOp/LoopOp results) have their elements promoted.
    for inst in instructions(block)
        current_type = value_type(inst)
        current_type === nothing && continue
        is_token_type(current_type) && continue
        new_type = promote_scalar_type(CC.widenconst(current_type))
        new_type === nothing && continue
        inst[:type] = new_type
    end

    # Phase 5: Promote block argument types (loop IVs, carries).
    # BlockArgument is immutable, so we create a new one and replace all uses.
    for (i, arg) in enumerate(block.args)
        is_token_type(arg.type) && continue
        T = CC.widenconst(arg.type)
        T <: Tile && continue
        T <: Number || continue
        new_arg = BlockArgument(arg.id, Tile{T, Tuple{}})
        replace_uses!(block, arg, new_arg)
        block.args[i] = new_arg
    end
end

"""Promote scalar Number types to 0D Tile types. Returns the promoted type,
or `nothing` if no promotion needed. Also promotes Tuple element types."""
function promote_scalar_type(@nospecialize(T))
    T <: Number && return Tile{T, Tuple{}}
    # a Union or UnionAll of tuples passes `<: Tuple` but has no `parameters`
    if T isa DataType && T <: Tuple
        params = T.parameters
        any(Base.isvarargtype, params) && return nothing
        any_promoted = false
        new_params = Any[]
        for P in params
            P = CC.widenconst(P)
            if P <: Number && !(P <: Tile)
                any_promoted = true
                P = Tile{P, Tuple{}}
            end
            push!(new_params, P)
        end
        any_promoted || return nothing
        return Tuple{new_params...}
    end
    return nothing
end
