# Canonicalization Passes
#
# Imperative passes that canonicalize the IR before optimization.

function canonicalize!(ir::R.IR)
    scalar_elim_pass!(ir)
    lower_intr_pass!(ir)
end


#=============================================================================
 Intrinsics lowering
=============================================================================#

# Lowers Julia Core intrinsics and builtins to cuTile Intrinsics.

# Require matching element types for both operands.
same_eltype(a::Symbol, b::Symbol) = (match, driver) ->
    eltype(R.operand_type(driver.ir, match.bindings[a])) ===
    eltype(R.operand_type(driver.ir, match.bindings[b]))

const INTRINSIC_RULES = R.RewriteRule[
    # Integer arithmetic
    R.@rewrite Core.Intrinsics.add_int(~x, ~y) => k"tile.addi"(~x, ~y)
    R.@rewrite Core.Intrinsics.sub_int(~x, ~y) => k"tile.subi"(~x, ~y)
    R.@rewrite Core.Intrinsics.mul_int(~x, ~y) => k"tile.muli"(~x, ~y)
    R.@rewrite Core.Intrinsics.neg_int(~x)     => k"tile.negi"(~x)
    # the remainder of the `steprange_last` overlay
    R.@rewrite Core.Intrinsics.urem_int(~x, ~y) => k"tile.remi"(~x, ~y, $(Signedness.Unsigned))
    # the wider counters of `R.exclusive_loops!`
    R.@rewrite Core.Intrinsics.sext_int(~T, ~x) => k"tile.exti"(~x, ~T, $(Signedness.Signed))
    R.@rewrite Core.Intrinsics.zext_int(~T, ~x) => k"tile.exti"(~x, ~T, $(Signedness.Unsigned))
    R.@rewrite Core.Intrinsics.trunc_int(~T, ~x) => k"tile.trunci"(~x, ~T)

    # Integer comparison
    R.@rewrite Core.Intrinsics.slt_int(~x, ~y) =>
            k"tile.cmpi"(~x, ~y, $(ComparisonPredicate.LessThan), $(Signedness.Signed))
    R.@rewrite Core.Intrinsics.sle_int(~x, ~y) =>
            k"tile.cmpi"(~x, ~y, $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Signed))
    R.@rewrite Core.Intrinsics.ult_int(~x, ~y) =>
            k"tile.cmpi"(~x, ~y, $(ComparisonPredicate.LessThan), $(Signedness.Unsigned))
    R.@rewrite Core.Intrinsics.ule_int(~x, ~y) =>
            k"tile.cmpi"(~x, ~y, $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Unsigned))

    # Bitwise
    R.@rewrite Core.Intrinsics.and_int(~x, ~y) => k"tile.andi"(~x, ~y)
    R.@rewrite Core.Intrinsics.or_int(~x, ~y)  => k"tile.ori"(~x, ~y)
    R.@rewrite Core.Intrinsics.xor_int(~x, ~y) => k"tile.xori"(~x, ~y)

    # Keep Julia's `not_int(x === y)` until loop promotion has recognized
    # the range emptiness test. Then emit one integer comparison.
    R.@rewrite(Core.Intrinsics.not_int(one_use(k"tile.egal"(~x::Union{ScalarInt, Tile{<:ScalarInt}},
                                                            ~y::Union{ScalarInt, Tile{<:ScalarInt}}))) =>
               k"tile.cmpi"(~x, ~y, $(ComparisonPredicate.NotEqual), $(Signedness.Signed)),
               same_eltype(:x, :y))

    # not_int: xori with all-ones constant (type-dependent). Unlike the binary
    # bitwise ops above, the constant makes these rules type-directed, so each
    # one has to admit the scalar form too (`!` on a Bool, `~` on an integer).
    R.@rewrite Core.Intrinsics.not_int(~x::Union{Bool, Tile{Bool}})     => k"tile.xori"(~x, $(true))
    R.@rewrite Core.Intrinsics.not_int(~x::Union{Int32, Tile{Int32}})   => k"tile.xori"(~x, $(Int32(-1)))
    R.@rewrite Core.Intrinsics.not_int(~x::Union{Int64, Tile{Int64}})   => k"tile.xori"(~x, $(Int64(-1)))
    R.@rewrite Core.Intrinsics.not_int(~x::Union{UInt32, Tile{UInt32}}) => k"tile.xori"(~x, $(~UInt32(0)))
    R.@rewrite Core.Intrinsics.not_int(~x::Union{UInt64, Tile{UInt64}}) => k"tile.xori"(~x, $(~UInt64(0)))

    # Float arithmetic
    R.@rewrite Core.Intrinsics.add_float(~x, ~y) => k"tile.addf"(~x, ~y)
    R.@rewrite Core.Intrinsics.sub_float(~x, ~y) => k"tile.subf"(~x, ~y)
    R.@rewrite Core.Intrinsics.mul_float(~x, ~y) => k"tile.mulf"(~x, ~y)
    R.@rewrite Core.Intrinsics.div_float(~x, ~y) => k"tile.divf"(~x, ~y)
    R.@rewrite Core.Intrinsics.neg_float(~x)     => k"tile.negf"(~x)
    # `muladd` may be computed fused (rounded once) or as a multiply and an add;
    # Tile IR has a native `fma`, so always fuse.
    R.@rewrite Core.Intrinsics.muladd_float(~x, ~y, ~z) => k"tile.fma"(~x, ~y, ~z)
    # Base's `asin` and `acos` call `sqrt_llvm` directly.
    R.@rewrite Core.Intrinsics.sqrt_llvm(~x) => k"tile.sqrt"(~x)

    # Float comparison
    R.@rewrite Core.Intrinsics.lt_float(~x, ~y) =>
            k"tile.cmpf"(~x, ~y, $(ComparisonPredicate.LessThan))
    R.@rewrite Core.Intrinsics.le_float(~x, ~y) =>
            k"tile.cmpf"(~x, ~y, $(ComparisonPredicate.LessThanOrEqual))
    R.@rewrite Core.Intrinsics.eq_float(~x, ~y) =>
            k"tile.cmpf"(~x, ~y, $(ComparisonPredicate.Equal))
    R.@rewrite Core.Intrinsics.ne_float(~x, ~y) =>
            k"tile.cmpf"(~x, ~y, $(ComparisonPredicate.NotEqual), $(ComparisonOrdering.Unordered))

    # Bitcast (reinterpret): Core.Intrinsics.bitcast(T, x) → Intrinsics.bitcast(x, T)
    R.@rewrite Core.Intrinsics.bitcast(~T, ~x) => k"tile.bitcast"(~x, ~T)

    # Builtins
    R.@rewrite (===)(~x, ~y) => k"tile.egal"(~x, ~y)
    R.@rewrite Core.ifelse(~c, ~x, ~y) => k"tile.select"(~c, ~x, ~y)
]

lower_intr_pass!(ir::R.IR) = R.rewrite!(ir, INTRINSIC_RULES; result_type = tile_result_type)

# A nested elementwise rewrite takes the type of its first SSA operand.
# Convert scalar kernel arguments to zero-dimensional tiles. If there are
# only literals, prefer the first number's type (as in `negf(1.0f0)` during
# FMA fusion). Otherwise fall back to the original result type.
function tile_result_type(d, @nospecialize(f), args, root::IRValue)
    for o in args
        o isa IRValue && return boundary_jltype(R.type(d.ir, o))
    end
    for o in args
        o isa Literal && o.value isa Number && return boundary_jltype(typeof(o.value))
    end
    return R.type(d.ir, root)
end


#=============================================================================
 Scalar Elimination
=============================================================================#

# Install TileLayer before converting calls and replacing scalar types.
# A function lifted over a tile (`f.(tile)` or `map(f, tile)`) still contains
# scalar code operating on `to_scalar` results. Forward the original tiles
# and propagate their shapes through the nested regions. If-conversion
# later flattens branches with shaped conditions.
#
# After conversion, scalars remain only as literals and kernel arguments.
# Codegen turns the latter into tiles at the kernel boundary.

function scalar_elim_pass!(ir::R.IR)
    R.batch!(ir) do
        R.setlayer!(ir, TileLayer())
        convert_calls!(ir)

        # Nested regions can use these results before shape propagation visits them.
        eliminate_calls!(ir, Intrinsics.to_scalar)

        propagate_tile_types!(ir, ROOT)
        fill_unshaped_values!(ir)

        # A scalar independent of the inputs may still need broadcasting.
        fill_unshaped_results!(ir)
        eliminate_calls!(ir, Intrinsics.from_scalar)

        promote_scalar_types!(ir)
    end
end

# Replace every call to `func` with its first operand.
function eliminate_calls!(ir::R.IR, func)
    R.walk(ir) do op
        callee(ir, op) === func || return
        R.replace!(ir, op => (R.operands(ir, op, :args)[1],))
    end
end

# A lifted function that ignores its input, such as `map(x -> 0f0, tile)`,
# returns a scalar. Fill the target shape explicitly in this case.
function fill_unshaped_results!(ir::R.IR)
    R.walk(ir) do op
        callee(ir, op) === Intrinsics.from_scalar || return
        T = CC.widenconst(R.type(ir, result(ir, op)))
        is_shaped_tile_type(T) || return
        x = R.operands(ir, op, :args)[1]
        is_shaped_tile_type(tile_operand_type(ir, x)) && return
        replace_call!(ir, op, Intrinsics.constant, Literal(size(T)), x, Literal(eltype(T));
                      types = (T,))
    end
end

# Find the broadcast shape, leaving incompatible shapes for codegen to
# diagnose. Delay promotion of scalars until all loop carries have their
# final shapes. An operand that looks scalar on the first pass may grow
# a shape when a backedge supplies a tile.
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

# Type of an operand (`Any` when unknown), or `nothing` for tokens.
function tile_operand_type(ir::R.IR, @nospecialize(x))
    T = R.operand_type(ir, x)
    is_token_type(T) ? nothing : CC.widenconst(T)
end

# Operations that consumed to_scalar results still have scalar types but now receive
# tile-typed operands; give them the broadcast shape of those operands. Regions are
# visited in program order, so values defined outside a region are typed before the
# region uses them.
function propagate_tile_types!(ir::R.IR, r::Region)
    for op in R.ops(ir, r)
        if is_loop(R.kind(ir, op))
            propagate_loop_types!(ir, op)
            continue
        elseif R.ownsregions(R.kind(ir, op))
            foreach(sub -> propagate_tile_types!(ir, sub), R.regions(ir, op))
            R.kind(ir, op) == k"core.if" && propagate_if_types!(ir, op)
            continue
        end

        func = callee(ir, op)
        func === nothing && continue
        ops = R.operands(ir, op, :args)

        # isa is a scalar type check, not a tile operation — its result shape
        # should not inherit from operands. (On Julia nightly, InferenceCache
        # interactions can leave isa unresolved in the IR; see _combine_masks.)
        func === isa && continue

        v = result(ir, op)
        current_type = R.type(ir, v)
        is_token_type(current_type) && continue
        T = CC.widenconst(current_type)
        T <: Tile && continue     # already tile-typed
        T <: Number || continue   # only promote scalar number types

        # A field of a tuple that carries its own shape.
        if func === getfield && length(ops) >= 2 && (i = constant_operand(ir, ops[2])) isa Int
            PT = tile_operand_type(ir, ops[1])
            if PT isa DataType && PT <: Tuple && 1 <= i <= length(PT.parameters)
                FT = CC.widenconst(PT.parameters[i])
                FT <: Tile{T} && R.settype!(ir, v, FT)
                continue
            end
        end

        shape = broadcast_tile_shape(tile_operand_type(ir, o) for o in ops)
        shape === nothing && continue
        R.settype!(ir, v, Tile{T, Tuple{shape...}})
    end
end

# Give each scalar result of an `if` the broadcast shape of the values its arms
# yield. A shaped condition will be flattened into selects, whose result
# also has the condition's shape.
function propagate_if_types!(ir::R.IR, op::Op)
    cond_type = tile_operand_type(ir, R.operand(ir, op, :cond))
    for (i, v) in enumerate(R.results(ir, op))
        P = CC.widenconst(R.type(ir, v))
        P <: Number && !(P <: Tile) || continue
        types = Any[cond_type]
        for arm in R.regions(ir, op)
            term = R.terminator(ir, arm)
            R.kind(ir, term) == k"core.yield" && i <= length(R.operands(ir, term)) &&
                push!(types, tile_operand_type(ir, R.operands(ir, term)[i]))
        end
        shape = broadcast_tile_shape(types)
        shape === nothing || R.settype!(ir, v, Tile{P, Tuple{shape...}})
    end
end

is_loop(k::R.Kind) = k == k"scf.for" || k == k"core.loop" || k == k"scf.while"

# A loop carry can start as a scalar and receive a tile on a backedge.
# Retype the body until all carries stabilize. In a lifted function each
# carry can acquire the common shape only once. Propagate shapes to loop
# results as well. Codegen enforces scalar bounds and conditions.
function propagate_loop_types!(ir::R.IR, op::Op)
    while true
        foreach(sub -> propagate_tile_types!(ir, sub), R.regions(ir, op))
        changed = false
        for r in R.regions(ir, op)
            changed |= widen_to_inputs!(ir, R.entry(r))
        end
        changed || break
    end
    widen_to_inputs!(ir, R.completion(op))
end

# Infer argument and result shapes from incoming transfers. An owner-defined
# counter has no input and stays scalar. Return whether any type changed.
function widen_to_inputs!(ir::R.IR, target::R.Target)
    vals = R.signature(ir, target)
    types = [Any[] for _ in vals]
    for tr in R.incoming(ir, target), (i, (_, u)) in enumerate(R.bindings(ir, tr))
        u === nothing || push!(types[i], tile_operand_type(ir, R.operand(ir, u)))
    end
    changed = false
    for (v, ts) in zip(vals, types)
        T = R.type(ir, v)
        is_token_type(T) && continue
        T = CC.widenconst(T)
        T <: Number && !(T <: Tile) || continue
        shape = broadcast_tile_shape(ts)
        shape === nothing && continue
        R.settype!(ir, v, Tile{T, Tuple{shape...}})
        changed = true
    end
    return changed
end

# A shaped carry or result can still receive a scalar on one path. For
# example, `c ? x + 1 : 0` supplies a constant on the false path. Wait until
# enclosing loop carries have their final shapes before filling these slots.
# Branches with shaped conditions become selects that broadcast automatically.
function fill_unshaped_values!(ir::R.IR)
    owners = Op[]
    R.walk(op -> R.ownsregions(R.kind(ir, op)) && push!(owners, op), ir)
    for op in owners
        k = R.kind(ir, op)
        if k == k"core.if"
            is_shaped_condition(ir, R.operand(ir, op, :cond)) && continue
            fill_unshaped_inputs!(ir, R.completion(op))
        elseif is_loop(k)
            foreach(r -> fill_unshaped_inputs!(ir, R.entry(r)), R.regions(ir, op))
            fill_unshaped_inputs!(ir, R.completion(op))
        end
    end
end

# Fill scalar inputs at the transfer site. Tile inputs already have the
# required shape because map and broadcast supply a common input shape.
function fill_unshaped_inputs!(ir::R.IR, target::R.Target)
    fills = Tuple{Op, R.Use, Any}[]
    for tr in R.incoming(ir, target), (v, u) in R.bindings(ir, tr)
        u === nothing && continue
        T = CC.widenconst(R.type(ir, v))
        is_shaped_tile_type(T) || continue
        x = R.operand(ir, u)
        x isa Absent && continue
        is_shaped_tile_type(tile_operand_type(ir, x)) && continue
        push!(fills, (R.source_op(tr), u, T))
    end
    for (src, u, T) in fills
        x = R.operand(ir, u)
        is_shaped_tile_type(tile_operand_type(ir, x)) && continue
        fill = insert_call!(ir, R.before(src), Intrinsics.constant, Literal(size(T)), x,
                            Literal(eltype(T)); type = T)
        R.setoperand!(ir, u, result(ir, fill))
    end
end

is_shaped_tile_type(@nospecialize(T)) = T isa DataType && T <: Tile && !isempty(size(T))

# Promote any remaining scalar Number types to 0D tiles: intrinsics that natively
# return scalars (get_tile_block_id, item, etc.), scalar arithmetic on them (addi of two
# block IDs), the results of control flow and its regions' arguments (loop counters,
# carries). Tuple types have their elements promoted.
function promote_scalar_types!(ir::R.IR)
    promote!(v) = (T = R.type(ir, v);
                   is_token_type(T) || (new = promote_scalar_type(CC.widenconst(T));
                                        new === nothing || R.settype!(ir, v, new)))
    R.walk(ir) do op
        foreach(promote!, R.results(ir, op))
        for r in R.regions(ir, op)
            foreach(promote!, R.arguments(ir, r))
        end
    end
end

"""Promote numbers and numeric tuple elements to zero-dimensional tiles.
Return `nothing` when no type changes. Preserve `Union{}` so that a call
that never returns remains visible to dead-code elimination."""
function promote_scalar_type(@nospecialize(T))
    T === Union{} && return nothing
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
