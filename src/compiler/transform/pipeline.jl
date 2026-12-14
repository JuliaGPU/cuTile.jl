# Rewrite rules and pass order for kernels and subprograms.

#=============================================================================
 Print Fusion (rewrite)
=============================================================================#

# Julia's string interpolation introduces a `format_string` call.
# Pass the pieces directly to `print_tko`.

const PRINT_FUSION_RULES = R.RewriteRule[
    R.@rewrite k"tile.print_tko"(k"tile.format_string"(~parts...), ~rest...) =>
             k"tile.print_tko"(~parts..., ~rest...)
]

#=============================================================================
 FMA Fusion (rewrite)
=============================================================================#

# Match cuTile Python's `fuse_mul_addsub`. Binding `~m` twice requires both
# operations to use the same rounding mode and flush-to-zero setting.

const FMA_RULES = R.RewriteRule[
    R.@rewrite k"tile.addf"(one_use(k"tile.mulf"(~x, ~y, ~m)), ~z, ~m) =>
            k"tile.fma"(~x, ~y, ~z, ~m)
    R.@rewrite k"tile.addf"(~z, one_use(k"tile.mulf"(~x, ~y, ~m)), ~m) =>
            k"tile.fma"(~x, ~y, ~z, ~m)
    R.@rewrite k"tile.subf"(one_use(k"tile.mulf"(~x, ~y, ~m)), ~z, ~m) =>
            k"tile.fma"(~x, ~y, k"tile.negf"(~z), ~m)
    R.@rewrite k"tile.subf"(~z, one_use(k"tile.mulf"(~x, ~y, ~m)), ~m) =>
            k"tile.fma"(k"tile.negf"(~x), ~y, ~z, ~m)
]



#=============================================================================
 Algebraic Simplification (rewrite)
=============================================================================#

# Accept distinct SSA values if they represent the same known constant.
function same_const(keys::Symbol...)
    (match, driver) -> begin
        vals = map(keys) do k
            const_value(driver.context, match.bindings[k])
        end
        all(!isnothing, vals) && allequal(vals)
    end
end

"""Move integer arithmetic before a reshape or broadcast. Recreate the
constant at the input shape so earlier additions and subtractions can cancel."""
function commute_arith_transparent(d, op, match)
    ir = d.ir
    x = match.bindings[:x]
    c = match.bindings[:c]

    scalar = const_value(d.context, c)
    scalar === nothing && return false

    # Moving one constant past another would let the rule fire indefinitely.
    const_value(d.context, x) !== nothing && return false

    xT = CC.widenconst(R.operand_type(ir, x))
    xT <: Tile || return false

    root = R.kind(ir, op)  # tile.subi or tile.addi

    transparent = R.kind(ir, match.ops[2])

    # Leave same-shape operations to the identity rules.
    size(R.type(ir, result(ir, op))) == size(xT) && return false

    x_shape = size(xT)
    bc = insert!(d, R.before(op), k"tile.broadcast", scalar, x_shape;
                 type = Tile{eltype(xT), Tuple{x_shape...}})
    # Record the new constant so later rules can use it without rerunning analysis.
    d.context[bc] = convert(eltype(xT), scalar)

    new = insert!(d, R.before(op), root, x, bc; type = xT)
    R.replace!(d, op, transparent, new, match.bindings[:s])
    return true
end

const ALGEBRA_RULES = R.RewriteRule[
    # Repeated `~c` matches the same SSA value.
    R.@rewrite k"tile.subi"(k"tile.addi"(~x, ~c), ~c) => ~x
    R.@rewrite k"tile.addi"(k"tile.subi"(~x, ~c), ~c) => ~x

    # `arange` adds one and gather subtracts it. Each may use a separate
    # broadcast of the same constant.
    R.@rewrite(k"tile.subi"(k"tile.addi"(~x, ~c0), ~c1) => ~x, same_const(:c0, :c1))
    R.@rewrite(k"tile.addi"(k"tile.subi"(~x, ~c0), ~c1) => ~x, same_const(:c0, :c1))

    # Cancel the same pair when the index also includes an offset.
    R.@rewrite(k"tile.subi"(k"tile.addi"(~a, k"tile.addi"(~b, ~c0)), ~c1) =>
             k"tile.addi"(~a, ~b), same_const(:c0, :c1))
    R.@rewrite(k"tile.addi"(k"tile.subi"(~a, k"tile.subi"(~b, ~c0)), ~c1) =>
             k"tile.subi"(~a, ~b), same_const(:c0, :c1))

    # Expose cancellations hidden by shape changes.
    R.@rewriter k"tile.subi"(k"tile.reshape"(~x, ~s), ~c) => commute_arith_transparent
    R.@rewriter k"tile.addi"(k"tile.reshape"(~x, ~s), ~c) => commute_arith_transparent
    R.@rewriter k"tile.subi"(k"tile.broadcast"(~x, ~s), ~c) => commute_arith_transparent
    R.@rewriter k"tile.addi"(k"tile.broadcast"(~x, ~s), ~c) => commute_arith_transparent

    # A contiguous axis has unit stride. Removing the multiply exposes
    # `idx + other_idx * other_stride` to the tileiras vectorizer, which
    # can then combine stores from adjacent lanes.
    R.@rewrite k"tile.muli"(~x, $(1)) => ~x
    R.@rewrite k"tile.muli"($(1), ~x) => ~x
]



#=============================================================================
 Identity Fold (rewrite)
=============================================================================#

# Scalar elimination can leave broadcasts and reshapes that preserve the input shape.

function is_identity_op(match, driver)
    x = match.bindings[:x]
    in_t = R.operand_type(driver.ir, x)
    out_t = R.type(driver.ir, result(driver.ir, first(match.ops)))
    out_t === nothing && return false
    in_T = CC.widenconst(in_t)
    out_T = CC.widenconst(out_t)
    in_T <: Tile && out_T <: Tile || return false
    return size(in_T) == size(out_T)
end

const IDENTITY_RULES = R.RewriteRule[
    R.@rewrite(k"tile.broadcast"(~x, ~shape) => ~x, is_identity_op)
    R.@rewrite(k"tile.reshape"(~x, ~shape) => ~x, is_identity_op)
]

#=============================================================================
 Comparison Strength Reduction (rewrite)
=============================================================================#

# (x + 1) <= y is equivalent to x < y unless the addition wraps to
# typemin. The same test on the outer sum covers a + (b + 1).
function can_decrement_sum(match, driver)
    add = match.ops[2]
    T = result_eltype(driver.ir, add)
    T !== nothing && T <: Signed || return false
    lo = bounds(driver.context, result(driver.ir, add)).lo
    return lo !== nothing && lo > typemin(T)
end

const COMPARISON_RULES = R.RewriteRule[
    R.@rewrite(k"tile.cmpi"(k"tile.addi"(~x, $(1)), ~y,
                            $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Signed)) =>
               k"tile.cmpi"(~x, ~y, $(ComparisonPredicate.LessThan), $(Signedness.Signed)),
               can_decrement_sum)
    R.@rewrite(k"tile.cmpi"(k"tile.addi"(~a, k"tile.addi"(~b, $(1))), ~y,
                            $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Signed)) =>
               k"tile.cmpi"(k"tile.addi"(~a, ~b), ~y,
                            $(ComparisonPredicate.LessThan), $(Signedness.Signed)),
               can_decrement_sum)
]

#=============================================================================
 Power Strength Reduction (rewrite)
=============================================================================#

# Lower `x .^ 2.0f0` to a multiply, as in the variance calculation in
# layernorm. Julia already handles integer exponents via `literal_pow`.
# Compare by value to accept any floating-point type. Since `pow` ignores
# `@fpmode`, the multiply must use the default mode.

function is_pow_two(match, driver)
    c = const_value(driver.context, match.bindings[:exp])
    # Scalar extensions can define `==` after the compiler's frozen world.
    c !== nothing && Base.invokelatest(==, c, 2)::Bool
end

const POWER_RULES = R.RewriteRule[
    R.@rewrite(k"tile.pow"(~x, ~exp) => k"tile.mulf"(~x, ~x, $(FPMode())), is_pow_two)
]

#=============================================================================
 Combined Rule Set
=============================================================================#

# Finish normalization before FMA fusion. For a difference of two products,
# eliminating only one identity broadcast could fuse the other product first.
# Expose both so fusion consistently prefers `fma(x, y, neg(z))`.
const NORMALIZATION_RULES = R.RewriteRule[
    IDENTITY_RULES...,
    ALGEBRA_RULES...,
    POWER_RULES...,
]

#=============================================================================
 Pass Pipeline
=============================================================================#

# `constants` answers literal patterns and supplies the default guard context.
function rewrite_patterns!(ir::R.IR, rules::Vector{R.RewriteRule}; constants=nothing,
                           context=constants)
    constant = constants === nothing ? nothing :
               (d, v) -> (c = const_value(constants, v); c === nothing ? nothing : Some(c))
    R.rewrite!(ir, rules; constant, context, result_type = tile_result_type)
end

"""
    run_passes!(ir; alias_groups=(), const_argtypes=nothing, fpmode=FPMode(),
                world=nothing) -> (DivByInfo, BoundsInfo)

Run the passes on structured IR from `emit_structured`. For kernels,
`alias_groups` records arrays that overlap at launch and `const_argtypes`
holds constant arguments. Subprograms inherit `fpmode` from the enclosing
operation. `world` identifies the world used for inference.

Return divisibility and bounds facts. Codegen uses them to derive
`AssumePredicate` chains for individual operands via `op_predicates`.
"""
Base.@nospecializeinfer function run_passes!(ir::R.IR;
                                             @nospecialize(alias_groups::AliasGroups=()),
                                             @nospecialize(const_argtypes::Union{Vector{Any}, Nothing}=nothing),
                                             fpmode::FPMode=FPMode(),
                                             world::Union{UInt, Nothing}=nothing)
    # Token threading extends branch yields, and if-conversion requires them.
    hoist_returns!(ir)
    lower_throws!(ir; world, const_argtypes)
    resolve_boundscheck!(ir)
    canonicalize!(ir)
    # No current rewrite rule makes a branch condition newly constant, so the
    # fold only needs to run here, before normalization and token threading.
    fold_constant_branches!(ir)
    # Ignore settings on discarded paths. Resolve the remaining modes before
    # moving, merging or fusing floating-point operations.
    resolve_fpmodes!(ir, fpmode; const_argtypes)
    forward_if_projections!(ir)
    eliminate_loop_guards!(ir)
    if_convert!(ir)

    rewrite_patterns!(ir, PRINT_FUSION_RULES)

    constants = analyze_constants(ir)
    rewrite_patterns!(ir, NORMALIZATION_RULES; constants)
    rewrite_patterns!(ir, FMA_RULES; constants)

    # Merge equivalent views and field accesses before computing aliases.
    R.cse!(ir)

    alias_info = analyze_aliases(ir; alias_groups)

    token_order_pass!(ir, alias_info)

    assign_rng_streams!(ir)
    lower_rng_state!(ir)
    # A load can leave a loop only if it is safe to speculate and its
    # ordering token comes from outside the loop.
    R.licm!(ir)

    # Comparison rewrites need bounds to rule out wrapping increments.
    divby_info = analyze_divisibility(ir)
    bounds_info = analyze_bounds(ir)
    rewrite_patterns!(ir, COMPARISON_RULES; constants, context=bounds_info)

    # Reuse the bounds to mark integer operations whose results fit.
    no_wrap_pass!(ir, bounds_info)

    R.dce!(ir)

    return divby_info, bounds_info
end
