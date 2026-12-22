# Pass Pipeline
#
# Defines all IR passes and their execution order. Rewrite-based passes
# (`@rewrite` rule sets) are defined inline here; larger transforms live
# alongside this file under `transform/`, and dataflow analyses live under
# `analysis/`. `run_passes!` orchestrates the whole sequence.

#=============================================================================
 Print Fusion (rewrite)
=============================================================================#

# Fuse format_string (from string interpolation overlay) into print_tko.
# Julia lowers `print("hello $x")` → `print(string("hello ", x))`, which our
# overlays compile to `print_tko(format_string("hello ", x), "\n")`.
# This rule inlines format_string's args into the print_tko call.

const PRINT_FUSION_RULES = RewriteRule[
    @rewrite Intrinsics.print_tko(Intrinsics.format_string(~parts...), ~rest...) =>
             Intrinsics.print_tko(~parts..., ~rest...)
]

#=============================================================================
 FMA Fusion (rewrite)
=============================================================================#

# mul+add/sub → fma to reduce register pressure.
# Mirrors cuTile Python's fuse_mul_addsub in rewrite_patterns.py, which only
# fuses a multiply and an add/sub with the same rounding mode and flush-to-zero
# setting: the repeated `~m` binds the `FPMode` operand of both.

const FMA_RULES = RewriteRule[
    @rewrite Intrinsics.addf(one_use(Intrinsics.mulf(~x, ~y, ~m)), ~z, ~m) =>
            Intrinsics.fma(~x, ~y, ~z, ~m)
    @rewrite Intrinsics.addf(~z, one_use(Intrinsics.mulf(~x, ~y, ~m)), ~m) =>
            Intrinsics.fma(~x, ~y, ~z, ~m)
    @rewrite Intrinsics.subf(one_use(Intrinsics.mulf(~x, ~y, ~m)), ~z, ~m) =>
            Intrinsics.fma(~x, ~y, Intrinsics.negf(~z), ~m)
    @rewrite Intrinsics.subf(~z, one_use(Intrinsics.mulf(~x, ~y, ~m)), ~m) =>
            Intrinsics.fma(Intrinsics.negf(~x), ~y, ~z, ~m)
]

fma_fusion_pass!(sci::StructuredIRCode) = rewrite_patterns!(sci, FMA_RULES)

#=============================================================================
 Algebraic Simplification (rewrite)
=============================================================================#

# Cancel inverse addi/subi pairs: x+c-c → x, x-c+c → x.
# Repeated ~c binds enforce that both operands are the same value.

# Guard factory: check that the given bindings all resolve to the same constant
# value. Like MLIR's ConstantLikeMatcher: matches on attribute value, not SSA
# identity. Returns a guard function for use with @rewrite.
function same_const(keys::Symbol...)
    (match, driver) -> begin
        vals = map(keys) do k
            const_value(driver.constants, match.bindings[k])
        end
        all(!isnothing, vals) && allequal(vals)
    end
end

"""Commute addi/subi past a transparent op (reshape or broadcast) by recreating
the constant at the pre-transparent shape. The transparent op is determined from
the matched intermediate instruction, so one function handles both reshape and
broadcast patterns."""
function commute_arith_transparent(sci, block, inst, match, driver)
    x = match.bindings[:x]
    c = match.bindings[:c]

    scalar = const_value(driver.constants, c)
    scalar === nothing && return false

    # Don't commute when x is also a constant (would loop).
    const_value(driver.constants, x) !== nothing && return false

    x_type = value_type(block, x)
    x_type === nothing && return false
    xT = CC.widenconst(x_type)
    xT <: Tile || return false

    val = ssavalue(inst)
    root_func = driver.defs[val].func  # Intrinsics.subi or Intrinsics.addi

    # Determine transparent op (reshape or broadcast) from first operand
    inner_val = def_operands(driver.defs[val])[1]
    transparent_func = driver.defs[inner_val].func

    # Don't commute through identity ops (same shape in/out) — that's a
    # pointless restructuring that breaks pattern matching for other rules.
    # Identity transparent ops are handled by IDENTITY_RULES instead.
    inst_type = value_type(block, val)
    inst_type === nothing && return false
    size(CC.widenconst(inst_type)) == size(xT) && return false

    # Insert broadcast of the scalar to x's shape and register as constant
    x_shape = size(xT)
    bc_type = Tile{eltype(xT), Tuple{x_shape...}}
    bc = insert_before!(driver.rewriter, block, val,
                        Expr(:call, Intrinsics.broadcast, scalar, x_shape), bc_type;
                        flag=inferred_flags(Intrinsics.broadcast))
    # Side-inject the freshly synthesized constant into the dataflow result so
    # downstream pattern matches see it. Bypasses tmerge (this is a brand-new
    # SSA value, not a merge).
    driver.constants[ssavalue(bc)] = convert(eltype(xT), scalar)

    # Insert op(x, broadcast) with x's type
    op = insert_before!(driver.rewriter, block, val,
                        Expr(:call, root_func, x, ssavalue(bc)), xT;
                        flag=inferred_flags(root_func))

    # Replace root with transparent_op(op_result, s). Func changes
    # (subi/addi → reshape/broadcast), so recompute the flag from the new
    # func's declared effects — the inferred bits describe the OLD op.
    replace_stmt!(driver.rewriter, block, val,
                  Expr(:call, transparent_func, ssavalue(op), match.bindings[:s]);
                  flag=inferred_flags(transparent_func))
    push!(driver.worklist, val)
    add_users_to_worklist!(driver, val)
    return true
end

const ALGEBRA_RULES = RewriteRule[
    # SSA-identity cancellation: subi(addi(x, c), c) where c is the same SSA value
    @rewrite Intrinsics.subi(Intrinsics.addi(~x, ~c), ~c) => ~x
    @rewrite Intrinsics.addi(Intrinsics.subi(~x, ~c), ~c) => ~x

    # Constant-value cancellation: subi(addi(x, c0), c1) where c0 == c1 as values
    # (different SSA defs, same constant). Catches 1-based indexing patterns where
    # arange(N)+1 produces one broadcast(1) and gather's -1 produces another.
    # Generalizes MLIR's arith.addi/subi canonicalization for matching constants.
    @rewrite(Intrinsics.subi(Intrinsics.addi(~x, ~c0), ~c1) => ~x, same_const(:c0, :c1))
    @rewrite(Intrinsics.addi(Intrinsics.subi(~x, ~c0), ~c1) => ~x, same_const(:c0, :c1))

    # Nested cancellation: (a + (b + c)) - c → a + b
    # Catches arange pattern where iota+1 is added to an offset, then gather/scatter
    # subtracts 1: subi(addi(offset, addi(iota, 1)), 1) → addi(offset, iota).
    @rewrite(Intrinsics.subi(Intrinsics.addi(~a, Intrinsics.addi(~b, ~c0)), ~c1) =>
             Intrinsics.addi(~a, ~b), same_const(:c0, :c1))
    @rewrite(Intrinsics.addi(Intrinsics.subi(~a, Intrinsics.subi(~b, ~c0)), ~c1) =>
             Intrinsics.subi(~a, ~b), same_const(:c0, :c1))

    # Commute addi/subi through transparent ops (reshape, broadcast).
    # Moves arithmetic past the transparent op so cancellation rules above can fire.
    @rewriter Intrinsics.subi(Intrinsics.reshape(~x, ~s), ~c) => commute_arith_transparent
    @rewriter Intrinsics.addi(Intrinsics.reshape(~x, ~s), ~c) => commute_arith_transparent
    @rewriter Intrinsics.subi(Intrinsics.broadcast(~x, ~s), ~c) => commute_arith_transparent
    @rewriter Intrinsics.addi(Intrinsics.broadcast(~x, ~s), ~c) => commute_arith_transparent

    # muli identity: x * 1 → x. Drives the contiguous-axis stride fold in
    # gather/scatter offset chains: for a `TileArray` with `ArraySpec`
    # `contiguous=true`, `getfield(getfield(arg, :strides), 1)` is statically
    # `1` (recognised by `analyze_constants`), and constant analysis
    # propagates through `broadcast`/`reshape`/`from_scalar`. The fold drops
    # the `muli(idx, broadcast(1))` so the surviving offset has the
    # `idx + idx_other_axis * stride_other` shape that tileiras's
    # auto-vectorizer matches against — without it, the contiguous-axis
    # stride is a runtime value and consecutive lanes' addresses differ by
    # an unknown scalar, forcing scalar (`STG.E.U16`) stores instead of
    # wide vector (`STG.E.128`) stores. Mirrors Python cuTile's
    # `_gather_scatter_pointer_and_mask` static-stride skip
    # (`if static_stride == 1: offset_delta = ind`).
    @rewrite Intrinsics.muli(~x, $(1)) => ~x
    @rewrite Intrinsics.muli($(1), ~x) => ~x
]

algebra_pass!(sci::StructuredIRCode) = rewrite_patterns!(sci, ALGEBRA_RULES)

#=============================================================================
 Identity Fold (rewrite)
=============================================================================#

# Eliminate identity broadcasts and reshapes (same shape in/out). These are
# no-ops left behind by the broadcast system after scalar elimination.

function is_identity_op(match, driver)
    x = match.bindings[:x]
    val = first(match.matched_ssas)
    entry = driver.defs[val]
    in_t = value_type(entry.block, x)
    out_t = value_type(entry.block, val)
    in_t === nothing && return false
    out_t === nothing && return false
    in_T = CC.widenconst(in_t)
    out_T = CC.widenconst(out_t)
    in_T <: Tile && out_T <: Tile || return false
    return size(in_T) == size(out_T)
end

# Keep the check of an index that is a constant out of bounds, for codegen to
# report. Any other is removed before it can hide the index from an analysis.
function is_valid_or_dynamic_index(match, driver)
    index = const_value(driver.constants, match.bindings[:x])
    n = const_value(driver.constants, match.bindings[:n])
    return index === nothing || 0 <= index < n
end

const IDENTITY_RULES = RewriteRule[
    @rewrite(Intrinsics.broadcast(~x, ~shape) => ~x, is_identity_op)
    @rewrite(Intrinsics.reshape(~x, ~shape) => ~x, is_identity_op)
    @rewrite(Intrinsics.check_constant_index(~x, ~n, ~axis) => ~x, is_valid_or_dynamic_index)
]

#=============================================================================
 Comparison Strength Reduction (rewrite)
=============================================================================#

# (x + 1) <= y  →  x < y  for signed integers.
# Canonicalizes Julia's 1-based `arange(N) .+ 1 .<= limit` mask pattern
# into 0-based `arange(N) .< limit`, eliminating the tile-wide addi(iota, 1).

const COMPARISON_RULES = RewriteRule[
    # Direct: cmpi(addi(x, 1), y, <=, signed) → cmpi(x, y, <, signed)
    @rewrite Intrinsics.cmpi(Intrinsics.addi(~x, $(1)), ~y,
                              $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Signed)) =>
             Intrinsics.cmpi(~x, ~y, $(ComparisonPredicate.LessThan), $(Signedness.Signed))

    # Nested: cmpi(addi(a, addi(b, 1)), y, <=, signed) → cmpi(addi(a, b), y, <, signed)
    @rewrite(Intrinsics.cmpi(Intrinsics.addi(~a, Intrinsics.addi(~b, $(1))), ~y,
                              $(ComparisonPredicate.LessThanOrEqual), $(Signedness.Signed)) =>
             Intrinsics.cmpi(Intrinsics.addi(~a, ~b), ~y,
                              $(ComparisonPredicate.LessThan), $(Signedness.Signed)))
]

#=============================================================================
 Power Strength Reduction (rewrite)
=============================================================================#

# pow(x, 2) → mulf(x, x): replaces an expensive transcendental with a multiply.
# The MLIR Tile IR backend has no canonicalization for pow, so this is purely
# a Julia-level optimization. Applies to the variance computation in layernorm
# (centered_tx .^ 2.0f0). Uses a guard with == so it matches any float type
# (Float16, BFloat16, Float32, Float64, TFloat32). Integer-literal exponents
# (x .^ 2) are already handled by Julia's literal_pow → x*x → mulf(x, x).
# `pow` doesn't honour `@fpmode`, so the multiply gets the default mode rather
# than that of the enclosing scope.

function is_pow_two(match, driver)
    c = const_value(driver.constants, match.bindings[:exp])
    # `invokelatest`: `==` on extension scalar types is defined after the
    # world the pipeline runs in (see `lookup_dtype!`).
    c !== nothing && Base.invokelatest(==, c, 2)::Bool
end

const POWER_RULES = RewriteRule[
    @rewrite(Intrinsics.pow(~x, ~exp) => Intrinsics.mulf(~x, ~x, $(FPMode())), is_pow_two)
]

#=============================================================================
 Combined Rule Set
=============================================================================#

# Phase split: normalization runs to fixpoint *before* fusion sees the IR.
#
# This way FMA rules never see a `subf(broadcast(mulf), broadcast(mulf))`
# with only one of the identity broadcasts eliminated, where the asymmetric
# rule 4 (`fma(neg(x), y, z)`) would fire instead of rule 3
# (`fma(x, y, neg(z))`, what Python's `fuse_mul_addsub` produces), regardless
# of the order in which the driver visits instructions.
const NORMALIZATION_RULES = RewriteRule[
    IDENTITY_RULES...,
    ALGEBRA_RULES...,
    COMPARISON_RULES...,
    POWER_RULES...,
]

#=============================================================================
 Pass Pipeline
=============================================================================#

"""
    run_passes!(sci::StructuredIRCode; alias_groups=(), const_argtypes=nothing,
                fpmode=FPMode(), world=nothing, region_body=false) -> (DivByInfo, BoundsInfo)

Run the full pass pipeline on a StructuredIRCode. Called for both
kernel and subprogram compilation. `alias_groups` lists the kernel arrays the
launch found overlapping; see `AliasGroups`. `const_argtypes` holds the
kernel's constant arguments, and `fpmode` the mode a subprogram inherits from
the operation it is compiled for. `world` is the world `sci` was inferred in.
`region_body` is set for the body of a reduce or scan, whose branches are
flattened into `select`s. Returns the divisibility / bounds
dataflow results; the caller stores them on the `CGCtx` so consumer-op
codegen (`make_tensor_view`, `load_ptr_tko`, `store_ptr_tko`) can
derive per-operand `AssumePredicate` chains on demand via
`op_predicates` (analysis/assume.jl).
"""
Base.@nospecializeinfer function run_passes!(sci::StructuredIRCode;
                                             @nospecialize(alias_groups::AliasGroups=()),
                                             @nospecialize(const_argtypes::Union{Vector{Any}, Nothing}=nothing),
                                             fpmode::FPMode=FPMode(),
                                             world::Union{UInt, Nothing}=nothing,
                                             region_body::Bool=false)
    # First, so that every later pass sees branches that yield: the token pass
    # extends the yields, and if-conversion only flattens arms that yield.
    hoist_returns!(sci.entry)
    lower_throws!(sci; world, const_argtypes)
    resolve_boundscheck!(sci)
    canonicalize!(sci)
    # No current rewrite rule makes a branch condition newly constant, so the
    # fold only needs to run here, before normalization and token threading.
    fold_constant_branches!(sci)
    # Before if-conversion, the rewrites, CSE and LICM, which merge, move or
    # fuse floating-point operations, and after the fold, so that settings in
    # discarded branches don't matter.
    resolve_fpmodes!(sci, fpmode; const_argtypes)
    forward_if_projections!(sci)
    eliminate_loop_guards!(sci)
    # After the fold, so that arms holding a constant branch (`@boundscheck`)
    # can be flattened.
    if_convert!(sci; region_body)

    rewrite_patterns!(sci, PRINT_FUSION_RULES)

    constants = analyze_constants(sci)
    rewrite_patterns!(sci, NORMALIZATION_RULES; constants)
    rewrite_patterns!(sci, FMA_RULES; constants)

    # Common-subexpression elimination. Runs after the rewrite pass so
    # algebraic equivalences (`x+c-c → x`, etc.) and FMA fusions have
    # already canonicalised; CSE then collapses what's left. Runs
    # before alias analysis so the alias map is built over the
    # deduplicated form. The dedup naturally extends to TileViews and
    # the `getfield(arg, :ptr|:sizes|:strides)` chains that feed them,
    # which is what downstream consumers (codegen assume wraps, LICM)
    # benefit from most.
    cse_pass!(sci)

    alias_info = analyze_aliases(sci; alias_groups)

    token_order_pass!(sci, alias_info)

    assign_rng_streams!(sci)
    lower_rng_state!(sci)

    licm_pass!(sci)

    # Run dataflow analyses. Pure: does *not* mutate the SCI — the
    # codegen consumer ops query these on demand to derive each
    # operand's `AssumePredicate` chain.
    divby_info  = analyze_divisibility(sci)
    bounds_info = analyze_bounds(sci)

    # Attach `no_signed_wrap` / `no_unsigned_wrap` flags to integer
    # arithmetic where the bounds analysis proves the result fits in
    # the destination width. Reuses the same `bounds_info` result;
    # mutates `addi`/`subi`/`muli` Exprs in place by appending an
    # `IntegerOverflow.T` operand that the codegen forwards as the
    # encoder's overflow kwarg.
    no_wrap_pass!(sci, bounds_info)

    dce_pass!(sci)

    return divby_info, bounds_info
end
