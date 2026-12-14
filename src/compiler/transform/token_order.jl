# Order memory operations with explicit Tile IR tokens. Like cuTile Python's
# `token_order_pass`, track two tokens per alias set. LAST_STORE records
# stores that a load must wait for. LAST_OP also joins outstanding loads,
# so a store waits for all accesses to potentially overlapping memory.
# A release waits for every alias set. Acquires and grid dependency waits
# update a global token that all subsequent accesses consume.
#
# First summarize each region's memory effects. Then thread the affected
# tokens through loops and branches as ordinary SSA values. Each transfer
# passes the tokens current at its terminator to the destination.


#=============================================================================
 Per-region memory effects
=============================================================================#

# The effect of an individual operation comes from analysis/effects.jl.
# Here we summarize effects by region and alias set.

"""
    MemoryEffects

Per-region summary of which alias sets are read/written, in the order of the
region's first access to each (see `TokenMap` on why the order matters).
"""
struct MemoryEffects
    effects::OrderedDict{AliasSet, MemoryEffect}
    has_acquire::Bool
end

MemoryEffects() = MemoryEffects(OrderedDict{AliasSet, MemoryEffect}(), false)

function Base.union(a::MemoryEffects, b::MemoryEffects)
    result = OrderedDict{AliasSet, MemoryEffect}()
    for (k, v) in a.effects; result[k] = v; end
    for (k, v) in b.effects
        result[k] = max(get(result, k, MEM_NONE), v)
    end
    return MemoryEffects(result, a.has_acquire | b.has_acquire)
end

const EMPTY_MEMORY_EFFECTS = MemoryEffects()

function compute_region_memory_effects!(ir::R.IR, r::Region, alias_info::AliasInfo,
                                        cache::Dict{Region, MemoryEffects})
    haskey(cache, r) && return cache[r]
    effects = MemoryEffects()
    for op in R.ops(ir, r)
        if R.ownsregions(R.kind(ir, op))
            for b in R.regions(ir, op)
                effects = union(effects, compute_region_memory_effects!(ir, b, alias_info, cache))
            end
        else
            resolved_func = callee(ir, op)
            resolved_func === nothing && continue
            operands = R.operands(ir, op, :args)
            mem_effect = classify_memory_op(resolved_func)
            mem_effect == MEM_NONE && continue
            alias_set = isempty(operands) ? ALIAS_UNIVERSE :
                                           alias_class(alias_info, first(operands))
            effects.effects[alias_set] = max(get(effects.effects, alias_set, MEM_NONE), mem_effect)
            mo = extract_memory_order(ir, resolved_func, operands)
            if has_acquire_order(mo) || resolved_func === Intrinsics.gdc_wait_tko
                effects = MemoryEffects(effects.effects, true)
            end
        end
    end
    cache[r] = effects
    return effects
end

#=============================================================================
 Token map
=============================================================================#

function collect_join_tokens_ir(token_key::TokenKey, token_map::TokenMap,
                                memory_order=nothing)
    tokens_to_join = Any[token_map[token_key]]
    for (other_key, other_tok) in token_map
        should_join = false
        if other_key isa AcquireTokenKey
            should_join = true
        elseif other_key isa AliasTokenKey && token_key isa AliasTokenKey
            if memory_order !== nothing && has_release_order(memory_order)
                should_join = other_key.role == LAST_OP
            end
            if other_key.role == token_key.role
                should_join = should_join ||
                    aliases(other_key.alias_set, token_key.alias_set) == MayAlias
            end
        end
        if should_join && !any(t -> t === other_tok, tokens_to_join)
            push!(tokens_to_join, other_tok)
        end
    end
    return tokens_to_join
end

join_tokens!(ir::R.IR, pos, tokens) =
    result(ir, R.insert!(ir, pos, K_JOIN_TOKENS, tokens...; types = (TokenType,)))

function get_input_token_ir!(ir::R.IR, op::Op, token_key::TokenKey,
                             token_map::TokenMap, memory_order=nothing)
    haskey(token_map, token_key) || return token_map[ACQUIRE_TOKEN_KEY]
    tokens = collect_join_tokens_ir(token_key, token_map, memory_order)
    length(tokens) == 1 && return tokens[1]
    return join_tokens!(ir, R.before(op), tokens)
end

function has_release_order(memory_order)
    memory_order === nothing && return false
    return memory_order === MemoryOrder.Release || memory_order === MemoryOrder.AcqRel
end

function has_acquire_order(memory_order)
    memory_order === nothing && return false
    return memory_order === MemoryOrder.Acquire || memory_order === MemoryOrder.AcqRel
end

"""
    extract_memory_order(ir, resolved_func, operands) -> Union{MemoryOrder.T, Nothing}

Extract the compile-time `memory_order` from an ordered memory intrinsic.
"""
function extract_memory_order(ir::R.IR, resolved_func, operands)
    mo_idx = if resolved_func === Intrinsics.atomic_cas
        5
    elseif is_atomic_intrinsic(resolved_func)
        4
    elseif resolved_func === Intrinsics.load_partition_view ||
           resolved_func === Intrinsics.load_strided_view ||
           resolved_func === Intrinsics.load_gather_scatter_view
        6
    elseif resolved_func === Intrinsics.store_partition_view ||
           resolved_func === Intrinsics.store_strided_view ||
           resolved_func === Intrinsics.store_gather_scatter_view
        7
    else
        return nothing
    end
    mo_idx > length(operands) && return nothing
    # The memory_order is typically a compile-time constant
    mo = constant_operand(ir, operands[mo_idx])
    return mo isa MemoryOrder.T ? mo : nothing
end

"""
    token_keys_for(effects) -> Vector{TokenKey}

Return the tokens a region changes in the order used for loop carries and branch results.
"""
function token_keys_for(effects::MemoryEffects)
    keys = TokenKey[]
    for (alias_set, effect) in effects.effects
        effect == MEM_NONE && continue
        if effect >= MEM_LOAD
            push!(keys, last_op_key(alias_set))
        end
        if effect == MEM_STORE
            push!(keys, last_store_key(alias_set))
        end
    end
    if effects.has_acquire
        push!(keys, ACQUIRE_TOKEN_KEY)
    end
    return keys
end

#=============================================================================
 Loop parallel store optimization
=============================================================================#

"""
    LoopParallelInfo

Track stores that can use the tokens from before the loop.
"""
struct LoopParallelInfo
    parallel_stores::Set{Op}               # eligible stores
    parent_token_map::TokenMap  # token state before the loop
end

"""
    stored_array_may_alias_internally(alias_set, argtypes) -> Bool

Return whether two distinct in-bounds indices might refer to the same memory
location, for example along a dimension with zero stride. Check the `ArraySpec`
when `alias_set` identifies a single `TileArray` argument or field. Otherwise
return `true` so stores stay ordered across iterations.
"""
function stored_array_may_alias_internally(alias_set::AliasSet, argtypes::Vector{Any})
    alias_set isa AliasUniverse && return true
    length(alias_set) == 1 || return true
    T = root_type(only(alias_set), argtypes)
    T isa DataType && T <: TileArray || return true
    spec = array_spec(T)
    spec === nothing && return true
    return spec.may_alias_internally
end

"""
    get_parallel_stores(ir, op, alias_info, argtypes, effects_cache) -> Set{Op}

Find stores that can use the token from before the counted loop. Every
memory operation in the body must have an unambiguous alias set. The only
access to the store's alias set, including nested regions, must be a direct
`store_partition_view` in the body. Distinct indices must refer to distinct
locations, and at least one index must be an injective affine function of
the induction variable.
"""
function get_parallel_stores(ir::R.IR, op::Op, alias_info::AliasInfo, argtypes::Vector{Any},
                             effects_cache::Dict{Region, MemoryEffects})
    body = R.region(ir, op, :body)
    body_effects = get(effects_cache, body, EMPTY_MEMORY_EFFECTS)

    # Bail if any alias set is ALIAS_UNIVERSE or ambiguous
    for (alias_set, _) in body_effects.effects
        (alias_set isa AliasUniverse || length(alias_set) > 1) && return Set{Op}()
    end

    # Compute nested memory effects (from control flow inside the loop body only)
    nested_effects = EMPTY_MEMORY_EFFECTS
    for x in R.ops(ir, body)
        R.ownsregions(R.kind(ir, x)) || continue
        for b in R.regions(ir, x)
            nested_effects = union(nested_effects,
                compute_region_memory_effects!(ir, b, alias_info, effects_cache))
        end
    end

    # Collect memory ops per alias set (direct operations only, not nested control flow)
    alias_set_to_ops = Dict{AliasSet, Vector{Tuple{Op, Any, Any}}}()
    for x in R.ops(ir, body)
        R.ownsregions(R.kind(ir, x)) && continue
        resolved_func = callee(ir, x)
        resolved_func === nothing && continue
        operands = R.operands(ir, x, :args)
        mem_effect = classify_memory_op(resolved_func)
        mem_effect == MEM_NONE && continue
        alias_set = alias_class(alias_info, first(operands))
        push!(get!(Vector{Tuple{Op, Any, Any}}, alias_set_to_ops, alias_set),
              (x, resolved_func, operands))
    end

    parallel = Set{Op}()
    iv = first(R.arguments(ir, body))
    for (alias_set, ops) in alias_set_to_ops
        length(ops) != 1 && continue
        x, resolved_func, operands = ops[1]
        # Must be store_partition_view
        resolved_func === Intrinsics.store_partition_view || continue
        # No nested effects on this alias set
        get(nested_effects.effects, alias_set, MEM_NONE) != MEM_NONE && continue
        # Distinct indices must refer to distinct memory locations.
        stored_array_may_alias_internally(alias_set, argtypes) && continue
        # The fifth argument to store_partition_view is the index tuple.
        indices_tuple = length(operands) >= 5 ? operands[5] : nothing
        indices_tuple !== nothing && is_injective_iv_index(ir, body, indices_tuple, iv) || continue
        push!(parallel, x)
    end
    return parallel
end

# Whether `val` is computed by an operation directly in region `body`.
defined_in(ir::R.IR, body::Region, @nospecialize(val)) =
    (d = defining_op(ir, val); d !== nothing && parent(ir, d) == body)

# A value is invariant across iterations of the loop `body` when it is a
# compile-time constant or defined before the loop body. Loop-carried
# region arguments and values computed inside the body are rejected —
# conservative, since anything invariant-but-in-body merely keeps the
# token carry.
function is_loop_invariant(ir::R.IR, body::Region, val)
    if val isa IRValue
        d = R.def(ir, val)
        d isa ArgumentOf && return d.region == ROOT
        return !defined_in(ir, body, val)
    end
    return constant_operand(ir, val) isa Integer
end

# `muli` returns the low half of the product, so its arithmetic is modulo
# 2^n. Multiplication is injective in that ring exactly when the constant
# is odd; merely being nonzero is insufficient (e.g. 2x collides for
# inputs separated by 2^(n-1)).
is_injective_multiplier(ir::R.IR, val) = (c = constant_operand(ir, val)) isa Integer && isodd(c)

# Julia's one-based `store` lowers even a plain induction variable to `iv - 1`.
# Accept shifts by invariants, reflection, multiplication by an odd constant
# and integer extension. Each preserves distinct indices even with wrapping
# arithmetic. Operations such as `iv ÷ 2` can send two iterations to the same
# tile, so their stores must stay ordered.
function is_injective_iv_affine(ir::R.IR, body::Region, val, iv::IRValue, depth::Int=0)
    depth > 10 && return false
    val === iv && return true
    defined_in(ir, body, val) || return false
    op = defining_op(ir, val)
    func = callee(ir, op)
    func === nothing && return false
    args = R.operands(ir, op, :args)
    if func === Intrinsics.addi || func === Intrinsics.subi
        length(args) >= 2 || return false
        a, b = args[1], args[2]
        return (is_injective_iv_affine(ir, body, a, iv, depth + 1) && is_loop_invariant(ir, body, b)) ||
               (is_loop_invariant(ir, body, a) && is_injective_iv_affine(ir, body, b, iv, depth + 1))
    elseif func === Intrinsics.muli
        length(args) >= 2 || return false
        a, b = args[1], args[2]
        return (is_injective_iv_affine(ir, body, a, iv, depth + 1) && is_injective_multiplier(ir, b)) ||
               (is_injective_multiplier(ir, a) && is_injective_iv_affine(ir, body, b, iv, depth + 1))
    elseif func === Intrinsics.exti
        length(args) >= 1 || return false
        return is_injective_iv_affine(ir, body, args[1], iv, depth + 1)
    end
    return false
end

# The indices tuple qualifies when at least one element is an injective
# affine function of the IV: iterations then differ in that coordinate,
# and — given the array cannot alias internally — write disjoint memory.
function is_injective_iv_index(ir::R.IR, body::Region, indices_tuple, iv::IRValue)
    defined_in(ir, body, indices_tuple) || return false
    op = defining_op(ir, indices_tuple)
    callee(ir, op) === Core.tuple || return false
    return any(a -> is_injective_iv_affine(ir, body, a, iv), R.operands(ir, op, :args))
end

#=============================================================================
 The main pass
=============================================================================#

struct TokenOrder
    ir::R.IR
    alias_info::AliasInfo
    argtypes::Vector{Any}
    effects::Dict{Region, MemoryEffects}
    # the token state each terminator was reached in, for the transfers it makes
    at_exit::Dict{Op, TokenMap}
end

function token_order_pass!(ir::R.IR, alias_info::AliasInfo)
    t = TokenOrder(ir, alias_info, R.julia_info(ir).argtypes, Dict{Region, MemoryEffects}(),
                   Dict{Op, TokenMap}())
    root_effects = compute_region_memory_effects!(ir, ROOT, alias_info, t.effects)

    root_token = result(ir, R.insert!(ir, R.at_start(ROOT), K_MAKE_TOKEN;
                                      types = (TokenType,)))

    # Seed used alias sets in program order so we join tokens in that order.
    # Include ALIAS_UNIVERSE for unknown operands. Unused sets keep the
    # root token throughout, so their order does not matter.
    token_map = TokenMap()
    for alias_set in Iterators.flatten((keys(root_effects.effects), (ALIAS_UNIVERSE,),
                                        alias_classes(alias_info)))
        token_map[last_op_key(alias_set)] = root_token
        token_map[last_store_key(alias_set)] = root_token
    end
    token_map[ACQUIRE_TOKEN_KEY] = root_token

    R.batch!(ir) do
        transform_region!(t, ROOT, token_map, nothing)
    end
    return nothing
end

#=============================================================================
 Region transformation
=============================================================================#

function transform_region!(t::TokenOrder, r::Region, token_map::TokenMap,
                           parallel_info::Union{LoopParallelInfo, Nothing})
    ir = t.ir
    for op in collect(R.ops(ir, r))
        k = R.kind(ir, op)
        if R.isterminator(k)
            t.at_exit[op] = copy(token_map)
        elseif k == k"scf.for" || k == k"core.loop" || k == k"scf.while"
            transform_loop!(t, op, token_map)
        elseif k == k"core.if"
            transform_if!(t, op, token_map)
        else
            transform_statement!(t, op, token_map, parallel_info)
        end
    end
end

# Append the input token to the memory operation and return its output token.
function thread_token!(ir::R.IR, op::Op, @nospecialize(token))
    append_operand!(ir, op, token)
    return result(ir, R.insert!(ir, R.after(op), K_TOKEN_RESULT, R.Token(op);
                                types = (TokenType,)))
end

function transform_statement!(t::TokenOrder, op::Op, token_map::TokenMap,
                              parallel_info::Union{LoopParallelInfo, Nothing})
    ir = t.ir
    resolved_func = callee(ir, op)
    resolved_func === nothing && return
    operands = R.operands(ir, op, :args)
    mem_effect = classify_memory_op(resolved_func)
    mem_effect == MEM_NONE && return

    alias_set = isempty(operands) ? ALIAS_UNIVERSE : alias_class(t.alias_info, first(operands))
    memory_order = extract_memory_order(ir, resolved_func, operands)

    if mem_effect == MEM_LOAD
        input_token = get_input_token_ir!(ir, op, last_store_key(alias_set), token_map,
                                          memory_order)
        result_token = thread_token!(ir, op, input_token)

        # A later store must wait for this load and all earlier loads.
        lop_key = last_op_key(alias_set)
        token_map[lop_key] = join_tokens!(ir, R.after(defining_op(ir, result_token)),
                                          (token_map[lop_key], result_token))

        if has_acquire_order(memory_order) || resolved_func === Intrinsics.gdc_wait_tko
            token_map[ACQUIRE_TOKEN_KEY] = result_token
        end

    elseif mem_effect == MEM_STORE
        # Independent stores can start before the previous iteration finishes.
        if parallel_info !== nothing && op in parallel_info.parallel_stores &&
           !has_release_order(memory_order)
            lop_key = last_op_key(alias_set)
            lst_key = last_store_key(alias_set)
            parent_tok = parallel_info.parent_token_map[lop_key]

            # The store still has to wait for any acquire in the loop.
            input_token = if haskey(token_map, ACQUIRE_TOKEN_KEY) &&
                             parent_tok !== token_map[ACQUIRE_TOKEN_KEY]
                join_tokens!(ir, R.before(op), (parent_tok, token_map[ACQUIRE_TOKEN_KEY]))
            else
                parent_tok
            end
            result_token = thread_token!(ir, op, input_token)

            # Later accesses must wait for all iterations' stores.
            joined = join_tokens!(ir, R.after(defining_op(ir, result_token)),
                                  (token_map[lop_key], result_token))
            token_map[lop_key] = joined
            token_map[lst_key] = joined
            return
        end

        # Release ordering joins with all prior memory operations.
        input_token = get_input_token_ir!(ir, op, last_op_key(alias_set), token_map,
                                          memory_order)
        result_token = thread_token!(ir, op, input_token)

        token_map[last_op_key(alias_set)] = result_token
        token_map[last_store_key(alias_set)] = result_token

        if has_acquire_order(memory_order)
            token_map[ACQUIRE_TOKEN_KEY] = result_token
        end
    end
end

#=============================================================================
 Control flow transformation
=============================================================================#

# Carry one token for each key the loop's regions can change.
function transform_loop!(t::TokenOrder, op::Op, token_map::TokenMap)
    ir = t.ir
    regions = R.regions(ir, op)
    keys = token_keys_for(reduce(union, (get(t.effects, r, EMPTY_MEMORY_EFFECTS) for r in regions)))
    parallel_info = nothing
    if R.kind(ir, op) == k"scf.for"
        pstores = get_parallel_stores(ir, op, t.alias_info, t.argtypes, t.effects)
        isempty(pstores) || (parallel_info = LoopParallelInfo(pstores, copy(token_map)))
    end
    inits = Any[token_map[key] for key in keys]
    results = R.add_loop_state!(ir, op, TokenType, inits) do rs, args
        for (r, tokens) in zip(rs, args)
            inner = copy(token_map)
            for (key, tok) in zip(keys, tokens)
                inner[key] = tok
            end
            transform_region!(t, r, inner, parallel_info)
        end
        term -> Any[t.at_exit[term][key] for key in keys]
    end
    for (key, res) in zip(keys, results)
        token_map[key] = res
    end
end

function transform_if!(t::TokenOrder, op::Op, token_map::TokenMap)
    ir = t.ir
    arms = R.regions(ir, op)
    merged_effects = union((get(t.effects, a, EMPTY_MEMORY_EFFECTS) for a in arms)...)
    # Each arm starts with the incoming tokens. Breaks and continues
    # pass tokens to their loop. Only yields supply the `if` results.
    for a in arms
        transform_region!(t, a, copy(token_map), nothing)
    end
    for key in token_keys_for(merged_effects)
        token_map[key] = R.add_input!(ir, R.completion(op), TokenType;
                                      value = src -> t.at_exit[R.source_op(src)][key])
    end
end
