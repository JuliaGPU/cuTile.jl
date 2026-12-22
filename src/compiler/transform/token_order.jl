# Token Ordering Pass
#
# Transforms a StructuredIRCode by inserting explicit token operations
# (MakeTokenNode, JoinTokensNode, TokenResultNode) and adding token carries
# to loop/branch control flow. After this pass, codegen simply emits what
# the IR says — no manual token threading in control_flow.jl or intrinsics.
#
# WHY: Tile IR uses a token-based memory ordering model (similar to LLVM's
# token type). Every memory operation (load, store, atomic) consumes an input
# token and produces an output token. The chain of tokens defines the
# happens-before ordering between memory accesses.
#
# HOW: The pass maintains a `token_map::TokenMap` mapping each
# (alias_set, role) pair to its current token SSA value. Two roles exist per
# alias set:
#   - LAST_OP:    token from the most recent load or store (RAW/WAR tracking)
#   - LAST_STORE: token from the most recent store only (WAW tracking)
# Plus a global ACQUIRE token for acquire operations.
#
# For loads, the input token comes from LAST_STORE of the same alias set
# (read-after-write dependency). For stores, the input token joins all
# LAST_OP tokens of overlapping alias sets (write-after-read + write-after-write).
# Release-ordered atomics additionally join ALL LAST_OP tokens across all alias
# sets (memory fence semantics). Acquire-ordered atomics and grid dependency
# waits update the global ACQUIRE token.
#
# The pass adds token carries to loops (init_values + block args + terminator
# operands) and token results to IfOp types, then inserts getfield extractions
# after control flow ops to update the parent scope's token_map.
#
# Mirrors cuTile Python's `token_order_pass`.

using Core: SSAValue, Argument

#=============================================================================
 Per-block memory effects
=============================================================================#

# `classify_memory_op` and `MemoryEffect` are defined in `analysis/effects.jl`
# (shared with licm and cse). `MemoryEffects` below is the per-block, alias-set
# keyed summary specific to this pass.

"""
    MemoryEffects

Per-block summary of which alias sets are read/written, in the order of the
block's first access to each (see `TokenMap` on why the order matters).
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

#=============================================================================
 Compute per-block memory effects
=============================================================================#

# The alias set a memory operation accesses: that of its first operand, or all
# memory for an operation without operands and for a foreign call, whose callee
# can access memory none of its operands refer to.
function memory_op_alias_set(alias_info::AliasInfo, resolved_func, operands)
    (isempty(operands) || resolved_func === Intrinsics.foreign_call) && return ALIAS_UNIVERSE
    return alias_class(alias_info, first(operands))
end

# Whether an operation is ordered before every later memory operation, as an
# acquire is, whatever its memory order. A foreign call is (as in cuTile Python):
# its callee may write memory through other means than its operands.
always_acquires(resolved_func) = resolved_func === Intrinsics.foreign_call

function compute_block_memory_effects!(block::Block, alias_info::AliasInfo,
                                       cache::Dict{UInt64, MemoryEffects})
    block_id = objectid(block)
    haskey(cache, block_id) && return cache[block_id]

    effects = MemoryEffects()
    for inst in instructions(block)
        s = inst[:stmt]
        if s isa ControlFlowOp
            for b in blocks(s)
                effects = union(effects, compute_block_memory_effects!(b, alias_info, cache))
            end
        else
            call = resolve_call(block, s)
            call === nothing && continue
            resolved_func, operands = call
            mem_effect = classify_memory_op(resolved_func)
            mem_effect == MEM_NONE && continue
            alias_set = memory_op_alias_set(alias_info, resolved_func, operands)
            effects.effects[alias_set] = max(get(effects.effects, alias_set, MEM_NONE), mem_effect)
            mo = extract_memory_order(resolved_func, operands)
            if has_acquire_order(mo) || resolved_func === Intrinsics.gdc_wait_tko ||
               always_acquires(resolved_func)
                effects = MemoryEffects(effects.effects, true)
            end
        end
    end
    cache[block_id] = effects
    return effects
end

#=============================================================================
 Token map (IR-level, SSAValue/BlockArgument)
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

function get_input_token_ir!(block::Block, ref::SSAValue,
                              token_key::TokenKey, token_map::TokenMap,
                              memory_order=nothing)
    haskey(token_map, token_key) || return token_map[ACQUIRE_TOKEN_KEY]
    tokens = collect_join_tokens_ir(token_key, token_map, memory_order)
    length(tokens) == 1 && return tokens[1]
    join_inst = insert_before!(block, ref, JoinTokensNode(tokens), TOKEN_TYPE)
    return ssavalue(join_inst)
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
    extract_memory_order(resolved_func, operands) -> Union{MemoryOrder.T, Nothing}

Extract the compile-time `memory_order` from an ordered memory intrinsic.
"""
function extract_memory_order(resolved_func, operands)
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
    mo_arg = operands[mo_idx]
    # The memory_order is typically a compile-time constant (QuoteNode or literal)
    if mo_arg isa QuoteNode
        return mo_arg.value
    elseif mo_arg isa MemoryOrder.T
        return mo_arg
    end
    return nothing
end

#=============================================================================
 Control flow exit tokens (matching Python's _get_cf_exit_tokens)
=============================================================================#

"""
    get_cf_exit_tokens(effects, token_map) -> Vector{Any}

Collect current tokens for each alias set with memory effects.
These are appended to ContinueOp/BreakOp/YieldOp when leaving a CF region.
"""
function get_cf_exit_tokens(effects::MemoryEffects, token_map::TokenMap)
    tokens = Any[]
    for (alias_set, effect) in effects.effects
        effect == MEM_NONE && continue
        if effect == MEM_LOAD
            push!(tokens, token_map[last_op_key(alias_set)])
        elseif effect == MEM_STORE
            push!(tokens, token_map[last_op_key(alias_set)])
            push!(tokens, token_map[last_store_key(alias_set)])
        end
    end
    if effects.has_acquire
        push!(tokens, token_map[ACQUIRE_TOKEN_KEY])
    end
    return tokens
end

#=============================================================================
 Loop parallel store optimization
=============================================================================#

"""
    LoopParallelInfo

Carries parallel store information into the loop body during transformation.
Matches Python's `InnermostLoopInfo` dataclass.
"""
struct LoopParallelInfo
    parallel_stores::Set{Int}              # SSA indices of eligible stores
    parent_token_map::TokenMap             # token state before the loop
end

"""
    stored_array_may_alias_internally(alias_set, argtypes) -> Bool

Whether the array behind `alias_set` may map two distinct in-bounds indices
to the same memory location (e.g. a zero stride). Mirrors the
`may_alias_internally` predicate Python's `_filter_by_store_index` consults
(token_order.py:522-538); here the fact lives in the `ArraySpec` type
parameter of the `TileArray` the alias set roots at, which may be a kernel
argument or a field of one. Anything that isn't a single `TileArray` root with
a spec answers `true` — conservative callers must then keep iteration-ordering
tokens.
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
    get_parallel_stores(op::ForOp, alias_info, argtypes, effects_cache) -> Set{Int}

Identify stores in a ForOp body that can use the parent's token instead of a
loop-carried token. A store is eligible when:

1. No ALIAS_UNIVERSE or multi-element alias set in loop body
2. Exactly one memory op on its alias set in the loop body (direct stmts only)
3. That op is `store_partition_view`
4. No nested CF ops have effects on that alias set
5. The stored array cannot alias itself internally (distinct indices →
   distinct memory)
6. Store's index tuple contains a provably injective affine function of the
   loop's induction variable

Matches Python's `_get_parallel_stores` (token_order.py:462-508) and
`_filter_by_store_index` (token_order.py:522-538).
"""
function get_parallel_stores(op::ForOp, alias_info::AliasInfo, argtypes::Vector{Any},
                              effects_cache::Dict{UInt64, MemoryEffects})
    body = op.body
    body_effects = get(effects_cache, objectid(body), EMPTY_MEMORY_EFFECTS)

    # Bail if any alias set is ALIAS_UNIVERSE or ambiguous
    for (alias_set, _) in body_effects.effects
        (alias_set isa AliasUniverse || length(alias_set) > 1) && return Set{Int}()
    end

    # Compute nested memory effects (from ControlFlowOps inside the loop body only)
    nested_effects = EMPTY_MEMORY_EFFECTS
    for inst in instructions(body)
        s = inst[:stmt]
        s isa ControlFlowOp || continue
        for b in blocks(s)
            nested_effects = union(nested_effects,
                compute_block_memory_effects!(b, alias_info, effects_cache))
        end
    end

    # Collect memory ops per alias set (direct statements only, not nested CFs)
    alias_set_to_ops = Dict{AliasSet, Vector{Tuple{Int, Any, Any}}}()
    for inst in instructions(body)
        s = inst[:stmt]
        s isa ControlFlowOp && continue
        call = resolve_call(body, s)
        call === nothing && continue
        resolved_func, operands = call
        mem_effect = classify_memory_op(resolved_func)
        mem_effect == MEM_NONE && continue
        alias_set = memory_op_alias_set(alias_info, resolved_func, operands)
        ops = get!(Vector{Tuple{Int, Any, Any}}, alias_set_to_ops, alias_set)
        push!(ops, (inst.ssa_idx, resolved_func, operands))
    end

    parallel = Set{Int}()
    iv = op.iv_arg
    for (alias_set, ops) in alias_set_to_ops
        length(ops) != 1 && continue
        ssa_idx, resolved_func, operands = ops[1]
        # Must be store_partition_view
        resolved_func === Intrinsics.store_partition_view || continue
        # No nested effects on this alias set
        get(nested_effects.effects, alias_set, MEM_NONE) != MEM_NONE && continue
        # Distinct indices must mean distinct memory (Python's
        # `may_alias_internally` guard)
        stored_array_may_alias_internally(alias_set, argtypes) && continue
        # Injective index: the indices tuple contains an injective affine
        # function of the induction variable
        # store_partition_view(pv, tile, latency, allow_tma, indices_tuple)
        indices_tuple = length(operands) >= 5 ? operands[5] : nothing
        indices_tuple !== nothing && is_injective_iv_index(body, indices_tuple, iv) || continue
        push!(parallel, ssa_idx)
    end
    return parallel
end

# A value is invariant across iterations of the loop `body` when it is a
# compile-time constant or defined before the loop body. Loop-carried
# block arguments and values computed inside the body are rejected —
# conservative, since anything invariant-but-in-body merely keeps the
# token carry.
function is_loop_invariant(body::Block, val)
    val isa SSAValue && return !haskey(body.body, val.id)
    val isa BlockArgument && return false
    val isa Argument && return true
    val isa QuoteNode && return val.value isa Integer
    return val isa Integer
end

# `muli` returns the low half of the product, so its arithmetic is modulo
# 2^n. Multiplication is injective in that ring exactly when the constant
# is odd; merely being nonzero is insufficient (e.g. 2x collides for
# inputs separated by 2^(n-1)).
is_injective_multiplier(val) =
    (val isa Integer && isodd(val)) ||
    (val isa QuoteNode && val.value isa Integer && isodd(val.value))

# Check if a value is a provably injective affine function of the loop's
# induction variable: the IV itself, `x ± invariant`, `invariant - x`,
# `x * c` with `c` an odd constant, or an integer extension of such a
# value (Julia's 1-based `store` always lowers the index through
# `iv - 1`, so the bare-identity check Python uses would never fire
# here). Non-injective derivations (`iv ÷ 2`, `iv % k`, `min(iv, c)`, …)
# must NOT qualify: two iterations would hit the same tile and the
# parallel store would drop the WAW ordering between them.
function is_injective_iv_affine(body::Block, val, iv::BlockArgument, depth::Int=0)
    depth > 10 && return false
    val === iv && return true
    val isa SSAValue || return false
    entry = get(body.body, val.id, nothing)
    entry === nothing && return false
    call = resolve_call(body, entry.stmt)
    call === nothing && return false
    func, args = call
    if func === Intrinsics.addi || func === Intrinsics.subi
        length(args) >= 2 || return false
        a, b = args[1], args[2]
        return (is_injective_iv_affine(body, a, iv, depth + 1) && is_loop_invariant(body, b)) ||
               (is_loop_invariant(body, a) && is_injective_iv_affine(body, b, iv, depth + 1))
    elseif func === Intrinsics.muli
        length(args) >= 2 || return false
        a, b = args[1], args[2]
        return (is_injective_iv_affine(body, a, iv, depth + 1) && is_injective_multiplier(b)) ||
               (is_injective_multiplier(a) && is_injective_iv_affine(body, b, iv, depth + 1))
    elseif func === Intrinsics.exti
        length(args) >= 1 || return false
        return is_injective_iv_affine(body, args[1], iv, depth + 1)
    end
    return false
end

# The indices tuple qualifies when at least one element is an injective
# affine function of the IV: iterations then differ in that coordinate,
# and — given the array cannot alias internally — write disjoint memory.
function is_injective_iv_index(body::Block, indices_tuple, iv::BlockArgument)
    indices_tuple isa SSAValue || return false
    entry = get(body.body, indices_tuple.id, nothing)
    entry === nothing && return false
    call = resolve_call(body, entry.stmt)
    call === nothing && return false
    func, args = call
    func === Core.tuple || return false
    return any(a -> is_injective_iv_affine(body, a, iv), args)
end

#=============================================================================
 The main pass
=============================================================================#

function token_order_pass!(sci::StructuredIRCode, alias_info::AliasInfo)
    effects_cache = Dict{UInt64, MemoryEffects}()
    entry_effects = compute_block_memory_effects!(sci.entry, alias_info, effects_cache)

    # Insert root MakeTokenNode at entry
    root_inst = pushfirst!(sci.entry, MakeTokenNode(), TOKEN_TYPE)
    root_token = ssavalue(root_inst)

    # Initialize: all alias sets start at root token. Always include
    # ALIAS_UNIVERSE — unrecognised/unknown operands resolve to it and
    # must have a seeded last-op / last-store slot. The sets that memory
    # operations use come first, in program order, which is the order their
    # tokens are joined in (see `TokenMap`); the others, in whatever order,
    # only ever hold the root token.
    token_map = TokenMap()
    for alias_set in Iterators.flatten((keys(entry_effects.effects), (ALIAS_UNIVERSE,),
                                        alias_classes(alias_info)))
        token_map[last_op_key(alias_set)] = root_token
        token_map[last_store_key(alias_set)] = root_token
    end
    token_map[ACQUIRE_TOKEN_KEY] = root_token

    transform_block!(sci.entry, alias_info, sci.argtypes, token_map, effects_cache,
                      nothing, nothing, nothing, nothing)
    return nothing
end

#=============================================================================
 Block transformation
=============================================================================#

function transform_block!(block::Block,
                           alias_info::AliasInfo,
                           argtypes::Vector{Any},
                           token_map::TokenMap,
                           effects_cache::Dict{UInt64, MemoryEffects},
                           loop_effects::Union{MemoryEffects, Nothing},
                           ifelse_effects::Union{MemoryEffects, Nothing},
                           token_carries,
                           parallel_info::Union{LoopParallelInfo, Nothing}=nothing)
    # Snapshot to avoid invalidation from insertions
    snapshot = collect(instructions(block))

    for inst in snapshot
        s = inst[:stmt]
        if s isa ControlFlowOp
            transform_control_flow!(block, inst, s,
                                     alias_info, argtypes, token_map, effects_cache,
                                     loop_effects, token_carries)
        else
            transform_statement!(block, inst, alias_info, token_map, parallel_info)
        end
    end

    # Append exit tokens to the block's terminator (for loops and branches)
    transform_terminator!(block, token_map, loop_effects, ifelse_effects, token_carries)
end

function transform_statement!(block::Block, inst::Instruction,
                                alias_info::AliasInfo,
                                token_map::TokenMap,
                                parallel_info::Union{LoopParallelInfo, Nothing}=nothing)
    s = inst[:stmt]
    call = resolve_call(block, s)
    call === nothing && return
    resolved_func, operands = call
    mem_effect = classify_memory_op(resolved_func)
    mem_effect == MEM_NONE && return

    alias_set = memory_op_alias_set(alias_info, resolved_func, operands)
    memory_order = extract_memory_order(resolved_func, operands)

    if mem_effect == MEM_LOAD
        input_token = get_input_token_ir!(block, ssavalue(inst),
                                           last_store_key(alias_set), token_map,
                                           memory_order)
        push!(s.args, input_token)

        result_inst = insert_after!(block, ssavalue(inst), TokenResultNode(inst.ssa_idx), TOKEN_TYPE)
        result_token = ssavalue(result_inst)

        # Eagerly join with last_op token (Python line 176-179)
        lop_key = last_op_key(alias_set)
        last_op_tok = token_map[lop_key]
        join_inst = insert_after!(block, ssavalue(result_inst),
                       JoinTokensNode([last_op_tok, result_token]), TOKEN_TYPE)
        token_map[lop_key] = ssavalue(join_inst)

        if has_acquire_order(memory_order)
            token_map[ACQUIRE_TOKEN_KEY] = result_token
        end

    elseif mem_effect == MEM_STORE
        # Loop parallel store optimization (Python _try_loop_parallel_store, lines 499-541)
        if parallel_info !== nothing && inst.ssa_idx in parallel_info.parallel_stores &&
           !has_release_order(memory_order)
            lop_key = last_op_key(alias_set)
            lst_key = last_store_key(alias_set)
            parent_tok = parallel_info.parent_token_map[lop_key]

            # Handle ACQUIRE_TOKEN_KEY if needed
            input_token = if haskey(token_map, ACQUIRE_TOKEN_KEY) &&
                             parent_tok !== token_map[ACQUIRE_TOKEN_KEY]
                join_inst = insert_before!(block, ssavalue(inst),
                                JoinTokensNode([parent_tok, token_map[ACQUIRE_TOKEN_KEY]]),
                                TOKEN_TYPE)
                ssavalue(join_inst)
            else
                parent_tok
            end
            push!(s.args, input_token)

            result_inst = insert_after!(block, ssavalue(inst),
                             TokenResultNode(inst.ssa_idx), TOKEN_TYPE)
            result_token = ssavalue(result_inst)

            # Eagerly join with loop's LAST_OP (maintains token_map invariant)
            loop_last_op = token_map[lop_key]
            join_inst = insert_after!(block, ssavalue(result_inst),
                           JoinTokensNode([loop_last_op, result_token]), TOKEN_TYPE)
            token_map[lop_key] = ssavalue(join_inst)
            token_map[lst_key] = ssavalue(join_inst)
            return
        end

        # Release ordering joins with all prior memory operations.
        input_token = get_input_token_ir!(block, ssavalue(inst),
                                           last_op_key(alias_set), token_map,
                                           memory_order)
        push!(s.args, input_token)

        result_inst = insert_after!(block, ssavalue(inst), TokenResultNode(inst.ssa_idx), TOKEN_TYPE)
        result_token = ssavalue(result_inst)

        token_map[last_op_key(alias_set)] = result_token
        token_map[last_store_key(alias_set)] = result_token

        if has_acquire_order(memory_order) || resolved_func === Intrinsics.gdc_wait_tko
            token_map[ACQUIRE_TOKEN_KEY] = result_token
        end

        # Operations on other alias sets already wait for the universe tokens,
        # but a loop-parallel store only waits for its own alias set's token
        # from before the loop and for the acquire token.
        always_acquires(resolved_func) && (token_map[ACQUIRE_TOKEN_KEY] = result_token)
    end
end

function transform_terminator!(block::Block, token_map::TokenMap,
                                 loop_effects::Union{MemoryEffects, Nothing},
                                 ifelse_effects::Union{MemoryEffects, Nothing},
                                 token_carries=nothing)
    term = terminator(block)
    term === nothing && return

    # ConditionOp (WhileOp before-block): extend args with exit tokens so that
    # the codegen-generated BreakOp carries them.
    if term isa ConditionOp && loop_effects !== nothing
        exit_tokens = get_cf_exit_tokens(loop_effects, token_map)
        if token_carries !== nothing
            for (cr, tok) in zip(token_carries, exit_tokens)
                term_value!(cr, term, tok)
            end
        else
            append!(operands(term), exit_tokens)
        end
        return
    end

    effects = if (term isa ContinueOp || term isa BreakOp) && loop_effects !== nothing
        loop_effects
    elseif term isa YieldOp && ifelse_effects !== nothing
        ifelse_effects
    elseif term isa YieldOp && loop_effects !== nothing
        loop_effects
    else
        nothing
    end
    effects === nothing && return

    exit_tokens = get_cf_exit_tokens(effects, token_map)

    # ContinueOp/BreakOp are always direct loop exits → in carries → use term_value!
    # YieldOp with ifelse_effects → IfOp branch → NOT in carries → append
    # YieldOp with only loop_effects → WhileOp after block → in carries → term_value!
    if token_carries !== nothing && !(term isa YieldOp && ifelse_effects !== nothing)
        for (cr, tok) in zip(token_carries, exit_tokens)
            term_value!(cr, term, tok)
        end
    else
        append!(operands(term), exit_tokens)
    end
end

#=============================================================================
 Control flow transformation
=============================================================================#

# --- Loops (ForOp, LoopOp) ---
# Matching Python's Loop handling (token_order.py:228-280)

function transform_control_flow!(parent_block::Block, inst::Instruction,
                                  op::ForOp,
                                  alias_info, argtypes, token_map, effects_cache,
                                  parent_loop_effects=nothing, parent_token_carries=nothing)
    # Compute parallel stores for ForOps (only ForOps have induction variables)
    pstores = get_parallel_stores(op, alias_info, argtypes, effects_cache)
    parallel_info = isempty(pstores) ? nothing :
        LoopParallelInfo(pstores, copy(token_map))
    transform_loop!(parent_block, inst, op, alias_info, argtypes,
                     token_map, effects_cache, parallel_info)
end

function transform_control_flow!(parent_block::Block, inst::Instruction,
                                  op::LoopOp,
                                  alias_info, argtypes, token_map, effects_cache,
                                  parent_loop_effects=nothing, parent_token_carries=nothing)
    transform_loop!(parent_block, inst, op, alias_info, argtypes,
                     token_map, effects_cache, nothing)
end

"""
    token_keys_for(effects) -> Vector{TokenKey}

The ordered list of token keys produced by a CF op for the given memory effects,
matching the order in which `add_token_carries!` pushes them. Used to map
extracted SSA values back to their token keys.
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

"""
    extract_token_getfields!(parent_block, inst, start_idx, effects, token_map)

Insert getfield extractions after a control flow op for each per-alias token
result. Updates `token_map` with SSAValues pointing to the extracted tokens.
`start_idx` is the 0-based index of the first token result.
"""
function extract_token_getfields!(parent_block::Block, inst::Instruction, start_idx::Int,
                                  effects::MemoryEffects, token_map::TokenMap)
    keys = token_keys_for(effects)
    isempty(keys) && return
    last_ref = ssavalue(inst)
    for (i, key) in enumerate(keys)
        idx = start_idx + i
        gf_inst = insert_after!(parent_block, last_ref,
            Expr(:call, GlobalRef(Core, :getfield), ssavalue(inst), idx), TOKEN_TYPE)
        token_map[key] = ssavalue(gf_inst)
        last_ref = ssavalue(gf_inst)
    end
end

"""
    insert_token_result_getfields!(parent_block, inst, block_args, n_user, effects, token_map)

Insert getfield extractions after a loop for each per-alias token result.
Rebuilds the result type from `block_args` (so post-`add_token_carries!`
TOKEN_TYPE-instance args become TokenType-typed fields) and extracts the
trailing token positions. Cannot use `extract_carry_results!` because the
existing tuple type may not reflect the freshly-added token carries — the
body args are the canonical source.
"""
function insert_token_result_getfields!(parent_block::Block, inst::Instruction,
                                         block_args, n_user::Int,
                                         effects::MemoryEffects, token_map::TokenMap)
    length(block_args) > n_user || return
    all_types = Type[is_token_type(arg.type) ? TokenType : arg.type for arg in block_args]
    inst[:type] = isempty(all_types) ? Nothing : Tuple{all_types...}
    extract_token_getfields!(parent_block, inst, n_user, effects, token_map)
end

"""
    add_token_carries!(loop_carries, body_token_map, token_map, effects) -> token_carry_pairs

Add per-alias-set token carries to a loop via the `carries()` API.
Returns `(key => CarryRef)` pairs: keys for token_map updates, CarryRef handles
for `term_value!`, `body_arg`, and `after_arg`.
"""
function add_token_carries!(loop_carries, body_token_map::TokenMap,
                             token_map::TokenMap, effects::MemoryEffects)
    token_carry_pairs = Pair[]
    for (alias_set, effect) in effects.effects
        effect == MEM_NONE && continue
        if effect >= MEM_LOAD
            key = last_op_key(alias_set)
            cr = push!(loop_carries, token_map[key], TOKEN_TYPE)
            body_token_map[key] = body_arg(cr)
            push!(token_carry_pairs, key => cr)
        end
        if effect == MEM_STORE
            key = last_store_key(alias_set)
            cr = push!(loop_carries, token_map[key], TOKEN_TYPE)
            body_token_map[key] = body_arg(cr)
            push!(token_carry_pairs, key => cr)
        end
    end
    if effects.has_acquire
        cr = push!(loop_carries, token_map[ACQUIRE_TOKEN_KEY], TOKEN_TYPE)
        body_token_map[ACQUIRE_TOKEN_KEY] = body_arg(cr)
        push!(token_carry_pairs, ACQUIRE_TOKEN_KEY => cr)
    end
    return token_carry_pairs
end

"""
    transform_loop!(...)

Add per-alias-set token carries to a ForOp/LoopOp.
"""
function transform_loop!(parent_block::Block, inst::Instruction,
                           op::Union{ForOp, LoopOp},
                           alias_info::AliasInfo,
                           argtypes::Vector{Any},
                           token_map::TokenMap,
                           effects_cache::Dict{UInt64, MemoryEffects},
                           parallel_info::Union{LoopParallelInfo, Nothing}=nothing)
    body = op.body
    body_effects = get(effects_cache, objectid(body), EMPTY_MEMORY_EFFECTS)

    body_token_map = copy(token_map)
    result_token_map = copy(token_map)
    n_user_carries = length(op.init_values)

    token_carry_pairs = add_token_carries!(carries(op), body_token_map, token_map, body_effects)
    token_carry_refs = last.(token_carry_pairs)

    # Recurse — pass token_carry_refs so transform_terminator! can overwrite
    # per-terminator carry values; pass parallel_info for ForOp parallel stores
    transform_block!(body, alias_info, argtypes, body_token_map, effects_cache,
                      body_effects, nothing, token_carry_refs, parallel_info)

    insert_token_result_getfields!(parent_block, inst, body.args,
                                    n_user_carries, body_effects, result_token_map)
    merge!(token_map, result_token_map)
end

# --- WhileOp ---
# WhileOp has before/after regions. We treat it similarly to a loop but need to
# handle both regions.

function transform_control_flow!(parent_block::Block, inst::Instruction,
                                  op::WhileOp,
                                  alias_info, argtypes, token_map, effects_cache,
                                  parent_loop_effects=nothing, parent_token_carries=nothing)
    before_effects = get(effects_cache, objectid(op.before), EMPTY_MEMORY_EFFECTS)
    after_effects = get(effects_cache, objectid(op.after), EMPTY_MEMORY_EFFECTS)
    loop_effects = union(before_effects, after_effects)

    body_token_map = copy(token_map)
    result_token_map = copy(token_map)
    n_user_carries = length(op.init_values)

    token_carry_pairs = add_token_carries!(carries(op), body_token_map, token_map, loop_effects)
    token_carry_refs = last.(token_carry_pairs)

    # Build after_token_map from after block's args via after_arg()
    after_token_map = copy(token_map)
    for (key, cr) in token_carry_pairs
        after_token_map[key] = after_arg(cr)
    end

    # Transform before region — pass token_carry_refs for ConditionOp overwrite
    transform_block!(op.before, alias_info, argtypes, body_token_map, effects_cache,
                      loop_effects, nothing, token_carry_refs)

    # Propagate before's final token state to after_token_map.
    # The after block receives values from before's ConditionOp, so it should
    # see the token state AFTER the before block's transformations (e.g., CAS result).
    for (key, val) in body_token_map
        after_token_map[key] = val
    end

    # Transform after region — also pass token_carry_refs for terminator overwrite
    transform_block!(op.after, alias_info, argtypes, after_token_map, effects_cache,
                      loop_effects, nothing, token_carry_refs)

    insert_token_result_getfields!(parent_block, inst, op.before.args,
                                    n_user_carries, loop_effects, result_token_map)
    merge!(token_map, result_token_map)
end

# --- IfOp ---
# Matching Python's IfElse handling (token_order.py:294-334)

function transform_control_flow!(parent_block::Block, inst::Instruction,
                                  op::IfOp,
                                  alias_info, argtypes, token_map, effects_cache,
                                  parent_loop_effects=nothing, parent_token_carries=nothing)
    then_effects = get(effects_cache, objectid(op.then_region), EMPTY_MEMORY_EFFECTS)
    else_effects = get(effects_cache, objectid(op.else_region), EMPTY_MEMORY_EFFECTS)
    merged_effects = union(then_effects, else_effects)

    # Transform both branches. Pass parent_loop_effects + parent_token_carries so that
    # ContinueOp/BreakOp inside branches (common for LoopOp→IfOp patterns) get
    # token exit values overwritten correctly.
    then_map = copy(token_map)
    transform_block!(op.then_region, alias_info, argtypes, then_map, effects_cache,
                      parent_loop_effects, merged_effects, parent_token_carries)
    else_map = copy(token_map)
    transform_block!(op.else_region, alias_info, argtypes, else_map, effects_cache,
                      parent_loop_effects, merged_effects, parent_token_carries)

    # Count token results for type update
    n_token_results = 0
    for (_, effect) in merged_effects.effects
        effect == MEM_NONE && continue
        n_token_results += (effect == MEM_LOAD) ? 1 : 2
    end
    n_token_results += merged_effects.has_acquire ? 1 : 0

    if n_token_results > 0
        ssas = extract_carry_results!(parent_block, inst, fill(TokenType, n_token_results))
        keys = token_keys_for(merged_effects)
        for (key, val) in zip(keys, ssas)
            token_map[key] = val
        end
    end
end

# Fallback
function transform_control_flow!(parent_block::Block, inst::Instruction,
                                  op::ControlFlowOp,
                                  alias_info, argtypes, token_map, effects_cache,
                                  parent_loop_effects=nothing, parent_token_carries=nothing)
end
