# Token ordering and the RegionIR effect summaries share the same memory
# classification for resolved intrinsics.

@enum MemoryEffect MEM_NONE MEM_LOAD MEM_STORE

"""
    classify_memory_op(resolved_func) -> MemoryEffect

Classify a resolved intrinsic by how it accesses memory. Treat atomics and
ordering operations with observable effects conservatively as stores.
"""
function classify_memory_op(resolved_func)
    if resolved_func === Intrinsics.load_partition_view ||
       resolved_func === Intrinsics.load_strided_view ||
       resolved_func === Intrinsics.load_gather_scatter_view ||
       resolved_func === Intrinsics.load_ptr_tko
        return MEM_LOAD
    elseif resolved_func === Intrinsics.store_partition_view ||
           resolved_func === Intrinsics.store_strided_view ||
           resolved_func === Intrinsics.store_gather_scatter_view ||
           resolved_func === Intrinsics.store_ptr_tko
        return MEM_STORE
    elseif resolved_func === Intrinsics.print_tko || is_gdc_intrinsic(resolved_func)
        return MEM_STORE
    elseif is_atomic_intrinsic(resolved_func) || is_atomic_red_view(resolved_func)
        return MEM_STORE
    else
        return MEM_NONE
    end
end

is_gdc_intrinsic(func) = func === Intrinsics.gdc_launch_dependents_tko ||
                         func === Intrinsics.gdc_wait_tko

function is_atomic_intrinsic(func)
    isdefined(Intrinsics, :atomic_cas) && func === Intrinsics.atomic_cas && return true
    for op in (:atomic_xchg, :atomic_add, :atomic_max, :atomic_min,
               :atomic_or, :atomic_and, :atomic_xor)
        isdefined(Intrinsics, op) && func === getfield(Intrinsics, op) && return true
    end
    return false
end

# Relaxed view atomics use ordinary store token ordering.
function is_atomic_red_view(func)
    for op in (:atomic_red_view_add, :atomic_red_view_max, :atomic_red_view_min,
               :atomic_red_view_or, :atomic_red_view_and, :atomic_red_view_xor)
        isdefined(Intrinsics, op) && func === getfield(Intrinsics, op) && return true
    end
    return false
end

"""
    intrinsic_effects(func) -> Union{CC.Effects, Nothing}

Return the declared effects of a cuTile intrinsic. Intrinsic methods have
`not_callable()` bodies, so start with `EFFECTS_TOTAL` and apply any `efunc`
override. Return `nothing` for other functions, whose effects are unknown.
"""
function intrinsic_effects(@nospecialize(func))
    func isa Function || return nothing
    parentmodule(func) === Intrinsics || return nothing
    effects = CC.EFFECTS_TOTAL
    override = efunc(func, effects)
    override !== nothing && (effects = override)
    return effects
end



#=============================================================================
 Effect summaries of the `tile` kinds
=============================================================================#

# RegionIR's DCE, CSE, LICM and cuTile's if-conversion use these summaries.
# After `lower_throws!`, unused effect-free intrinsics can be removed. A
# dynamic summary must also account for operand evaluation. For instance,
# an unresolved global can throw when read.
#
# A load can repeat on the same memory. Only bounds-checked view loads can
# be speculated. Loads and stores use `:read` and `:write` until token
# threading orders all potentially overlapping accesses. Once they take a
# token, `:ordered` lets passes rely on the token chain.
#
# Assertions and RNG state operations stay in place even though their
# summaries report no memory access.

const TILE_PURE = (; removable = true, speculatable = true, repeatable = true, memory = :none)
const TILE_PINNED = (; removable = false, speculatable = false, repeatable = false,
                     memory = :none)

function tile_summary(@nospecialize(f))
    (f === getfield || f === tuple) && return TILE_PURE
    classify_memory_op(f) === MEM_NONE || return memory_summary
    f in INTEGER_DIVISIONS && return division_summary
    return intrinsic_effects(f).effect_free === CC.ALWAYS_TRUE ? TILE_PURE : TILE_PINNED
end

function memory_summary(ir::R.IR, op::Op)
    f = callee(ir, op)
    free = intrinsic_effects(f).effect_free === CC.ALWAYS_TRUE
    load = classify_memory_op(f) === MEM_LOAD
    ordered = any(o -> o isa IRValue && is_token_type(R.type(ir, o)), R.operands(ir, op))
    # (view, latency, allow_tma, indices, check_bounds, ...)
    checked = f !== Intrinsics.load_ptr_tko && get(R.operands(ir, op, :args), 5, nothing) === Literal(true)
    return (; removable = free && !evaluates_operands(ir, op),
            speculatable = free && load && checked, repeatable = free && load,
            memory = ordered ? :ordered : load ? :read : :write)
end

evaluates_operands(ir::R.IR, op::Op) = any(o -> R.evaluated(ir, o), R.operands(ir, op))

# Check the divisor at the division's bit width. Zero is always invalid.
# For signed division, -1 could overflow with a typemin dividend.
function division_summary(ir::R.IR, op::Op)
    _, y, signedness = R.operands(ir, op, :args)
    T = eltype(CC.widenconst(R.type(ir, result(ir, op))))
    d = local_constant(ir, y)
    valid = d isa Integer && T <: Integer &&
            (d = d % T; !iszero(d) &&
                        (constant_operand(ir, signedness) === Signedness.Unsigned || d != -1))
    return (; TILE_PURE..., removable = !evaluates_operands(ir, op), speculatable = valid)
end

# Look through constant, broadcast and reshape operations for a scalar literal.
function local_constant(ir::R.IR, @nospecialize(x))
    while x isa IRValue
        op = defining_op(ir, x)
        op === nothing && return nothing
        f = callee(ir, op)
        if f === Intrinsics.constant
            x = R.operands(ir, op, :args)[2]
        elseif f === Intrinsics.broadcast || f === Intrinsics.reshape
            x = R.operands(ir, op, :args)[1]
        else
            return nothing
        end
    end
    return x isa Literal && x.value isa Number ? x.value : nothing
end
