# `assign_rng_streams!` assigns stream 0 to `rng_default()` and a distinct
# positive integer to each `rng_stream()` call. Scalar replacement exposes
# the stream ID in each `DeviceRNG` as a literal.
#
# `lower_rng_state!` replaces reads and writes of each stream's counter
# and seed with SSA values. A loop carries only the slots its body changes.
# Likewise an `if` returns only the slots its arms change. Each terminator
# passes the state at that point to its target.

#=============================================================================
 Call recognition
=============================================================================#

const RNG_READS = (Intrinsics.rng_counter, Intrinsics.rng_seed)
const RNG_WRITES = (Intrinsics.rng_advance, Intrinsics.rng_set_seed)

is_rng(@nospecialize(f), fs) = any(g -> g === f, fs)

# The first argument is the stream. Writes take a second argument.
function rng_operand(ir::R.IR, op::Op, n::Int)
    args = R.operands(ir, op, :args)
    n <= length(args) || throw(IRError("RNG intrinsic missing operand #$n"))
    return args[n]
end

# Accept an integer literal or a `julia.value` that holds one.
function const_int(ir::R.IR, @nospecialize(x))
    op = defining_op(ir, x)
    op !== nothing && R.kind(ir, op) == k"julia.value" && (x = R.operand(ir, op, :value))
    x isa Literal || return nothing
    c = constant_operand(ir, x)
    return c isa Integer ? c : nothing
end

function stream_key(ir::R.IR, op::Op)
    x = rng_operand(ir, op, 1)
    k = const_int(ir, x)
    k === nothing && throw(IRError("RNG stream operand must resolve to an `Int` literal (got $x)"))
    return Int(k)
end

#=============================================================================
 Per-stream state
=============================================================================#

# Each stream has a `:counter` and a `:seed`.
const RngSlot = Tuple{Int, Symbol}
# An uninitialized slot reads as `UInt32(0)`.
const RngStateMap = Dict{RngSlot, Any}

slot_value(map::RngStateMap, slot::RngSlot) = something(map[slot], Literal(UInt32(0)))

# The write intrinsic that changes a slot.
slot_writer(slot::RngSlot) = slot[2] === :counter ? Intrinsics.rng_advance : Intrinsics.rng_set_seed

# Whether region `r` (or a region nested in it) writes `slot`.
function modifies(ir::R.IR, r::Region, slot::RngSlot)
    found = false
    R.walk(ir, r) do op
        found || (found = callee(ir, op) === slot_writer(slot) && stream_key(ir, op) == slot[1])
    end
    return found
end

const SLOT_TYPE = Tile{UInt32, Tuple{}}

struct RngLowering
    ir::R.IR
    slots::Vector{RngSlot}      # every slot, in the order carries and results are added
    # Each transfer reads its source terminator's final state.
    at_exit::Dict{Op, RngStateMap}
end

#=============================================================================
 Statement-level rewrites
=============================================================================#

function lower_rng_call!(L::RngLowering, op::Op, @nospecialize(f), map::RngStateMap)
    ir = L.ir
    hkey = stream_key(ir, op)
    if f === Intrinsics.rng_counter || f === Intrinsics.rng_seed
        slot = (hkey, f === Intrinsics.rng_counter ? :counter : :seed)
        R.replace!(ir, op => (slot_value(map, slot),))
        return
    elseif f === Intrinsics.rng_advance
        n_operand = rng_operand(ir, op, 2)
        n = const_int(ir, n_operand)
        rhs = n isa Integer ? Literal(UInt32(n)) : n_operand
        add = insert_call!(ir, R.before(op), Intrinsics.addi,
                           slot_value(map, (hkey, :counter)), rhs; type = SLOT_TYPE)
        map[(hkey, :counter)] = result(ir, add)
    else
        operand = rng_operand(ir, op, 2)
        n = const_int(ir, operand)
        map[(hkey, :seed)] = n isa Integer ? Literal(UInt32(n)) : operand
    end
    R.erase!(ir, op)
end

#=============================================================================
 Region traversal
=============================================================================#

function lower_region!(L::RngLowering, r::Region, map::RngStateMap)
    ir = L.ir
    for op in collect(R.ops(ir, r))
        k = R.kind(ir, op)
        if R.isterminator(k)
            L.at_exit[op] = copy(map)
        elseif k == k"scf.for" || k == k"core.loop" || k == k"scf.while" || k == k"core.if"
            lower_control_flow!(L, op, map)
        elseif R.ownsregions(k)
            foreach(sub -> lower_region!(L, sub, copy(map)), R.regions(ir, op))
        else
            f = callee(ir, op)
            is_rng(f, (RNG_READS..., RNG_WRITES...)) && lower_rng_call!(L, op, f, map)
        end
    end
end

# Add zero to turn a literal into an SSA value before the loop.
function materialize_slot!(ir::R.IR, op::Op, map::RngStateMap, slot::RngSlot)
    cur = map[slot]
    cur isa IRValue && return cur
    lit = something(cur, Literal(UInt32(0)))::Literal
    v = result(ir, insert_call!(ir, R.before(op), Intrinsics.addi, lit, Literal(UInt32(0));
                                type = SLOT_TYPE))
    map[slot] = v
    return v
end

function lower_control_flow!(L::RngLowering, op::Op, map::RngStateMap)
    ir = L.ir
    k = R.kind(ir, op)
    regions = collect(R.regions(ir, op))
    active = filter(slot -> any(r -> modifies(ir, r, slot), regions), L.slots)
    if isempty(active)
        foreach(r -> lower_region!(L, r, copy(map)), regions)
        return
    end
    if k == k"core.if"
        foreach(r -> lower_region!(L, r, copy(map)), regions)
        for slot in active
            map[slot] = R.add_input!(ir, R.completion(op), SLOT_TYPE;
                value = src -> slot_value(L.at_exit[R.source_op(src)], slot))
        end
        return
    end
    inits = Any[materialize_slot!(ir, op, map, slot) for slot in active]
    results = R.add_loop_state!(ir, op, SLOT_TYPE, inits) do rs, args
        for (r, vals) in zip(rs, args)
            inner = copy(map)
            for (slot, v) in zip(active, vals)
                inner[slot] = v
            end
            lower_region!(L, r, inner)
        end
        term -> Any[slot_value(L.at_exit[term], slot) for slot in active]
    end
    for (slot, res) in zip(active, results)
        map[slot] = res
    end
end

#=============================================================================
 Main entry point
=============================================================================#

"""
    assign_rng_streams!(ir)

Replace `Intrinsics.rng_default()` with the literal `0`. Number calls to
`Intrinsics.rng_stream()` in program order starting at `1`. Run this pass
before `lower_rng_state!`.
"""
function assign_rng_streams!(ir::R.IR)
    next_id = 1
    R.walk(ir) do op
        f = callee(ir, op)
        if f === Intrinsics.rng_stream
            R.replace!(ir, op => (Literal(next_id),))
            next_id += 1
        elseif f === Intrinsics.rng_default
            R.replace!(ir, op => (Literal(0),))
        end
    end
    return nothing
end

"""
    lower_rng_state!(ir)

Replace counter and seed intrinsics with SSA operations for each stream ID
assigned by `assign_rng_streams!`. Leave kernels without RNG calls unchanged.
"""
function lower_rng_state!(ir::R.IR)
    # Include streams first written inside a branch or loop.
    streams = Set{Int}()
    R.walk(ir) do op
        is_rng(callee(ir, op), (RNG_READS..., RNG_WRITES...)) && push!(streams, stream_key(ir, op))
    end
    isempty(streams) && return nothing
    slots = RngSlot[(h, which) for h in streams for which in (:counter, :seed)]
    map = RngStateMap(slot => nothing for slot in slots)
    # Start each counter at zero and use the host seed for every stream,
    # including non-default ones. The host seed varies between launches.
    # Within a launch, `rng_key` mixes in the stream ID and `Random.seed!`
    # can overwrite the seed of an individual stream.
    ks = insert_call!(ir, R.at_start(ROOT), Intrinsics.kernel_state; type = KernelState)
    seed = insert_call!(ir, R.after(ks), getfield, result(ir, ks), Literal(QuoteNode(:seed));
                        type = SLOT_TYPE)
    for slot in keys(map)
        slot[2] === :seed && (map[slot] = result(ir, seed))
    end
    R.batch!(ir) do
        lower_region!(RngLowering(ir, slots, Dict{Op, RngStateMap}()), ROOT, map)
    end
    return nothing
end
