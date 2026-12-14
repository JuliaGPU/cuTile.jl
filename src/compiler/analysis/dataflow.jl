# Forward dataflow over SSA values. As in MLIR's SparseForwardDataFlowAnalysis,
# the lattice belongs to each value. RegionIR transfers determine how values
# meet at control-flow joins. Walk the IR until a full pass changes no facts.

"""
    LatticeAnchor

An operation result or a region argument, including a kernel argument.
"""
const LatticeAnchor = IRValue


#=============================================================================
 Analysis protocol
=============================================================================#

"""
    ForwardAnalysis{T}

A monotone forward analysis with lattice elements of type `T`. Implement
the following methods for a concrete analysis `a`.

- `bottom(a)::T` is the initial value for every SSA value.
- `top(a)::T` represents an unknown result. Joining with top gives top.
- `tmerge(a, x::T, y::T)::T` computes the least upper bound. The driver
  detects changes using `===` and `==`, so `T` must support equality.
- `transfer(a, result, func, ops, ir, op)::T` computes the result of a
  resolved call. Use `result[v]` to read the current facts for an SSA
  operand `v`. Leave `result` unchanged.

The driver joins inputs separately for each region argument and each
result of a region owner. For example, each `if` result receives the
corresponding value from each arm. A counted loop can return its initial
values if it skips the body.

Override these methods to refine the defaults.

- `operand_value(a, result, op)::T` looks up SSA values and returns top
  for other operands. Override it to recognize literals.
- `init_arg(a, i, argtype)::T` initializes kernel argument `i` to top.
- `produced_value(a, result, ir, owner)::T` returns top for an argument
  supplied by the owner itself, such as a loop counter.
- `max_iters(a)::Int` limits the number of passes to 32 by default.
  `analyze` throws `NotConverged` if the final pass still changes facts.
"""
abstract type ForwardAnalysis{T} end

function bottom end
function top end
function tmerge end
function transfer end

init_arg(a::ForwardAnalysis{T}, ::Int, @nospecialize(_)) where {T} = top(a)::T
max_iters(::ForwardAnalysis) = 32


#=============================================================================
 Result
=============================================================================#

"""
    DataflowResult{A, T}

Facts computed by analysis `A` for individual SSA values.

- `r[v]` returns the lattice element for `v`, or bottom if absent.
- `r[v] = x` records a fact without merging. Use this only for new SSA values,
  such as a broadcast of a known constant inserted during rewriting.
  Rerun the analysis when changing an existing definition.
- `has_value(r, v)` distinguishes a stored entry from a missing one.
- `pairs(r)` iterates over stored entries.
"""
struct DataflowResult{A <: ForwardAnalysis, T}
    analysis::A
    values::Dict{LatticeAnchor, T}
    ir::R.IR
end

DataflowResult(a::ForwardAnalysis{T}, ir::R.IR) where {T} =
    DataflowResult{typeof(a), T}(a, Dict{LatticeAnchor, T}(), ir)

Base.getindex(r::DataflowResult, @nospecialize(key)) =
    key isa LatticeAnchor ? get(r.values, key, bottom(r.analysis)) : bottom(r.analysis)

function Base.setindex!(r::DataflowResult{A, T}, val::T,
                        key::LatticeAnchor) where {A, T}
    r.values[key] = val
    return r
end

"""
    has_value(r, key) -> Bool

Return whether `r` contains an entry for `key`.
"""
has_value(r::DataflowResult, @nospecialize(key)) =
    key isa LatticeAnchor && haskey(r.values, key)

"""Iterate over stored SSA values and their lattice elements."""
Base.pairs(r::DataflowResult) = pairs(r.values)

"""Iterate over the stored lattice elements."""
Base.values(r::DataflowResult) = values(r.values)

"""
    operand_value(analysis, result, op) -> T

Read the current fact for an SSA operand. Other operands default to top.
Override this method to interpret literals.
"""
operand_value(a::ForwardAnalysis, r::DataflowResult, @nospecialize(op)) =
    op isa LatticeAnchor ? r[op] : top(a)

"""
    constant_operand(ir, x) -> value or nothing

Return the known constant for `x`, or `nothing` if unknown.
"""
constant_operand(ir::R.IR, @nospecialize(x)) =
    (c = R.known_constant(ir, x); c === nothing ? nothing : something(c))

function bitinteger_eltype(@nospecialize(T))
    T = CC.widenconst(T)
    T isa DataType || return nothing
    T <: Tile && (T = eltype(T))
    return T isa DataType && T <: Base.BitInteger ? T : nothing
end

bitinteger_width(T::DataType) = T === Bool ? 1 : sizeof(T) * 8

#=============================================================================
 Driver
=============================================================================#

"""Raised when an analysis still changes after `max_iters` passes."""
struct NotConverged <: Exception
    msg::String
end
Base.showerror(io::IO, e::NotConverged) = print(io, e.msg)

"""
    analyze(analysis, ir) -> DataflowResult

Initialize kernel arguments with `init_arg` and apply transfer functions
until the analysis reaches a fixed point.
"""
function analyze(analysis::A, ir::R.IR) where {A <: ForwardAnalysis}
    result = DataflowResult(analysis, ir)

    for (i, (v, argtype)) in enumerate(zip(kernel_args(ir), R.julia_info(ir).argtypes))
        x = init_arg(analysis, i, argtype)
        is_bottom(analysis, x) || (result[v] = x)
    end

    into = Dict{R.Target, Vector{R.Transfer}}()
    for tr in R.transfers(ir)
        push!(get!(Vector{R.Transfer}, into, tr.target), tr)
    end
    walk = DataflowWalk(ir, into, ChangeTracker(true, nothing))
    cap = max_iters(analysis)
    for _ in 1:cap
        walk.tracker.dirty || return result
        walk.tracker.dirty = false
        walk!(analysis, result, ROOT, walk)
    end
    walk.tracker.dirty && throw(NotConverged(
        "dataflow analysis $(nameof(A)) did not converge in $cap iterations " *
        "(last changed anchor: $(walk.tracker.last_changed))"))
    return result
end

# Rotating values through loop carries can take one pass per carry.
# On timeout, discard partial facts so all queries fall back to unknown.
function analyze_or_give_up(analysis::A, ir::R.IR) where {A <: ForwardAnalysis}
    try
        return analyze(analysis, ir)
    catch e
        e isa NotConverged || rethrow()
        return DataflowResult(analysis, ir)
    end
end

"""
    ChangeTracker

Track whether a pass changed any facts. Keep the last changed SSA value
for the diagnostic if the analysis fails to converge.
"""
mutable struct ChangeTracker
    dirty::Bool
    last_changed::Union{Nothing, LatticeAnchor}
end

"""Return whether `v` is the bottom element of `analysis`."""
is_bottom(analysis::ForwardAnalysis, @nospecialize(v)) = v === bottom(analysis)


#=============================================================================
 Region walk & transfer dispatch
=============================================================================#

struct DataflowWalk
    ir::R.IR
    into::Dict{R.Target, Vector{R.Transfer}}   # the transfers into each target
    tracker::ChangeTracker
end

function walk!(analysis::ForwardAnalysis, result::DataflowResult, r::Region, w::DataflowWalk)
    ir = w.ir
    for op in R.ops(ir, r)
        k = R.kind(ir, op)
        R.isterminator(k) && continue
        if R.ownsregions(k)
            transfer_cf!(analysis, result, op, w)
        elseif (f = callee(ir, op)) !== nothing
            record!(analysis, result, R.result(ir, op),
                    transfer(analysis, result, f, R.operands(ir, op, :args), ir, op), w.tracker)
        elseif k == k"julia.pi"
            # A type refinement leaves the runtime value unchanged.
            record!(analysis, result, R.result(ir, op),
                    operand_value(analysis, result, R.operand(ir, op, :value)), w.tracker)
        else
            # Record top for unknown operations. Bottom is the identity of
            # a join, so leaving a result at bottom would let facts from a
            # different path survive the merge.
            for v in R.results(ir, op)
                record!(analysis, result, v, top(analysis), w.tracker)
            end
        end
    end
end

# An owner may produce a value itself or forward an input operand.
input_value(analysis, result, ir, owner::Op, @nospecialize(u)) =
    u === nothing ? produced_value(analysis, result, ir, owner) :
                    operand_value(analysis, result, R.operand(ir, u))

"""
    produced_value(analysis, result, ir, owner) -> T

Return the fact for an argument produced by `owner`, such as a counted
loop's induction variable. The default is top.
"""
produced_value(a::ForwardAnalysis, ::DataflowResult, ::R.IR, ::Op) = top(a)

"""
    transfer_cf!(analysis, result, op, walk)

Join incoming values at each region entry, walk the region, then join
the values that complete `op` into its results.
"""
function transfer_cf!(analysis::ForwardAnalysis, result::DataflowResult, op::Op,
                      w::DataflowWalk)
    ir = w.ir
    for r in R.regions(ir, op)
        record_inputs!(analysis, result, op, R.entry(r), w)
        walk!(analysis, result, r, w)
    end
    record_inputs!(analysis, result, op, R.completion(op), w)
end

function record_inputs!(analysis::ForwardAnalysis, result::DataflowResult, op::Op,
                        t::R.Target, w::DataflowWalk)
    for tr in get(w.into, t, R.Transfer[]), (v, u) in R.bindings(w.ir, tr)
        record!(analysis, result, v, input_value(analysis, result, w.ir, op, u), w.tracker)
    end
end

"""
    record!(analysis, result, key, new_val, tracker)

Join `new_val` with the current fact for `key`. Record any change in
`tracker` so the driver runs another pass.
"""
function record!(analysis::ForwardAnalysis{T}, result::DataflowResult,
                 key::LatticeAnchor, new_val::T, tracker::ChangeTracker) where {T}
    if has_value(result, key)
        old = result[key]
        merged = tmerge(analysis, old, new_val)
        # Identity detects a stable NaN even though `NaN == NaN` is false.
        (merged === old || merged == old) && return
        result[key] = merged
    else
        is_bottom(analysis, new_val) && return  # don't pollute the dict with ⊥
        result[key] = new_val
    end
    tracker.dirty = true
    tracker.last_changed = key
    return
end
