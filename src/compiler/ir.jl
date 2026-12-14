# cuTile uses RegionIR's `:single_exit` form with counted loops promoted.
# Scalar elimination turns calls to cuTile intrinsics, `getfield` and `tuple`
# into `tile` operations. Other calls keep their Julia representation.

import RegionIR as R
using RegionIR: Op, Region, ROOT, ArgumentOf, Literal, Absent, SourceLocation, @k_str,
                 result, defining_op
const IRValue = R.Value             # (`Value` is a Tile IR bytecode value)

# In addition to one kind per function, the dialect has three operations
# for memory ordering and one for errors.
#
# - `tile.make_token` creates the root token at kernel entry.
# - `tile.join_tokens` orders a token after all its inputs.
# - `tile.token_result` names the operation that produced a memory token.
# - `tile.throw` reports a compile-time error or emits a failing assertion.
#   Leaving out the exception object lets DCE remove its construction.
const K_MAKE_TOKEN = k"tile.make_token"
const K_JOIN_TOKENS = k"tile.join_tokens"
const K_TOKEN_RESULT = k"tile.token_result"
const K_THROW = k"tile.throw"

# Map between Julia functions and their corresponding `tile` kinds.
const KIND_OF = IdDict{Any, R.Kind}()
const FUNC_OF = Dict{R.Kind, Any}()

function tile_functions()
    fs = Any[getfield, tuple]
    for n in names(Intrinsics; all = true)
        (n in (:eval, :include) || startswith(string(n), '#')) && continue
        isdefined(Intrinsics, n) || continue
        f = getfield(Intrinsics, n)
        f isa Function && parentmodule(f) === Intrinsics && push!(fs, f)
    end
    return fs
end

# Tokens order memory accesses but touch no memory themselves. Without an
# explicit memory summary, LICM would treat token operations as writes.
const TOKEN_SUMMARY = (; removable = true, speculatable = false, repeatable = false,
                       memory = :none)

# Register after defining the intrinsics for the precompilation workload,
# then again in `__init__` to populate RegionIR's registry in the new process.
function register_tile_dialect()
    R.register_kind!(:tile, :make_token; results = 1, summary = TOKEN_SUMMARY)
    R.register_kind!(:tile, :join_tokens; operands = [Symbol("tokens...")], results = 1,
                     summary = TOKEN_SUMMARY)
    R.register_kind!(:tile, :token_result;
                     operands = [R.OperandRole(:producer; token = true)], results = 1,
                     summary = TOKEN_SUMMARY)
    R.register_kind!(:tile, :throw; attributes = [:message => String, :runtime => Bool])
    for f in tile_functions()
        k = R.register_kind!(:tile, nameof(f); operands = [Symbol("args...")], results = 1,
                             summary = tile_summary(f))
        KIND_OF[f] = k
        FUNC_OF[k] = f
    end
    return
end

"""
    TileLayer()

Check cuTile's type rules after scalar elimination. Once `R.setlayer!`
installs this layer, the IR uses tile types and cannot be exported to Julia.
"""
struct TileLayer end

# A counted loop uses a zero-dimensional counter and bounds of the same
# element type. An `if` can take a scalar Bool or a Boolean tile. If-conversion
# flattens branches on shaped conditions. Codegen diagnoses loops with shaped
# bounds or conditions because a loop cannot run separately for each element.
function R.layer_problems(::TileLayer, ir::R.IR)
    out = Pair{Op, String}[]
    R.walk(ir) do op
        k = R.kind(ir, op)
        if k == k"core.if" || k == k"scf.condition"
            c = R.operand(ir, op, :cond)
            T = CC.widenconst(R.operand_type(ir, c))
            T <: Union{Bool, Tile{Bool}} ||
                push!(out, op => "a branch on $(T === Any ? c : T), not a Bool tile")
            return
        end
        k == k"scf.for" || return
        iv = first(R.arguments(ir, R.region(ir, op, :body)))
        T = R.type(ir, iv)
        T isa DataType && T <: Tile && size(T) == () ||
            push!(out, op => "a counted loop whose counter is a $T, not a 0-d tile")
        # Kernel arguments acquire their tile types at the boundary.
        for name in (:lower, :upper, :step)
            o = R.operand(ir, op, name)
            o isa IRValue || continue
            S = R.type(ir, o)
            eltype(boundary_jltype(CC.widenconst(S))) === eltype(T) ||
                push!(out, op => "a counted loop whose $name is a $S, not a $T")
        end
    end
    return out
end


## Reading calls

# `R.operands(ir, op, :args)` returns the arguments for both representations.
# For Julia calls it skips the callee. For tile operations it covers all operands.

"""Return the function for a tile operation or a resolved Julia call.
Return `nothing` for an unknown callee or a missing definition."""
callee(ir::R.IR, ::Nothing) = nothing
function callee(ir::R.IR, op::Op)
    k = R.kind(ir, op)
    f = get(FUNC_OF, k, nothing)
    f === nothing || return f
    k == k"julia.call" || k == k"julia.invoke" || return nothing
    c = R.callee(ir, op)
    return c === nothing ? nothing : something(c)
end

"""
    insert_call!(ir, pos, f, args...; type) -> Op

Insert a call to `f` with arguments `args` and result type `type` at `pos`.
Use the corresponding tile operation if available, otherwise a Julia call.
"""
function insert_call!(ir::R.IR, pos::R.Position, @nospecialize(f), @nospecialize(args...); type)
    k, os = call_operands(f, args)
    return R.insert!(ir, pos, k, os...; types = (type,))
end

"""Replace `op` in place with a call to `f` using the same rules as `insert_call!`."""
function replace_call!(ir::R.IR, op::Op, @nospecialize(f), @nospecialize(args...); kwargs...)
    k, os = call_operands(f, args)
    return R.replace!(ir, op, k, os...; kwargs...)
end

function call_operands(@nospecialize(f), args)
    k = get(KIND_OF, f, nothing)
    return k === nothing ? (k"julia.call", Any[Literal(f), args...]) : (k, args)
end

# Look up constants in the IR's valid worlds (the current world on Julia
# 1.11). A launch compiles in the world frozen by `invoke_frozen` when cuTile
# loaded, which can predate the kernel's globals. Keep the original binding
# if a literal would be interpreted as IR syntax or evaluated at the use.
function global_value(ir::R.IR, @nospecialize(x))
    x isa GlobalRef || return x
    c = R.known_constant(ir, x)
    c === nothing && return x
    v = something(c)
    v isa Union{GlobalRef, QuoteNode} && return x
    l = Literal(v)
    return R.evaluated(ir, l) ? x : l
end

# Preserve result IDs when converting calls to tile operations. Forward
# constants through `pi` and `value` so a constant defined in a loop does
# not keep its users there. Only forward data. Forwarding an expression
# could change how often Julia evaluates it.
function convert_calls!(ir::R.IR)
    R.walk(ir) do op
        k = R.kind(ir, op)
        if k == k"julia.pi" || k == k"julia.value"
            x = global_value(ir, R.operand(ir, op, :value))
            x isa Literal && !R.evaluated(ir, x) && R.replace!(ir, op => (x,))
            return
        end
        iscall = k == k"julia.call" || k == k"julia.invoke"
        tk = iscall ? get(KIND_OF, callee(ir, op), nothing) : nothing
        if tk !== nothing
            R.replace!(ir, op, tk, (global_value(ir, o) for o in R.operands(ir, op, :args))...)
            return
        end
        # Leave the callee for `callee` to resolve.
        os = iscall ? R.operands(ir, op, :args) : R.operands(ir, op)
        for (i, o) in enumerate(collect(os))
            o isa GlobalRef || continue
            x = global_value(ir, o)
            x isa Literal && R.setoperand!(ir, iscall ? R.Use(ir, op, :args, i) : R.Use(op, i), x)
        end
    end
end

"""Return kernel arguments in root-region order, including the function first."""
kernel_args(ir::R.IR) = R.arguments(ir, ROOT)
