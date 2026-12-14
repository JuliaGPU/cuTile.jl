using cuTile: R
using cuTile.R: @k_str, Literal, Absent, if!, yield!, return!, arguments, result, terminator

const FORWARD_CONST = Int32(7)

# `if c` that yields nothing for its result on one arm and `x` on the other, whose result
# the function returns; `forward_if_projections!` run on it. Returns what is returned and
# the `if`'s result.
function forwarded(x)
    local res
    ir = hand_ir(Any[Any, Bool, Int32]) do ir, b
        c, arg = arguments(ir, R.ROOT)[2:3]
        op = if!(b, c; types = (Int32,)) do t, e, _
            yield!(t, Absent())
            yield!(e, x === :arg ? arg : x)
        end
        res = result(ir, op)
        return!(b, res)
    end
    ct.forward_if_projections!(ir)
    return ir, R.operand(ir, terminator(ir, R.ROOT), :value), res
end

@testset "forward_if_projections! forwards only what evaluates nothing" begin
    # a value defined outside the `if` replaces its result
    ir, returned, res = forwarded(:arg)
    @test returned == arguments(ir, R.ROOT)[3]
    # a binding replaces it where it is data, not where it is read (an IR without worlds
    # reads it on Julia 1.12 and later; 1.11 takes a constant as data)
    g = GlobalRef(@__MODULE__, :FORWARD_CONST)
    ir, returned, res = forwarded(g)
    @test R.evaluated(ir, g) == (VERSION >= v"1.12-")
    @test returned == (R.evaluated(ir, g) ? res : g)
end

# `body` lifted for `tt`, with the passes `eliminate_loop_guards!` relies on run before it:
# the conversion to `tile` operations and `forward_if_projections!`.
function lifted_loop(body, tt)
    ir = only(ct.code_structured(body, tt; optimize=false)).first
    ct.canonicalize!(ir)
    ct.forward_if_projections!(ir)
    return ir
end

# The `scf.for`s of `ir`, and how many of them are in an arm of a `core.if`.
function guarded_loops(ir)
    loops, guarded = 0, 0
    R.walk(ir) do op
        R.kind(ir, op) == k"scf.for" || return
        loops += 1
        o = R.owner(ir, R.parent(ir, op))
        o !== nothing && R.kind(ir, o) == k"core.if" && (guarded += 1)
    end
    return (; loops, guarded)
end

function sum_loads(a, start, stop)
    acc = zeros(Float32, (16,))
    for i in start:stop
        acc = acc .+ ct.load(a, i, (16,))
    end
    ct.store(a, 1, acc)
    return
end
sum_loads_from1(a, stop::Int32) = sum_loads(a, Int32(1), stop)
sum_loads_from1(a, stop::Int64) = sum_loads(a, 1, stop)
sum_loads_from2(a, stop) = sum_loads(a, oftype(stop, 2), stop)

@testset "eliminate_loop_guards! on lifted loops" begin
    spec = ct.ArraySpec{1}(16, true)
    A = ct.TileArray{Float32,1,Int32,spec}
    # From a constant start, `R.exclusive_loops!` counts the loop from one below it, which
    # runs zero times exactly when Julia's guard skips it.
    for f in (sum_loads_from1, sum_loads_from2), T in (Int32, Int64)
        ir = lifted_loop(f, Tuple{A, T})
        @test guarded_loops(ir) == (; loops = 1, guarded = 1)
        ct.eliminate_loop_guards!(ir)
        @test guarded_loops(ir) == (; loops = 1, guarded = 0)
        R.verify(ir)
    end
    # From a start known at run time the guard stays: the loop counts in a wider type
    # (32 bits) or within an outer loop of one or two trips (64 bits), whose bounds the
    # guarded arm computes.
    for T in (Int32, Int64)
        ir = lifted_loop(sum_loads, Tuple{A, T, T})
        ct.eliminate_loop_guards!(ir)
        @test guarded_loops(ir).guarded == 1
    end
end
