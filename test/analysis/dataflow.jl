# Unit tests for the generic forward sparse dataflow framework.
#
# These tests pin driver ergonomics and convergence behaviour using a toy
# analysis over plain Julia IR (via RegionIR's `code_structured`) and over IR
# built by hand. Deep CFG-correctness tests live in `test/codegen/*.jl`, where
# real cuTile intrinsic IR exercises `if`s and loops with shapes that we can
# assert against.

using cuTile: R
using cuTile.R: @k_str, Builder, Literal, value!, if!, loop!, yield!, continue!, break!,
                return!, results, regions, arguments

using cuTile: ForwardAnalysis, DataflowResult, analyze, record!, has_value, LatticeAnchor,
              constant_operand
import cuTile: bottom, top, tmerge, transfer, max_iters, operand_value

# An operand for building: values and globals as they are, anything else a literal.
lit(x) = x isa Union{R.Value, GlobalRef} ? x : Literal(x)
call!(b, f, args...; type) = value!(b, k"julia.call", Literal(f), map(lit, args)...; type)

structured(f, argtypes) =
    first(only(R.code_structured(f, argtypes; profile = :single_exit)))

# ── toy analysis: trivial 3-state constant tracking on Int scalars ───────

struct CToP end
const CTOP = CToP()

struct ConstInt <: ForwardAnalysis{Union{Nothing, Int, CToP}} end

bottom(::ConstInt) = nothing
top(::ConstInt) = CTOP
function tmerge(::ConstInt, a, b)
    a === nothing && return b
    b === nothing && return a
    a === CTOP && return CTOP
    b === CTOP && return CTOP
    a == b ? a : CTOP
end

function operand_value(::ConstInt, r::DataflowResult, @nospecialize(op))
    op isa LatticeAnchor && return r[op]
    c = constant_operand(r.ir, op)
    c isa Integer && return Int(c)
    CTOP
end

# Post-inference the IR contains Core.Intrinsics.add_int / sub_int rather
# than Base.:+ / Base.:- (which are inlined away), so hook those.
function transfer(a::ConstInt, r::DataflowResult, @nospecialize(func), ops,
                  ::R.IR, ::R.Op)
    if (func === Core.Intrinsics.add_int || func === Core.Intrinsics.sub_int) &&
       length(ops) == 2
        x = operand_value(a, r, ops[1]); y = operand_value(a, r, ops[2])
        if x isa Int && y isa Int
            return func === Core.Intrinsics.add_int ? x + y : x - y
        end
    end
    return CTOP
end


# ── driver basics ────────────────────────────────────────────────────────

@testset "analyze runs on straight-line IR" begin
    ir = structured(Tuple{Int}) do n::Int
        return n + 5 + 3
    end
    r = analyze(ConstInt(), ir)

    # init_arg seeds CTOP for the closure and the Int arg.
    @test r[ct.kernel_args(ir)[2]] === CTOP
    # Every result in the root region should have been visited.
    for op in R.ops(ir, R.ROOT), v in results(ir, op)
        @test has_value(r, v)
    end
end

@testset "analyze runs on a loop-bearing IR" begin
    ir = structured(Tuple{Int, Int}) do n::Int, acc::Int
        i = 0
        while i < n
            acc += 1
            i += 1
        end
        return acc
    end
    r = analyze(ConstInt(), ir)

    # The loop is promoted to a counted one. Its body arguments should have
    # received a lattice value: the counter is produced by the loop (⊤), the
    # carries at least their initial values.
    fors = filter(op -> R.kind(ir, op) == k"scf.for", all_ops(ir))
    @test length(fors) == 1
    for arg in arguments(ir, only(regions(ir, only(fors))))
        @test has_value(r, arg)
    end
end


# A region owner cuTile knows nothing about: it runs its region once and completes with
# what the region yields.
const K_FAKE_CF = R.register_kind!(:dataflow_test, :fake_cf; results = 1, regions = 1,
    owner = R.RegionOwner(
        entry_successors = (ir, op) -> [R.entry(only(regions(ir, op)))],
        region_successors = (ir, op, r) -> [R.completion(op)]))

@testset "unknown region owners are analysed through their transfers" begin
    local inner, outer
    ir = hand_ir(Any[Any]) do ir, b
        op = R.build!(b, K_FAKE_CF; types = (Int,), regions = 1) do op
            rb = only(R.region_builders(b, op))
            inner = call!(rb, Core.Intrinsics.add_int, 2, 3; type = Int)
            yield!(rb, inner)
        end
        outer = only(results(ir, op))
        return!(b, outer)
    end
    r = analyze(ConstInt(), ir)

    # The region's operations are analysed, and the owner's result is what
    # the region yields to its completion, as the owner's interface says.
    @test r[inner] === 5
    @test r[outer] === 5
end

@testset "each result of an `if` or a loop has its own value" begin
    # A result joins what the transfers into its operation's completion carry at its
    # position: what the arms yield, what the loop breaks with.
    local ifop, lp
    ir = hand_ir(Any[Any, Bool]) do ir, b
        c = arguments(ir, R.ROOT)[2]
        ifop = if!(b, c; types = (Int, Int)) do t, e, _
            yield!(t, Literal(1), Literal(7))
            yield!(e, Literal(1), Literal(8))
        end
        lp = loop!(b, Literal(4); types = (Int, Int)) do body, args, op
            if!(body, c) do t, e, _
                break!(t, op, Literal(2), only(args))
                yield!(e)
            end
            continue!(body, op, only(args))
        end
        return!(b, Literal(nothing))
    end
    r = analyze(ConstInt(), ir)
    @test [r[v] for v in results(ir, ifop)] == [1, CTOP]
    @test [r[v] for v in results(ir, lp)] == [2, 4]
end

@testset "nested loop carries don't leak across loop scope" begin
    # Two nested loops. The inner `continue`'s values target the inner
    # loop; they must NOT be merged into the outer loop's carries.
    #
    # Outer carry: init 100, outer continue 100  → a_out stays at 100.
    # Inner carry: init 200, inner continue 999  → a_in collapses to CTOP.
    # If the framework crossed the inner loop scope, 999 would land on a_out
    # too, dragging it to CTOP.
    local a_out, a_in
    ir = hand_ir(Any[Any]) do ir, b
        loop!(b, Literal(100)) do body, args, outer
            a_out = only(args)
            loop!(body, Literal(200)) do ibody, iargs, inner
                a_in = only(iargs)
                continue!(ibody, inner, Literal(999))
            end
            continue!(body, outer, Literal(100))
        end
        return!(b, Literal(nothing))
    end
    r = analyze(ConstInt(), ir)

    @test r[a_out] === 100      # outer carry preserved; inner didn't leak in
    @test r[a_in]  === CTOP     # inner carry: 200 ⊔ 999 → ⊤
end


# ── soundness: ⊥ must never act as best-info at a join ──────────────────

@testset "pi passes through; unmodeled statements record ⊤" begin
    local pi_v, global_v
    ir = hand_ir(Any[Any]) do ir, b
        sum = call!(b, Core.Intrinsics.add_int, 2, 3; type = Int)
        pi_v = value!(b, k"julia.pi", sum; type = Int, attributes = (; type = Int))
        global_v = value!(b, k"julia.value", GlobalRef(Base, :pi); type = Any)
        return!(b, pi_v)
    end
    r = analyze(ConstInt(), ir)

    @test r[pi_v] === 5         # pi forwards its operand's fact
    @test r[global_v] === CTOP  # no transfer rule — never lingers at ⊥
end

@testset "pi-fed loop carry does not keep the init value's fact" begin
    # Loop carry: init 16, the continue passes a pi of an unanalysed
    # argument. The pi's result used to linger at ⊥ (the walk skipped
    # non-call statements), and ⊥ is the merge identity — so the carry
    # incorrectly kept "divisible by 16" across iterations that replace
    # it with an arbitrary value.
    local carry
    ir = hand_ir(Any[Any, Int]) do ir, b
        loop!(b, Literal(16)) do body, args, lp
            carry = only(args)
            p = value!(body, k"julia.pi", ct.kernel_args(ir)[2]; type = Int,
                       attributes = (; type = Int))
            continue!(body, lp, p)
        end
        return!(b, Literal(nothing))
    end

    r = cuTile.analyze_divisibility(ir)
    @test cuTile.div_by(r, carry) == 1
end

@testset "loops merge continues nested behind if branches" begin
    # A continue may sit inside a nested `if` arm rather than end the body.
    # Its values must be merged into the loop carries like the direct
    # back-edge's. (A counted loop cannot be continued from inside an `if`,
    # so this is a general loop.)
    local carry
    ir = hand_ir(Any[Any]) do ir, b
        loop!(b, Literal(100)) do body, args, lp
            carry = only(args)
            if!(body, Literal(true)) do t, e, _
                continue!(t, lp, Literal(999))
                yield!(e)
            end
            continue!(body, lp, carry)
        end
        return!(b, Literal(nothing))
    end

    r = analyze(ConstInt(), ir)
    @test r[carry] === CTOP     # 100 ⊔ 999 → ⊤, not 100
end


# ── user-written Intrinsics.assume ───────────────────────────────────────

@testset "assume(DivBy) refines through a QuoteNode predicate" begin
    # Pass-constructed assumes embed the predicate value directly; user-
    # written kernels arrive with it const-folded into a QuoteNode. Both
    # must refine.
    local v
    ir = hand_ir(Any[Any, Int]) do ir, b
        v = call!(b, cuTile.Intrinsics.assume, ct.kernel_args(ir)[2],
                  QuoteNode(cuTile.DivBy(16)); type = Int)
        return!(b, v)
    end

    r = cuTile.analyze_divisibility(ir)
    @test cuTile.div_by(r, v) == 16
end


# ── exti signedness (divisibility) ───────────────────────────────────────

# `func(constant(scalar), T, operands...)`, of type `T`: the IR and the call's result.
function converted_ir(scalar, func, T, operands...)
    local v
    S = typeof(scalar)
    RT = T isa GlobalRef ? getglobal(T.mod, T.name) : T
    ir = hand_ir(Any[Any]) do ir, b
        c = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), scalar, S; type = S)
        v = call!(b, func, c, T, operands...; type = RT)
        return!(b, v)
    end
    return ir, v
end

@testset "exti preserves sound divisibility" begin
    mk_exti(scalar, T, s) = begin
        ir, v = converted_ir(scalar, cuTile.Intrinsics.exti, T, QuoteNode(s))
        cuTile.div_by(cuTile.analyze_divisibility(ir), v)
    end

    # Sign-extension preserves the value, and so the divisor.
    @test mk_exti(Int8(-6), Int32, cuTile.Signedness.Signed) == 6

    # Zero-extension of Int8(-6) yields 250 = -6 + 2^8, which is not a
    # multiple of 6; only divisors of gcd(6, 2^8) = 2 survive.
    @test mk_exti(Int8(-6), Int32, cuTile.Signedness.Unsigned) == 2

    # Sign-extension of UInt8(250) produces -6, so the same reduction applies.
    @test mk_exti(UInt8(250), Int32, cuTile.Signedness.Signed) == 2

    # A differently signed destination also reinterprets the result.
    @test mk_exti(Int8(-6), UInt32, cuTile.Signedness.Signed) == 2

    # The reduction also works when 2^srcbits does not fit in Int.
    @test mk_exti(Int64(-6), Int128, cuTile.Signedness.Unsigned) == 2
end


@testset "bitcast preserves only sound analysis facts" begin
    bitcast_ir(scalar, T) = converted_ir(scalar, cuTile.Intrinsics.bitcast, T)
    divby(scalar, T) = let (ir, v) = bitcast_ir(scalar, T)
        cuTile.div_by(cuTile.analyze_divisibility(ir), v)
    end

    # Reinterpretation preserves bits, not the scalar value tracked by
    # ConstantAnalysis.
    ir, v = bitcast_ir(Int32(-1), UInt32)
    constants = cuTile.analyze_constants(ir)
    @test cuTile.const_value(constants, v) === nothing

    # A signedness change can add 2^width to the mathematical value. Only
    # power-of-two divisors survive that change.
    @test divby(Int32(-3), UInt32) == 1
    @test divby(Int32(-4), UInt32) == 4
    @test divby(Int32(-4), GlobalRef(Core, :UInt32)) == 4
    @test divby(Int64(-6), UInt64) == 2

    # Same-signedness integer bitcasts retain the divisor; non-integer
    # bitcasts do not carry integer divisibility facts.
    @test divby(Int32(-6), Int32) == 6
    @test divby(Int32(-4), Float32) == 1
end

@testset "divisibility of integer literals outside the Int range" begin
    function constant_divby(val)
        local c, bc
        T = typeof(val)
        ir = hand_ir(Any[Any]) do ir, b
            c = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), val, T; type = T)
            bc = call!(b, cuTile.Intrinsics.broadcast, val, QuoteNode((16,));
                       type = cuTile.Tile{T, Tuple{16}})
            return!(b, bc)
        end
        r = cuTile.analyze_divisibility(ir)
        return cuTile.div_by.(Ref(r), (c, bc, Literal(val)))
    end

    # Magnitudes that don't fit in an `Int` keep their power-of-2 part.
    max_pow2 = 1 << (Sys.WORD_SIZE - 2)
    @test constant_divby(0x8000_0000_0000_0000) == (max_pow2, max_pow2, max_pow2)
    @test constant_divby(0x8000_0000_0000_0010) == (16, 16, 16)
    @test constant_divby(typemax(UInt64)) == (1, 1, 1)
    @test constant_divby(typemin(Int)) == (max_pow2, max_pow2, max_pow2)
end


@testset "constant analysis evaluates integer conversions" begin
    function converted_constant(scalar, func, T, operands...)
        ir, v = converted_ir(scalar, func, T, operands...)
        cuTile.const_value(cuTile.analyze_constants(ir), v)
    end

    signed = QuoteNode(cuTile.Signedness.Signed)
    unsigned = QuoteNode(cuTile.Signedness.Unsigned)

    @test converted_constant(Int8(-6), cuTile.Intrinsics.exti, Int32, signed) ===
          Int32(-6)
    @test converted_constant(Int8(-6), cuTile.Intrinsics.exti, Int32, unsigned) ===
          Int32(250)
    @test converted_constant(UInt8(250), cuTile.Intrinsics.exti, Int32, signed) ===
          Int32(-6)
    @test converted_constant(Int8(-6), cuTile.Intrinsics.exti, UInt32, signed) ===
          UInt32(0xffff_fffa)
    @test converted_constant(Int64(-6), cuTile.Intrinsics.exti, UInt128, unsigned) ===
          UInt128(typemax(UInt64) - 5)

    @test converted_constant(Int64(1), cuTile.Intrinsics.trunci, Int32) === Int32(1)
    @test converted_constant(Int64(0xffff_ffff), cuTile.Intrinsics.trunci, Int32) ===
          Int32(-1)
    @test converted_constant(Int64(-1), cuTile.Intrinsics.trunci, UInt32) ===
          typemax(UInt32)
    @test converted_constant(typemax(UInt64), cuTile.Intrinsics.trunci, Int32) ===
          Int32(-1)
end

@testset "constant analysis merges by identity" begin
    a = cuTile.ConstantAnalysis()
    @test cuTile.tmerge(a, 0.0f0, 0.0f0) === 0.0f0
    @test cuTile.tmerge(a, 0.0f0, -0.0f0) === cuTile.CONSTANT_TOP
    @test cuTile.tmerge(a, NaN32, NaN32) === NaN32

    # and stops once a NaN no longer changes: an `if` whose arms both yield one
    local ifop
    ir = hand_ir(Any[Any, Bool]) do ir, b
        ifop = if!(b, arguments(ir, R.ROOT)[2]; types = (Float32,)) do t, e, _
            yield!(t, Literal(NaN32))
            yield!(e, Literal(NaN32))
        end
        return!(b, only(results(ir, ifop)))
    end
    r = analyze(cuTile.ConstantAnalysis(), ir)
    @test r[only(results(ir, ifop))] === NaN32
    # a loop that completes with one
    local lp
    ir = hand_ir(Any[Any]) do ir, b
        lp = loop!(b; types = (Float32,)) do body, args, op
            break!(body, op, Literal(NaN32))
        end
        return!(b, only(results(ir, lp)))
    end
    r = analyze(cuTile.ConstantAnalysis(), ir)
    @test r[only(results(ir, lp))] === NaN32
end

@testset "the analyses give up conservatively at their pass limit" begin
    # An outer loop carrying `n` arrays whose inner loop hands them back rotated by one:
    # each pass adds a root to each carry's alias set, so the sets settle after `n`.
    TA = ct.TileArray{Float32, 1, Int32, ct.ArraySpec{1}(16, true)}
    function rotation(n)
        local outer
        ir = hand_ir(Any[Any; Bool; fill(TA, n)]) do ir, b
            c = arguments(ir, R.ROOT)[2]
            arrays = arguments(ir, R.ROOT)[3:end]
            outer = loop!(b, arrays...; types = fill(TA, n)) do body, args, op
                inner = loop!(body; types = fill(TA, n)) do ib, _, iop
                    break!(ib, iop, circshift(args, 1)...)
                end
                if!(body, c) do t, e, _
                    continue!(t, op, results(ir, inner)...)
                    break!(e, op, args...)
                end
                R.unreachable!(body)
            end
            return!(b, Literal(nothing))
        end
        return cuTile.alias_class(cuTile.analyze_aliases(ir), first(results(ir, outer)))
    end
    @test length(rotation(4)) == 4                       # every array, and nothing else
    @test rotation(4) !== cuTile.ALIAS_UNIVERSE
    @test rotation(40) === cuTile.ALIAS_UNIVERSE         # (more passes than allowed)

    # the same with integers, all 8 but one 4: the 4 moves on a carry per pass
    function scalar_rotation(n)
        local outer
        ir = hand_ir(Any[Any, Bool]) do ir, b
            c = arguments(ir, R.ROOT)[2]
            inits = [Literal(i == 1 ? 4 : 8) for i in 1:n]
            outer = loop!(b, inits...; types = fill(Int, n)) do body, args, op
                inner = loop!(body; types = fill(Int, n)) do ib, _, iop
                    break!(ib, iop, circshift(args, 1)...)
                end
                if!(body, c) do t, e, _
                    continue!(t, op, results(ir, inner)...)
                    break!(e, op, args...)
                end
                R.unreachable!(body)
            end
            return!(b, last(results(ir, outer)))
        end
        v = last(results(ir, outer))
        cuTile.analyze_constants(ir)
        cuTile.analyze_bounds(ir)
        return cuTile.div_by(cuTile.analyze_divisibility(ir), v)
    end
    @test scalar_rotation(4) == 4
    @test scalar_rotation(40) == 1
end

@testset "constant analysis converges on a NaN constant" begin
    # The fixpoint loop re-records every value on each pass; a NaN is not `==`
    # to itself, so it must not count as a change.
    local nan
    ir = hand_ir(Any[Any]) do ir, b
        nan = call!(b, cuTile.Intrinsics.constant, (), NaN32, Float32; type = Float32)
        return!(b, nan)
    end
    @test cuTile.const_value(cuTile.analyze_constants(ir), nan) === NaN32
end


# ── convergence cap ──────────────────────────────────────────────────────

# A deliberately non-monotone analysis: its `tmerge` never stabilises, so the
# outer fixpoint loop must hit `max_iters` and error cleanly.
struct Oscillate <: ForwardAnalysis{Int} end
bottom(::Oscillate) = 0
top(::Oscillate) = typemax(Int)
tmerge(::Oscillate, a, b) = a == b ? a : a + 1      # non-monotone
transfer(::Oscillate, r, @nospecialize(func), ops, ::R.IR, ::R.Op) = 1
max_iters(::Oscillate) = 3

@testset "non-convergence is detected and errors" begin
    ir = structured(Tuple{Int, Int}) do n::Int, a::Int
        acc = a
        i = 0
        while i < n
            acc += 1
            i += 1
        end
        return acc
    end
    err = try
        analyze(Oscillate(), ir)
        nothing
    catch e
        e
    end
    @test err isa cuTile.NotConverged
    # The diagnostic should name the analysis and surface a concrete
    # offending anchor to point the reader at what oscillated.
    @test occursin("Oscillate", err.msg)
    @test occursin("last changed anchor", err.msg)
end
