# Codegen tests for `BoundsAnalysis` and the bounded-predicate
# emission path through `op_predicates` (analysis/assume.jl). The
# analysis tracks integer-valued SSA values to a closed `[lo, hi]`
# interval; `op_predicates` intersects the result with the structural
# lower bound (sizes/strides ≥ 0) and emits a sharper `Bounded(lo, hi)`
# predicate where the dataflow has information.
#
# Today the dataflow doesn't add information at `make_tensor_view`
# operands for typical kernels (sizes come from `getfield(arg, :sizes)`
# which is `top`, or literal tuples that the pass skips), so the
# observable IR is byte-identical to the prior hardcoded path. The
# real consumers are downstream — e.g. `no_wrap_pass!` on integer
# arithmetic — and the analysis is exercised directly below.

@testset "bounds — kernel-arg sizes still get Bounded(0, ?)" begin
    # Round-trip check: the structural lower bound `0` is preserved
    # when the dataflow has nothing else to add.
    spec = ct.ArraySpec{1}(16, true)
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
            ct.store(a, 1, ct.load(a, 1, (16,)))
            return
        end
        @check "assume bounded<0, ?>"
    end
end

@testset "bounds — slice operand keeps Bounded(0, ?) when both endpoints unknown" begin
    # `a[i:j]` with scalar args produces `subi(stop, start_0)` whose
    # bounds analysis is `top`. After intersection with structural
    # `[0, ∞)`, we still emit `bounded<0, ?>`.
    spec = ct.ArraySpec{1}(16, true)
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, Int32, Int32}) do a, i, j
            sub = @view a[i:j]
            ct.store(sub, 1, ct.load(sub, 1, (16,)))
            return
        end
        @check "assume bounded<0, ?>"
    end
end

#=============================================================================
 Direct-API tests for the analysis lattice & transfer rules. These
 bypass the codegen path and exercise `analyze_bounds` on small IR built
 by hand — they pin the lattice semantics (widening, interval
 arithmetic, counted loop IV seeding, getfield bounds) so future changes have
 to keep producing the same facts.
=============================================================================#

@testset "bounds — lattice basics" begin
    a = cuTile.BoundsAnalysis()

    # Bottom acts as identity in tmerge.
    @test cuTile.tmerge(a, cuTile.bottom(a), cuTile.IntRange(0, 5)) ==
          cuTile.IntRange(0, 5)
    @test cuTile.tmerge(a, cuTile.IntRange(0, 5), cuTile.bottom(a)) ==
          cuTile.IntRange(0, 5)

    # Aggressive widening: any disagreement opens the offending endpoint.
    @test cuTile.tmerge(a, cuTile.IntRange(0, 5), cuTile.IntRange(0, 5)) ==
          cuTile.IntRange(0, 5)
    @test cuTile.tmerge(a, cuTile.IntRange(0, 5), cuTile.IntRange(0, 6)) ==
          cuTile.IntRange(0, nothing)
    @test cuTile.tmerge(a, cuTile.IntRange(0, 5), cuTile.IntRange(-1, 5)) ==
          cuTile.IntRange(nothing, 5)
    @test cuTile.tmerge(a, cuTile.IntRange(0, 5), cuTile.IntRange(-1, 6)) ==
          cuTile.TOP_RANGE
end

@testset "bounds — interval arithmetic primitives" begin
    a = cuTile.BoundsAnalysis()

    # Addition: [a, b] + [c, d] = [a+c, b+d].
    @test cuTile.range_add(cuTile.IntRange(0, 5), cuTile.IntRange(2, 3)) ==
          cuTile.IntRange(2, 8)
    @test cuTile.range_add(cuTile.IntRange(0, nothing), cuTile.IntRange(2, 3)) ==
          cuTile.IntRange(2, nothing)

    # Subtraction: [a, b] - [c, d] = [a-d, b-c] (worst-case interval).
    @test cuTile.range_sub(cuTile.IntRange(5, 10), cuTile.IntRange(2, 3)) ==
          cuTile.IntRange(2, 8)

    # Negation flips and swaps endpoints.
    @test cuTile.range_neg(cuTile.IntRange(2, 8)) == cuTile.IntRange(-8, -2)
    @test cuTile.range_neg(cuTile.IntRange(2, nothing)) ==
          cuTile.IntRange(nothing, -2)
    @test cuTile.range_neg(cuTile.IntRange(typemin(Int), -1)) ==
          cuTile.IntRange(1, nothing)

    # Non-negative multiplication: [a, b] * [c, d] = [a*c, b*d].
    @test cuTile.range_mul(cuTile.IntRange(2, 4), cuTile.IntRange(3, 5)) ==
          cuTile.IntRange(6, 20)
    # Mul with one zero endpoint stays at zero.
    @test cuTile.range_mul(cuTile.IntRange(0, 5), cuTile.IntRange(3, 7)) ==
          cuTile.IntRange(0, 35)
    # Signed mixed signs falls back to top (we don't elaborate the
    # general case yet).
    @test cuTile.range_mul(cuTile.IntRange(-2, 4), cuTile.IntRange(3, 5)) ==
          cuTile.TOP_RANGE
end

using cuTile: R
using cuTile.R: @k_str, Builder, Literal, add!, value!, yield!, return!, regions, arguments

# An operand for building: values and globals as they are, anything else a literal.
lit(x) = x isa Union{R.Value, GlobalRef} ? x : Literal(x)
call!(b, f, args...; type) = value!(b, k"julia.call", Literal(f), map(lit, args)...; type)

@testset "bounds — counted loop IV upper bound is sound for step > 1" begin
    # `step` may be `:arg`, the kernel's `Int` argument.
    mk_for(lower, upper, step) = begin
        local iv
        ir = hand_ir(Any[Any, Int]) do ir, b
            step = step === :arg ? ct.kernel_args(ir)[2] : step
            fo = add!(b, k"scf.for", lit(lower), lit(upper), lit(step); regions = 1,
                      region_args = ((Int,),), attributes = (; inclusive = false))
            body = only(regions(ir, fo))
            iv = only(arguments(ir, body))
            yield!(Builder(ir, body))
            return!(b, Literal(nothing))
        end
        (cuTile.analyze_bounds(ir), iv)
    end

    # 0:4:<10 visits 0, 4, 8 — the last IV overshoots `upper - step`
    # (= 6), so only the exclusive bound `upper - 1` is sound.
    r, iv = mk_for(0, 10, 4)
    @test r[iv] == cuTile.IntRange(0, 9)

    # Trip length divides the step: the sharp `upper - step` applies.
    r, iv = mk_for(0, 12, 4)
    @test r[iv] == cuTile.IntRange(0, 8)

    # Step 1: exclusive upper bound minus one, as before.
    r, iv = mk_for(0, 10, 1)
    @test r[iv] == cuTile.IntRange(0, 9)

    # Unknown step: `iv < upper` alone still bounds the IV.
    r, iv = mk_for(0, 10, :arg)
    @test r[iv] == cuTile.IntRange(0, 9)

    # `upper - lower` = 5 * 2^61 does not fit in an Int and wraps to -step.
    # The loop visits -2^63 and -2^61, so the last IV is not `upper - step`.
    r, iv = mk_for(typemin(Int), 1 << 61, 3 << 61)
    @test r[iv] == cuTile.IntRange(typemin(Int), (1 << 61) - 1)
end

# `func(constant(scalar), T, operands...)`, of type `T`: the IR and the call's result.
function converted_ir(scalar, func, T, operands...)
    local v
    S = typeof(scalar)
    ir = hand_ir(Any[Any]) do ir, b
        c = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), scalar, S; type = S)
        v = call!(b, func, c, T, operands...; type = T)
        return!(b, v)
    end
    return ir, v
end

@testset "bounds — exti consults signedness" begin
    mk_exti(scalar, T, s) = begin
        ir, v = converted_ir(scalar, cuTile.Intrinsics.exti, T, QuoteNode(s))
        cuTile.bounds(cuTile.analyze_bounds(ir), v)
    end

    # Sign-extension preserves the mathematical value.
    @test mk_exti(Int32(-5), Int64, cuTile.Signedness.Signed) == cuTile.IntRange(-5, -5)

    # Zero-extension of a possibly-negative value reinterprets the bits
    # (Int32(-5) zexts to 2^32 - 5) — the range must not pass through.
    @test mk_exti(Int32(-5), Int64, cuTile.Signedness.Unsigned) == cuTile.TOP_RANGE

    # Zero-extension of a provably non-negative value stays exact.
    @test mk_exti(Int32(5), Int64, cuTile.Signedness.Unsigned) == cuTile.IntRange(5, 5)

    # Sign-extension reinterprets the high bit of an unsigned source.
    @test mk_exti(UInt8(250), Int32, cuTile.Signedness.Signed) == cuTile.TOP_RANGE

    # Values below the signed maximum have the same interpretation.
    @test mk_exti(UInt8(5), Int32, cuTile.Signedness.Signed) == cuTile.IntRange(5, 5)

    # The destination interpretation can also change the value.
    @test mk_exti(Int8(-5), UInt32, cuTile.Signedness.Signed) == cuTile.TOP_RANGE
    @test mk_exti(Int8(5), UInt32, cuTile.Signedness.Signed) == cuTile.IntRange(5, 5)
end

@testset "bounds — bitcast consults source and destination signedness" begin
    bitcast_bounds(scalar, T) = let (ir, v) = converted_ir(scalar, cuTile.Intrinsics.bitcast, T)
        cuTile.bounds(cuTile.analyze_bounds(ir), v)
    end

    @test bitcast_bounds(Int32(-1), UInt32) == cuTile.TOP_RANGE
    @test bitcast_bounds(Int32(5), UInt32) == cuTile.IntRange(5, 5)
    @test bitcast_bounds(UInt8(250), Int8) == cuTile.TOP_RANGE
    @test bitcast_bounds(UInt8(5), Int8) == cuTile.IntRange(5, 5)
    @test bitcast_bounds(Int32(-1), Float32) == cuTile.TOP_RANGE

    # The unknown bitcast range must not justify a no-wrap flag on an add
    # that wraps from typemax(UInt32) to zero.
    local add
    ir = hand_ir(Any[Any]) do ir, b
        c = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), Int32(-1), Int32; type = Int32)
        cast = call!(b, cuTile.Intrinsics.bitcast, c, UInt32; type = UInt32)
        one = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), UInt32(1), UInt32;
                    type = UInt32)
        add = call!(b, cuTile.Intrinsics.addi, cast, one; type = UInt32)
        return!(b, add)
    end
    r = cuTile.analyze_bounds(ir)
    @test cuTile.bounds(r, add) == cuTile.TOP_RANGE
    cuTile.no_wrap_pass!(ir, r)
    @test length(ct.R.operands(ir, ct.defining_op(ir, add), :args)) == 2
end

@testset "bounds — arithmetic clamps to the result element width" begin
    mk_add(T) = begin
        local add
        ir = hand_ir(Any[Any]) do ir, b
            c = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), typemax(Int32), Int32;
                      type = Int32)
            add = call!(b, cuTile.Intrinsics.addi, c, c; type = T)
            return!(b, add)
        end
        cuTile.bounds(cuTile.analyze_bounds(ir), add)
    end

    # i32 + i32 wraps at runtime: the exact sum 2^32 - 2 escapes Int32,
    # so the wrapped value can land anywhere.
    @test mk_add(Int32) == cuTile.TOP_RANGE

    # The same sum fits an Int64 destination and is kept exact.
    @test mk_add(Int64) ==
          cuTile.IntRange(2 * Int(typemax(Int32)), 2 * Int(typemax(Int32)))
end

@testset "bounds — host Int overflow widens to top" begin
    local twice, plus2
    ir = hand_ir(Any[Any, Int]) do ir, b
        x = call!(b, cuTile.Intrinsics.assume, ct.kernel_args(ir)[2],
                  QuoteNode(cuTile.Bounded(typemin(Int), -1)); type = Int)
        twice = call!(b, cuTile.Intrinsics.addi, x, x; type = Int)
        plus2 = call!(b, cuTile.Intrinsics.addi, twice, 2; type = Int)
        return!(b, plus2)
    end

    r = cuTile.analyze_bounds(ir)
    @test cuTile.bounds(r, twice) == cuTile.TOP_RANGE
    @test cuTile.bounds(r, plus2) == cuTile.TOP_RANGE

    cuTile.no_wrap_pass!(ir, r)
    @test length(ct.R.operands(ir, ct.defining_op(ir, plus2), :args)) == 2
end

@testset "bounds — assume(Bounded) refines through a QuoteNode predicate" begin
    local v
    ir = hand_ir(Any[Any, Int]) do ir, b
        v = call!(b, cuTile.Intrinsics.assume, ct.kernel_args(ir)[2],
                  QuoteNode(cuTile.Bounded(0, 63)); type = Int)
        return!(b, v)
    end

    r = cuTile.analyze_bounds(ir)
    @test cuTile.bounds(r, v) == cuTile.IntRange(0, 63)
end

@testset "bounds — combine narrows structural with dataflow" begin
    a = cuTile.BoundsAnalysis()
    nonneg = cuTile.IntRange(0, nothing)

    # Sharper dataflow info wins: structural [0, ∞) ∩ [5, 10] = [5, 10].
    @test cuTile.combine_bound(nonneg, cuTile.IntRange(5, 10)) ==
          cuTile.IntRange(5, 10)

    # Negative dataflow lower is clamped to structural 0.
    @test cuTile.combine_bound(nonneg, cuTile.IntRange(-3, 10)) ==
          cuTile.IntRange(0, 10)

    # Top dataflow falls through to structural.
    @test cuTile.combine_bound(nonneg, cuTile.TOP_RANGE) == nonneg
end

@testset "bounds — integer literals outside the Int range are unbounded" begin
    mask = 0x8000_0000_0000_0000
    local c, bc
    ir = hand_ir(Any[Any]) do ir, b
        c = call!(b, cuTile.Intrinsics.constant, QuoteNode(()), mask, UInt64; type = UInt64)
        bc = call!(b, cuTile.Intrinsics.broadcast, mask, QuoteNode((16,));
                   type = cuTile.Tile{UInt64, Tuple{16}})
        return!(b, bc)
    end
    r = cuTile.analyze_bounds(ir)
    @test all(==(cuTile.TOP_RANGE), cuTile.bounds.(Ref(r), (c, bc, Literal(mask))))
end

@testset "bounds — kernels with integer literals outside the Int range compile" begin
    spec = ct.ArraySpec{1}(16, true)

    # Float64 sign mask
    @test @filecheck begin
        @check_label "entry"
        @check "xori"
        code_tiled(Tuple{ct.TileArray{UInt64,1,Int32,spec}}) do a
            t = ct.load(a, 1, (16,))
            ct.store(a, 1, t .⊻ 0x8000_0000_0000_0000)
            return
        end
    end

    # `abs(typemin(Int))` overflows
    @test @filecheck begin
        @check_label "entry"
        @check "muli"
        code_tiled(Tuple{ct.TileArray{Int64,1,Int32,spec}}) do a
            t = ct.load(a, 1, (16,))
            ct.store(a, 1, t .* typemin(Int))
            return
        end
    end
end
