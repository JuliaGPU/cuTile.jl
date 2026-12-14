using cuTile: R
using cuTile.R: @k_str, Literal, if!, return!, unreachable!, arguments, result, results,
                terminator, regions

kinds(ir, r) = [R.kind(ir, op) for op in R.ops(ir, r)]

@testset "hoist_returns!" begin
    # Arms that return values become arms that yield them, followed by a return of the
    # `if`'s result; what followed the `if` cannot run and goes.
    ir = hand_ir(Any[Any, Bool, Int32, Int32]) do ir, b
        c, x, y = arguments(ir, R.ROOT)[2:4]
        if!(b, c) do t, e, _
            return!(t, x)
            return!(e, y)
        end
        s = result(ir, R.add!(b, k"julia.call", GlobalRef(Base, :add_int), x, y;
                              types = (Int32,)))
        s = result(ir, R.add!(b, k"julia.call", GlobalRef(Base, :add_int), s, y;
                              types = (Int32,)))
        return!(b, s)
    end
    R.verify(ir)
    ct.hoist_returns!(ir)
    R.verify(ir)
    @test kinds(ir, R.ROOT) == [k"core.if", k"core.return"]
    op = R.first_op(ir, R.ROOT)
    @test R.type(ir, only(results(ir, op))) === Int32
    @test [R.operands(ir, terminator(ir, r)) for r in regions(ir, op)] ==
          [[arguments(ir, R.ROOT)[3]], [arguments(ir, R.ROOT)[4]]]
    @test R.operand(ir, terminator(ir, R.ROOT), :value) == only(results(ir, op))

    # Returning nothing returns the literal: a value an arm defines is not visible after
    # the `if`.
    ir = hand_ir(Any[Any, Bool]) do ir, b
        c = arguments(ir, R.ROOT)[2]
        if!(b, c) do t, e, _
            n = R.add!(t, k"julia.call", GlobalRef(Base, :identity), Literal(nothing);
                       types = (Nothing,))
            return!(t, result(ir, n))
            return!(e, Literal(nothing))
        end
        unreachable!(b)
    end
    ct.hoist_returns!(ir)
    R.verify(ir)
    @test kinds(ir, R.ROOT) == [k"core.if", k"core.return"]
    @test R.operand(ir, terminator(ir, R.ROOT), :value) === Literal(nothing)
end
