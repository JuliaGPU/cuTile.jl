using cuTile: R
using cuTile.R: @k_str, Builder, Literal, Absent, value!, if!, loop!, yield!, break!,
                return!, unreachable!, results, operands, regions, isalive

count_ifs(ir) = count(op -> R.kind(ir, op) == k"core.if", all_ops(ir))
empty_if!(b, cond) = if!(b, cond) do t, e, _
    yield!(t)
    yield!(e)
end

@testset "bounds-check resolution" begin
    local if1, get, if2, bcs
    ir = hand_ir(Any[Any]) do ir, b
        bc = value!(b, k"julia.boundscheck"; type = Bool)
        if1 = empty_if!(b, bc)
        get = R.def(ir, value!(b, k"julia.call", Literal(getfield), Literal((1, 2)),
                               Literal(1), bc; type = Int)).op
        bc_false = value!(b, k"julia.boundscheck", Literal(false); type = Bool)
        if2 = empty_if!(b, bc_false)
        return!(b, Literal(nothing))
        bcs = [R.def(ir, v).op for v in (bc, bc_false)]
    end

    ct.resolve_boundscheck!(ir)

    expected = Base.JLOptions().check_bounds == 2 ? false : true
    @test !any(op -> isalive(ir, op), bcs)
    @test R.operand(ir, if1, :cond) == Literal(expected)
    @test operands(ir, get)[4] == Literal(expected)
    @test R.operand(ir, if2, :cond) == Literal(Base.JLOptions().check_bounds == 1)
end

@testset "constant branch folding" begin
    @testset "single result and region splicing" begin
        local second
        ir = hand_ir(Any[Any]) do ir, b
            op = if!(b, Literal(true); types = (Int,)) do t, e, _
                first = value!(t, k"julia.call", Literal(Core.Intrinsics.add_int),
                               Literal(1), Literal(2); type = Int)
                second = value!(t, k"julia.call", Literal(Core.Intrinsics.add_int), first,
                                Literal(3); type = Int)
                yield!(t, second)
                yield!(e, Literal(0))
            end
            return!(b, only(results(ir, op)))
        end

        ct.fold_constant_branches!(ir)

        @test count_ifs(ir) == 0
        ret = R.terminator(ir, R.ROOT)
        @test R.operand(ir, ret, :value) == second
        @test R.parent(ir, R.def(ir, second).op) == R.ROOT
    end

    @testset "multiple results reach a fixpoint" begin
        ir = hand_ir(Any[Any]) do ir, b
            outer = if!(b, Literal(true); types = (Bool, Int)) do t, e, _
                yield!(t, Literal(true), Literal(11))
                yield!(e, Literal(false), Absent())
            end
            flag, x = results(ir, outer)
            inner = if!(b, flag; types = (Int,)) do t, e, _
                yield!(t, x)
                yield!(e, Literal(0))
            end
            return!(b, only(results(ir, inner)))
        end

        ct.fold_constant_branches!(ir)

        @test count_ifs(ir) == 0
        @test R.operand(ir, R.terminator(ir, R.ROOT), :value) == Literal(11)
    end

    @testset "splat condition" begin
        # (a branch on a tile: the IR is converted, as when the fold runs)
        ir = hand_ir(Any[Any]) do ir, b
            R.setlayer!(ir, ct.TileLayer())
            cond = value!(b, k"julia.call", Literal(ct.Intrinsics.constant), Literal(()),
                          Literal(true), Literal(Bool); type = ct.Tile{Bool, Tuple{}})
            empty_if!(b, cond)
            return!(b, Literal(nothing))
        end

        ct.fold_constant_branches!(ir)
        @test count_ifs(ir) == 0
    end

    @testset "unsupported and runtime branches remain" begin
        # an arm that leaves the enclosing loop
        ir = hand_ir(Any[Any]) do ir, b
            loop!(b) do body, _, lp
                if!(body, Literal(true)) do t, e, _
                    break!(t, lp)
                    yield!(e)
                end
                break!(body, lp)
            end
            return!(b, Literal(nothing))
        end

        ct.fold_constant_branches!(ir)
        @test count_ifs(ir) == 1

        ir = hand_ir(Any[Any, Bool]) do ir, b
            empty_if!(b, R.arguments(ir, R.ROOT)[2])
            return!(b, Literal(nothing))
        end

        ct.fold_constant_branches!(ir)
        @test count_ifs(ir) == 1
    end
end
