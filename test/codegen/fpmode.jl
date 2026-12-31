spec1d = ct.ArraySpec{1}(16, true)
spec2d = ct.ArraySpec{2}(16, true)

@testset "@fpmode" begin

@testset "default (no @fpmode)" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            @check "addf"
            @check_not "rounding"
            @check_not "flush_to_zero"
            r = t + t
            ct.store(a, pid, r)
            return nothing
        end
    end
end

@testset "rounding_mode only" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                @check "addf"
                @check "rounding<zero>"
                @check_not "flush_to_zero"
                r = t + t
            end
            ct.store(a, pid, r)
            return nothing
        end
    end
end

@testset "flush_to_zero only" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.@fpmode flush_to_zero=true begin
                @check "addf"
                @check "flush_to_zero"
                @check_not "rounding"
                r = t + t
            end
            ct.store(a, pid, r)
            return nothing
        end
    end
end

@testset "rounding_mode + flush_to_zero" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.@fpmode rounding_mode=ct.Rounding.Zero flush_to_zero=true begin
                @check "addf"
                @check "rounding<zero>"
                @check "flush_to_zero"
                r = t + t
            end
            ct.store(a, pid, r)
            return nothing
        end
    end
end

@testset "scope: ops outside @fpmode are unaffected" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            # before: default
            @check "addf"
            @check_not "rounding"
            r1 = t + t
            ct.@fpmode rounding_mode=ct.Rounding.Zero flush_to_zero=true begin
                # inside: Zero + FTZ
                @check "addf"
                @check "rounding<zero>"
                @check "flush_to_zero"
                r2 = r1 + t
            end
            # after: default again
            @check "addf"
            @check_not "rounding"
            r3 = r2 + t
            ct.store(a, pid, r3)
            return nothing
        end
    end
end

@testset "nesting with inheritance" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.@fpmode rounding_mode=ct.Rounding.Zero flush_to_zero=true begin
                # outer: Zero + FTZ
                @check "addf"
                @check "rounding<zero>"
                @check "flush_to_zero"
                r1 = t + t
                ct.@fpmode rounding_mode=ct.Rounding.NearestEven begin
                    # inner: NearestEven (overridden) + FTZ (inherited)
                    @check "addf"
                    @check_not "rounding"
                    @check "flush_to_zero"
                    r2 = r1 + t
                end
                # back to outer: Zero + FTZ
                @check "addf"
                @check "rounding<zero>"
                @check "flush_to_zero"
                r3 = r2 + t
            end
            ct.store(a, pid, r3)
            return nothing
        end
    end
end

@testset "FMA fusion respects scopes" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}

    # multiply inside the scope, add outside
    @test @filecheck begin
        @check_label "entry"
        @check_not "fma"
        @check "mulf {{.*}} rounding<zero>"
        @check "addf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,)); tc = ct.load(c, 1, (16,))
            p = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                ta .* tb
            end
            ct.store(c, 1, p .+ tc)
            return
        end
    end

    # multiply outside the scope, add inside
    @test @filecheck begin
        @check_label "entry"
        @check_not "fma"
        @check "mulf"
        @check_not "flush_to_zero"
        @check "addf {{.*}} flush_to_zero"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,)); tc = ct.load(c, 1, (16,))
            p = ta .* tb
            r = ct.@fpmode flush_to_zero=true begin
                p .+ tc
            end
            ct.store(c, 1, r)
            return
        end
    end

    # multiply outside the scope, subtraction in a branch inside it
    @test @filecheck begin
        @check_label "entry"
        @check_not "fma"
        @check "mulf"
        @check_not "rounding"
        @check "if"
        @check "subf {{.*}} rounding<zero>"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,)); tc = ct.load(c, 1, (16,))
            p = ta .* tb
            ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                if ct.bid(1) == 1
                    ct.store(c, 1, tc .- p)
                end
            end
            return
        end
    end

    # both in the same scope, with a nested scope in between
    @test @filecheck begin
        @check_label "entry"
        @check "fma {{.*}} rounding<zero>"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,)); tc = ct.load(c, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                p = ta .* tb
                q = ct.@fpmode flush_to_zero=true begin
                    tc .+ tc
                end
                q .- p
            end
            ct.store(c, 1, r)
            return
        end
    end
end

@testset "subprogram propagation (reduction)" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            t = ct.load(a, pid, (4, 16))
            ct.@fpmode flush_to_zero=true begin
                @check "reduce"
                # The combiner body should inherit FTZ
                @check "addf"
                @check "flush_to_zero"
                s = sum(t; dims=2)
            end
            Base.donotdelete(s)
            return nothing
        end
    end
end

@testset "modes survive CSE, LICM and FMA fusion" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    TB = ct.TileArray{Float32,2,Int32,spec2d}

    # CSE keeps the same product in two scopes apart
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "mulf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA,TA}) do a, b, c, d
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            p = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                ta .* tb
            end
            q = ta .* tb
            ct.store(c, 1, p); ct.store(d, 1, q)
            return
        end
    end

    # ... and two reductions whose combiners inherit different modes
    @test @filecheck begin
        @check_label "entry"
        @check "reduce"
        @check "addf {{.*}} rounding<zero>"
        @check "reduce"
        @check "addf"
        @check_not "rounding"
        code_tiled(Tuple{TB,TB,TB}) do a, c, d
            ta = ct.load(a, (1,1), (4,16))
            p = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                sum(ta; dims=2)
            end
            q = sum(ta; dims=2)
            ct.store(c, (1,1), p); ct.store(d, (1,1), q)
            return
        end
    end

    # LICM hoists a loop-invariant operation together with its mode
    @test @filecheck begin
        @check_label "entry"
        @check "divf {{.*}} rounding<zero>"
        @check "for"
        @check "divf {{.*}} rounding<zero>"
        code_tiled(Tuple{TA,TA,TA,Int32}) do a, b, c, n
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            acc = ct.load(c, 1, (16,))
            for i in Int32(1):n
                acc = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                    acc ./ (ta ./ tb)
                end
            end
            ct.store(c, 1, acc)
            return
        end
    end

    # distinct scopes with the same mode fuse
    @test @filecheck begin
        @check_label "entry"
        @check "fma {{.*}} rounding<zero>"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,)); tc = ct.load(c, 1, (16,))
            p = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                ta .* tb
            end
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                p .+ tc
            end
            ct.store(c, 1, r)
            return
        end
    end
end

@testset "scope ends at an early return" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "addf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA}) do a, c
            t = ct.load(a, 1, (16,))
            if ct.bid(1) == 1
                ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                    ct.store(c, 1, t .* t)
                    return
                end
            end
            ct.store(c, 1, t .+ t)
            return
        end
    end
end

@testset "scope ends at a return from an inlined function" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}

    # every path returns from the scope, whose end is never reached
    function rz_product(x, y)
        ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            return x .* y
        end
    end
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "divf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            ct.store(c, 1, rz_product(ta, tb) ./ tb)
            return
        end
    end

    # ... also two scopes at once, called from within a third
    function rz_ftz_product(x, y)
        ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            ct.@fpmode flush_to_zero=true begin
                return x .* y
            end
        end
    end
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero> flush_to_zero"
        @check "divf {{.*}} rounding<positive_inf> :"
        @check "subf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.PosInf begin
                rz_ftz_product(ta, tb) ./ tb
            end
            ct.store(c, 1, r .- tb)
            return
        end
    end

    # the returned value is computed in the scope, that of a closure's return
    # doesn't leave it
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "divf {{.*}} rounding<zero>"
        @check "subf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA}) do a, b, c
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                p = map(ta) do x
                    return x * x
                end
                p ./ tb
            end
            ct.store(c, 1, r .- tb)
            return
        end
    end

    # one arm returns the product; the other ends the scope and divides
    function rz_product_or_quotient(x, y, c)
        ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            c && return x .* y
        end
        x ./ y
    end
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "divf"
        @check_not "rounding"
        @check "subf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA,Int32}) do a, b, c, n
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            p = rz_product_or_quotient(ta, tb, n > ct.bid(1))
            ct.store(c, 1, p .- tb)
            return
        end
    end

    # each arm returns from a scope of its own, with equal modes
    function rz_product_or_quotient2(x, y, c)
        ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            c && return x .* y
        end
        ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            return x ./ y
        end
    end
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "divf {{.*}} rounding<zero>"
        @check "subf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA,Int32}) do a, b, c, n
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            p = rz_product_or_quotient2(ta, tb, n > ct.bid(1))
            ct.store(c, 1, p .- tb)
            return
        end
    end

    # ... called from within another scope
    function rz_product_or_quotient3(x, y, c)
        if c
            ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                return x .* y
            end
        else
            ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                return x ./ y
            end
        end
    end
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero> flush_to_zero"
        @check "divf {{.*}} rounding<zero> flush_to_zero"
        @check "subf {{.*}}  flush_to_zero"
        @check "addf"
        @check_not "flush_to_zero"
        code_tiled(Tuple{TA,TA,TA,Int32}) do a, b, c, n
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            r = ct.@fpmode flush_to_zero=true begin
                rz_product_or_quotient3(ta, tb, n > ct.bid(1)) .- tb
            end
            ct.store(c, 1, r .+ tb)
            return
        end
    end

    # returning from inside a loop in the scope
    function rz_quotients(x, y, n)
        acc = x
        ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            for i in Int32(1):n
                acc = acc ./ y
                i == ct.bid(1) && return acc
            end
        end
        acc .* y
    end
    @test @filecheck begin
        @check_label "entry"
        @check "divf {{.*}} rounding<zero>"
        @check "mulf"
        @check_not "rounding"
        @check "subf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,TA,Int32}) do a, b, c, n
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            p = rz_quotients(ta, tb, n)
            ct.store(c, 1, p .- tb)
            return
        end
    end
end

@testset "operations taking a mode" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    @test @filecheck begin
        @check_label "entry"
        @check "sqrt {{.*}} rounding<zero> flush_to_zero"
        @check "exp2 {{.*}} flush_to_zero"
        @check "rsqrt {{.*}} flush_to_zero"
        @check "maxf {{.*}} flush_to_zero"
        @check "minf {{.*}} flush_to_zero"
        @check "fma {{.*}} rounding<zero> flush_to_zero"
        @check "fma {{.*}} rounding<zero> flush_to_zero"
        code_tiled(Tuple{TA}) do a
            t = ct.load(a, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero flush_to_zero=true begin
                sqrt.(t) .- exp2.(t) .- ct.rsqrt.(t) .- max.(t, 1f0) .- min.(t, 2f0) .-
                    fma.(t, t, t) .- muladd.(t, t, 3f0)
            end
            ct.store(a, 1, r)
            return
        end
    end
    @test @filecheck begin
        @check_label "entry"
        @check "tanh {{.*}} rounding<approx>"
        code_tiled(Tuple{TA}) do a
            t = ct.load(a, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Approx begin
                tanh.(t)
            end
            ct.store(a, 1, r)
            return
        end
    end
    @test @filecheck begin
        @check_label "entry"
        @check "divf {{.*}} rounding<full>"
        code_tiled(Tuple{TA,TA}) do a, b
            x = ct.load(a, 1, (16,))
            y = ct.load(b, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Full begin
                x ./ y
            end
            ct.store(a, 1, r)
            return
        end
    end
end

@testset "exp only takes approximate rounding" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    function exps(a, b, c, d)
        t = ct.load(a, 1, (16,))
        p = ct.@fpmode rounding_mode=ct.Rounding.Approx begin
            exp.(t)
        end
        q = exp.(t)
        r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            exp.(t)
        end
        ct.store(b, 1, p); ct.store(c, 1, q); ct.store(d, 1, r)
        return
    end

    # the approximate `exp` isn't merged with the full-precision ones
    @test @filecheck begin
        @check_label "entry"
        @check " = exp {{.*}} rounding<approx>"
        @check " = exp %"
        @check_not "rounding"
        code_tiled(exps, Tuple{TA,TA,TA,TA}; bytecode_version=v"13.3")
    end

    # only `Float32` has an approximate `exp`, and only from v13.3
    for (T, version) in ((Float16, v"13.3"), (Float64, v"13.3"), (Float32, v"13.2"))
        TT = ct.TileArray{T,1,Int32,spec1d}
        @test @filecheck begin
            @check_label "entry"
            @check " = exp %"
            @check_not "rounding"
            code_tiled(exps, Tuple{TT,TT,TT,TT}; bytecode_version=version)
        end
    end
end

@testset "if-converted branch with a scope" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    f(x) = x > 0f0 ? (ct.@fpmode rounding_mode=ct.Rounding.Zero begin x * x end) : x + x
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "addf"
        @check_not "rounding"
        @check "select"
        @check "subf"
        @check_not "rounding"
        code_tiled(Tuple{TA}) do a
            t = ct.load(a, 1, (16,))
            ct.store(a, 1, f.(t) .- t)
            return
        end
    end
end

@testset "scan combiner refines the inherited mode" begin
    @test @filecheck begin
        @check_label "entry"
        @check "scan"
        @check "reverse=true"
        @check "addf {{.*}} rounding<zero> flush_to_zero"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            t = ct.load(a, 1, (16,))
            r = ct.@fpmode flush_to_zero=true begin
                accumulate(t; dims=1, init=0f0, rev=true) do x, y
                    ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                        x + y
                    end
                end
            end
            ct.store(a, 1, r)
            return
        end
    end
end

@testset "scan combiner inherits the mode" begin
    @test @filecheck begin
        @check_label "entry"
        @check "scan"
        @check "addf {{.*}} flush_to_zero"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            t = ct.load(a, 1, (16,))
            r = ct.@fpmode flush_to_zero=true begin
                cumsum(t; dims=1)
            end
            ct.store(a, 1, r)
            return
        end
    end
end

@testset "constants are only folded in the default mode" begin
    # rounded to nearest, 1 + 2^-23 + 2^-24 would give 1 + 2^-22
    @test @filecheck begin
        @check_label "entry"
        @check "addf {{.*}} rounding<zero>"
        code_tiled(Tuple{}) do
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                ct.Tile(nextfloat(1f0)) + ct.Tile(Float32(0x1p-24))
            end
            Base.donotdelete(r)
            return
        end
    end
end

@testset "x^2 rewritten to a multiply keeps the default mode" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    @test @filecheck begin
        @check_label "entry"
        @check "mulf"
        @check_not "flush_to_zero"
        @check "mulf {{.*}} flush_to_zero"
        code_tiled(Tuple{TA,TA,TA,TA}) do a, b, c, d
            ta = ct.load(a, 1, (16,)); tb = ct.load(b, 1, (16,))
            p, q = ct.@fpmode flush_to_zero=true begin
                ta .^ 2.0f0, ta .* tb
            end
            ct.store(c, 1, p); ct.store(d, 1, q)
            return
        end
    end
end

@testset "settings must be constant" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    kernel(a, c, flag) = begin
        t = ct.load(a, 1, (16,))
        r = ct.@fpmode flush_to_zero=flag begin
            t .* t
        end
        ct.store(c, 1, r)
        return
    end

    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} flush_to_zero"
        code_tiled(kernel, Tuple{TA,TA,ct.Constant{Bool,true}})
    end
    sci, _ = only(cuTile.code_structured(kernel, Tuple{TA,TA,ct.Constant{Bool,true}}))
    @test occursin("FPMode(nothing, true)", sprint(show, sci))
    @test_throws "compile-time constants" code_tiled(kernel, Tuple{TA,TA,Bool})

    # a setting selected by a constant
    selected(a, flag) = begin
        t = ct.load(a, 1, (16,))
        r = ct.@fpmode rounding_mode=(flag ? ct.Rounding.Zero : ct.Rounding.NearestEven) begin
            t .* t
        end
        ct.store(a, 1, r)
        return
    end
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        code_tiled(selected, Tuple{TA,ct.Constant{Bool,true}})
    end
    selected_val(a, ::Val{F}) where {F} = selected(a, F)
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        code_tiled(selected_val, Tuple{TA,Val{true}})
    end

    # a setting narrowed to a constant by a branch
    @test @filecheck begin
        @check_label "entry"
        @check "mulf"
        @check_not "flush_to_zero"
        code_tiled(Tuple{TA,Int32}) do a, n
            t = ct.load(a, 1, (16,))
            flag = ifelse(n > ct.bid(1), nothing, false)
            if flag === nothing
                t = ct.@fpmode flush_to_zero=flag begin
                    t .* t
                end
            end
            ct.store(a, 1, t)
            return
        end
    end

    # in a reduction's combiner, compiled during codegen
    @test_throws "`@fpmode` settings must be compile-time constants" code_tiled(Tuple{TA}) do a
        t = ct.load(a, 1, (16,))
        r = reduce(t; dims=1, init=0f0) do x, y
            ct.@fpmode flush_to_zero=(x > y) begin
                x + y
            end
        end
        ct.store(a, 1, t .+ r)
        return
    end

    # ... reported along with the kernel's other errors
    err = try
        code_tiled(Tuple{TA}) do a
            t = ct.load(a, 1, (16,))
            u = Float32.(count_ones.(reinterpret.(UInt32, t)))
            r = reduce(t; dims=1, init=0f0) do x, y
                ct.@fpmode flush_to_zero=(x > y) begin
                    x + y
                end
            end
            ct.store(a, 1, u .+ r)
            return
        end
    catch err
        err
    end
    @test err isa cuTile.CodegenErrors
    msg = sprint(showerror, err)
    @test occursin("2 errors", msg)
    @test occursin("Unsupported function call", msg)
    @test occursin("`@fpmode` settings must be compile-time constants", msg)

    @test_throws "invalid `@fpmode` setting" code_tiled(Tuple{TA}) do a
        t = ct.load(a, 1, (16,))
        r = ct.@fpmode flush_to_zero=1 begin
            t .* t
        end
        ct.store(a, 1, r)
        return
    end
end

@testset "leaving a scope from a loop" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}

    # structurization moves the code before `break` out of the loop
    @test @filecheck begin
        @check_label "entry"
        @check "addf {{.*}} rounding<zero>"
        @check "subf"
        @check_not "rounding"
        @check "mulf {{.*}} rounding<zero>"
        @check "divf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,Int32}) do a, c, n
            t = ct.load(a, 1, (16,))
            while n > 0
                ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                    if n == ct.bid(1)
                        ct.store(c, 1, t .* t)
                        break
                    end
                    ct.store(c, 2, t .+ t)
                end
                ct.store(c, 3, t .- 1f0)
                n -= Int32(1)
            end
            ct.store(c, 4, t ./ 3f0)
            return
        end
    end

    # `continue`, past the rest of the scope and of the loop body
    @test @filecheck begin
        @check_label "entry"
        @check "subf"
        @check_not "rounding"
        @check "mulf {{.*}} rounding<zero>"
        @check "addf {{.*}} rounding<zero>"
        @check "divf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,Int32}) do a, c, n
            t = ct.load(a, 1, (16,))
            for i in Int32(1):n
                ct.store(c, 1, t .- Float32(i))
                ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                    ct.store(c, 2, t .* Float32(i))
                    i == ct.bid(1) && continue
                    ct.store(c, 3, t .+ Float32(i))
                end
                ct.store(c, 4, t ./ Float32(i))
            end
            return
        end
    end

    # a `break` out of a loop inside the scope stays in the scope
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "addf {{.*}} rounding<zero>"
        @check "divf"
        @check_not "rounding"
        code_tiled(Tuple{TA,TA,Int32}) do a, c, n
            t = ct.load(a, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                acc = t
                for i in Int32(1):n
                    i == ct.bid(1) && break
                    acc = acc .* t
                end
                acc .+ t
            end
            ct.store(c, 1, r ./ 3f0)
            return
        end
    end
end

@testset "scope with code that throws" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "addf"
        @check_not "rounding"
        @check "assert {{.*}}, \"ArgumentError: too small\""
        code_tiled(Tuple{TA,TA,Int32}) do a, c, n
            t = ct.load(a, 1, (16,))
            r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                n > 3 || throw(ArgumentError("too small"))
                t .* t
            end
            ct.store(c, 1, r .+ t)
            return
        end
    end
end

@testset "reflection leaves its input alone" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    ir, rettype = only(ct.code_typed(Tuple{TA}) do a
        t = ct.load(a, 1, (16,))
        r = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
            t .* t
        end
        ct.store(a, 1, r)
        return
    end)
    structured() = sprint(show, first(only(ct.code_structured(ir, rettype))))
    first_time = structured()
    @test occursin("FPMode", first_time)
    @test structured() == first_time
end

@testset "goto" begin
    TA = ct.TileArray{Float32,1,Int32,spec1d}
    @test @filecheck begin
        @check_label "entry"
        @check "mulf {{.*}} rounding<zero>"
        @check "divf"
        @check_not "rounding"
        code_tiled(Tuple{TA,Int32}) do a, n
            t = ct.load(a, 1, (16,))
            ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                n > 0 && @goto outside
                t = t .* t
            end
            @label outside
            ct.store(a, 1, t ./ 3f0)
            return
        end
    end

    @test_throws "try" Core.eval(@__MODULE__, quote
        function (n)
            n > 0 && @goto inside
            ct.@fpmode rounding_mode=ct.Rounding.Zero begin
                n += 1
                @label inside
                n += 1
            end
            n
        end
    end)
end

@testset "outside of a kernel" begin
    sv = Base.ScopedValues.ScopedValue(1)
    f(x) = ct.@fpmode rounding_mode=ct.Rounding.Zero begin
        y = x + 1
        x > 0 && return (y, sv[])
        y
    end
    @test Base.ScopedValues.with(() -> f(1), sv => 2) == (2, 2)
    @test f(-1) == 0
end

end
