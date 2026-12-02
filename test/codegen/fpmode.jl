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

end
