# math primitives

using CUDA


@testset "bitwise operations" begin

@testset "andi (bitwise AND)" begin
    function bitwise_and_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1},
                                c::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        ct.store(c, pid, map(&, ta, tb))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    c = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) bitwise_and_kernel(a, b, c)

    @test Array(c) == Array(a) .& Array(b)
end

@testset "ori (bitwise OR)" begin
    function bitwise_or_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1},
                               c::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        ct.store(c, pid, map(|, ta, tb))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    c = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) bitwise_or_kernel(a, b, c)

    @test Array(c) == Array(a) .| Array(b)
end

@testset "xori (bitwise XOR)" begin
    function bitwise_xor_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1},
                                c::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        ct.store(c, pid, map(xor, ta, tb))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    c = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) bitwise_xor_kernel(a, b, c)

    @test Array(c) == Array(a) .⊻ Array(b)
end

@testset "not_int on scalars" begin
    # `!` on a Bool and `~` on an integer both lower through `not_int`, which
    # needs a per-type all-ones constant — so unlike the binary ops above, its
    # rules are type-directed and have to cover the scalar form explicitly.
    function scalar_not_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        flag = pid > Int32(1)
        value = a[pid]
        ct.store(b, pid, (!flag ? Int32(1) : Int32(0)) + ~value)
        return
    end

    n = 64
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=n scalar_not_kernel(a, b)

    expected = (.~Array(a)) .+ Int32[i == 1 for i in 1:n]
    @test Array(b) == expected
end

@testset "shli (shift left)" begin
    function shift_left_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        ct.store(b, pid, map(x -> x << Int32(4), tile))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x0fff_ffff), n))
    b = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) shift_left_kernel(a, b)

    @test Array(b) == Array(a) .<< Int32(4)
end

@testset "shri (shift right)" begin
    function shift_right_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        ct.store(b, pid, map(x -> x >> Int32(8), tile))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) shift_right_kernel(a, b)

    @test Array(b) == Array(a) .>> Int32(8)
end

@testset "shifts by any integer count" begin
    # As in Julia: the count may be of another type than the shifted value, a
    # count at or past the width shifts every bit out, and a negative count
    # shifts the other way.
    function runtime_shift_kernel(a::ct.TileArray{T,1}, counts::ct.TileArray{C,1},
                                  l::ct.TileArray{T,1}, r::ct.TileArray{T,1},
                                  u::ct.TileArray{T,1}) where {T, C}
        x = ct.load(a, 1, (16,))
        c = ct.load(counts, 1, (16,))
        ct.store(l, 1, map(<<, x, c))
        ct.store(r, 1, map(>>, x, c))
        ct.store(u, 1, map(>>>, x, c))
        return
    end
    function constant_shift_kernel(a::ct.TileArray{T,1}, l::ct.TileArray{T,1},
                                   r::ct.TileArray{T,1}, u::ct.TileArray{T,1},
                                   count) where {T}
        x = ct.load(a, 1, (16,))
        ct.store(l, 1, map(v -> v << count, x))
        ct.store(r, 1, map(v -> v >> count, x))
        ct.store(u, 1, map(v -> v >>> count, x))
        return
    end

    shifted_values(T) = T[typemin(T), typemax(T), one(T), ~zero(T), rand(T, 12)...]
    function shift_counts(T, C)
        width = 8 * sizeof(T)
        wanted = (0, 1, width - 1, width, width + 1, typemax(C), -1, 1 - width, -width, typemin(C))
        C[c for c in wanted if typemin(C) <= c <= typemax(C)]
    end

    @testset "$T by run-time $C" for T in (Int8, UInt16, Int32, UInt64),
                                     C in (Bool, Int8, UInt8, Int32, Int64, UInt64)
        x = shifted_values(T)
        y = C[c for (_, c) in zip(x, Iterators.cycle(shift_counts(T, C)))]
        l, r, u = CUDA.zeros(T, 16), CUDA.zeros(T, 16), CUDA.zeros(T, 16)
        @cuda backend=cuTile runtime_shift_kernel(CuArray(x), CuArray(y), l, r, u)
        @test Array(l) == x .<< y
        @test Array(r) == x .>> y
        @test Array(u) == x .>>> y
    end

    @testset "$T by $(repr(count))" for T in (UInt16, Int32),
                                        count in (3, 0x03, Int8(-3), 8 * sizeof(T), -40)
        x = shifted_values(T)
        l, r, u = CUDA.zeros(T, 16), CUDA.zeros(T, 16), CUDA.zeros(T, 16)
        @cuda backend=cuTile constant_shift_kernel(CuArray(x), l, r, u, ct.Constant(count))
        @test Array(l) == x .<< count
        @test Array(r) == x .>> count
        @test Array(u) == x .>>> count
    end

    # A scalar count is not narrowed to the element type of the tile.
    function scalar_shift_kernel(a::ct.TileArray{T,1}, l::ct.TileArray{T,1},
                                 r::ct.TileArray{T,1}, u::ct.TileArray{T,1},
                                 count) where {T}
        x = ct.load(a, 1, (16,))
        ct.store(l, 1, x .<< count)
        ct.store(r, 1, x .>> count)
        ct.store(u, 1, x .>>> count)
        return
    end
    @testset "Int8 by scalar $(repr(count))" for count in (3, 256, 259, -253, typemin(Int64), true)
        x = shifted_values(Int8)
        l, r, u = CUDA.zeros(Int8, 16), CUDA.zeros(Int8, 16), CUDA.zeros(Int8, 16)
        @cuda backend=cuTile scalar_shift_kernel(CuArray(x), l, r, u, count)
        @test Array(l) == x .<< count
        @test Array(r) == x .>> count
        @test Array(u) == x .>>> count
    end
end

@testset "combined bitwise ops" begin
    # (a & b) | (a ^ b) \u2014 exercises all three ops in a single kernel
    function combined_bitwise_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1},
                                     c::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        ct.store(c, pid, map(|, map(&, ta, tb), map(xor, ta, tb)))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    c = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) combined_bitwise_kernel(a, b, c)

    @test Array(c) == (Array(a) .& Array(b)) .| (Array(a) .⊻ Array(b))
end

@testset "bitwise NOT (~)" begin
    function bitwise_not_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        ct.store(b, pid, map(~, tile))
        return
    end

    n = 1024
    tile_size = 16
    a = CuArray(rand(Int32(0):Int32(0x7fff_ffff), n))
    b = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) bitwise_not_kernel(a, b)

    @test Array(b) == .~Array(a)
end

end


@testset "isnan" begin
    function isnan_kernel(a::ct.TileArray{Float32,1}, out::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        ct.store(out, pid, ifelse.(isnan.(ta), 1.0f0, 0.0f0))
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    CUDA.@allowscalar a[1:16:end] .= NaN32
    out = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) isnan_kernel(a, out)

    @test Array(out) == Float32.(isnan.(Array(a)))
end

@testset "float ^ integer exponent" begin
    function pow_int_kernel(a::ct.TileArray{Float32,1}, e::ct.TileArray{Int32,1},
                            out::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ct.store(out, pid, ct.load(a, pid, (16,)) .^ ct.load(e, pid, (16,)))
        return
    end

    bases = Float32[2, -2, 0.5, -0.5, 0, -0.0, 1, -1, 3, -3, Inf, -Inf, NaN, 7, -7, -1]
    exps = Int32[0, 1, 2, 3, -1, -2, 5, -3, 0, 4, 0, 3, 0, 7, 7, 16_777_217]

    a = CuArray(bases)
    e = CuArray(exps)
    out = CUDA.zeros(Float32, 16)

    @cuda backend=cuTile pow_int_kernel(a, e, out)

    got = Array(out)
    want = bases .^ exps
    @test all(got[i] === want[i] || (isnan(got[i]) && isnan(want[i])) ||
              isapprox(got[i], want[i]; rtol=1f-5) for i in firstindex(got):lastindex(got)-1)
    @test got[end] === -1f0
end

@testset "float ^ Int64 exponent" begin
    function pow_int64_kernel(a::ct.TileArray{Float32,1}, e::ct.TileArray{Int64,1},
                              out::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ct.store(out, pid, ct.load(a, pid, (16,)) .^ ct.load(e, pid, (16,)))
        return
    end

    n = 256
    a = CUDA.rand(Float32, n) .+ 0.5f0
    e = CuArray(rand(-4:8, n))
    out = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) pow_int64_kernel(a, e, out)

    @test Array(out) ≈ Array(a) .^ Array(e) rtol=1f-4
end

if cuTile.bytecode_version() >= v"13.4"
@testset "Intrinsics.powi" begin
    function powi_kernel(a::ct.TileArray{Float32,1}, e::ct.TileArray{Int32,1},
                         out::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ct.store(out, pid, ct.Intrinsics.powi(ct.load(a, pid, (16,)),
                                              ct.load(e, pid, (16,))))
        return
    end

    n = 256
    a = CUDA.rand(Float32, n) .+ 0.5f0
    e = CuArray(Int32.(rand(-4:8, n)))
    out = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) powi_kernel(a, e, out)

    @test Array(out) ≈ Array(a) .^ Array(e) rtol=1f-3
end
end

@testset "Base math functions over tiles" begin
    for (name, f, gen) in [
        # These branch per element. Inputs stay within each domain, outside of
        # which Base throws.
        ("log1p",    log1p,             () -> 4 .* rand(Float32, 256) .- 0.999f0),
        ("expm1",    expm1,             () -> 4 .* randn(Float32, 256)),
        ("asin",     asin,              () -> 2 .* rand(Float32, 256) .- 1),
        ("acos",     acos,              () -> 2 .* rand(Float32, 256) .- 1),
        ("hypot",    x -> hypot(x, 2x), () -> randn(Float32, 256)),
        ("atan",     atan,              () -> 4 .* randn(Float32, 256)),
        ("copysign", x -> copysign(2f0, x), () -> randn(Float32, 256)),
        ("muladd",   x -> muladd(x, x, 1f0), () -> randn(Float32, 256)),
        ("Float64 muladd", x -> Float32(muladd(Float64(x), 2.0, 1.0)), () -> randn(Float32, 256)),
        ("isinf",    x -> Float32(isinf(x)),
                     () -> [randn(Float32, 252); Inf32; -Inf32; NaN32; floatmax(Float32)]),
    ]
        @testset "$name" begin
            function base_math_kernel(out::ct.TileArray{Float32,1}, x::ct.TileArray{Float32,1}, f)
                ct.store(out, 1, f.(ct.load(x, 1, (256,))))
                return
            end
            x = gen()
            out = CUDA.zeros(Float32, 256)
            @cuda backend=cuTile base_math_kernel(out, CuArray(x), f)
            @test Array(out) ≈ f.(x) rtol=1f-5
        end
    end

    # Edge cases: tiny arguments, the boundaries of the argument reduction, -1,
    # overflow, and special values. Results are within 1 ulp of the correctly
    # rounded value.
    function edge_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,2})
        ct.store(out, (1, 1), log1p.(ct.load(x, (1, 1), (32, 1))))
        ct.store(out, (1, 2), expm1.(ct.load(x, (1, 2), (32, 1))))
        return
    end
    small = Float32[0, -0f0, 1f-30, -1f-30, 1f-10, -1f-10, 1f-7, -1f-7, 3f-8, -3f-8, 1f-4, -1f-4]
    log1p_x = vcat(small, Float32[0.4142, 0.4143, -0.2929, -0.293, -0.5, -0.9999, -1, 0.5,
                                  1, 10, 1f6, 1f30, floatmax(Float32), Inf, -2, NaN, 0.3, 3, 2, 0.7])
    expm1_x = vcat(small, Float32[0.34, 0.35, -0.35, 1.03, 1.04, -1.04, 18, 19, -18, -19,
                                  88.72, 88.7228, 88.723, 100, -100, Inf, -Inf, NaN, 5, -5])
    out = CUDA.zeros(Float32, 32, 2)
    @cuda backend=cuTile edge_kernel(out, CuArray([log1p_x expm1_x]))
    O = Array(out)
    rounded(f, x) = f === log1p && x < -1 ? NaN32 : Float32(f(Float64(x)))
    @test all(isapprox.(O[:, 1], rounded.(log1p, log1p_x); rtol=eps(Float32), nans=true))
    @test all(isapprox.(O[:, 2], rounded.(expm1, expm1_x); rtol=eps(Float32), nans=true))

    # Float16 rounds the Float32 result.
    function half_kernel(out::ct.TileArray{Float16,2}, x::ct.TileArray{Float16,2})
        ct.store(out, (1, 1), log1p.(ct.load(x, (1, 1), (256, 1))))
        ct.store(out, (1, 2), expm1.(ct.load(x, (1, 2), (256, 1))))
        return
    end
    xh = Float16.([rand(Float32, 256) .* 4 .- 0.99f0 randn(Float32, 256) .* 4])
    outh = CUDA.zeros(Float16, 256, 2)
    @cuda backend=cuTile half_kernel(outh, CuArray(xh))
    @test Array(outh) ≈ [log1p.(xh[:, 1]) expm1.(xh[:, 2])] rtol=eps(Float16)
end

@testset "rounding to an integral value" begin
    function round_tile_kernel(out::ct.TileArray, x::ct.TileArray, f)
        pid = ct.bid(1)
        ct.store(out, pid, f.(ct.load(x, pid, (8,))))
        return
    end
    function round_scalar_kernel(out::ct.TileArray, x::ct.TileArray, f)
        i = ct.bid(1)
        out[i] = f(x[i])
        return
    end
    function round_int_tile_kernel(out::ct.TileArray, x::ct.TileArray, f)
        pid = ct.bid(1)
        ct.store(out, pid, f.(Int32, ct.load(x, pid, (8,))))
        return
    end
    function round_int_scalar_kernel(out::ct.TileArray, x::ct.TileArray, f)
        i = ct.bid(1)
        out[i] = f(Int32, x[i])
        return
    end

    # Ties next to even and odd integers and the values either side of them,
    # signed zeros, subnormals, and values at and beyond 2^23, from which every
    # Float32 is an integer.
    finite = Float32[0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5,
                     prevfloat(0.5f0), -prevfloat(0.5f0), nextfloat(0.5f0), -nextfloat(0.5f0),
                     0, -0f0, 0.3, -0.3, 1.7, -1.7, 1f-40, -1f-40,
                     4194304.5, -4194304.5, 4194305.5, -4194305.5, 8388607.5, -8388607.5,
                     8388608, -8388608, 8388609, -8388609, 1f9, -1f9]
    x = [finite; Float32[NaN, -NaN, Inf, -Inf, floatmax(Float32), -floatmax(Float32), 1f30, -1f30]]

    @testset "$f" for f in (floor, ceil, trunc, round)
        out = CUDA.zeros(Float32, length(x))
        @cuda backend=cuTile blocks=length(x) ÷ 8 round_tile_kernel(out, CuArray(x), f)
        @test isequal(Array(out), f.(x))
        out = CUDA.zeros(Float32, length(x))
        @cuda backend=cuTile blocks=length(x) round_scalar_kernel(out, CuArray(x), f)
        @test isequal(Array(out), f.(x))

        out = CUDA.zeros(Int32, length(finite))
        @cuda backend=cuTile blocks=length(finite) ÷ 8 round_int_tile_kernel(out, CuArray(finite), f)
        @test Array(out) == f.(Int32, finite)
        out = CUDA.zeros(Int32, length(finite))
        @cuda backend=cuTile blocks=length(finite) round_int_scalar_kernel(out, CuArray(finite), f)
        @test Array(out) == f.(Int32, finite)
    end

    # Ties at the largest magnitude that has them, where `round` has to tell an
    # even neighbour from an odd one without rounding the comparison.
    @testset "$T $f" for T in (Float16, ct.BFloat16, Float64), f in (floor, ceil, trunc, round)
        m = maxintfloat(T) / 4
        xt = T[0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0, -0.0, 0.3, -1.7, prevfloat(T(0.5)),
               m + T(0.5), -(m + T(1.5)), NaN, Inf, -Inf]
        out = CuArray(zeros(T, length(xt)))
        @cuda backend=cuTile blocks=length(xt) ÷ 8 round_tile_kernel(out, CuArray(xt), f)
        @test isequal(Array(out), f.(xt))
    end

    # The mode of an enclosing `@fpmode` does not reach `round`'s arithmetic,
    # where Tile IR rejects `Approx` and, for other types than `Float32`,
    # flushing to zero.
    function round_fpmode_kernel(out::ct.TileArray, x::ct.TileArray)
        pid = ct.bid(1)
        t = ct.load(x, pid, (8,))
        r = ct.@fpmode rounding_mode=ct.Rounding.Approx flush_to_zero=true begin
            round.(t)
        end
        ct.store(out, pid, r)
        return
    end
    @testset "$T under @fpmode" for T in (Float32, Float64)
        xt = T.(x)
        out = CuArray(zeros(T, length(xt)))
        @cuda backend=cuTile blocks=length(xt) ÷ 8 round_fpmode_kernel(out, CuArray(xt))
        @test isequal(Array(out), round.(xt))
    end
end

@testset "Rounding.Full Float32 division" begin
    function full_div_kernel(out::ct.TileArray{Float32,1}, a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        x = ct.load(a, 1, (32,))
        y = ct.load(b, 1, (32,))
        q = ct.@fpmode rounding_mode=ct.Rounding.Full begin
            x ./ y
        end
        ct.store(out, 1, q)
        return
    end
    xs = Float32[
        1f38, 3f38, 2f0^126, 2f0^127, 1f0,
        1f-40, 1f-39, 2f0^-126, 2f0^-127, 0f0,
        -0f0, 1f0, -1f0, 0f0, Inf32, 1f0,
        Inf32, 1f0, 3f0, 7f0, 1f20, 1f-20,
        1f0, 2f0, 5f0, 11f0, 13f0, 17f0, 19f0, 23f0, 29f0, 31f0,
    ]
    ys = Float32[
        1f38, 2f38, 2f0^126, 2f0^127, 1f38,
        1f-40, 1f-39, 2f0^-126, 2f0^-127, 1f0,
        1f0, 0f0, 0f0, 0f0, 2f0, Inf32,
        Inf32, 3f0, 7f0, 11f0, 1f-20, 1f20,
        1f0, 3f0, 7f0, 13f0, 17f0, 19f0, 23f0, 29f0, 31f0, 37f0,
    ]
    out = CUDA.zeros(Float32, 32)
    @cuda backend=cuTile full_div_kernel(out, CuArray(xs), CuArray(ys))
    got = Array(out)
    ref = xs ./ ys
    # Full-range division must not underflow to 0 for |b| > 2^126.
    @test got[1] ≈ 1f0 rtol=2 * eps(Float32)
    @test got[2] ≈ 1.5f0 rtol=2 * eps(Float32)
    @test got[3] ≈ 1f0 rtol=2 * eps(Float32)
    @test got[4] ≈ 1f0 rtol=2 * eps(Float32)
    @test got[6] ≈ 1f0 rtol=2 * eps(Float32)
    @test got[10] === 0f0 && got[11] === -0f0
    @test got[12] === Inf32 && got[13] === -Inf32 && isnan(got[14]) && isnan(got[17])
    for i in eachindex(got)
        isfinite(ref[i]) || continue
        @test isapprox(got[i], ref[i]; rtol=2 * eps(Float32), atol=0f0)
    end
end
