using CUDA

@testset "scalar-tile operations" begin

for (name, kernel_expr, cpu_expr) in [
    ("tile / scalar",   :(tile / 2.0f0),    :(Array(a) ./ 2.0f0)),
    ("tile / integer",  :(tile / 4),         :(Array(a) ./ 4.0f0)),
    ("scalar ./ tile",  :(1.0f0 ./ tile),    :(1.0f0 ./ Array(a))),
    ("tile .+ scalar",  :(tile .+ 3.5f0),    :(Array(a) .+ 3.5f0)),
    ("scalar .+ tile",  :(2.5f0 .+ tile),    :(2.5f0 .+ Array(a))),
    ("tile .- scalar",  :(tile .- 1.5f0),    :(Array(a) .- 1.5f0)),
    ("scalar .- tile",  :(5.0f0 .- tile),    :(5.0f0 .- Array(a))),
    ("tile * scalar",   :(tile * 2.5f0),     :(Array(a) .* 2.5f0)),
    ("scalar * tile",   :(3.0f0 * tile),     :(3.0f0 .* Array(a))),
    ("tile .^ 2",       :(tile .^ 2),        :(Array(a) .^ 2)),
    ("tile .^ 3",       :(tile .^ 3),        :(Array(a) .^ 3)),
    ("tile .^ scalar",  :(tile .^ 2.0f0),    :(Array(a) .^ 2.0f0)),
    ("tile .+ Ref",     :(tile .+ Ref(1.5f0)), :(Array(a) .+ 1.5f0)),
]
    sym = Symbol("scalar_tile_", replace(name, r"[^a-zA-Z0-9]" => "_"))
    @eval @testset $name begin
        function $sym(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            ct.store(b, pid, $kernel_expr)
            return
        end
        a = CUDA.rand(Float32, 1024) .+ 0.1f0
        b = CUDA.zeros(Float32, 1024)
        @cuda backend=cuTile blocks=cld(1024, 16) $sym(a, b)
        @test Array(b) ≈ $cpu_expr
    end
end

end

@testset "tile broadcasting" begin

@testset "1D broadcast: (1,) .+ (128,)" begin
    # Test broadcasting a single-element tile to a larger tile
    function broadcast_1d_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                  c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        # Load scalar-like tile (1 element)
        scalar_tile = ct.load(a, 1, (1,))
        # Load full tile (128 elements)
        full_tile = ct.load(b, pid, (128,))
        # Broadcast add: (1,) .+ (128,) -> (128,)
        result = scalar_tile .+ full_tile
        ct.store(c, pid, result)
        return
    end

    n = 1024
    tile_size = 128
    a = CUDA.rand(Float32, 1)  # Single element
    b = CUDA.rand(Float32, n)
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) broadcast_1d_kernel(a, b, c)

    # Each output element should be a[1] + b[i]
    a_cpu = Array(a)
    b_cpu = Array(b)
    c_cpu = Array(c)
    @test c_cpu ≈ a_cpu[1] .+ b_cpu
end

@testset "2D broadcast: (1, 128) .+ (64, 1)" begin
    # Test broadcasting 2D tiles with complementary shapes
    function broadcast_2d_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2},
                                  c::ct.TileArray{Float32,2})
        # Load row tile (1, 128) and column tile (64, 1)
        row_tile = ct.load(a, (1, 1), (1, 128))
        col_tile = ct.load(b, (1, 1), (64, 1))
        # Broadcast add: (1, 128) .+ (64, 1) -> (64, 128)
        result = row_tile .+ col_tile
        ct.store(c, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, 1, n)   # Row vector
    b = CUDA.rand(Float32, m, 1)   # Column vector
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile broadcast_2d_kernel(a, b, c)

    # Result should be outer sum: c[i,j] = a[1,j] + b[i,1]
    a_cpu = Array(a)
    b_cpu = Array(b)
    c_cpu = Array(c)
    expected = a_cpu .+ b_cpu  # Julia broadcasting
    @test c_cpu ≈ expected
end

@testset "broadcast mul: (4, 1) .* (1, 8)" begin
    function broadcast_mul_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2},
                                   c::ct.TileArray{Float32,2})
        col_tile = ct.load(a, (1, 1), (4, 1))
        row_tile = ct.load(b, (1, 1), (1, 8))
        # Broadcast multiply: (4, 1) .* (1, 8) -> (4, 8)
        result = col_tile .* row_tile
        ct.store(c, (1, 1), result)
        return
    end

    a = CUDA.rand(Float32, 4, 1)
    b = CUDA.rand(Float32, 1, 8)
    c = CUDA.zeros(Float32, 4, 8)

    @cuda backend=cuTile broadcast_mul_kernel(a, b, c)

    a_cpu = Array(a)
    b_cpu = Array(b)
    c_cpu = Array(c)
    expected = a_cpu .* b_cpu  # Outer product
    @test c_cpu ≈ expected
end

@testset "broadcast sub: (128,) .- (1,)" begin
    function broadcast_sub_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                   c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        full_tile = ct.load(a, pid, (128,))
        scalar_tile = ct.load(b, 1, (1,))
        # Broadcast subtract: (128,) .- (1,) -> (128,)
        result = full_tile .- scalar_tile
        ct.store(c, pid, result)
        return
    end

    n = 1024
    tile_size = 128
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, 1)  # Single element
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) broadcast_sub_kernel(a, b, c)

    a_cpu = Array(a)
    b_cpu = Array(b)
    c_cpu = Array(c)
    @test c_cpu ≈ a_cpu .- b_cpu[1]
end

@testset "broadcast div: (64, 128) ./ (1, 128)" begin
    # Divide each row by a scaling vector
    function broadcast_div_kernel(a::ct.TileArray{Float32,2}, scale::ct.TileArray{Float32,2},
                                   c::ct.TileArray{Float32,2})
        data = ct.load(a, (1, 1), (64, 128))
        scale_row = ct.load(scale, (1, 1), (1, 128))
        # Broadcast divide: (64, 128) ./ (1, 128) -> (64, 128)
        result = data ./ scale_row
        ct.store(c, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    scale = CUDA.rand(Float32, 1, n) .+ 0.1f0  # Non-zero scale factors
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile broadcast_div_kernel(a, scale, c)

    a_cpu = Array(a)
    scale_cpu = Array(scale)
    c_cpu = Array(c)
    expected = a_cpu ./ scale_cpu
    @test c_cpu ≈ expected
end

@testset "explicit broadcast_to" begin
    # Test ct.broadcast_to() for explicit shape broadcasting
    function broadcast_to_kernel(a::ct.TileArray{Float32,2}, c::ct.TileArray{Float32,2})
        # Load a row tile (1, 128)
        row_tile = ct.load(a, (1, 1), (1, 128))
        # Explicitly broadcast to (64, 128)
        expanded = ct.broadcast_to(row_tile, (64, 128))
        ct.store(c, (1, 1), expanded)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, 1, n)
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile broadcast_to_kernel(a, c)

    a_cpu = Array(a)
    c_cpu = Array(c)
    # Each row of c should equal the single row of a
    for i in 1:m
        @test c_cpu[i, :] ≈ a_cpu[1, :]
    end
end

@testset "1D-to-2D broadcast: (64,) .+ (64, 128)" begin
    function broadcast_1d_2d_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,2},
                                     c::ct.TileArray{Float32,2})
        col = ct.load(a, 1, (64,))           # 1D: (64,)
        tile = ct.load(b, (1, 1), (64, 128))  # 2D: (64, 128)
        result = col .+ tile                   # broadcast (64,) → (64, 1) → (64, 128)
        ct.store(c, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m)
    b = CUDA.rand(Float32, m, n)
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile broadcast_1d_2d_kernel(a, b, c)

    expected = Array(a) .+ Array(b)  # Julia: (64,) broadcasts along dim 1
    @test Array(c) ≈ expected
end

end

@testset "comparison operations" begin

for (name, op1, op2) in [
    ("< and >",   :<,  :>),
    ("<= and >=", :<=, :>=),
]
    sym = Symbol("cmp_", replace(name, r"[^a-zA-Z0-9]" => "_"))
    @eval @testset "float $($name)" begin
        function $sym(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                      out1::ct.TileArray{Float32,1}, out2::ct.TileArray{Float32,1})
            pid = ct.bid(1)
            ta = ct.load(a, pid, (16,))
            tb = ct.load(b, pid, (16,))
            ct.store(out1, pid, ifelse.(broadcast($op1, ta, tb), 1.0f0, 0.0f0))
            ct.store(out2, pid, ifelse.(broadcast($op2, ta, tb), 1.0f0, 0.0f0))
            return
        end
        n = 1024
        a = CUDA.rand(Float32, n)
        b = CUDA.rand(Float32, n)
        out1 = CUDA.zeros(Float32, n)
        out2 = CUDA.zeros(Float32, n)
        @cuda backend=cuTile blocks=cld(n, 16) $sym(a, b, out1, out2)
        @test Array(out1) ≈ Float32.(broadcast($op1, Array(a), Array(b)))
        @test Array(out2) ≈ Float32.(broadcast($op2, Array(a), Array(b)))
    end
end

@testset "float .== and .!=" begin
    function cmp_eq_ne_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                              out_eq::ct.TileArray{Float32,1}, out_ne::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        ct.store(out_eq, pid, ifelse.(ta .== tb, 1.0f0, 0.0f0))
        ct.store(out_ne, pid, ifelse.(ta .!= tb, 1.0f0, 0.0f0))
        return
    end

    n = 1024
    # Use integer-valued floats so equality is meaningful
    a = CUDA.fill(Float32(1), n)
    b = CUDA.fill(Float32(1), n)
    # Set half to different values
    CUDA.@allowscalar b[1:512] .= 2.0f0
    out_eq = CUDA.zeros(Float32, n)
    out_ne = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) cmp_eq_ne_kernel(a, b, out_eq, out_ne)

    @test Array(out_eq) ≈ Float32.(Array(a) .== Array(b))
    @test Array(out_ne) ≈ Float32.(Array(a) .!= Array(b))
end

@testset "NaN comparison semantics" begin
    # Test that all comparison ops follow IEEE 754 NaN semantics:
    # NaN != x → true; all other comparisons with NaN → false
    for (name, op) in [("==", :(==)), ("!=", :(!=)),
                        ("<", :(<)), ("<=", :(<=)),
                        (">", :(>)), (">=", :(>=))]
        sym = Symbol("cmp_nan_", replace(name, r"[^a-zA-Z0-9]" => "_"))
        @eval @testset $name begin
            function $sym(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                          out::ct.TileArray{Float32,1})
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(b, pid, (16,))
                ct.store(out, pid, ifelse.(broadcast($op, ta, tb), 1.0f0, 0.0f0))
                return
            end
            n = 1024
            a = CUDA.rand(Float32, n)
            b = CUDA.rand(Float32, n)
            # Sprinkle NaN in both arrays at different positions
            CUDA.@allowscalar a[1:16:end] .= NaN32
            CUDA.@allowscalar b[2:16:end] .= NaN32
            out = CUDA.zeros(Float32, n)
            @cuda backend=cuTile blocks=cld(n, 16) $sym(a, b, out)
            @test Array(out) == Float32.(broadcast($op, Array(a), Array(b)))
        end
    end
end

@testset "nested integer offsets" begin
    function nested_offsets(out::ct.TileArray{Int32,1}, a::Int32, b::Int32)
        x = a - (b - Int32(1)) + Int32(1)
        y = a + (b + Int32(1)) - Int32(1)
        ct.store(out, 1, fill(x, (16,)))
        ct.store(out, 2, fill(y, (16,)))
        return
    end

    out = CUDA.zeros(Int32, 32)
    for (a, b) in ((Int32(5), Int32(2)), (typemax(Int32), typemin(Int32)))
        @cuda backend=cuTile nested_offsets(out, a, b)
        @test Array(out)[[1, 17]] == Int32[a - b + Int32(2), a + b]
    end
end

@testset "signed comparison after a wrapping addition" begin
    function compare_increment(out::ct.TileArray{Int32,1}, x::Int32, b::Int32, y::Int32)
        direct = ifelse(x + Int32(1) <= y, Int32(1), Int32(0))
        nested = ifelse(x + (b + Int32(1)) <= y, Int32(1), Int32(0))
        ct.store(out, 1, fill(direct, (16,)))
        ct.store(out, 2, fill(nested, (16,)))
        return
    end

    out = CUDA.zeros(Int32, 32)
    for (x, b) in ((typemax(Int32), Int32(0)), (typemax(Int32) - Int32(1), Int32(1)))
        @cuda backend=cuTile compare_increment(out, x, b, Int32(0))
        @test Array(out)[[1, 17]] == [x + Int32(1) <= 0, x + (b + Int32(1)) <= 0]
    end
end

@testset "tile vs scalar comparison" begin
    function cmp_scalar_kernel(a::ct.TileArray{Float32,1},
                               out::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        ct.store(out, pid, ifelse.(ta .> 0.5f0, 1.0f0, 0.0f0))
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    out = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) cmp_scalar_kernel(a, out)

    @test Array(out) ≈ Float32.(Array(a) .> 0.5f0)
end

end

@testset "power operations" begin

@testset "tile .^ tile" begin
    function pow_tt_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                           c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        ct.store(c, pid, ta .^ tb)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n) .+ 0.5f0  # Ensure positive base
    b = CUDA.rand(Float32, n) .+ 0.5f0
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) pow_tt_kernel(a, b, c)

    @test Array(c) ≈ Array(a) .^ Array(b) rtol=1e-4
end

@testset "tile .^ scalar" begin
    function pow_ts_kernel(a::ct.TileArray{Float32,1}, c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        ct.store(c, pid, ta .^ 2.0f0)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n) .+ 0.1f0
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) pow_ts_kernel(a, c)

    @test Array(c) ≈ Array(a) .^ 2.0f0 rtol=1e-4
end

end

@testset "ifelse broadcasting" begin

@testset "ifelse same-shape" begin
    function where_same_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                               c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        mask = ta .> tb
        result = ifelse.(mask, ta, tb)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, n)
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) where_same_kernel(a, b, c)

    @test Array(c) ≈ ifelse.(Array(a) .> Array(b), Array(a), Array(b)) rtol=1e-5
end

@testset "ifelse with scalar y" begin
    function where_scalar_y_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        mask = ta .> 0.5f0
        result = ifelse.(mask, ta, 0.0f0)
        ct.store(b, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) where_scalar_y_kernel(a, b)

    @test Array(b) ≈ ifelse.(Array(a) .> 0.5f0, Array(a), 0.0f0) rtol=1e-5
end

@testset "ifelse with scalar x" begin
    function where_scalar_x_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        mask = ta .> 0.5f0
        result = ifelse.(mask, 1.0f0, ta)
        ct.store(b, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) where_scalar_x_kernel(a, b)

    @test Array(b) ≈ ifelse.(Array(a) .> 0.5f0, 1.0f0, Array(a)) rtol=1e-5
end

@testset "ifelse with broadcasting" begin
    function where_broadcast_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        mask = ct.load(a, (1, 1), (1, 128))  # (1, 128) mask
        tile = ct.load(a, (1, 1), (64, 128))  # (64, 128) tile
        result = ifelse.(mask .> 0.5f0, tile, 0.0f0)
        ct.store(b, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile where_broadcast_kernel(a, b)

    a_cpu = Array(a)
    mask_cpu = a_cpu[1:1, :] .> 0.5f0
    expected = ifelse.(mask_cpu, a_cpu, 0.0f0)
    @test Array(b) ≈ expected rtol=1e-5
end

@testset "ifelse. same-shape" begin
    function ifelse_same_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        result = ifelse.(ta .> tb, ta, tb)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, n)
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) ifelse_same_kernel(a, b, c)

    @test Array(c) ≈ ifelse.(Array(a) .> Array(b), Array(a), Array(b)) rtol=1e-5
end

@testset "ifelse. with scalar y" begin
    function ifelse_scalar_y_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        result = ifelse.(ta .> 0.5f0, ta, 0.0f0)
        ct.store(b, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) ifelse_scalar_y_kernel(a, b)

    @test Array(b) ≈ ifelse.(Array(a) .> 0.5f0, Array(a), 0.0f0) rtol=1e-5
end

@testset "ifelse. with both scalars" begin
    function ifelse_both_scalar_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        result = ifelse.(ta .> 0.5f0, 1.0f0, 0.0f0)
        ct.store(b, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) ifelse_both_scalar_kernel(a, b)

    @test Array(b) ≈ ifelse.(Array(a) .> 0.5f0, 1.0f0, 0.0f0) rtol=1e-5
end

@testset "ifelse. with broadcasting shapes" begin
    function ifelse_broadcast_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        col_mask = ct.load(a, (1, 1), (64, 1))  # (64, 1) column
        tile = ct.load(a, (1, 1), (64, 128))     # (64, 128) tile
        result = ifelse.(col_mask .> 0.5f0, tile, 0.0f0)
        ct.store(b, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile ifelse_broadcast_kernel(a, b)

    a_cpu = Array(a)
    mask_cpu = a_cpu[:, 1:1] .> 0.5f0
    expected = ifelse.(mask_cpu, a_cpu, 0.0f0)
    @test Array(b) ≈ expected rtol=1e-5
end

@testset "ifelse with scalar literals inside a broadcast function" begin
    # Literals inside a broadcast function stay 0-D, so the select has
    # mixed-shape operands that must be broadcast to a common shape.
    function ifelse_literal_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        v = ct.load(x, pid, (16,))
        ct.store(out, (pid, 1), reshape((v -> ifelse(v > 0.5f0, v, 0f0)).(v), (16, 1)))
        ct.store(out, (pid, 2), reshape((v -> ifelse(v > 0.5f0, 1f0, 0f0)).(v), (16, 1)))
        return
    end

    n = 1024
    x = CUDA.rand(Float32, n)
    out = CUDA.zeros(Float32, n, 2)

    @cuda backend=cuTile blocks=cld(n, 16) ifelse_literal_kernel(out, x)

    X = Array(x)
    @test Array(out) == [ifelse.(X .> 0.5f0, X, 0f0) ifelse.(X .> 0.5f0, 1f0, 0f0)]
end

end # where / ifelse broadcasting

@testset "broadcast function whose result uses no tile" begin
    # The result is a scalar, constant or computed from the block index, and
    # fills a tile of the arguments' shape.
    function unshaped_result_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        v = ct.load(x, pid, (16,))
        ct.store(out, (pid, 1), reshape(map(_ -> 2f0, v), (16, 1)))
        ct.store(out, (pid, 2), reshape((_ -> Float32(pid)).(v), (16, 1)))
        return
    end

    n = 64
    x = CUDA.rand(Float32, n)
    out = CUDA.zeros(Float32, n, 2)

    @cuda backend=cuTile blocks=cld(n, 16) unshaped_result_kernel(out, x)

    @test Array(out) == [fill(2f0, n) repeat(Float32.(1:cld(n, 16)), inner=16)]
end

@testset "max / min broadcasting" begin

@testset "max. float tile-tile" begin
    function max_float_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                              c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        result = max.(ta, tb)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, n)
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) max_float_kernel(a, b, c)

    @test Array(c) ≈ max.(Array(a), Array(b)) rtol=1e-5
end

@testset "min. float tile-tile" begin
    function min_float_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                              c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        result = min.(ta, tb)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, n)
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) min_float_kernel(a, b, c)

    @test Array(c) ≈ min.(Array(a), Array(b)) rtol=1e-5
end

@testset "max. float tile-scalar (ReLU)" begin
    function relu_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        result = max.(ta, 0.0f0)
        ct.store(b, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n) .- 0.5f0  # Mix of positive and negative
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) relu_kernel(a, b)

    @test Array(b) ≈ max.(Array(a), 0.0f0) rtol=1e-5
end

@testset "min. float tile-scalar" begin
    function clamp_max_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        result = min.(ta, 1.0f0)
        ct.store(b, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n) .* 2.0f0  # Values in [0, 2]
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) clamp_max_kernel(a, b)

    @test Array(b) ≈ min.(Array(a), 1.0f0) rtol=1e-5
end

@testset "max. integer tile-tile (signed)" begin
    function max_int_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1},
                            c::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        result = max.(ta, tb)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CuArray(rand(Int32(-100):Int32(100), n))
    b = CuArray(rand(Int32(-100):Int32(100), n))
    c = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, 16) max_int_kernel(a, b, c)

    @test Array(c) == max.(Array(a), Array(b))
end

@testset "min. integer tile-tile (signed)" begin
    function min_int_kernel(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1},
                            c::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        result = min.(ta, tb)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CuArray(rand(Int32(-100):Int32(100), n))
    b = CuArray(rand(Int32(-100):Int32(100), n))
    c = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, 16) min_int_kernel(a, b, c)

    @test Array(c) == min.(Array(a), Array(b))
end

@testset "max. broadcasting: (64,1) vs (1,128)" begin
    function max_broadcast_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2},
                                  c::ct.TileArray{Float32,2})
        col_tile = ct.load(a, (1, 1), (64, 1))
        row_tile = ct.load(b, (1, 1), (1, 128))
        result = max.(col_tile, row_tile)
        ct.store(c, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, 1)
    b = CUDA.rand(Float32, 1, n)
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile max_broadcast_kernel(a, b, c)

    @test Array(c) ≈ max.(Array(a), Array(b)) rtol=1e-5
end

end # max / min broadcasting

@testset "fma broadcasting" begin

@testset "fma. same-shape" begin
    function fma_same_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                             c::ct.TileArray{Float32,1}, d::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        tc = ct.load(c, pid, (16,))
        result = fma.(ta, tb, tc)
        ct.store(d, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, n)
    c = CUDA.rand(Float32, n)
    d = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) fma_same_kernel(a, b, c, d)

    @test Array(d) ≈ fma.(Array(a), Array(b), Array(c)) rtol=1e-5
end

@testset "fma. with scalar c" begin
    function fma_scalar_c_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                 c::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        ta = ct.load(a, pid, (16,))
        tb = ct.load(b, pid, (16,))
        result = fma.(ta, tb, 1.0f0)
        ct.store(c, pid, result)
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.rand(Float32, n)
    c = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) fma_scalar_c_kernel(a, b, c)

    @test Array(c) ≈ fma.(Array(a), Array(b), 1.0f0) rtol=1e-5
end

@testset "fma. with broadcasting bias" begin
    function fma_broadcast_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2},
                                  bias::ct.TileArray{Float32,2}, c::ct.TileArray{Float32,2})
        ta = ct.load(a, (1, 1), (64, 128))
        tb = ct.load(b, (1, 1), (64, 128))
        tbias = ct.load(bias, (1, 1), (1, 128))  # (1, 128) bias row
        result = fma.(ta, tb, tbias)
        ct.store(c, (1, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.rand(Float32, m, n)
    bias = CUDA.rand(Float32, 1, n)
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile fma_broadcast_kernel(a, b, bias, c)

    @test Array(c) ≈ fma.(Array(a), Array(b), Array(bias)) rtol=1e-5
end

@testset "fma fusion with scalar operands" begin
    # Scalar literals and arguments inside a broadcast function stay 0-D, so
    # fusing `x * y ± z` yields an fma (and possibly a negf) with mixed-shape
    # operands, which must be broadcast to the product's shape.
    function fma_scalar_operands_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,1},
                                        s::Float32)
        pid = ct.bid(1)
        v = ct.load(x, pid, (16,))
        ct.store(out, (pid, 1), reshape((v -> 1 + 3v * v).(v), (16, 1)))
        ct.store(out, (pid, 2), reshape((v -> 3v * v - 1).(v), (16, 1)))
        ct.store(out, (pid, 3), reshape((v -> 2 - 3v).(v), (16, 1)))
        ct.store(out, (pid, 4), reshape((v -> s * 2f0 + v).(v), (16, 1)))
        return
    end

    n = 1024
    x = CUDA.rand(Float32, n)
    out = CUDA.zeros(Float32, n, 4)

    @cuda backend=cuTile blocks=cld(n, 16) fma_scalar_operands_kernel(out, x, 2f0)

    X = Array(x)
    @test Array(out) ≈ [(1 .+ 3 .* X .* X) (3 .* X .* X .- 1) (2 .- 3 .* X) (4 .+ X)] rtol=1e-5
end

end # fma broadcasting

@testset "type argument broadcasting" begin

@testset "convert.(Float16, tile)" begin
    function convert_f16_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float16,1})
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        ct.store(b, pid, convert.(Float16, tile))
        return
    end

    n = 1024
    a = CUDA.rand(Float32, n)
    b = CUDA.zeros(Float16, n)

    @cuda backend=cuTile blocks=cld(n, 16) convert_f16_kernel(a, b)

    @test Array(b) == Float16.(Array(a))
end

@testset "convert.(Float32, float16_tile)" begin
    function convert_f32_kernel(a::ct.TileArray{Float16,1}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        ct.store(b, pid, convert.(Float32, tile))
        return
    end

    n = 1024
    a = CUDA.rand(Float16, n)
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=cld(n, 16) convert_f32_kernel(a, b)

    @test Array(b) == Float32.(Array(a))
end

@testset "unsafe_trunc.(Int32, float_tile)" begin
    function unsafe_trunc_i32_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        ct.store(b, pid, unsafe_trunc.(Int32, tile))
        return
    end

    n = 1024
    a = CuArray(Float32.(rand(-100:100, n)) .+ 0.7f0)
    b = CUDA.zeros(Int32, n)

    @cuda backend=cuTile blocks=cld(n, 16) unsafe_trunc_i32_kernel(a, b)

    @test Array(b) == unsafe_trunc.(Int32, Array(a))
end

end # type argument broadcasting

@testset "multi-arg map" begin
    @testset "binary map(+, ...)" begin
        function map_add_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                c::ct.TileArray{Float32,1})
            pid = ct.bid(1)
            ta = ct.load(a, pid, (16,))
            tb = ct.load(b, pid, (16,))
            ct.store(c, pid, map(+, ta, tb))
            return
        end

        n = 1024
        a = CUDA.rand(Float32, n)
        b = CUDA.rand(Float32, n)
        c = CUDA.zeros(Float32, n)
        @cuda backend=cuTile blocks=cld(n, 16) map_add_kernel(a, b, c)
        @test Array(c) ≈ Array(a) + Array(b)
    end

    @testset "ternary map(fma, ...)" begin
        function map_fma_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                c::ct.TileArray{Float32,1}, d::ct.TileArray{Float32,1})
            pid = ct.bid(1)
            ta = ct.load(a, pid, (16,))
            tb = ct.load(b, pid, (16,))
            tc = ct.load(c, pid, (16,))
            ct.store(d, pid, map(fma, ta, tb, tc))
            return
        end

        n = 1024
        a = CUDA.rand(Float32, n)
        b = CUDA.rand(Float32, n)
        c = CUDA.rand(Float32, n)
        d = CUDA.zeros(Float32, n)
        @cuda backend=cuTile blocks=cld(n, 16) map_fma_kernel(a, b, c, d)
        @test Array(d) ≈ fma.(Array(a), Array(b), Array(c))
    end

    @testset "nested broadcast a .+ b .* c" begin
        function nested_bc_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                  c::ct.TileArray{Float32,1}, d::ct.TileArray{Float32,1})
            pid = ct.bid(1)
            ta = ct.load(a, pid, (16,))
            tb = ct.load(b, pid, (16,))
            tc = ct.load(c, pid, (16,))
            ct.store(d, pid, ta .+ tb .* tc)
            return
        end

        n = 1024
        a = CUDA.rand(Float32, n)
        b = CUDA.rand(Float32, n)
        c = CUDA.rand(Float32, n)
        d = CUDA.zeros(Float32, n)
        @cuda backend=cuTile blocks=cld(n, 16) nested_bc_kernel(a, b, c, d)
        @test Array(d) ≈ Array(a) .+ Array(b) .* Array(c)
    end

    @testset "ifelse broadcast" begin
        function ifelse_bc_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                  c::ct.TileArray{Float32,1})
            pid = ct.bid(1)
            ta = ct.load(a, pid, (16,))
            tb = ct.load(b, pid, (16,))
            mask = ta .> tb
            ct.store(c, pid, ifelse.(mask, ta, tb))
            return
        end

        n = 1024
        a = CUDA.rand(Float32, n)
        b = CUDA.rand(Float32, n)
        c = CUDA.zeros(Float32, n)
        @cuda backend=cuTile blocks=cld(n, 16) ifelse_bc_kernel(a, b, c)
        @test Array(c) ≈ max.(Array(a), Array(b))
    end
end
@testset "scalar literal promotion" begin
    function loose_literals(a::ct.TileArray{Float16,1}, b::ct.TileArray{Int32,1})
        a_tile = ct.load(a, 1, (16,))
        b_tile = ct.load(b, 1, (16,))
        ct.store(a, 1, a_tile .+ 2.5)
        ct.store(b, 1, b_tile .+ 1)
        return
    end

    a = CUDA.fill(Float16(1), 16)
    b = CUDA.fill(Int32(1), 16)
    @cuda backend=cuTile loose_literals(a, b)
    @test Array(a) == fill(Float16(3.5), 16)
    @test Array(b) == fill(Int32(2), 16)
end

@testset "scalar sub-expressions in a broadcast" begin
    # A sub-expression over scalars only is evaluated once in its own types,
    # then promoted like a scalar argument written directly.
    function scalar_subexpressions(out::ct.TileArray{Float32,2}, a::ct.TileArray{Float32,1},
                                   h::ct.TileArray{Float16,1}, shifted::ct.TileArray{Int64,1},
                                   counts::ct.TileArray{Int8,1},
                                   x::Float32, y::Float32, z::Float32, i::Int64)
        t = ct.load(a, 1, (16,))
        ct.store(out, (1, 1), reshape(t .+ x .+ y .* z, (16, 1)))
        ct.store(out, (1, 2), reshape(t .+ (x .* (y .+ z)), (16, 1)))
        ct.store(out, (1, 3), reshape((x .* y) .+ t, (16, 1)))
        ct.store(out, (1, 4), reshape(t .+ i .* x, (16, 1)))
        ct.store(out, (1, 5), reshape(t .+ Ref(x) .* y, (16, 1)))
        ct.store(out, (1, 6), reshape(abs.(t .- convert.(Float32, i)), (16, 1)))
        # Results that are not numbers reach the function as they are.
        ct.store(out, (1, 7), reshape(((v, p) -> (v + p[1]) * p[2]).(t, tuple.(x, y)), (16, 1)))
        c = ct.load(counts, 1, (16,))
        ct.store(out, (1, 8), reshape(convert.(typeof.(x), c), (16, 1)))
        ct.store(out, (1, 9), reshape(((v, r) -> v + r.x).(t, Ref.(x)), (16, 1)))
        ct.store(h, 1, ct.load(h, 1, (16,)) .+ x .* y)
        ct.store(shifted, 1, (i .- 4) .<< c)
        return
    end

    A = rand(Float32, 16)
    # Zeros keep the addition from rounding away how the product was narrowed.
    H = [zeros(Float16, 4); rand(Float16, 12)]
    counts = Int8.(0:15)
    x, y, z, i = 0.1f0, 3.7f0, 1.3f0, 5
    out = CUDA.zeros(Float32, 16, 9)
    h = CuArray(H)
    shifted = CUDA.zeros(Int64, 16)
    @cuda backend=cuTile scalar_subexpressions(out, CuArray(A), h, shifted, CuArray(counts),
                                               x, y, z, i)
    O = Array(out)
    @test O[:, 1] == A .+ x .+ y .* z
    @test O[:, 2] == A .+ (x .* (y .+ z))
    @test O[:, 3] == (x .* y) .+ A
    @test O[:, 4] == A .+ i .* x
    @test O[:, 5] == A .+ Ref(x) .* y
    @test O[:, 6] == abs.(A .- convert.(Float32, i))
    @test O[:, 7] == ((v, p) -> (v + p[1]) * p[2]).(A, tuple.(x, y))
    @test O[:, 8] == convert.(typeof.(x), counts)
    @test O[:, 9] == ((v, r) -> v + r.x).(A, Ref.(x))
    @test Array(h) == H .+ Float16(x * y)
    @test Array(shifted) == (i .- 4) .<< counts
end

@testset "scalar operands that keep their own type" begin
    # The scalar value of a shift and the magnitude of `copysign` and
    # `flipsign` keep their type next to a narrower tile, as in Julia.
    function independent_scalars(shifted::ct.TileArray{Int64,1}, counts::ct.TileArray{Int8,1},
                                 copied::ct.TileArray{Float64,1}, flipped::ct.TileArray{Float64,1},
                                 signs::ct.TileArray{Float16,1})
        c = ct.load(counts, 1, (16,))
        s = ct.load(signs, 1, (16,))
        ct.store(shifted, 1, 1 .<< c)
        ct.store(copied, 1, copysign.(0.1, s))
        ct.store(flipped, 1, flipsign.(0.1, s))
        return
    end

    counts = Int8.(0:15)
    signs = Float16.(-8:7)
    shifted = CUDA.zeros(Int64, 16)
    copied = CUDA.zeros(Float64, 16)
    flipped = CUDA.zeros(Float64, 16)
    @cuda backend=cuTile independent_scalars(shifted, CuArray(counts), copied, flipped,
                                             CuArray(signs))
    @test Array(shifted) == 1 .<< counts
    @test Array(copied) == copysign.(0.1, signs)
    @test Array(flipped) == flipsign.(0.1, signs)
end

@testset "scalar operands in functions broadcast over 2-D tiles" begin
    # Each scalar is the first operand (`x > 0f0` is `0f0 < x`), so the result
    # takes the type of the broadcast scalar.
    function scalar_operand_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,2})
        t = ct.load(x, (1, 1), (64, 4))
        ct.store(out, (1, 1), (x -> 2x).(t))
        ct.store(out, (1, 2), map(x -> 1f0 - x, t))
        ct.store(out, (1, 3), (x -> Float32(x > 0f0)).(t))
        return
    end

    x = CUDA.randn(Float32, 64, 4)
    out = CUDA.zeros(Float32, 64, 12)
    @cuda backend=cuTile scalar_operand_kernel(out, x)

    X = Array(x)
    O = Array(out)
    @test O[:, 1:4] == 2 .* X
    @test O[:, 5:8] == 1f0 .- X
    @test O[:, 9:12] == Float32.(X .> 0f0)
end

@testset "scalar functions with branches" begin
    # A branch on a per-element condition is flattened: both arms run and the
    # results are selected per element.
    hyp(x, y) = isinf(x) | isinf(y) ? Inf32 : sqrt(muladd(x, x, y * y))
    piecewise(x) = x < -1f0 ? -1f0 : x > 1f0 ? x * x : x

    function branch_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,2})
        t = ct.load(x, (1, 1), (64, 4))
        ct.store(out, (1, 1), hyp.(t, t))
        ct.store(out, (1, 2), piecewise.(t))
        return
    end

    x = CUDA.randn(Float32, 64, 4)
    CUDA.@allowscalar x[1, 1] = Inf32
    out = CUDA.zeros(Float32, 64, 8)
    @cuda backend=cuTile branch_kernel(out, x)

    X = Array(x)
    O = Array(out)
    @test O[:, 1:4] ≈ hyp.(X, X)
    @test O[:, 5:8] == piecewise.(X)
end

@testset "scalar functions with branches that yield a tuple" begin
    # A tuple used whole after the branch: selected per element on a
    # per-element condition, yielded by the branch on a uniform one.
    function signed_abs(v)
        p = v > 0f0 ? (v, 1f0) : (-v, -1f0)
        Base.donotdelete(p)
        p[1] * p[2] + p[2]
    end
    function scaled(v, c)
        p = c > 0f0 ? (v, 2f0) : (-v, 3f0)
        Base.donotdelete(p)
        p[1] * p[2]
    end
    function pick(v, l, r)
        p = v > 0f0 ? l : r
        Base.donotdelete(p)
        p[1] * v + Float32(p[2])
    end
    function tuple_branch_kernel(out::ct.TileArray{Float32,2}, x::ct.TileArray{Float32,2}, c::Float32,
                                 l::Tuple{Float32,Int32}, r::Tuple{Float32,Int32})
        t = ct.load(x, (1, 1), (64, 1))
        ct.store(out, (1, 1), signed_abs.(t))
        ct.store(out, (1, 2), map(v -> scaled(v, c), t))
        ct.store(out, (1, 3), map(v -> pick(v, l, r), t))
        return
    end

    x = CUDA.randn(Float32, 64, 1)
    X = Array(x)
    l, r = (2f0, Int32(5)), (-3f0, Int32(7))
    for c in (1f0, -1f0)
        out = CUDA.zeros(Float32, 64, 3)
        @cuda backend=cuTile tuple_branch_kernel(out, x, c, l, r)
        O = Array(out)
        @test O[:, 1] == signed_abs.(vec(X))
        @test O[:, 2] == scaled.(vec(X), c)
        @test O[:, 3] ≈ pick.(vec(X), Ref(l), Ref(r))
    end
end

@testset "scalar functions with loops" begin
    # A loop whose trip count is the same for all elements runs once for the
    # whole tile, its carries holding a value per element.
    acc(v) = (s = Int32(0); for i in Int32(1):Int32(3); s += v; end; s)
    from_value(v) = (s = v; for i in Int32(1):Int32(3); s += v; end; s)
    dynamic(v, n) = (s = Int32(0); for i in Int32(1):n; s += v; end; s)
    uniform_while(v, n) = (s = Int32(0); k = Int32(1); while k * k <= n; s += v; k += Int32(1); end; s)
    early_exit(v, n) = (s = Int32(1); for i in Int32(1):Int32(10); i > n && break; s = s * Int32(2) + v; end; s)
    reset(v, n) = (s = Int32(0); for i in Int32(1):Int32(3); s = n > i ? s + Int32(1) : Int32(0); s += v; end; s)
    nested(v, n) = (s = Int32(0); for i in Int32(1):Int32(2); u = s; for j in Int32(1):n; u += v; end; s = u + Int32(1); end; s)
    # `b` is a 0-d tile; `s + b` takes the shape of `s` once `s` has one.
    with_0d(v, b) = (s = Int32(0); for i in Int32(1):Int32(3); s = (s + b) + v; end; s)

    function loop_kernel(out::ct.TileArray{Int32,2}, x::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        t = ct.load(x, pid, (16,))
        b = t[1]
        ct.store(out, (pid, 1), reshape(map(acc, t), (16, 1)))
        ct.store(out, (pid, 2), reshape(map(from_value, t), (16, 1)))
        ct.store(out, (pid, 3), reshape(map(v -> dynamic(v, pid), t), (16, 1)))
        ct.store(out, (pid, 4), reshape(map(v -> uniform_while(v, pid), t), (16, 1)))
        ct.store(out, (pid, 5), reshape(map(v -> early_exit(v, pid), t), (16, 1)))
        ct.store(out, (pid, 6), reshape(map(v -> reset(v, pid), t), (16, 1)))
        ct.store(out, (pid, 7), reshape(map(v -> nested(v, pid), t), (16, 1)))
        ct.store(out, (pid, 8), reshape(map(v -> with_0d(v, b), t), (16, 1)))
        return
    end

    n = 64
    x = Int32.(1:n)
    out = CUDA.zeros(Int32, n, 8)
    @cuda backend=cuTile blocks=cld(n, 16) loop_kernel(out, CuArray(x))

    pids = Int32.(cld.(1:n, 16))
    firsts = x[16 .* (pids .- 1) .+ 1]
    O = Array(out)
    @test O[:, 1] == acc.(x)
    @test O[:, 2] == from_value.(x)
    @test O[:, 3] == dynamic.(x, pids)
    @test O[:, 4] == uniform_while.(x, pids)
    @test O[:, 5] == early_exit.(x, pids)
    @test O[:, 6] == reset.(x, pids)
    @test O[:, 7] == nested.(x, pids)
    @test O[:, 8] == with_0d.(x, firsts)
end

@testset "scalar functions with branches on a uniform condition" begin
    # A condition that is the same for all elements keeps the branch. An arm
    # whose value uses no tile, constant or computed from the block index,
    # must still yield a tile of the result's shape.
    function uniform_branch_kernel(out::ct.TileArray{Int32,2}, x::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        t = ct.load(x, pid, (16,))
        ct.store(out, (pid, 1), reshape(map(v -> pid == 1 ? v + Int32(1) : Int32(7), t), (16, 1)))
        ct.store(out, (pid, 2), reshape(map(v -> pid != 1 ? pid * Int32(10) : v, t), (16, 1)))
        return
    end

    n = 64
    x = Int32.(1:n)
    out = CUDA.zeros(Int32, n, 2)
    @cuda backend=cuTile blocks=cld(n, 16) uniform_branch_kernel(out, CuArray(x))

    pids = cld.(1:n, 16)
    O = Array(out)
    @test O[:, 1] == ifelse.(pids .== 1, x .+ Int32(1), Int32(7))
    @test O[:, 2] == ifelse.(pids .!= 1, Int32.(pids) .* Int32(10), x)
end

@testset "guarded integer division" begin
    # Both arms run, so the divisions must not see the zero divisors (or
    # typemin / -1) their branches exclude.
    fs = (x -> x != Int32(0) ? Int32(100) ÷ x : Int32(0),
          x -> x == Int32(0) ? Int32(-1) : rem(Int32(7), x),
          x -> x != Int32(0) ? fld(Int32(100), x) : Int32(0),
          x -> x != Int32(0) ? cld(Int32(100), x) : Int32(0),
          x -> x != Int32(0) && x != Int32(-1) ? typemin(Int32) ÷ x : Int32(0))
    function div_kernel(out::ct.TileArray{Int32,2}, x::ct.TileArray{Int32,2}, y::Int32)
        t = ct.load(x, (1, 1), (64, 1))
        ct.store(out, (1, 1), fs[1].(t))
        ct.store(out, (1, 2), fs[2].(t))
        ct.store(out, (1, 3), fs[3].(t))
        ct.store(out, (1, 4), fs[4].(t))
        ct.store(out, (1, 5), fs[5].(t))
        # A divisor that is the same for all elements.
        ct.store(out, (1, 6), (x -> x > Int32(0) ? Int32(100) ÷ y : Int32(0)).(t))
        return
    end

    x = Int32.(rand(-3:3, 64, 1))
    x[1:2] .= (0, -1)
    out = CUDA.zeros(Int32, 64, 6)
    @cuda backend=cuTile div_kernel(out, CuArray(x), Int32(0))

    O = Array(out)
    for (i, f) in enumerate(fs)
        @test O[:, i] == f.(vec(x))
    end
    @test all(iszero, O[vec(x) .<= 0, 6])

    @cuda backend=cuTile div_kernel(out, CuArray(x), Int32(7))
    @test Array(out)[:, 6] == [x > 0 ? 100 ÷ Int32(7) : Int32(0) for x in vec(x)]
end

@testset "guarded integer division that throws" begin
    d(x) = x != Int32(0) ? Int32(100) ÷ x : throw(DivideError())
    function div_kernel(a::ct.TileArray{Int32,1})
        ct.store(a, 1, d.(ct.load(a, 1, (16,))))
        return
    end
    x = Int32[-8:-1; 1:8]
    a = CuArray(x)
    @cuda backend=cuTile div_kernel(a)
    @test Array(a) == d.(x)

    # A failed assertion crashes the CUDA context, so this runs in a subprocess.
    script = """
    using CUDA, cuTile
    import cuTile as ct
    d(x) = x != Int32(0) ? Int32(100) ÷ x : throw(DivideError())
    function div_kernel(a::ct.TileArray{Int32,1})
        ct.store(a, 1, d.(ct.load(a, 1, (16,))))
        return
    end
    a = CuArray(Int32[1:7; 0; 9:16])
    @cuda backend=cuTile div_kernel(a)
    CUDA.synchronize()
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    output = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout=output, stderr=output))
    @test proc.exitcode != 0
    @test contains(String(take!(output)), "DivideError: integer division error")
end

@testset "assertions in flattened branches" begin
    # The domain check of `asin` is only asserted for elements that call it.
    clamped_asin(x) = abs(x) > 1f0 ? 0f0 : asin(x)

    function asin_kernel(out::ct.TileArray{Float32,1}, x::ct.TileArray{Float32,1})
        ct.store(out, 1, clamped_asin.(ct.load(x, 1, (64,))))
        return
    end

    x = 4 .* rand(Float32, 64) .- 2
    out = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile asin_kernel(out, CuArray(x))
    @test Array(out) ≈ clamped_asin.(x)
end
