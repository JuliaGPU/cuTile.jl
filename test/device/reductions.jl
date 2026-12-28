using CUDA

@testset "sum along axis 2" begin
    function sum_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        sums = sum(tile; dims=2)
        ct.store(b, pid, sums)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m sum_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ sum(a_cpu[i, :]) rtol=1e-3
    end
end

@testset "sum along axis 1" begin
    function sum_axis1_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (1, pid), (64, 1))
        sums = sum(tile; dims=1)
        ct.store(b, pid, sums)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, n)

    @cuda backend=cuTile blocks=n sum_axis1_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for j in 1:n
        @test b_cpu[j] ≈ sum(a_cpu[:, j]) rtol=1e-3
    end
end

@testset "maximum along axis 2" begin
    function maximum_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        maxes = maximum(tile; dims=2)
        ct.store(b, pid, maxes)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m maximum_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ maximum(a_cpu[i, :])
    end
end

@testset "minimum along axis 2" begin
    function minimum_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        mins = minimum(tile; dims=2)
        ct.store(b, pid, mins)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m minimum_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ minimum(a_cpu[i, :])
    end
end

@testset "prod along axis 2" begin
    function prod_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        prods = prod(tile; dims=2)
        ct.store(b, pid, prods)
        return
    end

    m, n = 64, 128
    # Use small values to avoid overflow/underflow
    a = CuArray(rand(Float32, m, n) .* 0.1f0 .+ 0.95f0)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m prod_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ prod(a_cpu[i, :]) rtol=1e-2
    end
end

@testset "reduce with custom combiner" begin
    function custom_reduce_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        sums = reduce((x, y) -> x + y, tile; dims=2, init=0.0f0)
        ct.store(b, pid, sums)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m custom_reduce_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ sum(a_cpu[i, :]) rtol=1e-3
    end
end

@testset "combiner that returns early" begin
    function maxof(acc, elem)
        if acc >= elem
            return acc
        end
        return elem
    end
    function early_return_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1},
                                 c::ct.TileArray{Float32,2})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        ct.store(b, pid, reduce(maxof, tile; dims=2, init=-Inf32))
        ct.store(c, (pid, 1), accumulate(maxof, tile; dims=2, init=-Inf32))
        return
    end

    m, n = 64, 128
    a = CUDA.randn(Float32, m, n)
    b = CUDA.zeros(Float32, m)
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile blocks=m early_return_kernel(a, b, c)

    a_cpu = Array(a)
    @test Array(b) == vec(reduce(maxof, a_cpu; dims=2, init=-Inf32))
    @test Array(c) == accumulate(maxof, a_cpu; dims=2, init=-Inf32)
end

@testset "combiner that returns early from a short-circuit condition" begin
    # A maximum that skips NaNs, so NaN is its identity. Both edges of the
    # `||` that are taken lead to the same `return acc`.
    function nanmax(acc, elem)
        if isnan(elem) || elem <= acc
            return acc
        end
        return elem
    end
    function short_circuit_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1},
                                  c::ct.TileArray{Float32,2})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        ct.store(b, pid, reduce(nanmax, tile; dims=2, init=NaN32))
        ct.store(c, (pid, 1), accumulate(nanmax, tile; dims=2, init=NaN32))
        return
    end

    m, n = 64, 128
    a_cpu = randn(Float32, m, n)
    a_cpu[rand(1:m*n, m*n ÷ 4)] .= NaN32
    a = CuArray(a_cpu)
    b = CUDA.zeros(Float32, m)
    c = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile blocks=m short_circuit_kernel(a, b, c)

    @test isequal(Array(b), vec(reduce(nanmax, a_cpu; dims=2, init=NaN32)))
    @test isequal(Array(c), accumulate(nanmax, a_cpu; dims=2, init=NaN32))
end

@testset "combiner that returns a tuple from a branch" begin
    # argmax over (value, index) pairs; ties go to the smaller index.
    function argmax_pair(x, y)
        if x[1] > y[1] || (x[1] == y[1] && x[2] < y[2])
            return x
        end
        return y
    end
    function tuple_branch_kernel(a::ct.TileArray{Float32,2}, vals::ct.TileArray{Float32,1},
                                 idxs::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        indices = reshape(ct.arange(128), (1, 128))
        v, i = mapreduce(identity, argmax_pair, tile, indices; dims=2,
                         init=(-Inf32, typemax(Int32)))
        ct.store(vals, pid, v)
        ct.store(idxs, pid, i)
        return
    end

    m, n = 64, 128
    a = CuArray(Float32.(rand(1:8, m, n)))
    vals = CUDA.zeros(Float32, m)
    idxs = CUDA.zeros(Int32, m)

    @cuda backend=cuTile blocks=m tuple_branch_kernel(a, vals, idxs)

    a_cpu = Array(a)
    @test Array(vals) == vec(maximum(a_cpu; dims=2))
    @test Array(idxs) == [argmax(a_cpu[i, :]) for i in 1:m]
end

@testset "reduction dimensions" begin
    function sum_dims_empty_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        tile = ct.load(a, (1, 1), (8, 16))
        ct.store(b, (1, 1), sum(tile; dims=()))
        return
    end

    function sum_dims_order_kernel(a::ct.TileArray{Float32,2},
                                   b12::ct.TileArray{Float32,2},
                                   b21::ct.TileArray{Float32,2})
        tile = ct.load(a, (1, 1), (2, 2))
        ct.store(b12, (1, 1), sum(tile; dims=(1, 2)))
        ct.store(b21, (1, 1), sum(tile; dims=(2, 1)))
        return
    end

    function sum_dims_range_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        tile = ct.load(a, (1, 1), (8, 16))
        ct.store(b, (1, 1), sum(tile; dims=1:2))
        return
    end

    function sum_dims_colon_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        tile = ct.load(a, (1, 1), (8, 16))
        b[1] = sum(tile; dims=:)
        return
    end

    function sum_dims23_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        tile = ct.load(a, (1, 1), (8, 16))
        ct.store(b, (1, 1), sum(tile; dims=(2, 3)))
        return
    end

    m, n = 8, 16
    a = CUDA.rand(Float32, m, n)
    a_cpu = Array(a)

    b = CUDA.zeros(Float32, m, n)
    @cuda backend=cuTile sum_dims_empty_kernel(a, b)
    @test Array(b) == a_cpu

    order_input = CuArray(Float32[-1.0f10 -1; 1.0f10 -1])
    b12 = CUDA.zeros(Float32, 1, 1)
    b21 = similar(b12)
    @cuda backend=cuTile sum_dims_order_kernel(order_input, b12, b21)
    @test Array(b12) == Array(b21) == sum(Array(order_input); dims=(1, 2))

    b = CUDA.zeros(Float32, 1, 1)
    @cuda backend=cuTile sum_dims_range_kernel(a, b)
    @test Array(b) ≈ sum(a_cpu; dims=1:2) rtol=1e-3

    b_scalar = CUDA.zeros(Float32, 1)
    @cuda backend=cuTile sum_dims_colon_kernel(a, b_scalar)
    @test Array(b_scalar)[1] ≈ sum(a_cpu; dims=:) rtol=1e-3

    b = CUDA.zeros(Float32, m, 1)
    @cuda backend=cuTile sum_dims23_kernel(a, b)
    @test Array(b) ≈ sum(a_cpu; dims=(2, 3)) rtol=1e-3
end

@testset "3D reduction dimensions" begin
    function max_dims23_kernel(a::ct.TileArray{Float32,3}, b::ct.TileArray{Float32,3})
        tile = ct.load(a, (1, 1, 1), (4, 8, 16))
        ct.store(b, (1, 1, 1), maximum(tile; dims=(2, 3)))
        return
    end

    function mapreduce_dims13_kernel(a::ct.TileArray{Float32,3}, b::ct.TileArray{Float32,3})
        tile = ct.load(a, (1, 1, 1), (4, 8, 16))
        ct.store(b, (1, 1, 1), mapreduce(abs, +, tile; dims=(1, 3), init=0.0f0))
        return
    end

    function sum_dims_colon_3d_kernel(a::ct.TileArray{Float32,3}, b::ct.TileArray{Float32,1})
        tile = ct.load(a, (1, 1, 1), (4, 8, 16))
        b[1] = sum(tile; dims=:)
        return
    end

    d1, d2, d3 = 4, 8, 16
    a = CUDA.rand(Float32, d1, d2, d3) .- 0.5f0
    a_cpu = Array(a)

    b = CUDA.zeros(Float32, d1, 1, 1)
    @cuda backend=cuTile max_dims23_kernel(a, b)
    @test Array(b) ≈ maximum(a_cpu; dims=(2, 3))

    b = CUDA.zeros(Float32, 1, d2, 1)
    @cuda backend=cuTile mapreduce_dims13_kernel(a, b)
    @test Array(b) ≈ mapreduce(abs, +, a_cpu; dims=(1, 3)) rtol=1e-3

    b = CUDA.zeros(Float32, 1)
    @cuda backend=cuTile sum_dims_colon_3d_kernel(a, b)
    # The signed data can sum to nearly zero, so bound the rounding error by
    # the magnitude of the terms rather than of the result.
    @test Array(b)[1] ≈ sum(a_cpu) atol=1e-5 * sum(abs, a_cpu)
end

@testset "count dimensions" begin
    function count_dims12_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Int32,2})
        tile = ct.load(a, (1, 1), (8, 16))
        ct.store(b, (1, 1), count(tile .> 0.0f0; dims=(1, 2)))
        return
    end

    a = CUDA.rand(Float32, 8, 16) .- 0.5f0
    b = CUDA.zeros(Int32, 1, 1)
    @cuda backend=cuTile count_dims12_kernel(a, b)
    @test Array(b)[1, 1] == count(>(0.0f0), Array(a))
end

@testset "multi-tile mapreduce dimensions" begin
    function pair_reduce_kernel(a::ct.TileArray{Float32,2},
                                bv::ct.TileArray{Float32,2}, bt::ct.TileArray{Float32,2})
        tile = ct.load(a, (1, 1), (8, 16))
        tag = tile .* 2.0f0
        function reducer(accs, elems)
            cond = accs[1] >= elems[1]
            (ifelse(cond, accs[1], elems[1]), ifelse(cond, accs[2], elems[2]))
        end
        vals, tags = mapreduce(identity, reducer, tile, tag;
                               dims=(1, 2), init=(typemin(Float32), 0.0f0))
        ct.store(bv, (1, 1), vals)
        ct.store(bt, (1, 1), tags)
        return
    end

    a = CUDA.rand(Float32, 8, 16)
    bv = CUDA.zeros(Float32, 1, 1)
    bt = CUDA.zeros(Float32, 1, 1)
    @cuda backend=cuTile pair_reduce_kernel(a, bv, bt)

    a_cpu = Array(a)
    @test Array(bv)[1, 1] == maximum(a_cpu)
    @test Array(bt)[1, 1] == 2.0f0 * maximum(a_cpu)
end

@testset "map(abs, tile)" begin
    function map_abs_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        result = map(abs, tile)
        ct.store(b, (pid, 1), result)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n) .- 0.5f0
    b = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile blocks=m map_abs_kernel(a, b)

    @test Array(b) ≈ abs.(Array(a)) rtol=1e-5
end

@testset "mapreduce(abs, +, tile)" begin
    function mapreduce_abs_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        sums = mapreduce(abs, +, tile; dims=2, init=0.0f0)
        ct.store(b, pid, sums)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n) .- 0.5f0
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m mapreduce_abs_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ sum(abs, a_cpu[i, :]) rtol=1e-3
    end
end

@testset "mapreduce(x -> x * x, +, tile)" begin
    function mapreduce_sq_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        sums = mapreduce(x -> x * x, +, tile; dims=2, init=0.0f0)
        ct.store(b, pid, sums)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m mapreduce_sq_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ sum(x -> x^2, a_cpu[i, :]) rtol=1e-3
    end
end

# Reduce the columns of `a` on the device
function reduce_columns(f, a::Matrix{T}, ::Type{R}=T) where {T, R}
    function kernel(a::ct.TileArray{T,2}, b::ct.TileArray{R,2}) where {T, R}
        j = ct.bid(1)
        tile = ct.load(a, (1, j), (16, 1))
        ct.store(b, (1, j), convert(ct.Tile{R}, f(tile)))
        return
    end
    b = CUDA.zeros(R, 1, size(a, 2))
    @cuda backend=cuTile blocks=size(a, 2) kernel(CuArray(a), b)
    return Array(b)
end

@testset "reductions without init" begin
    a = randn(Float32, 16, 8)
    @testset "$op" for op in (+, *, max, min)
        @test reduce_columns(t -> reduce(op, t; dims=1), a) ≈ reduce(op, a; dims=1)
        @test reduce_columns(t -> mapreduce(abs, op, t; dims=1), a) ≈
              mapreduce(abs, op, a; dims=1)
    end

    # negative and positive elements only, so that 0 is not an identity
    @test reduce_columns(t -> reduce(max, t; dims=1), -abs.(a)) == maximum(-abs.(a); dims=1)
    @test reduce_columns(t -> reduce(min, t; dims=1), abs.(a)) == minimum(abs.(a); dims=1)

    b = rand(Int32, 16, 8) .| Int32(0x10)
    @testset "$op" for op in (+, max, min, &, |, xor)
        @test reduce_columns(t -> reduce(op, t; dims=1), b) ==
              mapslices(col -> foldl(op, col), b; dims=1)
    end

    # the neutral element is that of the mapped type, not of the tile's
    nonzero(x) = x != 0
    c = Int32.(rand(0:20, 16, 8) .> 0)
    @test reduce_columns(t -> mapreduce(nonzero, &, t; dims=1), c) == all(nonzero, c; dims=1)
end

@testset "reductions with a function" begin
    a = randn(Float32, 16, 8)
    @testset "$f" for (f, op) in ((sum, +), (prod, *), (maximum, max), (minimum, min))
        @test reduce_columns(t -> f(abs2, t; dims=1), a) ≈ f(abs2, a; dims=1)
        @test reduce_columns(t -> ct.Tile(f(abs2, t)), a) ≈ f(abs2, a; dims=1)
        @test reduce_columns(t -> f(abs2, t; dims=1, init=ct.neutral_element(op, Float32)), a) ≈
              f(abs2, a; dims=1)
    end

    a[:, 1] .= 1
    a[:, 2] .= -1
    positive(x) = x > 0
    @testset "$f" for f in (any, all, count)
        @test reduce_columns(t -> f(positive, t; dims=1), a, Int32) == f(positive, a; dims=1)
        @test reduce_columns(t -> ct.Tile(f(positive, t)), a, Int32) == f(positive, a; dims=1)
    end

    a[3, 3] = NaN32
    @test isequal(reduce_columns(t -> maximum(abs, t; dims=1, propagate_nan=true), a),
                  maximum(abs, a; dims=1))
end

@testset "reductions over all dimensions by default" begin
    # Reduce all of `a` on the device, in a single block
    function reduce_all(f, a::Matrix{T}, ::Type{R}=T) where {T, R}
        function kernel(a::ct.TileArray{T,2}, b::ct.TileArray{R,1}) where {T, R}
            b[1] = f(ct.load(a, (1, 1), (8, 16)))
            return
        end
        b = CUDA.zeros(R, 1)
        @cuda backend=cuTile kernel(CuArray(a), b)
        return Array(b)[]
    end

    a = rand(Float32, 8, 16) .+ 0.5f0
    @testset "$op" for op in (+, *, max, min)
        @test reduce_all(t -> reduce(op, t), a) ≈ reduce(op, a)
        @test reduce_all(t -> mapreduce(abs2, op, t), a) ≈ mapreduce(abs2, op, a)
        init = ct.neutral_element(op, Float32)
        @test reduce_all(t -> reduce(op, t; init=ct.neutral_element(op, Float32)), a) ≈
              reduce(op, a; init)
    end

    @test reduce_all(t -> sum(t; init=0), a) ≈ sum(a)
    @test reduce_all(t -> prod(t; init=1), a) ≈ prod(a)
    @test reduce_all(t -> sum(abs2, t; init=0), a) ≈ sum(abs2, a)
    @test reduce_all(t -> maximum(t; init=-Inf32), a) == maximum(a)
    @test reduce_all(t -> count(t .> 1), a, Int32) == count(>(1), a)

    # reducing a 0-dimensional tile returns its element
    @test reduce_all(t -> reduce(+, ct.Tile(sum(t))), a) ≈ sum(a)

    @test reduce_all(a) do t
        function minmax(accs, elems)
            (min(accs[1], elems[1]), max(accs[2], elems[2]))
        end
        lo, hi = mapreduce(identity, minmax, t, t; init=(Inf32, -Inf32))
        hi - lo
    end == maximum(a) - minimum(a)
end

@testset "mapreduce with a function of several tiles" begin
    a = rand(Float32, 16, 8)
    @test reduce_columns(t -> mapreduce(*, +, t, t .+ 1; dims=1), a) ≈
          mapreduce(*, +, a, a .+ 1; dims=1)
    @test reduce_columns(t -> ct.Tile(mapreduce(*, +, t, t .+ 1)), a) ≈
          mapreduce(*, +, a, a .+ 1; dims=1)
    @test reduce_columns(t -> mapreduce(muladd, max, t, t .+ 1, t .- 1; dims=1, init=-Inf32), a) ≈
          mapreduce(muladd, max, a, a .+ 1, a .- 1; dims=1)
    # the reduction works on the type returned by the function
    @test reduce_columns(t -> mapreduce(<, &, t, t .+ 1; dims=1), a, Int32) == ones(Int32, 1, 8)
end

@testset "reductions of Bool tiles" begin
    a = randn(Float32, 16, 8)
    a[:, 1] .= 1
    a[:, 2] .= -1
    b = a .> 0
    positive(x) = x > 0
    @testset "$f" for f in (sum, prod)
        @test reduce_columns(t -> f(t .> 0.0f0; dims=1), a, Int) == f(b; dims=1)
        @test reduce_columns(t -> f(positive, t; dims=1), a, Int) == f(b; dims=1)
        @test reduce_columns(t -> ct.Tile(f(t .> 0.0f0)), a, Int) == f(b; dims=1)
        @test reduce_columns(t -> ct.Tile(f(t .> 0.0f0; dims=:)), a, Int) == f(b; dims=1)
    end
    @test reduce_columns(t -> mapreduce(positive, +, t; dims=1), a, Int) == sum(b; dims=1)
    @test reduce_columns(t -> reduce(+, t .> 0.0f0; dims=1, init=false), a, Int) == sum(b; dims=1)
    @test reduce_columns(t -> reduce((x, y) -> x + y, t .> 0.0f0; dims=1, init=0), a, Int) ==
          sum(b; dims=1)

    # widened elements don't overflow
    c = fill(Int8(100), 16, 8)
    @test reduce_columns(t -> reduce(Base.add_sum, t; dims=1), c, Int) == sum(c; dims=1)

    # widening an unsigned type to a signed one keeps values with the top bit set
    d = reshape(collect(0x80:0xff), 16, 8)
    add16(x, y) = Int16(x) + Int16(y)
    @test reduce_columns(t -> reduce(add16, t; dims=1, init=0), d, Int16) == sum(Int16, d; dims=1)
end

@testset "scans of Bool tiles" begin
    function scan_kernel(a, sums, products, accumulated)
        tile = ct.load(a, ct.bid(1), (16,)) .> 0.0f0
        ct.store(sums, ct.bid(1), cumsum(tile; dims=1))
        ct.store(products, ct.bid(1), cumprod(tile; dims=1))
        ct.store(accumulated, ct.bid(1), accumulate(+, tile; dims=1, init=false, rev=true))
        return
    end

    a = randn(Float32, 16)
    a[1:4] .= 1
    sums, products, accumulated = CUDA.zeros(Int, 16), CUDA.zeros(Bool, 16), CUDA.zeros(Int, 16)
    @cuda backend=cuTile scan_kernel(CuArray(a), sums, products, accumulated)
    @test Array(sums) == cumsum(a .> 0)
    @test Array(products) == cumprod(a .> 0)
    @test Array(accumulated) == reverse(accumulate(+, reverse(a .> 0)))
end

@testset "dropdims" begin
    # Mean-subtract pattern: reduce row to get mean, dropdims the singleton,
    # then broadcast-subtract from the original tile and store the column norms.
    function dropdims_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))            # (1, 128)
        row_sum = sum(tile; dims=2)                       # (1, 1)
        row_sum_1d = dropdims(row_sum; dims=2)            # (1,)
        ct.store(b, pid, row_sum_1d)
        return
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)

    @cuda backend=cuTile blocks=m dropdims_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    for i in 1:m
        @test b_cpu[i] ≈ sum(a_cpu[i, :]) rtol=1e-3
    end
end

@testset "1D cumsum (forward)" begin
    function cumsum_1d_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                              tile_size::Int)
        bid = ct.bid(1)
        tile = ct.load(a, bid, (tile_size,))
        result = cumsum(tile; dims=1)
        ct.store(b, bid, result)
        return nothing
    end

    sz = 32
    N = 1024
    a = CUDA.rand(Float32, N)
    b = CUDA.zeros(Float32, N)

    @cuda backend=cuTile blocks=cld(N, sz) cumsum_1d_kernel(a, b, ct.Constant(sz))

    # Per-tile cumulative sum
    a_cpu = Array(a)
    b_cpu = Array(b)
    a_reshaped = reshape(a_cpu, sz, :)
    expected = mapslices(x -> accumulate(+, x), a_reshaped, dims=1)
    @test b_cpu ≈ vec(expected) rtol=1e-3
end

@testset "2D cumsum along axis 1" begin
    function cumsum_2d_axis1_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,2})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (4, 8))
        result = cumsum(tile; dims=1)
        ct.store(b, (pid, 1), result)
        return nothing
    end

    m, n = 32, 8
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m, n)

    @cuda backend=cuTile blocks=cld(m, 4) cumsum_2d_axis1_kernel(a, b)

    a_cpu = Array(a)
    b_cpu = Array(b)
    # cumsum along dim 1 within each 4-row tile
    for bid in 0:(cld(m, 4)-1)
        rows = (bid*4+1):(bid*4+4)
        for j in 1:n
            @test b_cpu[rows, j] ≈ accumulate(+, a_cpu[rows, j]) rtol=1e-3
        end
    end
end

@testset "1D reverse cumsum" begin
    function reverse_cumsum_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                    tile_size::Int)
        bid = ct.bid(1)
        tile = ct.load(a, bid, (tile_size,))
        result = cumsum(tile; dims=1, rev=true)
        ct.store(b, bid, result)
        return nothing
    end

    sz = 32
    N = 1024
    a = CUDA.rand(Float32, N)
    b = CUDA.zeros(Float32, N)

    @cuda backend=cuTile blocks=cld(N, sz) reverse_cumsum_kernel(a, b, ct.Constant(sz))

    a_cpu = Array(a)
    b_cpu = Array(b)
    a_reshaped = reshape(a_cpu, sz, :)
    expected = mapslices(x -> reverse(accumulate(+, reverse(x))), a_reshaped, dims=1)
    @test b_cpu ≈ vec(expected) rtol=1e-3
end

@testset "1D cumprod" begin
    function cumprod_1d_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                               tile_size::Int)
        bid = ct.bid(1)
        tile = ct.load(a, bid, (tile_size,))
        result = cumprod(tile; dims=1)
        ct.store(b, bid, result)
        return nothing
    end

    sz = 32
    N = 1024
    # Use values close to 1.0 to avoid overflow/underflow
    a = CuArray(rand(Float32, N) .* 0.1f0 .+ 0.95f0)
    b = CUDA.zeros(Float32, N)

    @cuda backend=cuTile blocks=cld(N, sz) cumprod_1d_kernel(a, b, ct.Constant(sz))

    a_cpu = Array(a)
    b_cpu = Array(b)
    a_reshaped = reshape(a_cpu, sz, :)
    expected = mapslices(x -> accumulate(*, x), a_reshaped, dims=1)
    @test b_cpu ≈ vec(expected) rtol=1e-2
end

@testset "scans without dims or init" begin
    # Scan the columns of `a` on the device
    function scan_columns(f, a::Matrix{T}) where {T}
        function kernel(a::ct.TileArray{T,2}, b::ct.TileArray{T,2}) where {T}
            j = ct.bid(1)
            tile = ct.load(a, (1, j), (16,))
            ct.store(b, (1, j), f(tile))
            return
        end
        b = similar(CuArray(a))
        @cuda backend=cuTile blocks=size(a, 2) kernel(CuArray(a), b)
        return Array(b)
    end

    # Negative elements for `max` and positive ones for `min`, so that 0 is not an identity
    a = rand(Float32, 16, 8) .+ 0.5f0
    @testset "$op" for (op, x) in ((+, a), (*, a), (max, -a), (min, a))
        @test scan_columns(t -> accumulate(op, t), x) ≈ accumulate(op, x; dims=1)
        @test scan_columns(t -> accumulate(op, t; dims=1), x) ≈ accumulate(op, x; dims=1)
    end
    x = rand(Int32, 16, 8)
    @testset "$op" for op in (+, max, min, &, |, xor)
        @test scan_columns(t -> accumulate(op, t), x) == accumulate(op, x; dims=1)
    end

    @test scan_columns(t -> accumulate((x, y) -> x + y, t; init=0), a) ≈ cumsum(a; dims=1)
    @test scan_columns(cumsum, a) ≈ cumsum(a; dims=1)
    @test scan_columns(cumprod, a) ≈ cumprod(a; dims=1)
    @test scan_columns(t -> cumsum(t; rev=true), a) ≈
          reverse(cumsum(reverse(a; dims=1); dims=1); dims=1)

    @test scan_columns(t -> cumsum(t; dims=2), a) == cumsum(a; dims=3) == a
end

@testset "1D reduce operations" begin
    TILE_SIZE = 32
    N = 1024

    function reduce_sum_1d(a::ct.TileArray{T,1}, b::ct.TileArray{T,1},
                           tileSz::Int) where {T}
        ct.store(b, ct.bid(1), sum(ct.load(a, ct.bid(1), (tileSz,)); dims=1))
        return nothing
    end

    function reduce_max_1d(a::ct.TileArray{T,1}, b::ct.TileArray{T,1},
                           tileSz::Int) where {T}
        ct.store(b, ct.bid(1), maximum(ct.load(a, ct.bid(1), (tileSz,)); dims=1))
        return nothing
    end

    function cpu_reduce(a_reshaped::AbstractArray{T}, op) where {T}
        result = mapslices(op, a_reshaped, dims=1)[:]
        # For unsigned sum, apply mask to handle overflow
        if T <: Unsigned && op === sum
            result .= result .& typemax(T)
        end
        return result
    end

    TEST_TYPES = [Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float16, Float32, Float64]

    TEST_OPS = [
        (reduce_sum_1d, sum),
        (reduce_max_1d, maximum),
    ]

    @testset "Type: $elType, Operation: $gpu_kernel" for elType in TEST_TYPES, (gpu_kernel, cpu_op) in TEST_OPS
        # Generate input data with type-appropriate ranges to avoid overflow
        if elType == UInt8
            a_gpu = CuArray{UInt8}(rand(UInt8(0):UInt8(7), N))
        elseif elType == Int8
            a_gpu = CuArray{Int8}(rand(-3:3, N))
        elseif elType == Int16
            a_gpu = CuArray{Int16}(rand(-800:800, N))
        elseif elType == UInt16
            a_gpu = CuArray{UInt16}(rand(1:2000, N))
        elseif elType <: Integer && elType <: Signed
            a_gpu = CuArray{elType}(rand(-1000:1000, N))
        else
            a_gpu = CUDA.rand(elType, N)
        end
        b_gpu = CUDA.zeros(elType, cld(N, TILE_SIZE))

        @cuda backend=cuTile blocks=cld(N, TILE_SIZE) gpu_kernel(a_gpu, b_gpu, ct.Constant(TILE_SIZE))

        a_cpu = Array(a_gpu)
        b_cpu = Array(b_gpu)
        a_reshaped = reshape(a_cpu, TILE_SIZE, :)
        cpu_result = cpu_reduce(a_reshaped, cpu_op)

        if elType <: AbstractFloat
            @test b_cpu ≈ cpu_result
        else
            @test b_cpu == cpu_result
        end
    end
end

@testset "1D scan (cumsum)" begin
    TILE_SIZE = 32
    N = 1024

    function scan_kernel(a::ct.TileArray{T,1}, b::ct.TileArray{T,1}, tileSz::Int) where {T}
        ct.store(b, ct.bid(1), cumsum(ct.load(a, ct.bid(1), (tileSz,)); dims=1))
        return nothing
    end

    TEST_TYPES = [Float16, Float32, Float64, Int32, Int64, UInt32, UInt64]

    @testset "Type: $elType" for elType in TEST_TYPES
        # Type-appropriate input generation (small values to avoid overflow in cumsum)
        if elType <: Integer && elType <: Signed
            a_gpu = CuArray{elType}(rand(elType(-3):elType(3), N))
        elseif elType <: Integer
            a_gpu = CuArray{elType}(rand(elType(0):elType(7), N))
        else
            a_gpu = CUDA.rand(elType, N)
        end
        b_gpu = CUDA.zeros(elType, N)

        @cuda backend=cuTile blocks=cld(N, TILE_SIZE) scan_kernel(a_gpu, b_gpu, ct.Constant(TILE_SIZE))

        a_cpu = Array(a_gpu)
        b_cpu = Array(b_gpu)

        # CPU reference: per-tile cumulative sum
        a_reshaped = reshape(a_cpu, TILE_SIZE, :)
        expected = mapslices(x -> accumulate(+, x), a_reshaped, dims=1)

        if elType <: AbstractFloat
            @test b_cpu ≈ vec(expected) rtol=1e-3
        else
            @test b_cpu == vec(expected)
        end
    end
end

@testset "any / all" begin
    TILE_SIZE = 16

    function any_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1},
                        tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        mask = tile .> 0.0f0
        result = any(mask; dims=1)
        ct.store(b, ct.bid(1), convert(ct.Tile{Int32}, result))
        return nothing
    end

    function all_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1},
                        tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        mask = tile .> 0.0f0
        result = all(mask; dims=1)
        ct.store(b, ct.bid(1), convert(ct.Tile{Int32}, result))
        return nothing
    end

    N = 64
    n_blocks = cld(N, TILE_SIZE)

    # All positive → any=true, all=true
    a_pos = CUDA.ones(Float32, N)
    b_any = CUDA.zeros(Int32, n_blocks)
    b_all = CUDA.zeros(Int32, n_blocks)
    @cuda backend=cuTile blocks=n_blocks any_kernel(a_pos, b_any, ct.Constant(TILE_SIZE))
    @cuda backend=cuTile blocks=n_blocks all_kernel(a_pos, b_all, ct.Constant(TILE_SIZE))
    @test all(Array(b_any) .== 1)
    @test all(Array(b_all) .== 1)

    # All negative → any=false, all=false
    a_neg = CUDA.fill(Float32(-1), N)
    b_any = CUDA.zeros(Int32, n_blocks)
    b_all = CUDA.zeros(Int32, n_blocks)
    @cuda backend=cuTile blocks=n_blocks any_kernel(a_neg, b_any, ct.Constant(TILE_SIZE))
    @cuda backend=cuTile blocks=n_blocks all_kernel(a_neg, b_all, ct.Constant(TILE_SIZE))
    @test all(Array(b_any) .== 0)
    @test all(Array(b_all) .== 0)

    # Mixed → any=true, all=false (first element positive, rest negative)
    a_mix = CUDA.fill(Float32(-1), N)
    # Set first element of each tile to positive
    a_mix_cpu = Array(a_mix)
    for i in 1:TILE_SIZE:N
        a_mix_cpu[i] = 1.0f0
    end
    a_mix = CuArray(a_mix_cpu)
    b_any = CUDA.zeros(Int32, n_blocks)
    b_all = CUDA.zeros(Int32, n_blocks)
    @cuda backend=cuTile blocks=n_blocks any_kernel(a_mix, b_any, ct.Constant(TILE_SIZE))
    @cuda backend=cuTile blocks=n_blocks all_kernel(a_mix, b_all, ct.Constant(TILE_SIZE))
    @test all(Array(b_any) .== 1)
    @test all(Array(b_all) .== 0)
end

@testset "count" begin
    TILE_SIZE = 16

    function count_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1},
                          tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        result = count(tile .> 0.0f0; dims=1)
        ct.store(b, ct.bid(1), result)
        return nothing
    end

    N = 64
    n_blocks = cld(N, TILE_SIZE)

    # Known pattern: 3 positive per tile
    a_cpu = fill(Float32(-1), N)
    for i in 1:TILE_SIZE:N
        a_cpu[i] = 1.0f0
        a_cpu[i+1] = 2.0f0
        a_cpu[i+2] = 3.0f0
    end
    a = CuArray(a_cpu)
    b = CUDA.zeros(Int32, n_blocks)

    @cuda backend=cuTile blocks=n_blocks count_kernel(a, b, ct.Constant(TILE_SIZE))

    @test all(Array(b) .== 3)
end

@testset "argmax / argmin" begin
    TILE_SIZE = 16

    function argmax_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Int32,2})
        tile = ct.load(a, ct.bid(1), (4, 16))
        result = argmax(tile; dims=2)
        ct.store(b, ct.bid(1), result)
        return nothing
    end

    function argmin_kernel(a::ct.TileArray{Float32,2}, b::ct.TileArray{Int32,2})
        tile = ct.load(a, ct.bid(1), (4, 16))
        result = argmin(tile; dims=2)
        ct.store(b, ct.bid(1), result)
        return nothing
    end

    m, n = 4, 16
    # Create data with known argmax/argmin positions
    a_cpu = zeros(Float32, m, n)
    for row in 1:m
        for col in 1:n
            a_cpu[row, col] = Float32(col)  # max at col 16, min at col 1
        end
    end
    a = CuArray(a_cpu)
    b_max = CUDA.zeros(Int32, m, 1)
    b_min = CUDA.zeros(Int32, m, 1)

    @cuda backend=cuTile argmax_kernel(a, b_max)
    @cuda backend=cuTile argmin_kernel(a, b_min)

    b_max_cpu = Array(b_max)
    b_min_cpu = Array(b_min)

    # argmax should return 16 (1-indexed) for all rows
    @test all(b_max_cpu .== 16)
    # argmin should return 1 (1-indexed) for all rows
    @test all(b_min_cpu .== 1)

    # Test with random data
    a_rand = CUDA.rand(Float32, m, n)
    b_max_rand = CUDA.zeros(Int32, m, 1)
    b_min_rand = CUDA.zeros(Int32, m, 1)

    @cuda backend=cuTile argmax_kernel(a_rand, b_max_rand)
    @cuda backend=cuTile argmin_kernel(a_rand, b_min_rand)

    a_rand_cpu = Array(a_rand)
    # Compare with CPU argmax/argmin (Julia returns CartesianIndex, extract column)
    for row in 1:m
        expected_max = argmax(a_rand_cpu[row, :])
        expected_min = argmin(a_rand_cpu[row, :])
        @test Array(b_max_rand)[row, 1] == expected_max
        @test Array(b_min_rand)[row, 1] == expected_min
    end
end

@testset "argmax / argmin of a vector" begin
    a = randn(Float32, 16, 8)
    @testset "$f" for f in (argmax, argmin)
        expected = Int32[f(col) for _ in 1:1, col in eachcol(a)]
        @test reduce_columns(t -> ct.Tile(f(reshape(t, (16,)))::Int32), a, Int32) == expected
        @test reduce_columns(t -> ct.Tile(f(reshape(t, (16,)); dims=:)::Int32), a, Int32) == expected
    end

    a[3, :] .= NaN32
    @test reduce_columns(t -> ct.Tile(argmax(reshape(t, (16,)); propagate_nan=true)), a, Int32) ==
          fill(Int32(3), 1, 8)
end

@testset "NaN reduction semantics" begin
    function nan_reduction_kernel(a::ct.TileArray{Float32,2},
                                  idx_default::ct.TileArray{Int32,2},
                                  idx_propagate::ct.TileArray{Int32,2},
                                  val_default::ct.TileArray{Float32,2},
                                  val_propagate::ct.TileArray{Float32,2})
        tile = ct.load(a, (1, 1), (2, 16))
        ct.store(idx_default, (1, 1), argmax(tile; dims=2))
        ct.store(idx_default, (1, 2), argmin(tile; dims=2))
        ct.store(idx_propagate, (1, 1), argmax(tile; dims=2, propagate_nan=true))
        ct.store(idx_propagate, (1, 2), argmin(tile; dims=2, propagate_nan=true))
        ct.store(val_default, (1, 1), maximum(tile; dims=2))
        ct.store(val_default, (1, 2), minimum(tile; dims=2))
        ct.store(val_propagate, (1, 1), maximum(tile; dims=2, propagate_nan=true))
        ct.store(val_propagate, (1, 2), minimum(tile; dims=2, propagate_nan=true))
        return nothing
    end

    a_cpu = repeat(reshape(Float32.(1:16), 1, 16), 2, 1)
    a_cpu[1, 1] = NaN
    a_cpu[2, 5] = NaN
    a_cpu[2, 9] = NaN
    a = CuArray(a_cpu)
    idx_default = CUDA.zeros(Int32, 2, 2)
    idx_propagate = CUDA.zeros(Int32, 2, 2)
    val_default = CUDA.zeros(Float32, 2, 2)
    val_propagate = CUDA.zeros(Float32, 2, 2)

    @cuda backend=cuTile nan_reduction_kernel(
        a, idx_default, idx_propagate, val_default, val_propagate)

    @test Array(idx_default) == Int32[16 2; 16 1]
    @test Array(idx_propagate) == Int32[1 1; 5 5]
    @test Array(val_default) == Float32[16 2; 16 1]
    @test all(isnan, Array(val_propagate))
end

@testset "sum without dims (1D)" begin
    function sum_no_dims_1d(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        b[ct.bid(1)] = sum(tile)
        return nothing
    end

    sz = 32; N = 1024
    a = CUDA.rand(Float32, N)
    b = CUDA.zeros(Float32, cld(N, sz))
    @cuda backend=cuTile blocks=cld(N, sz) sum_no_dims_1d(a, b, ct.Constant(sz))

    a_cpu = reshape(Array(a), sz, :)
    @test Array(b) ≈ vec(sum(a_cpu; dims=1)) rtol=1e-3
end

@testset "sum without dims (2D)" begin
    function sum_no_dims_2d(a::ct.TileArray{Float32,2}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1), (1, 128))
        b[pid] = sum(tile)
        return nothing
    end

    m, n = 64, 128
    a = CUDA.rand(Float32, m, n)
    b = CUDA.zeros(Float32, m)
    @cuda backend=cuTile blocks=m sum_no_dims_2d(a, b)

    a_cpu = Array(a)
    for i in 1:m
        @test Array(b)[i] ≈ sum(a_cpu[i, :]) rtol=1e-3
    end
end

@testset "any without dims (1D)" begin
    function any_no_dims_1d(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1}, tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        # Store as Int32 since we can't store Bool scalars directly
        b[ct.bid(1)] = Int32(any(tile .> 0.0f0))
        return nothing
    end

    sz = 32; N = 1024
    a = CUDA.rand(Float32, N) .- 0.5f0  # some positive, some negative
    b = CUDA.zeros(Int32, cld(N, sz))
    @cuda backend=cuTile blocks=cld(N, sz) any_no_dims_1d(a, b, ct.Constant(sz))

    a_cpu = reshape(Array(a), sz, :)
    for i in 1:cld(N, sz)
        @test Array(b)[i] == Int32(any(a_cpu[:, i] .> 0.0f0))
    end
end

@testset "all without dims (1D)" begin
    function all_no_dims_1d(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1}, tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        b[ct.bid(1)] = Int32(all(tile .> 0.0f0))
        return nothing
    end

    sz = 32; N = 1024
    a = CUDA.rand(Float32, N)  # all positive
    b = CUDA.zeros(Int32, cld(N, sz))
    @cuda backend=cuTile blocks=cld(N, sz) all_no_dims_1d(a, b, ct.Constant(sz))

    a_cpu = reshape(Array(a), sz, :)
    for i in 1:cld(N, sz)
        @test Array(b)[i] == Int32(all(a_cpu[:, i] .> 0.0f0))
    end
end

@testset "scalar arithmetic on reduction result" begin
    # Regression test: sum(tile) produces a 0D tile via reshape(tile, ()),
    # and dividing that by a scalar kernel arg must not fail due to shape
    # kind mismatch between the two 0D values (both must be RowMajorShape).
    function scalar_reduce_div(X::ct.TileArray{Float32,2}, Y::ct.TileArray{Float32,2},
                               M::Int, TILE_M::Int)
        bid_n = ct.bid(1)
        x = ct.load(X, (1, bid_n), (TILE_M,))
        rstd = 1 / sqrt(sum(x .* x) / M .+ 1.0f-6)
        ct.store(Y, (1, bid_n), x .* rstd)
        return
    end

    M, N = 128, 4
    X = CUDA.randn(Float32, M, N)
    Y = similar(X)
    @cuda backend=cuTile blocks=N scalar_reduce_div(X, Y, ct.Constant(M), ct.Constant(M))

    X_cpu = Array(X)
    Y_cpu = Array(Y)
    for j in 1:N
        col = X_cpu[:, j]
        rstd = 1 / sqrt(sum(col .^ 2) / M + 1f-6)
        @test Y_cpu[:, j] ≈ col .* rstd rtol=1e-3
    end
end

@testset "sum without dims (3D)" begin
    function sum_no_dims_3d(a::ct.TileArray{Float32,3}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1, 1), (1, 8, 16))
        b[pid] = sum(tile)
        return nothing
    end

    d1, d2, d3 = 4, 8, 16
    a = CUDA.rand(Float32, d1, d2, d3)
    b = CUDA.zeros(Float32, d1)
    @cuda backend=cuTile blocks=d1 sum_no_dims_3d(a, b)

    a_cpu = Array(a)
    for i in 1:d1
        @test Array(b)[i] ≈ sum(a_cpu[i, :, :]) rtol=1e-3
    end
end

@testset "maximum without dims (3D)" begin
    function maximum_no_dims_3d(a::ct.TileArray{Float32,3}, b::ct.TileArray{Float32,1})
        pid = ct.bid(1)
        tile = ct.load(a, (pid, 1, 1), (1, 8, 16))
        b[pid] = maximum(tile)
        return nothing
    end

    d1, d2, d3 = 4, 8, 16
    a = CUDA.rand(Float32, d1, d2, d3)
    b = CUDA.zeros(Float32, d1)
    @cuda backend=cuTile blocks=d1 maximum_no_dims_3d(a, b)

    a_cpu = Array(a)
    for i in 1:d1
        @test Array(b)[i] ≈ maximum(a_cpu[i, :, :]) rtol=1e-3
    end
end

@testset "count without dims (1D)" begin
    function count_no_dims_1d(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1}, tileSz::Int)
        tile = ct.load(a, ct.bid(1), (tileSz,))
        b[ct.bid(1)] = count(tile .> 0.0f0)
        return nothing
    end

    sz = 32; N = 1024
    a = CUDA.rand(Float32, N) .- 0.5f0
    b = CUDA.zeros(Int32, cld(N, sz))
    @cuda backend=cuTile blocks=cld(N, sz) count_no_dims_1d(a, b, ct.Constant(sz))

    a_cpu = reshape(Array(a), sz, :)
    for i in 1:cld(N, sz)
        @test Array(b)[i] == count(a_cpu[:, i] .> 0.0f0)
    end
end
