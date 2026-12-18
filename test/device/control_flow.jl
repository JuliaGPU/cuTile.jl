# control flow tests

using CUDA

@testset "early returns" begin

@testset "early return — taken" begin
    function early_return_skip(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, flag::Int32)
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        if flag == Int32(0)
            return nothing
        end
        ct.store(b, pid, tile .* 2.0f0)
        return nothing
    end

    a = CUDA.rand(Float32, 64)
    b = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile blocks=4 early_return_skip(a, b, Int32(0))
    @test all(Array(b) .== 0.0f0)
end

@testset "early return — not taken" begin
    function early_return_store(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, flag::Int32)
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        if flag == Int32(0)
            return nothing
        end
        ct.store(b, pid, tile .* 2.0f0)
        return nothing
    end

    a = CUDA.rand(Float32, 64)
    b = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile blocks=4 early_return_store(a, b, Int32(1))
    @test Array(b) ≈ Array(a) .* 2.0f0
end

@testset "multiple early returns" begin
    function multi_early_return(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                flag1::Int32, flag2::Int32)
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        if flag1 == Int32(0)
            return nothing
        end
        if flag2 == Int32(0)
            return nothing
        end
        ct.store(b, pid, tile .* 2.0f0)
        return nothing
    end

    a = CUDA.rand(Float32, 64)

    b1 = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile blocks=4 multi_early_return(a, b1, Int32(1), Int32(1))
    @test Array(b1) ≈ Array(a) .* 2.0f0

    b2 = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile blocks=4 multi_early_return(a, b2, Int32(0), Int32(1))
    @test all(Array(b2) .== 0.0f0)

    b3 = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile blocks=4 multi_early_return(a, b3, Int32(1), Int32(0))
    @test all(Array(b3) .== 0.0f0)
end

@testset "early return from a short-circuit condition" begin
    function short_circuit_return(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1},
                                  x::Float32, y::Float32)
        pid = ct.bid(1)
        if x > 0f0 || y > 0f0
        else
            return nothing
        end
        ct.store(b, pid, ct.load(a, pid, (16,)))
        return nothing
    end

    a = CUDA.rand(Float32, 64)
    for (x, y, taken) in ((1f0, -1f0, false), (-1f0, 1f0, false), (-1f0, -1f0, true))
        b = CUDA.zeros(Float32, 64)
        @cuda backend=cuTile blocks=4 short_circuit_return(a, b, x, y)
        @test Array(b) == (taken ? zeros(Float32, 64) : Array(a))
    end
end

end

@testset "branch yielding a tuple" begin
    # A tuple used whole stays one value in Julia's IR; the branch yields its
    # elements.
    function tuple_branch_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, n::Int32)
        pid = ct.bid(1)
        t = ct.load(a, pid, (16,))
        p = n > Int32(0) ? ((t .+ 1f0, t), n) : ((t .* 2f0, t), Int32(3))
        Base.donotdelete(p)
        (x, y), m = p
        ct.store(b, pid, x .* y .+ Float32(m))
        return
    end

    a = CUDA.rand(Float32, 64)
    a_cpu = Array(a)
    for n in (Int32(2), Int32(0))
        b = CUDA.zeros(Float32, 64)
        @cuda backend=cuTile blocks=4 tuple_branch_kernel(a, b, n)
        (x, y), m = n > 0 ? ((a_cpu .+ 1f0, a_cpu), n) : ((a_cpu .* 2f0, a_cpu), Int32(3))
        @test Array(b) ≈ x .* y .+ Float32(m)
    end
end

@testset "loop carrying a tuple" begin
    # A loop-carried tuple that starts from a tuple argument stays one value in
    # Julia's IR; the loop carries its elements.
    function fib(p, n)
        for _ in Int32(1):n
            p = (p[2], p[1] + p[2])
        end
        return p
    end
    function grow(p, x)
        while p[1][1] < x
            p = ((p[1][1] + p[2], p[1][2] * 2f0), p[2] + 1f0)
        end
        return p
    end
    function capped(p, n)
        for i in Int32(1):n
            p = (p[2], p[1] + Float32(i))
            p[1] > 10f0 && break
        end
        return p
    end
    # The inner loop's tuple becomes an element of the outer loop's.
    function nested(p, q, n)
        for i in Int32(1):n
            for _ in Int32(1):i
                p = (p[2], p[1] * 0.5f0 + 1f0)
            end
            q = (p, q[2] + 1f0)
        end
        return q
    end
    function tuple_loop_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,2},
                               n::Int32, p::Tuple{Float32,Float32},
                               q::Tuple{Tuple{Float32,Float32},Float32})
        pid = ct.bid(1)
        t = ct.load(a, pid, (16,))
        f = fib(p, n)
        ct.store(b, (pid, 1), reshape(t .* f[1] .+ f[2], (16, 1)))
        g = grow(q, Float32(n))
        Base.donotdelete(g)
        ct.store(b, (pid, 2), reshape(t .+ g[1][1] .+ g[1][2] .+ g[2], (16, 1)))
        c = capped(p, n)
        ct.store(b, (pid, 3), reshape(t .+ c[1] * c[2], (16, 1)))
        d = nested(p, q, n)
        Base.donotdelete(d)
        ct.store(b, (pid, 4), reshape(t .+ (d[1][1] + d[1][2] * d[2]), (16, 1)))
        return
    end

    a = CUDA.rand(Float32, 64)
    a_cpu = Array(a)
    p, q = (1f0, 2f0), ((0.5f0, 1f0), 1f0)
    for n in Int32.((0, 1, 5, 20))
        b = CUDA.zeros(Float32, 64, 4)
        @cuda backend=cuTile blocks=4 tuple_loop_kernel(a, b, n, p, q)
        f, g, c, d = fib(p, n), grow(q, Float32(n)), capped(p, n), nested(p, q, n)
        @test Array(b)[:, 1] ≈ a_cpu .* f[1] .+ f[2]
        @test Array(b)[:, 2] ≈ a_cpu .+ g[1][1] .+ g[1][2] .+ g[2]
        @test Array(b)[:, 3] ≈ a_cpu .+ c[1] * c[2]
        @test Array(b)[:, 4] ≈ a_cpu .+ (d[1][1] + d[1][2] * d[2])
    end
end

@testset "scalar indexing as loop bound" begin
    function scalar_index_loop_kernel(data::ct.TileArray{Float32,1},
                                      lengths::ct.TileArray{Int32,1},
                                      out::ct.TileArray{Float32,1})
        bid = ct.bid(1)
        len = lengths[bid]
        acc = zeros(Float32, (16,))
        for j in Int32(1):len
            tile = ct.load(data, j, (16,))
            acc = acc .+ tile
        end
        ct.store(out, bid, acc)
        return
    end

    # 3 blocks, each sums a different number of tiles
    n_tiles = Int32[2, 3, 1]
    data = CUDA.rand(Float32, 48)  # 3 tiles of 16
    lengths = CuArray(n_tiles)
    out = CUDA.zeros(Float32, 48)

    @cuda backend=cuTile blocks=3 scalar_index_loop_kernel(data, lengths, out)

    data_cpu = Array(data)
    out_cpu = Array(out)
    for bid in 1:3
        expected = zeros(Float32, 16)
        for j in 1:n_tiles[bid]
            expected .+= data_cpu[(j-1)*16+1 : j*16]
        end
        @test out_cpu[(bid-1)*16+1 : bid*16] ≈ expected
    end
end

@testset "for loop accumulation" begin
    function for_loop_acc_kernel(data::ct.TileArray{Float32,1},
                                 out::ct.TileArray{Float32,1},
                                 n_iters::Int32)
        pid = ct.bid(1)
        acc = zeros(Float32, (16,))
        for i in Int32(1):n_iters
            acc = acc .+ ct.load(data, i, (16,))
        end
        ct.store(out, pid, acc)
        return
    end

    n_iters = Int32(4)
    data = CUDA.rand(Float32, 64)   # 4 tiles of 16
    out = CUDA.zeros(Float32, 16)

    @cuda backend=cuTile for_loop_acc_kernel(data, out, n_iters)

    data_cpu = Array(data)
    expected = sum(reshape(data_cpu, 16, 4); dims=2)[:, 1]
    @test Array(out) ≈ expected
end

@testset "for loop with constant bound" begin
    function for_loop_const_kernel(data::ct.TileArray{Float32,1},
                                   out::ct.TileArray{Float32,1},
                                   N::Int)
        pid = ct.bid(1)
        acc = zeros(Float32, (16,))
        for i in Int32(1):Int32(N[])
            acc = acc .+ ct.load(data, i, (16,))
        end
        ct.store(out, pid, acc)
        return
    end

    data = CUDA.rand(Float32, 48)   # 3 tiles of 16
    out = CUDA.zeros(Float32, 16)

    @cuda backend=cuTile for_loop_const_kernel(data, out, ct.Constant(3))

    data_cpu = Array(data)
    expected = sum(reshape(data_cpu, 16, 3); dims=2)[:, 1]
    @test Array(out) ≈ expected
end

@testset "for loop with step (StepRange)" begin
    function for_loop_step_kernel(data::ct.TileArray{Float32,1},
                                   out::ct.TileArray{Float32,1},
                                   n_iters::Int32)
        pid = ct.bid(1)
        acc = zeros(Float32, (16,))
        for i in Int32(1):Int32(2):n_iters
            acc = acc .+ ct.load(data, i, (16,))
        end
        ct.store(out, pid, acc)
        return
    end

    # 5 tiles of 16; step=2 selects tiles 1, 3, 5
    data = CUDA.rand(Float32, 80)
    out = CUDA.zeros(Float32, 16)
    @cuda backend=cuTile for_loop_step_kernel(data, out, Int32(5))

    data_cpu = Array(data)
    expected = data_cpu[1:16] .+ data_cpu[33:48] .+ data_cpu[65:80]
    @test Array(out) ≈ expected
end

@testset "for loop with decrement (StepRange)" begin
    function for_loop_decr_kernel(data::ct.TileArray{Float32,1},
                                   out::ct.TileArray{Float32,1},
                                   n_iters::Int32)
        pid = ct.bid(1)
        acc = zeros(Float32, (16,))
        for i in n_iters:Int32(-1):Int32(1)
            acc = acc .+ ct.load(data, i, (16,))
        end
        ct.store(out, pid, acc)
        return
    end

    # 3 tiles; decrement from 3 to 1 should sum all tiles
    data = CUDA.rand(Float32, 48)
    out = CUDA.zeros(Float32, 16)
    @cuda backend=cuTile for_loop_decr_kernel(data, out, Int32(3))

    data_cpu = Array(data)
    expected = sum(reshape(data_cpu, 16, 3); dims=2)[:, 1]
    @test Array(out) ≈ expected
end

@testset "for loop over an empty or singleton range" begin
    # The loop isn't guarded by the range's emptiness check, so its bounds
    # alone must prevent it from running.
    function range_kernel(data::ct.TileArray{Float32,1}, out::ct.TileArray{Float32,1},
                          hits::ct.TileArray{Float32,1}, start::Integer, stop::Integer)
        acc = zeros(Float32, (16,))
        for i in start:stop
            acc = acc .+ ct.load(data, i, (16,))
            ct.store(hits, i, ones(Float32, (16,)))
        end
        ct.store(out, 1, acc)
        return
    end
    function step_range_kernel(data::ct.TileArray{Float32,1}, out::ct.TileArray{Float32,1},
                               hits::ct.TileArray{Float32,1}, start::Integer, stop::Integer)
        acc = zeros(Float32, (16,))
        for i in start:oftype(start, 2):stop
            acc = acc .+ ct.load(data, i, (16,))
            ct.store(hits, i, ones(Float32, (16,)))
        end
        ct.store(out, 1, acc)
        return
    end
    # The inner range starts at the outer loop's index, and `last` escapes the
    # loop with a value other than the loop's first index.
    function nested_range_kernel(data::ct.TileArray{Float32,1}, out::ct.TileArray{Float32,1},
                                 hits::ct.TileArray{Float32,1}, start::Integer, stop::Integer)
        acc = zeros(Float32, (16,))
        last = zero(start)
        for i in start:stop, j in i:stop
            acc = acc .+ ct.load(data, j, (16,))
            last = j
        end
        ct.store(out, 1, acc)
        ct.store(hits, 1, fill(Float32(last), (16,)))
        return
    end

    data = CUDA.rand(Float32, 64)   # 4 tiles of 16
    data_cpu = reshape(Array(data), 16, 4)
    for T in (Int32, Int64), (start, stop) in ((1, 0), (1, -3), (3, 2), (1, 1), (2, 4))
        for (kernel, step) in ((range_kernel, 1), (step_range_kernel, 2))
            out = CUDA.fill(42f0, 16)
            hits = CUDA.zeros(Float32, 64)
            @cuda backend=cuTile kernel(data, out, hits, T(start), T(stop))
            range = start:step:stop
            @test Array(out) ≈ vec(sum(data_cpu[:, range]; dims=2))
            @test reshape(Array(hits), 16, 4) == [Float32(j in range) for i in 1:16, j in 1:4]
        end

        out = CUDA.fill(42f0, 16)
        hits = CUDA.zeros(Float32, 64)
        @cuda backend=cuTile nested_range_kernel(data, out, hits, T(start), T(stop))
        js = [j for i in start:stop for j in i:stop]
        @test Array(out) ≈ vec(sum(data_cpu[:, js]; dims=2))
        @test all(==(isempty(js) ? 0 : last(js)), Array(hits)[1:16])
    end
end

@testset "for loop store each iteration" begin
    function for_loop_store_kernel(inp::ct.TileArray{Float32,1},
                                   out::ct.TileArray{Float32,1},
                                   n_iters::Int32)
        pid = ct.bid(1)
        acc = zeros(Float32, (16,))
        for i in Int32(1):n_iters
            acc = acc .+ ct.load(inp, i, (16,))
        end
        ct.store(out, pid, acc)
        return
    end

    n_iters = Int32(2)
    inp = CUDA.ones(Float32, 32)    # 2 tiles of 16, all ones
    out = CUDA.zeros(Float32, 16)

    @cuda backend=cuTile for_loop_store_kernel(inp, out, n_iters)

    @test all(Array(out) .≈ 2.0f0)
end

@testset "for loop whose body only overwrites a variable" begin
    # The overwritten `s + pid` is dead, which leaves the loop with nothing to
    # do; removing it must not leave behind a use of its bounds.
    function overwrite_kernel(out::ct.TileArray{Int32,1}, n::Int32)
        pid = ct.bid(1)
        s = Int32(0)
        for i in Int32(1):n
            s = s + pid
            s = pid
        end
        out[pid] = s + pid
        return
    end

    for n in Int32.((0, 3))
        out = CUDA.zeros(Int32, 4)
        @cuda backend=cuTile blocks=4 overwrite_kernel(out, n)
        @test Array(out) == (n > 0 ? 2 : 1) .* (1:4)
    end
end

@testset "tuple argument consumed by two loops" begin
    # Two sweeps over the same array passed inside a tuple; the second loop
    # used to reference an AssumeOp emitted inside the first loop's body.
    function center_columns(arrays, blocks::Int32)
        column = ct.bid(1)
        total = zeros(Float32, (16, 1))
        for block in Int32(1):blocks
            total = total .+ ct.load(arrays[2], (block, column), (16, 1))
        end
        mean = sum(total) / Float32(16 * blocks)
        for block in Int32(1):blocks
            values = ct.load(arrays[2], (block, column), (16, 1))
            ct.store(arrays[1], (block, column), values .- mean)
        end
        return
    end

    input = CUDA.rand(Float32, 64, 8)
    output = CUDA.zeros(Float32, 64, 8)
    @cuda backend=cuTile blocks=8 center_columns((output, input), Int32(4))
    host = Array(input)
    @test Array(output) ≈ host .- sum(host; dims = 1) ./ 64
end

@testset "view consumed by two loops" begin
    # The view's offset pointer is not a kernel argument, so it is wrapped by
    # its first consumer, inside the first loop's region. The second loop must
    # emit its own wrap rather than reference that one.
    function shift_add(a, b, n::Int32)
        sub = @view a[Int32(17):Int32(1040)]
        total = zeros(Float32, (16,))
        for i in Int32(1):n
            total = total .+ ct.load(sub, i, (16,))
        end
        for i in Int32(1):n
            ct.store(b, i, ct.load(sub, i, (16,)) .+ total)
        end
        return
    end

    a = CUDA.rand(Float32, 2048)
    b = CUDA.zeros(Float32, 64)
    @cuda backend=cuTile blocks=1 shift_add(a, b, Int32(4))
    host = Array(a)
    sums = vec(sum(reshape(host[17:80], 16, 4); dims = 2))
    @test Array(b) ≈ host[17:80] .+ repeat(sums, 4)
end
