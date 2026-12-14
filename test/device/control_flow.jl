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

@testset "for loop at the top of its type's range" begin
    # A Tile IR `for` excludes its bound and increments with wrap-around, so `b + 1` as
    # the bound of `a:b` ran zero times at `b == typemax`, and a stepped range whose last
    # element is within a step of `typemax` ran on from `typemin`. Each kernel stores its
    # trip count and a hash of the induction values carried through the loop.
    function hash_kernel(out::ct.TileArray{Int32,1}, r)
        n = Int32(0)
        h = Int32(0)
        for i in r
            n += Int32(1)
            h = h * Int32(3) + ((i - first(r)) % Int32) + Int32(1)
        end
        ct.store(out, 1, fill(n, (16,)))
        ct.store(out, 2, fill(h, (16,)))
        return
    end
    unit_kernel(out, a, b) = hash_kernel(out, a:b)
    step3_kernel(out, a, b) = hash_kernel(out, a:oftype(a, 3):b)
    from1_kernel(out, b) = hash_kernel(out, one(b):b)
    function while_kernel(out::ct.TileArray{Int32,1}, a::UInt32)
        n = Int32(0)
        i = a
        while i < 0x80000002
            n += Int32(1)
            i += 0x00000001
        end
        ct.store(out, 1, fill(n, (16,)))
        return
    end
    function cpu_hash(r)
        n = h = Int32(0)
        for i in r
            n += Int32(1)
            h = h * Int32(3) + ((i - first(r)) % Int32) + Int32(1)
        end
        return n, h
    end
    for (kernel, args, r) in
            ((unit_kernel, (Int32(5), Int32(4)), Int32(5):Int32(4)),                         # empty
             (unit_kernel, (typemax(Int32), typemax(Int32)), typemax(Int32):typemax(Int32)), # singleton
             (unit_kernel, (Int32(2147483645), typemax(Int32)), Int32(2147483645):typemax(Int32)),
             (unit_kernel, (typemax(Int64) - 2, typemax(Int64)), typemax(Int64)-2:typemax(Int64)),
             (unit_kernel, (typemin(Int64), typemin(Int64) + 2), typemin(Int64):typemin(Int64)+2),
             (unit_kernel, (0x7ffffffe, 0x80000001), 0x7ffffffe:0x80000001),                # sign crossing
             (unit_kernel, (typemax(UInt64) - 1, typemax(UInt64)), typemax(UInt64)-1:typemax(UInt64)),
             (step3_kernel, (Int16(32760), Int16(32766)), Int16(32760):Int16(3):Int16(32766)),
             (step3_kernel, (Int16(32759), Int16(32765)), Int16(32759):Int16(3):Int16(32765)),
             (step3_kernel, (Int32(2147483641), typemax(Int32)), Int32(2147483641):Int32(3):typemax(Int32)),
             (step3_kernel, (typemax(Int64) - 6, typemax(Int64)), typemax(Int64)-6:3:typemax(Int64)),
             (from1_kernel, (Int32(0),), Int32(1):Int32(0)),
             (from1_kernel, (Int32(4),), Int32(1):Int32(4)),
             (from1_kernel, (Int64(5),), 1:5))
        out = CUDA.zeros(Int32, 32)
        @cuda backend=cuTile kernel(out, args...)
        n, h = cpu_hash(r)
        @test Array(out)[[1, 17]] == [n, h]
    end
    out = CUDA.zeros(Int32, 16)
    @cuda backend=cuTile while_kernel(out, 0x7ffffffe)
    @test Array(out)[1] == 4
end

@testset "while loop with an inclusive bound" begin
    # `while k <= n` stays a general loop: at `n == typemax` the source never ends, which
    # a counted loop would. What it computes, at the boundaries where it ends (the
    # kernels of codegen/operations.jl and codegen/integration.jl).
    function guard_store_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, n::Int32)
        acc = zeros(Float32, (16,))
        if n >= Int32(1)
            ct.store(b, 2, acc)
            k = Int32(1)
            while k <= n
                acc = acc + ct.load(a, k, (16,))
                k += Int32(1)
            end
        end
        ct.store(b, 1, acc)
        return
    end
    function guard_else_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, n::Int32)
        acc = zeros(Float32, (16,))
        other = ct.load(a, 1, (16,))
        if n >= Int32(1)
            k = Int32(1)
            while k <= n
                acc = acc + ct.load(a, k, (16,))
                k += Int32(1)
            end
        else
            acc = other
        end
        ct.store(b, 1, acc)
        return
    end
    # loop-invariant code, some of it unsafe to speculate; `m = 3` keeps every load in
    # bounds for `n <= 1`
    function invariant_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, n::Int32, m::Int32)
        k = Int32(1)
        while k <= n
            r = m ÷ Int32(3)
            c = ct.load(a, m, (16,))
            q = m ÷ n
            s = rem(m, n)
            t = m ÷ Int32(-1)
            g = ct.gather(a, ct.arange(16) .+ m; check_bounds=false)
            u = ct.load(a, m, (16,); check_bounds=false)
            ct.store(b, k, ct.load(a, q + r + s + t, (16,)) .+ c .+ g .+ u)
            k += Int32(1)
        end
        return
    end

    data = CUDA.rand(Float32, 64)   # 4 tiles of 16
    data_cpu = Array(data)
    tiles = reshape(data_cpu, 16, 4)
    for n in Int32[typemin(Int32), -1, 0, 1, 2, 4]
        out = CUDA.fill(42f0, 32)
        @cuda backend=cuTile guard_store_kernel(data, out, n)
        out_cpu = reshape(Array(out), 16, 2)
        @test out_cpu[:, 1] ≈ vec(sum(tiles[:, 1:n]; dims=2))
        @test out_cpu[:, 2] == fill(n >= 1 ? 0f0 : 42f0, 16)

        out = CUDA.fill(42f0, 16)
        @cuda backend=cuTile guard_else_kernel(data, out, n)
        @test Array(out) ≈ (n >= 1 ? vec(sum(tiles[:, 1:n]; dims=2)) : tiles[:, 1])
    end
    for n in Int32[typemin(Int32), -1, 0, 1]
        out = CUDA.fill(42f0, 16)
        @cuda backend=cuTile invariant_kernel(data, out, n, Int32(3))
        @test Array(out) ≈ (n == 1 ? tiles[:, 1] .+ 2 .* tiles[:, 3] .+ data_cpu[4:19] : fill(42f0, 16))
    end
end

@testset "for loop whose index escapes" begin
    # The loop is a counted one with an empty body: what is left is its last index, or
    # the initial value for an empty range.
    function escape_kernel(b::ct.TileArray{Int32,1}, n::Int32)
        last = Int32(0)
        for k in Int32(1):n
            last = k
        end
        ct.store(b, 1, fill(last, (16,)))
        return
    end
    for n in Int32[typemin(Int32), -1, 0, 1, 3, typemax(Int32)]
        out = CUDA.zeros(Int32, 16)
        @cuda backend=cuTile escape_kernel(out, n)
        @test Array(out) == fill(max(n, Int32(0)), 16)
    end
end

@testset "last element of a StepRange" begin
    # the `steprange_last` overlay, for an unsigned range whose remainder has its top
    # bit set, and for empty and signed ranges
    function range_last_kernel(out::ct.TileArray{T,1}, start::T, step::T, stop::T) where {T}
        ct.store(out, 1, fill(last(start:step:stop), (16,)))
        return
    end
    for (a, s, b) in ((0x00000001, 0x90000000, 0x80000001), (0x00000001, 0x00000003, 0x0000000b),
                      (0x00000005, 0x00000002, 0x00000001), (Int32(-7), Int32(3), Int32(4)),
                      (Int32(4), Int32(-3), Int32(-7)), (Int32(2), Int32(5), Int32(1)))
        out = CUDA.zeros(typeof(a), 16)
        @cuda backend=cuTile range_last_kernel(out, a, s, b)
        @test Array(out) == fill(last(a:s:b), 16)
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

@testset "values of a loop's last iteration read after it" begin
    # Julia passes on what the last iteration computed without a value for the
    # loop to start from: the loop is entered with an undefined carry.
    function last_values_kernel(out::ct.TileArray{Int32,1})
        pid = ct.bid(1)
        y = z = pid
        for k in Int32(1):Int32(3)
            y = pid * k
            z = y + k
        end
        out[pid] = y + z
        return
    end
    function last_value_kernel(out::ct.TileArray{Int32,1}, n::Int32)
        pid = ct.bid(1)
        y = Int32(-1)
        for k in Int32(1):n
            y = pid * k
        end
        out[pid] = y
        return
    end

    out = CUDA.zeros(Int32, 4)
    @cuda backend=cuTile blocks=4 last_values_kernel(out)
    @test Array(out) == [6p + 3 for p in 1:4]
    for n in Int32.((0, 3))
        out = CUDA.zeros(Int32, 4)
        @cuda backend=cuTile blocks=4 last_value_kernel(out, n)
        @test Array(out) == (n > 0 ? 3 .* (1:4) : fill(-1, 4))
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

@testset "RNG state through both halves of a while loop" begin
    # Two streams advance in the loop's test (an `scf.while`'s before region) and in its
    # body (the after region); `j`, computed in the test, makes it a `core.loop`
    # instead. Both counters and the carried value reach the stores.
    function rng_while(a::ct.TileArray{UInt32,1}, b::ct.TileArray{UInt32,1},
                       c::ct.TileArray{Int32,1}, n::Int32)
        pid = ct.bid(1)
        i = Int32(0)
        acc = Int32(0)
        while (ct.Intrinsics.rng_advance(0, 1); ct.Intrinsics.rng_advance(1, 100); i < n)
            ct.Intrinsics.rng_advance(0, 10)
            acc += i + i
            i += Int32(1)
        end
        ct.store(a, pid, ct.Intrinsics.rng_counter(0))
        ct.store(b, pid, ct.Intrinsics.rng_counter(1))
        ct.store(c, pid, acc)
        return nothing
    end
    function rng_loop(a::ct.TileArray{UInt32,1}, b::ct.TileArray{UInt32,1},
                      c::ct.TileArray{Int32,1}, n::Int32)
        pid = ct.bid(1)
        i = Int32(0)
        acc = Int32(0)
        while (ct.Intrinsics.rng_advance(0, 1); ct.Intrinsics.rng_advance(1, 100); j = i + i; i < n)
            ct.Intrinsics.rng_advance(0, 10)
            acc += j
            i += Int32(1)
        end
        ct.store(a, pid, ct.Intrinsics.rng_counter(0))
        ct.store(b, pid, ct.Intrinsics.rng_counter(1))
        ct.store(c, pid, acc)
        return nothing
    end

    # (the shapes the comment above says)
    TA(T) = ct.TileArray{T, 1, Int32, ct.ArraySpec{1}(16, true)}
    for (kernel, k) in ((rng_while, ct.R.k"scf.while"), (rng_loop, ct.R.k"core.loop"))
        ir = first(only(ct.code_structured(kernel, Tuple{TA(UInt32), TA(UInt32), TA(Int32), Int32};
                                           optimize = false)))
        kinds = ct.R.Kind[]
        ct.R.walk(op -> push!(kinds, ct.R.kind(ir, op)), ir)
        @test k in kinds
    end

    for kernel in (rng_while, rng_loop), n in Int32[0, 1, 5]
        a = CUDA.zeros(UInt32, 1)
        b = CUDA.zeros(UInt32, 1)
        c = CUDA.zeros(Int32, 1)
        @cuda backend=cuTile blocks=1 kernel(a, b, c, n)
        @test Array(a) == [UInt32(11n + 1)]
        @test Array(b) == [UInt32(100(n + 1))]
        @test Array(c) == [n * (n - 1)]
    end

    # and through a counted loop
    function rng_for(a::ct.TileArray{UInt32,1}, b::ct.TileArray{UInt32,1},
                     c::ct.TileArray{Int32,1}, n::Int32)
        pid = ct.bid(1)
        acc = Int32(0)
        for i in Int32(1):n
            ct.Intrinsics.rng_advance(0, 10)
            ct.Intrinsics.rng_advance(1, 100)
            acc += i + i
        end
        ct.store(a, pid, ct.Intrinsics.rng_counter(0))
        ct.store(b, pid, ct.Intrinsics.rng_counter(1))
        ct.store(c, pid, acc)
        return nothing
    end
    for n in Int32[0, 1, 5]
        a = CUDA.zeros(UInt32, 1)
        b = CUDA.zeros(UInt32, 1)
        c = CUDA.zeros(Int32, 1)
        @cuda backend=cuTile blocks=1 rng_for(a, b, c, n)
        @test Array(a) == [UInt32(10n)]
        @test Array(b) == [UInt32(100n)]
        @test Array(c) == [n * (n + 1)]
    end
end

@testset "memory order through loops run zero, one and several times" begin
    # Each loop reads `a` and writes it back incremented, and copies it to `b` where it
    # tests whether to go on: every load must see the store of the iteration before, so
    # the loop carries the tokens that order them, through both halves of a while loop.
    function tok_for(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1}, n::Int32)
        for i in Int32(1):n
            ct.store(b, Int32(1), ct.load(a, Int32(1), (16,)))
            ct.store(a, Int32(1), ct.load(a, Int32(1), (16,)) .+ Int32(1))
        end
        return nothing
    end
    function tok_while(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1}, n::Int32)
        i = Int32(0)
        while (ct.store(b, Int32(1), ct.load(a, Int32(1), (16,))); i < n)
            ct.store(a, Int32(1), ct.load(a, Int32(1), (16,)) .+ Int32(1))
            i += Int32(1)
        end
        return nothing
    end
    function tok_loop(a::ct.TileArray{Int32,1}, b::ct.TileArray{Int32,1}, n::Int32)
        i = Int32(0)
        while (ct.store(b, Int32(1), ct.load(a, Int32(1), (16,))); j = i + i; i < n)
            ct.store(a, Int32(1), ct.load(a, Int32(1), (16,)) .+ Int32(1))
            i += Int32(1) + j - j
        end
        return nothing
    end

    TA = ct.TileArray{Int32, 1, Int32, ct.ArraySpec{1}(16, true)}
    for (kernel, k) in ((tok_for, ct.R.k"scf.for"), (tok_while, ct.R.k"scf.while"),
                        (tok_loop, ct.R.k"core.loop"))
        ir = first(only(ct.code_structured(kernel, Tuple{TA, TA, Int32}; optimize = false)))
        kinds = ct.R.Kind[]
        ct.R.walk(op -> push!(kinds, ct.R.kind(ir, op)), ir)
        @test k in kinds
    end

    for n in Int32[0, 1, 5]
        for (kernel, b_after) in ((tok_for, n), (tok_while, n + 1), (tok_loop, n + 1))
            a = CUDA.ones(Int32, 16)
            b = CUDA.zeros(Int32, 16)
            @cuda backend=cuTile blocks=1 kernel(a, b, n)
            @test Array(a) == fill(n + 1, 16)
            @test Array(b) == fill(b_after, 16)
        end
    end
end
