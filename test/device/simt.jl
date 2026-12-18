# SIMT functions (`ct.simt`): Julia functions compiled by CUDA.jl, called on tiles.

if !(cuTile.is_simt_preview_version(ct.bytecode_version()) &&
     cuTile.is_simt_preview_version(ct.tileiras_version()))
    @info "Skipping SIMT function tests: they need Tile IR bytecode and tileiras 13.5"
else

# `f` applied to the tiles of `xs` at block `bid(1)`, stored in `y`.
function map_kernel(f, y, xs::Vararg{Any, N}) where {N}
    i = ct.bid(1)
    ct.store(y; index=i, tile=f(map(x -> ct.load(x; index=i, shape=(256,)), xs)...))
    return
end
simt_map(f, xs...) = (y = similar(first(xs)); ct.launch(map_kernel, cld(length(y), 256), f, y, xs...); Array(y))

softplus(x) = x > 20f0 ? x : log1p(exp(x))

# a loop with a data-dependent trip count: Newton's method for y + tanh(y)/2 = a
function prox(a)
    y = a
    for _ in 1:20
        step = (y + tanh(y) / 2 - a) / (1 + (1 - tanh(y)^2) / 2)
        y -= step
        abs(step) < 1f-6 && break
    end
    return y
end

@testset "functions" begin
    x = CUDA.randn(Float32, 1024)
    y = CUDA.rand(Float32, 1024)
    @test simt_map(ct.simt(softplus; returns=Float32), x) ≈ softplus.(Array(x))
    @test simt_map(ct.simt((a, b) -> sinpi(a) * exp(b) + atan(a, b); returns=Float32), x, y) ≈
          sinpi.(Array(x)) .* exp.(Array(y)) .+ atan.(Array(x), Array(y))
    r = simt_map(ct.simt(prox; returns=Float32), x)
    @test r .+ tanh.(r) ./ 2 ≈ Array(x) atol=1f-5
    xd = CuArray(randn(Float64, 1024))
    @test simt_map(ct.simt(exp; returns=Float64), xd) ≈ exp.(Array(xd))
    xi = CuArray(rand(Int32(-100):Int32(100), 1024))
    @test simt_map(ct.simt(x -> x ÷ Int32(7) + x % Int32(3); returns=Int32), xi) ==
          Array(xi) .÷ Int32(7) .+ Array(xi) .% Int32(3)
end

scaler(s, o) = x -> s * x + o

@testset "closures" begin
    x = CUDA.randn(Float32, 1024)
    hx = Array(x)
    first = ct.simt(scaler(2f0, 1f0); returns=Float32)
    @test simt_map(first, x) ≈ 2 .* hx .+ 1
    # other captured values are arguments of the same kernel
    second = ct.simt(scaler(-3f0, 0.5f0); returns=Float32)
    @test simt_map(second, x) ≈ -3 .* hx .+ 0.5f0
    kernel(g) = ct.cufunction(map_kernel, Tuple{map(Core.Typeof ∘ ct.cuTileconvert, (g, x, x))...})
    @test kernel(first).fun === kernel(second).fun

    # captures of several types, nested in structs and tuples, and a Bool
    nested = let p = (1f0, (Int32(2), true)), q = UInt8(3)
        x -> p[2][2] ? x * p[1] + Float32(p[2][1]) + Float32(q) : x
    end
    @test simt_map(ct.simt(nested; returns=Float32), x) ≈ hx .+ 5
end

# tuples, Bools and integers, from mapped and shared arguments, in 2 dimensions
function stats_kernel(a, flags, scaled, rounded, f, threshold)
    t = ct.load(a; index=(1, 1), shape=(64, 32))
    b, s, r = f(t, threshold)
    ct.store(flags; index=(1, 1), tile=b)
    ct.store(scaled; index=(1, 1), tile=s)
    ct.store(rounded; index=(1, 1), tile=r)
    return
end

function select_kernel(y, x, f)
    t = ct.load(x; index=1, shape=(1024,))
    ct.store(y; index=1, tile=f(t .> 0f0, t))
    return
end

# compare and exchange neighbours, as a sorting network does
function exchange_kernel(x, lt)
    p = reshape(ct.load(x; index=1, shape=(256,)), (2, 128))
    a, b = ct.extract(p, (1, 1), (1, 128)), ct.extract(p, (2, 1), (1, 128))
    swap = lt(b, a)
    lo, hi = ifelse.(swap, b, a), ifelse.(swap, a, b)
    ct.store(x; index=1, tile=reshape(cat(lo, hi; dims=1), (256,)))
    return
end

@testset "results" begin
    f = ct.simt((x, t) -> (x > t, x * t, unsafe_trunc(Int32, x)); returns=Tuple{Bool, Float32, Int32})
    a = CUDA.randn(Float32, 64, 32) .* 10
    flags, scaled, rounded = CUDA.zeros(Bool, 64, 32), CUDA.zeros(Float32, 64, 32), CUDA.zeros(Int32, 64, 32)
    ct.launch(stats_kernel, 1, a, flags, scaled, rounded, f, 0.5f0)
    ha = Array(a)
    @test Array(flags) == (ha .> 0.5f0)
    @test Array(scaled) == ha .* 0.5f0
    @test Array(rounded) == unsafe_trunc.(Int32, ha)

    # Bool arguments, with more elements than threads
    x = CuArray(Float32.(repeat([1, -1, 1, 1, -1, -1, -1, 1], 128)))
    select = ct.simt((m, v) -> m ? v : -100f0; returns=Float32)
    y = similar(x)
    ct.launch(select_kernel, 1, y, x, select)
    @test Array(y) == ifelse.(Array(x) .> 0, Array(x), -100f0)

    # a comparator
    x = CUDA.randn(Float32, 256)
    hx = reshape(Array(x), 2, 128)
    ct.launch(exchange_kernel, 1, x, ct.simt(isless; returns=Bool))
    @test reshape(Array(x), 2, 128) == vcat(min.(hx[1:1, :], hx[2:2, :]), max.(hx[1:1, :], hx[2:2, :]))
end

# callables that print alike
struct SIMTOp{T} end
(::SIMTOp{T})(x) where {T} = T isa Int8 ? x - 1f0 : x + 1f0
function two_ops(y, x, f, g)
    t = ct.load(x; index=1, shape=(256,))
    ct.store(y; index=1, tile=f(t) .* g(t))
    return
end

@testset "symbols" begin
    x = CUDA.randn(Float32, 256)
    y = similar(x)
    ct.launch(two_ops, 1, y, x, ct.simt(SIMTOp{1}(); returns=Float32),
              ct.simt(SIMTOp{Int8(1)}(); returns=Float32))
    @test Array(y) ≈ (Array(x) .+ 1) .* (Array(x) .- 1)
end

# a combiner of a reduction, keeping the value of the largest magnitude
function reduce_kernel(y, x, op)
    t = ct.load(x; index=1, shape=(256,))
    ct.store(y; index=1, tile=reduce((a, b) -> op(a, b), t; dims=1, init=0f0))
    return
end

@testset "reduction" begin
    op = ct.simt((a, b) -> abs(a) >= abs(b) ? a : b; returns=Float32)
    x = CUDA.randn(Float32, 256)
    y = CUDA.zeros(Float32, 1)
    ct.launch(reduce_kernel, 1, y, x, op)
    hx = Array(x)
    @test Array(y)[1] == hx[argmax(abs.(hx))]
end

simt_helper(x) = x + 1f0
simt_target(x) = simt_helper(x) * 2f0

function plain(y, x)
    ct.store(y; index=1, tile=ct.load(x; index=1, shape=(256,)) .* 3f0)
    return
end

@testset "redefinition" begin
    f = ct.simt(simt_target; returns=Float32)
    x = CUDA.ones(Float32, 256)
    @test simt_map(f, x) == fill(4f0, 256)
    kernel() = ct.cufunction(map_kernel, Tuple{map(Core.Typeof ∘ ct.cuTileconvert, (f, x, x))...})
    before = kernel()
    digest = ct.kernel_digest(before)
    @eval simt_helper(x) = x + 2f0
    @test simt_map(f, x) == fill(6f0, 256)
    # Tuning records identify the code a kernel launches.
    @test kernel().fun !== before.fun
    @test ct.kernel_digest(before) == digest
    @test ct.kernel_digest(kernel()) != digest
    @eval simt_helper(x::Float32) = x + 3f0
    @test simt_map(f, x) == fill(8f0, 256)
    @eval simt_target(x) = simt_helper(x) * 10f0
    @test simt_map(f, x) == fill(40f0, 256)

    # a kernel without SIMT functions, after one with them
    y = similar(x)
    ct.launch(plain, 1, y, x)
    @test Array(y) == fill(3f0, 256)
end

end
