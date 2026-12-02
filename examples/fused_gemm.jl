# Fused GEMM epilogue example: C = act.(A * B .+ bias') in a single kernel
#
# cuTile Python has no matching sample. TileGym's fused linear + GLU kernel selects its
# activation with an integer constant; here the activation is an ordinary Julia function.
#
# SPDX-License-Identifier: Apache-2.0

using CUDA, NVTX
using CUDA.CUBLAS: CUBLAS
using cuTile: cuTile
import cuTile as ct

# Activations for any floating-point type. `gelu` is the tanh approximation.
# Any other scalar function that compiles for the device can be passed instead,
# including a closure over a number, such as `x -> scale * gelu(x)`.
gelu(x::T) where {T} = x / 2 * (1 + tanh(T(√(2/π)) * (x + T(0.044715) * x^3)))
silu(x) = x / (1 + exp(-x))

# C = act.(A * B .+ bias'), with A (M, K), B (K, N) and bias of length N. A and B
# share one element type, Float16 or BFloat16. The product accumulates in Float32,
# the epilogue runs on that accumulator, and the result is rounded to C's element
# type once, when it is stored.
function fused_gemm_kernel(C::ct.TileArray{T}, A, B, bias, act,
                           tm::Int, tn::Int, tk::Int) where {T}
    i, j = ct.bid(1), ct.bid(2)

    As = ct.eachtile(A, (tm, tk); padding_mode=ct.PaddingMode.Zero)
    Bs = ct.eachtile(B, (tk, tn); padding_mode=ct.PaddingMode.Zero)
    acc = zeros(Float32, tm, tn)
    for k in 1:size(As, 2)
        acc = muladd(As[i, k], Bs[k, j], acc)
    end

    b = ct.eachtile(bias, (tn,))[j]
    ct.eachtile(C, (tm, tn))[i, j] = T.(act.(acc .+ transpose(b)))
    return
end

#=============================================================================
 Host-side wrapper
=============================================================================#

# C = act.(A * B .+ bias') with the given tile sizes and `occupancy` compiler hint (see
# the Performance chapter of the manual).
function fused_gemm!(C, A, B, bias, act, tm, tn, tk; occupancy::Int=2)
    M, N = size(C)
    # Unlike matmul.jl, no block swizzle: on an RTX 5080 it gains under 2% here.
    @cuda backend=cuTile blocks=(cld(M, tm), cld(N, tn)) occupancy=occupancy fused_gemm_kernel(
        C, A, B, bias, act, ct.Constant(tm), ct.Constant(tn), ct.Constant(tk))
    return C
end

# The same with the tile sizes and occupancy that tuning found for this GPU, or else
# the first of each. Two CTAs per SM is about 12% faster than the compiler's default on
# an RTX 5080 (sm_120) at the benchmark shape. With `search=true`, a launch without a
# tuning record first tries every combination and records the fastest.
function fused_gemm!(C, A, B, bias, act; search::Bool=false)
    M, N = size(C)
    K = size(A, 2)
    ct.@tuned(search=search, shipped=joinpath(@__DIR__, "tuning"),
              key=nextpow.(2, (M, N, K)),
              tm=(128, 64, 256), tn=(128, 64, 256), tk=(64, 32, 16),
              occupancy=(2, 1, 4)) do (; tm, tn, tk, occupancy)
        fused_gemm!(C, A, B, bias, act, tm, tn, tk; occupancy)
    end
end

#=============================================================================
 Example harness
=============================================================================#

# The benchmark shape is the up-projection of a GPT-2-small/BERT-base-sized MLP
# (hidden size 768 → 3072) over 16384 tokens: K is short, so the epilogue's
# memory traffic is a large fraction of the work, and fusing it pays. SiLU is
# the default because cuBLASLt can fuse bias + GELU itself, but not SiLU.
function prepare(; benchmark::Bool=false,
                  M::Int=benchmark ? 16384 : 256,
                  N::Int=benchmark ? 3072 : 256,
                  K::Int=benchmark ? 768 : 256,
                  T::DataType=Float16, S::DataType=T,
                  act=benchmark ? silu : gelu)
    return (;
        A = CuArray{S}(cuRAND.randn(Float32, M, K) ./ 4),
        B = CuArray{S}(cuRAND.randn(Float32, K, N) ./ 4),
        bias = CuArray{T}(cuRAND.randn(Float32, N)),
        C = CuArray{T}(undef, M, N),
        act, M, N, K
    )
end

function run(data; search::Bool=false, nruns::Int=1, warmup::Int=0)
    (; A, B, bias, C, act) = data

    # the first call compiles, and searches if asked to
    fused_gemm!(C, A, B, bias, act; search)
    CUDA.@sync for _ in 1:warmup
        fused_gemm!(C, A, B, bias, act; search)
    end

    times = Float64[]
    NVTX.@range "cuTile" begin
        for i in 1:nruns
            NVTX.@range "run $i" begin
                t = CUDA.@elapsed fused_gemm!(C, A, B, bias, act; search)
                push!(times, t * 1000)  # ms
            end
        end
    end

    return (; C, times)
end

function verify(data, result)
    (; A, B, bias, act) = data
    expected = act.(Float32.(Array(A)) * Float32.(Array(B)) .+ Float32.(Array(bias))')
    actual = Float32.(Array(result.C))
    # within the output's rounding, plus a floor for the summation order
    rtol, atol = 2 * eps(eltype(result.C)), 1f-4
    @assert all(isapprox.(actual, expected; rtol, atol)) "max diff: $(maximum(abs.(actual - expected)))"
end

function metric(data)
    return 2 * data.M * data.N * data.K, "TFLOPS"
end

#=============================================================================
 Reference implementations for benchmarking
=============================================================================#

# Without fusion: a cuBLAS GEMM with Float32 accumulation that writes C in its
# own element type, then one broadcast kernel that reads it back, applies the
# epilogue and writes it again. Unlike the fused kernel, this rounds the product
# before adding the bias; a Float32 intermediate is slower still. (cuBLASLt can
# fuse bias + ReLU or GELU itself, but not an arbitrary function.)
function run_others(data; nruns::Int=1, warmup::Int=0)
    (; A, B, bias, act) = data
    T = eltype(data.C)
    H = similar(data.C)
    function unfused()
        CUBLAS.gemm!('N', 'N', 1f0, A, B, 0f0, H; compute_type=Float32)
        H .= T.(act.(Float32.(H) .+ Float32.(transpose(bias))))
    end

    CUDA.@sync for _ in 1:warmup
        unfused()
    end
    times = Float64[]
    NVTX.@range "cuBLAS + broadcast" begin
        for i in 1:nruns
            NVTX.@range "run $i" begin
                t = CUDA.@elapsed unfused()
                push!(times, t * 1000)
            end
        end
    end

    return Dict("cuBLAS + broadcast" => times)
end

#=============================================================================
 Main
=============================================================================#

function test_fused_gemm(M, N, K, tiles=nothing; T=Float16, S=T, act=gelu, name=nothing)
    name = something(name, "act.(A * B .+ bias'), ($M x $K) @ ($K x $N), $S → $T, act=$act, " *
                           (tiles === nothing ? "tuned tiles" : "tiles=$(join(tiles, " x "))"))
    println("--- $name ---")
    data = prepare(; M, N, K, T, S, act)
    result = if tiles === nothing
        run(data)
    else
        (; C=fused_gemm!(data.C, data.A, data.B, data.bias, data.act, tiles...))
    end
    verify(data, result)
    println("  passed")
end

function main()
    println("--- cuTile Fused GEMM Examples ---\n")

    test_fused_gemm(256, 256, 256)
    test_fused_gemm(256, 256, 256, (64, 64, 64))
    test_fused_gemm(256, 256, 256, (64, 64, 64); act=silu)
    test_fused_gemm(300, 200, 100, (64, 64, 32); act=x -> max(x, zero(x)), name="ReLU as a closure, ragged sizes")
    test_fused_gemm(512, 256, 384, (128, 128, 64); S=ct.BFloat16, T=ct.BFloat16)
    test_fused_gemm(256, 512, 256, (64, 128, 64); T=Float32, S=Float16, act=tanh)

    println("\n--- All fused GEMM examples completed ---")
end

if !isinteractive() && abspath(PROGRAM_FILE) == @__FILE__
    main()
end
