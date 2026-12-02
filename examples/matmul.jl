# Matrix multiplication example - Julia port of cuTile Python's MatMul.py sample
#
# SPDX-License-Identifier: Apache-2.0

using CUDA, NVTX
using LinearAlgebra
using cuTile: cuTile
import cuTile as ct

# 2D swizzle for better L2 cache locality. Takes a 1-indexed bid and
# returns 1-indexed (bid_m, bid_n). Modular arithmetic is done on the
# 0-indexed bid internally; the conversion is contained in this helper.
function swizzle_2d(M, N, tm, tn, GROUP_SIZE_M, bid)
    num_bid_m = cld(M, Int32(tm))
    num_bid_n = cld(N, Int32(tn))
    num_bid_in_group = Int32(GROUP_SIZE_M) * num_bid_n
    bid0 = bid - Int32(1)
    group_id = fld(bid0, num_bid_in_group)
    first_bid_m = group_id * Int32(GROUP_SIZE_M)
    group_size_m = min(num_bid_m - first_bid_m, Int32(GROUP_SIZE_M))
    bid_m = first_bid_m + rem(bid0, group_size_m) + Int32(1)
    bid_n = fld(rem(bid0, num_bid_in_group), group_size_m) + Int32(1)
    return bid_m, bid_n
end

# Matrix multiplication kernel with K reduction loop and 2D swizzle
# C = A @ B where A is (M, K), B is (K, N), C is (M, N)
function matmul_kernel(A::ct.TileArray{T,2}, B::ct.TileArray{T,2}, C::ct.TileArray{T,2},
                       tm::Int, tn::Int, tk::Int) where {T}
    # On sm_120, targeting two CTAs per SM is faster with the default tile sizes of `matmul!`,
    # but slower with larger tiles (e.g. TF32 with tk=64).
    ct.@compiler_options num_ctas=ct.ByTarget(v"10.0" => 2) occupancy=ct.ByTarget(v"12.0" => 2)
    # Use 1D grid with swizzle for better cache locality
    bid = ct.bid(1)
    M = size(A, 1)
    N = size(B, 2)
    bid_m, bid_n = swizzle_2d(M, N, tm, tn, 8, bid)

    # Number of K tiles to iterate over
    num_k = ct.num_tiles(A, 2, (tm, tk))

    # Initialize accumulator with Float32 for precision
    acc = zeros(Float32, tm, tn)

    # K reduction loop - accumulate partial products
    for k in Int32(1):num_k
        # Load and convert to TF32 for tensor cores (Float32 only)
        # padding_mode=Zero ensures out-of-bounds reads return zero (for non-aligned dimensions)
        a = ct.load(A; index=(bid_m, k), shape=(tm, tk), padding_mode=ct.PaddingMode.Zero)
        b = ct.load(B; index=(k, bid_n), shape=(tk, tn), padding_mode=ct.PaddingMode.Zero)
        if T === Float32
            a = convert(ct.Tile{ct.TFloat32}, a)
            b = convert(ct.Tile{ct.TFloat32}, b)
        end
        acc = muladd(a, b, acc)
    end

    # Convert accumulator to output type and store
    ct.store(C; index=(bid_m, bid_n), tile=convert(ct.Tile{T}, acc))

    return nothing
end

#=============================================================================
 Host-side wrapper
=============================================================================#

# C = A * B with the given tile sizes. `hints` are compiler hints for the launch, such as
# `occupancy`, overriding the kernel's `@compiler_options`.
function matmul!(C, A, B, tm, tn, tk; hints...)
    M, N = size(C)
    @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) hints... matmul_kernel(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(tk))
    return C
end

# C = A * B with the tile sizes and hints that tuning found for this GPU (see the
# Performance chapter of the manual), or else the first of each: 128x128 output tiles
# that span 128 bytes along K (64 elements for 2-byte types, 32 for Float32 as TF32),
# and the kernel's own hints. With `search=true`, a launch without a tuning record
# first tries every combination and records the fastest.
function matmul!(C, A, B; search::Bool=false)
    M, N = size(C)
    K = size(A, 2)
    tk = eltype(A) === Float32 ? (32, 16, 64) : (64, 32, 16)
    ct.@tuned(search=search, shipped=joinpath(@__DIR__, "tuning"),
              key=nextpow.(2, (M, N, K)),
              tm=(128, 64, 256), tn=(128, 64, 256), tk=tk,
              hints=((;), (occupancy=1,), (occupancy=2,), (occupancy=4,))) do (; tm, tn, tk, hints)
        matmul!(C, A, B, tm, tn, tk; hints...)
    end
end

#=============================================================================
 Example harness
=============================================================================#

function prepare(; benchmark::Bool=false,
                  M::Int=benchmark ? 4096 : 256,
                  N::Int=benchmark ? 4096 : 256,
                  K::Int=benchmark ? 4096 : 256,
                  T::DataType=Float32)
    return (;
        A = cuRAND.rand(T, M, K),
        B = cuRAND.rand(T, K, N),
        C = CuArray{T}(undef, M, N),
        M, N, K
    )
end

function run(data; search::Bool=false, nruns::Int=1, warmup::Int=0)
    (; A, B, C) = data

    # the first call compiles, and searches if asked to
    matmul!(C, A, B; search)
    CUDA.@sync for _ in 1:warmup
        matmul!(C, A, B; search)
    end

    times = Float64[]
    NVTX.@range "cuTile" begin
        for i in 1:nruns
            NVTX.@range "run $i" begin
                t = CUDA.@elapsed matmul!(C, A, B; search)
                push!(times, t * 1000)  # ms
            end
        end
    end

    return (; C, times)
end

function verify(data, result)
    expected = Array(data.A) * Array(data.B)
    @assert isapprox(Array(result.C), expected; rtol=1e-2) "max diff: $(maximum(abs.(Array(result.C) - expected)))"
end

function metric(data)
    # 2*M*N*K FLOPs (multiply-add = 2 ops)
    return 2 * data.M * data.N * data.K, "TFLOPS"
end

#=============================================================================
 Reference implementations for benchmarking
=============================================================================#

function run_others(data; nruns::Int=1, warmup::Int=0)
    (; A, B) = data
    results = Dict{String, Vector{Float64}}()

    C_gpuarrays = similar(A, size(A, 1), size(B, 2))

    # GPUArrays (uses cuBLAS under the hood via LinearAlgebra.mul!).
    # The cuTile kernel downcasts Float32 inputs to TF32 for tensor cores,
    # so let cuBLAS do the same to keep the comparison fair.
    CUDA.math_mode!(CUDA.FAST_MATH; precision=:TensorFloat32)
    try
        CUDA.@sync for _ in 1:warmup
            mul!(C_gpuarrays, A, B)
        end
        times_gpuarrays = Float64[]
        NVTX.@range "cuBLAS" begin
            for i in 1:nruns
                NVTX.@range "run $i" begin
                    t = CUDA.@elapsed mul!(C_gpuarrays, A, B)
                    push!(times_gpuarrays, t * 1000)
                end
            end
        end
        results["cuBLAS"] = times_gpuarrays
    finally
        CUDA.math_mode!(CUDA.DEFAULT_MATH)
    end

    return results
end

#=============================================================================
 Main
=============================================================================#

function test_matmul(::Type{T}, M, N, K, tiles=nothing; name=nothing) where T
    name = something(name, "matmul ($M x $K) @ ($K x $N), $T, " *
                           (tiles === nothing ? "tuned tiles" : "tiles=$(join(tiles, " x "))"))
    println("--- $name ---")
    data = prepare(; M, N, K, T)
    result = if tiles === nothing
        run(data)
    else
        (; C=matmul!(data.C, data.A, data.B, tiles...))
    end
    verify(data, result)
    println("  passed")
end

function main()
    println("--- cuTile Matrix Multiplication Examples ---\n")

    test_matmul(Float32, 256, 256, 256)
    test_matmul(Float16, 256, 256, 256)
    test_matmul(Float32, 256, 256, 256, (32, 32, 32))
    test_matmul(Float32, 512, 512, 512, (64, 64, 64))
    test_matmul(Float32, 256, 512, 128, (32, 32, 32))
    test_matmul(Float32, 1024, 1024, 1024, (64, 64, 64))

    println("\n--- All matmul examples completed ---")
end

if !isinteractive() && abspath(PROGRAM_FILE) == @__FILE__
    main()
end
