# Batch matrix multiplication example - Julia port of cuTile Python's BatchMatMul.py sample
#
# SPDX-License-Identifier: Apache-2.0
#
# Uses Julia-idiomatic batch-last ordering: A(M, K, Batch), B(K, N, Batch), C(M, N, Batch)
# This provides optimal memory access with Julia's column-major layout.

using CUDA, NVTX
using cuTile: cuTile
import cuTile as ct

# Batch matrix multiplication kernel
# A: (M, K, Batch), B: (K, N, Batch), C: (M, N, Batch)
# Grid: (M_tiles, N_tiles, Batch)
function batch_matmul_kernel(A::ct.TileArray{T,3}, B::ct.TileArray{T,3}, C::ct.TileArray{T,3},
                             tm::Int, tn::Int, tk::Int) where {T}
    # On sm_120, targeting two CTAs per SM is faster with the default tile sizes of `batch_matmul!`
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)

    # Grid dimensions (1-indexed)
    bid_m = ct.bid(1)      # M tile index
    bid_n = ct.bid(2)      # N tile index
    pid_batch = ct.bid(3)  # Batch index

    # Number of K tiles to iterate over
    K = size(A, 2)
    num_k = cld(K, Int32(tk))

    # Initialize accumulator with Float32 for precision
    acc = zeros(Float32, tm, tn)

    # K reduction loop
    for k in Int32(1):num_k
        # Load 3D tiles: (tm, tk, 1) and (tk, tn, 1)
        a = ct.load(A; index=(bid_m, k, pid_batch), shape=(tm, tk, 1),
                    padding_mode=ct.PaddingMode.Zero)
        b = ct.load(B; index=(k, bid_n, pid_batch), shape=(tk, tn, 1),
                    padding_mode=ct.PaddingMode.Zero)

        # Reshape 3D tiles to 2D for mma
        a_2d = reshape(a, (tm, tk))
        b_2d = reshape(b, (tk, tn))

        # Convert to TF32 for tensor cores (Float32 inputs only)
        if T === Float32
            a_2d = convert(ct.Tile{ct.TFloat32}, a_2d)
            b_2d = convert(ct.Tile{ct.TFloat32}, b_2d)
        end

        acc = muladd(a_2d, b_2d, acc)
    end

    # Convert to output type, reshape to 3D, and store
    result = convert(ct.Tile{T}, acc)
    result_3d = reshape(result, (tm, tn, 1))
    ct.store(C; index=(bid_m, bid_n, pid_batch), tile=result_3d)

    return nothing
end

#=============================================================================
 Host-side wrapper
=============================================================================#

# C[:, :, b] = A[:, :, b] * B[:, :, b] with the given tile sizes. `hints` are compiler
# hints for the launch, overriding the kernel's `@compiler_options`.
function batch_matmul!(C, A, B, tm, tn, tk; hints...)
    M, N, Batch = size(C)
    @cuda backend=cuTile blocks=(cld(M, tm), cld(N, tn), Batch) hints... batch_matmul_kernel(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(tk))
    return C
end

# The same with the tile sizes and hints that tuning found for this GPU, or else the
# first of each: 128x128 output tiles that span 128 bytes along K (see matmul.jl), and the
# kernel's own hints. With `search=true`, a launch without a tuning record first tries
# every combination and records the fastest.
function batch_matmul!(C, A, B; search::Bool=false)
    M, N, Batch = size(C)
    K = size(A, 2)
    tk = eltype(A) === Float32 ? (32, 16, 64) : (64, 32, 16)
    ct.@tuned(search=search, shipped=joinpath(@__DIR__, "tuning"),
              key=nextpow.(2, (M, N, K, Batch)),
              tm=(128, 64, 256), tn=(128, 64, 256), tk=tk,
              hints=((;), (occupancy=1,), (occupancy=2,), (occupancy=4,))) do (; tm, tn, tk, hints)
        batch_matmul!(C, A, B, tm, tn, tk; hints...)
    end
end

#=============================================================================
 Example harness
=============================================================================#

function prepare(; benchmark::Bool=false,
                  M::Int=benchmark ? 1024 : 256,
                  K::Int=benchmark ? 512 : 128,
                  N::Int=benchmark ? 2048 : 256,
                  Batch::Int=benchmark ? 8 : 4,
                  T::DataType=Float32)
    return (;
        A = cuRAND.rand(T, M, K, Batch),
        B = cuRAND.rand(T, K, N, Batch),
        C = CuArray{T}(undef, M, N, Batch),
        M, K, N, Batch
    )
end

function run(data; search::Bool=false, nruns::Int=1, warmup::Int=0)
    (; A, B, C) = data

    # the first call compiles, and searches if asked to
    batch_matmul!(C, A, B; search)
    CUDA.@sync for _ in 1:warmup
        batch_matmul!(C, A, B; search)
    end

    times = Float64[]
    NVTX.@range "cuTile" begin
        for i in 1:nruns
            NVTX.@range "run $i" begin
                t = CUDA.@elapsed batch_matmul!(C, A, B; search)
                push!(times, t * 1000)  # ms
            end
        end
    end

    return (; C, times)
end

function verify(data, result)
    (; A, B, M, N, Batch) = data
    A_cpu = Array(A)
    B_cpu = Array(B)
    expected = similar(A_cpu, M, N, Batch)
    for b in 1:Batch
        expected[:, :, b] = A_cpu[:, :, b] * B_cpu[:, :, b]
    end
    @assert isapprox(Array(result.C), expected; rtol=1e-2) "max diff: $(maximum(abs.(Array(result.C) - expected)))"
end

function metric(data)
    # 2*M*K*N*Batch FLOPs (multiply-add = 2 ops)
    return 2 * data.M * data.K * data.N * data.Batch, "TFLOPS"
end

#=============================================================================
 Reference implementations for benchmarking
=============================================================================#

function run_others(data; nruns::Int=1, warmup::Int=0)
    (; A, B, M, N, Batch) = data
    results = Dict{String, Vector{Float64}}()

    C_cublas = similar(A, M, N, Batch)

    # cuBLAS batched gemm via CUBLAS.gemm_strided_batched!.
    # The cuTile kernel downcasts Float32 inputs to TF32 for tensor cores,
    # so let cuBLAS do the same to keep the comparison fair.
    CUDA.math_mode!(CUDA.FAST_MATH; precision=:TensorFloat32)
    try
        CUDA.@sync for _ in 1:warmup
            cuBLAS.gemm_strided_batched!('N', 'N', one(eltype(A)), A, B, zero(eltype(A)), C_cublas)
        end
        times_cublas = Float64[]
        NVTX.@range "cuBLAS batched" begin
            for i in 1:nruns
                NVTX.@range "run $i" begin
                    t = CUDA.@elapsed cuBLAS.gemm_strided_batched!('N', 'N', one(eltype(A)), A, B, zero(eltype(A)), C_cublas)
                    push!(times_cublas, t * 1000)
                end
            end
        end
        results["cuBLAS batched"] = times_cublas
    finally
        CUDA.math_mode!(CUDA.DEFAULT_MATH)
    end

    return results
end

#=============================================================================
 Main
=============================================================================#

function test_batch_matmul(::Type{T}, M, K, N, Batch, tiles=nothing; name=nothing) where T
    name = something(name, "batch_matmul ($M x $K x $Batch) @ ($K x $N x $Batch), $T, " *
                           (tiles === nothing ? "tuned tiles" : "tiles=$(join(tiles, " x "))"))
    println("--- $name ---")
    data = prepare(; M, K, N, Batch, T)
    result = if tiles === nothing
        run(data)
    else
        (; C=batch_matmul!(data.C, data.A, data.B, tiles...))
    end
    verify(data, result)
    println("  passed")
end

function main()
    println("--- cuTile Batch Matrix Multiplication Examples ---\n")

    test_batch_matmul(Float32, 256, 128, 256, 4)
    test_batch_matmul(Float32, 256, 128, 256, 4, (32, 32, 32))
    test_batch_matmul(Float32, 512, 256, 512, 4, (64, 64, 64))
    test_batch_matmul(Float16, 512, 256, 1024, 4, (128, 256, 64))

    println("\n--- All batch matmul examples completed ---")
end

if !isinteractive() && abspath(PROGRAM_FILE) == @__FILE__
    main()
end
