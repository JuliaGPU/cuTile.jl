# Block-scaled matrix multiplication example - Julia port of cuTile Python's
# BlockScaledMatMul.py and NVFP4ScaledMatMul.py samples
#
# SPDX-License-Identifier: Apache-2.0
#
# Block-scaled formats store a matrix as low-precision elements plus one scale factor per
# block of consecutive elements along K. `ct.muladd_scaled` multiplies such operands on
# Blackwell tensor cores. The element type `T` and scale type `S` select the format:
#
#   T              S               block size
#   Float8_E4M3FN  Float8_E8M0FNU  32           MXFP8
#   Float8_E5M2    Float8_E8M0FNU  32           MXFP8
#   Float4_E2M1FN  Float8_E8M0FNU  32           MXFP4
#   Float4_E2M1FN  Float8_E4M3FN   16           NVFP4, with an extra per-tensor Float32 scale
#
# A and B are stored K-major, as (K, M) and (K, N) matrices, and the kernel computes
# C = alpha * transpose(A) * B. That is the memory layout of the Python sample's row-major A (M, K)
# and B (N, K), and the layout cuBLASLt requires for these formats. FP4 operands are packed
# two values per byte along K, in UInt8 arrays.

using CUDA, NVTX
using cuTile: cuTile
import cuTile as ct
using Microfloats: Float8_E4M3FN, Float8_E5M2, Float8_E8M0FNU, Float4_E2M1FN

# 2D swizzle for better L2 cache locality, as in matmul.jl.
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

block_size(::Type{T}, ::Type{Float8_E4M3FN}) where {T} = 16
block_size(::Type{T}, ::Type{S}) where {T, S} = 32

# Elements per byte of storage, and the storage type of an operand array.
packing(::Type{Float4_E2M1FN}) = 2
packing(::Type) = 1
storage_type(::Type{Float4_E2M1FN}) = UInt8
storage_type(::Type{T}) where {T} = T

# Rows of an operand array that hold tk elements along K.
k_rows(::ct.TileArray{UInt8}, tk) = tk ÷ 2
k_rows(::ct.TileArray, tk) = tk

# Load a (tk, tx) operand tile, unpacking FP4 values stored two per byte.
function load_operand(A::ct.TileArray{UInt8,2}, index, (tk, tx))
    packed = ct.load(A; index, shape=(k_rows(A, tk), tx), padding_mode=ct.PaddingMode.Zero)
    return reinterpret(Float4_E2M1FN, packed)
end
load_operand(A::ct.TileArray, index, shape) =
    ct.load(A; index, shape, padding_mode=ct.PaddingMode.Zero)

# Load a (tks, tx) scale tile. Scales come either as a (K/block_size, M) matrix, or in the
# swizzled 4D layout that `swizzle_scales` produces.
load_scale(S::ct.TileArray{<:Any,2}, index, shape) =
    ct.load(S; index, shape, padding_mode=ct.PaddingMode.Zero)
function load_scale(S::ct.TileArray{<:Any,4}, (k, bid), (tks, tx))
    t = ct.load(S; index=(Int32(1), Int32(1), k, bid), shape=(16, 32, tks ÷ 4, tx ÷ 128),
                padding_mode=ct.PaddingMode.Zero)
    t = permutedims(reshape(t, (4, 4, 32, tks ÷ 4, tx ÷ 128)), (1, 4, 3, 2, 5))
    return reshape(t, (tks, tx))
end

# C = alpha * transpose(A ⊙ A_scale) * (B ⊙ B_scale), accumulating in Float32.
# A: (K, M), A_scale: (K/block_size, M), B: (K, N), B_scale: (K/block_size, N), C: (M, N)
function blockscaled_matmul_kernel(A::ct.TileArray{<:Any,2}, A_scale::ct.TileArray{S},
                                   B::ct.TileArray{<:Any,2}, B_scale::ct.TileArray{S},
                                   C::ct.TileArray{Float32,2}, alpha::Float32,
                                   tm::Int, tn::Int, tk::Int, block_size::Int) where {S}
    bid = ct.bid(1)
    M = size(C, 1)
    N = size(C, 2)
    bid_m, bid_n = swizzle_2d(M, N, tm, tn, 8, bid)
    tks = tk ÷ block_size

    num_k = ct.num_tiles(A, 1, (k_rows(A, tk), tm))
    acc = zeros(Float32, tm, tn)
    for k in Int32(1):num_k
        # `muladd_scaled` wants (tm, tk) and (tm, tks) for the left operand.
        a = permutedims(load_operand(A, (k, bid_m), (tk, tm)), (2, 1))
        a_scale = permutedims(load_scale(A_scale, (k, bid_m), (tks, tm)), (2, 1))
        b = load_operand(B, (k, bid_n), (tk, tn))
        b_scale = load_scale(B_scale, (k, bid_n), (tks, tn))
        acc = ct.muladd_scaled(a, a_scale, b, b_scale, acc)
    end

    ct.store(C; index=(bid_m, bid_n), tile=acc .* alpha)
    return nothing
end

#=============================================================================
 Quantization

 The device-side counterpart of the Python samples' host-side quantization, and of the
 `quantize_*_fn` helpers in cuTile Python's fused quantize + matmul kernels.
=============================================================================#

# E8M0 scales are powers of two: round them up so that no element overflows `T`. E4M3
# scales only support round-to-nearest.
scale_rounding(::Type{Float8_E8M0FNU}) = RoundUp
scale_rounding(::Type) = RoundNearest

store_operand(Q::ct.TileArray{UInt8,2}, index, q) = ct.store(Q; index, tile=reinterpret(UInt8, q))
store_operand(Q::ct.TileArray, index, q) = ct.store(Q; index, tile=q)

# Quantize a (K, M) Float32 matrix X into Q (elements of type T) and Q_scale (one scale of
# type S per block_size elements along K). Each scale is chosen to bring its block's largest
# magnitude to about `floatmax(T)`; `global_scale` is the extra per-tensor factor NVFP4 needs
# because E4M3 scales have little range.
function quantize_kernel(X::ct.TileArray{Float32,2}, Q::ct.TileArray{<:Any,2},
                         Q_scale::ct.TileArray{S,2}, ::Type{T}, global_scale::Float32,
                         tk::Int, tm::Int, block_size::Int) where {S, T}
    bid_k = ct.bid(1)
    bid_m = ct.bid(2)
    x = ct.load(X; index=(bid_k, bid_m), shape=(tk, tm), padding_mode=ct.PaddingMode.Zero)

    blocks = reshape(x, (block_size, tk ÷ block_size, tm))
    amax = maximum(abs.(blocks); dims=1)
    nonzero_global_scale = ifelse(global_scale == 0f0, 1f0, global_scale)
    scale = S.(amax ./ (Float32(floatmax(T)) * nonzero_global_scale), scale_rounding(S))
    effective_scale = Float32.(scale) .* global_scale
    q = T.(blocks ./ ifelse.(effective_scale .== 0f0, 1f0, effective_scale))

    store_operand(Q, (bid_k, bid_m), reshape(q, (tk, tm)))
    ct.store(Q_scale; index=(bid_k, bid_m), tile=reshape(scale, (tk ÷ block_size, tm)))
    return nothing
end

function quantize(X::CuMatrix{Float32}, ::Type{T}, ::Type{S}; tk::Int=128, tm::Int=64) where {T, S}
    K, M = size(X)
    bs = block_size(T, S)
    K % bs == 0 || throw(ArgumentError("K must be a multiple of the block size $bs, got $K"))
    global_scale = S === Float8_E8M0FNU ? 1f0 :
                   maximum(abs, X) / (Float32(floatmax(T)) * Float32(floatmax(S)))
    Q = CuArray{storage_type(T)}(undef, K ÷ packing(T), M)
    Q_scale = CuArray{S}(undef, K ÷ bs, M)
    @cuda backend=cuTile blocks=(cld(K, tk), cld(M, tm)) quantize_kernel(
        X, Q, Q_scale, T, global_scale, ct.Constant(tk), ct.Constant(tm), ct.Constant(bs))
    return Q, Q_scale, global_scale
end

# Rearrange (K_s, M) scales into the layout of the PTX ISA's tcgen05 block scaling, which is
# also what cuBLASLt expects: for each 128-row by 4-block chunk, 512 consecutive bytes. This
# makes a kernel's scale loads contiguous. Port of the Python samples' `swizzle_32_4_4`.
function swizzle_scales(s::AbstractMatrix)
    Ks, M = size(s)
    (Ks % 4 == 0 && M % 128 == 0) ||
        throw(ArgumentError("swizzled scales need K_s divisible by 4 and M by 128, got ($Ks, $M)"))
    t = permutedims(reshape(s, 4, Ks ÷ 4, 32, 4, M ÷ 128), (1, 4, 3, 2, 5))
    return reshape(t, 16, 32, Ks ÷ 4, M ÷ 128)
end

#=============================================================================
 Example harness
=============================================================================#

function prepare(; benchmark::Bool=false,
                  M::Int=benchmark ? 4096 : 512,
                  N::Int=benchmark ? 4096 : 512,
                  K::Int=benchmark ? 4096 : 768,
                  T::DataType=Float8_E4M3FN, S::DataType=Float8_E8M0FNU,
                  swizzle::Bool=true)
    X = CUDA.rand(Float32, K, M)
    Y = CUDA.rand(Float32, K, N)
    A, A_scale, A_global = quantize(X, T, S)
    B, B_scale, B_global = quantize(Y, T, S)
    if swizzle
        A_scale = swizzle_scales(A_scale)
        B_scale = swizzle_scales(B_scale)
    end
    return (;
        X, Y, A, A_scale, B, B_scale,
        alpha = A_global * B_global,
        C = CuArray{Float32}(undef, M, N),
        T, S, M, N, K
    )
end

function run(data; tm::Int=128, tn::Int=128, tk::Int=128, nruns::Int=1, warmup::Int=0)
    (; A, A_scale, B, B_scale, C, alpha, T, S, M, N) = data
    bs = block_size(T, S)
    if ndims(A_scale) == 4 && (tm % 128 != 0 || tn % 128 != 0 || tk % (4 * bs) != 0)
        throw(ArgumentError("swizzled scales need tm and tn divisible by 128 and tk by $(4 * bs)"))
    end
    grid = cld(M, tm) * cld(N, tn)

    launch() = @cuda backend=cuTile blocks=grid blockscaled_matmul_kernel(
        A, A_scale, B, B_scale, C, alpha,
        ct.Constant(tm), ct.Constant(tn), ct.Constant(tk), ct.Constant(bs))

    launch()
    CUDA.@sync for _ in 1:warmup
        launch()
    end

    times = Float64[]
    NVTX.@range "cuTile" begin
        for i in 1:nruns
            NVTX.@range "run $i" begin
                t = CUDA.@elapsed launch()
                push!(times, t * 1000)  # ms
            end
        end
    end

    return (; C, times)
end

# Host-side dequantization, for verification.
unpack(Q::Matrix{UInt8}, ::Type{Float4_E2M1FN}) =
    [Float32(reinterpret(Float4_E2M1FN, (Q[cld(k, 2), m] >> (iseven(k) ? 4 : 0)) & 0x0f))
     for k in 1:2size(Q, 1), m in 1:size(Q, 2)]
unpack(Q::Matrix, ::Type) = Float32.(Q)
function dequantize(Q, Q_scale, ::Type{T}, ::Type{S}) where {T, S}
    scale = Array(Q_scale)
    if ndims(scale) == 4  # undo swizzle_scales
        Ks, M = 4 * size(scale, 3), 128 * size(scale, 4)
        scale = reshape(permutedims(reshape(scale, 4, 4, 32, Ks ÷ 4, M ÷ 128), (1, 4, 3, 2, 5)), Ks, M)
    end
    return unpack(Array(Q), T) .* repeat(Float32.(scale), inner=(block_size(T, S), 1))
end

function verify(data, result)
    (; X, Y, A, A_scale, B, B_scale, alpha, T, S) = data
    C = Array(result.C)

    # The kernel should exactly compute the product of the dequantized inputs, up to
    # Float32 summation order.
    expected = alpha .* (transpose(dequantize(A, A_scale, T, S)) * dequantize(B, B_scale, T, S))
    @assert isapprox(C, expected; rtol=1e-5) "max diff vs. dequantized: $(maximum(abs.(C - expected)))"

    # Quantization error dominates the difference with the unquantized product.
    unquantized = transpose(Array(X)) * Array(Y)
    @assert isapprox(C, unquantized; rtol=0.05) "max diff vs. Float32: $(maximum(abs.(C - unquantized)))"
end

# Block-scaled MMA needs Blackwell, and Float4_E2M1FN needs bytecode v13.3.
supported() = capability(device()) >= v"10" && cuTile.bytecode_version() >= v"13.3"

function metric(data)
    # 2*M*N*K FLOPs (multiply-add = 2 ops)
    return 2 * data.M * data.N * data.K, "TFLOPS"
end

#=============================================================================
 Main
=============================================================================#

function test_blockscaled_matmul(::Type{T}, ::Type{S}, M, N, K; swizzle=true, name=nothing) where {T, S}
    name = something(name, "block-scaled matmul ($K x $M)ᵀ @ ($K x $N), $T with $S scales" *
                           (swizzle ? " (swizzled)" : ""))
    println("--- $name ---")
    data = prepare(; M, N, K, T, S, swizzle)
    result = run(data)
    verify(data, result)
    println("  passed")
end

function main()
    println("--- cuTile Block-Scaled Matrix Multiplication Examples ---\n")

    if !supported()
        println("Skipped: needs a Blackwell GPU (sm_100 or newer) and Tile IR bytecode v13.3")
        return
    end

    for (T, S) in ((Float8_E4M3FN, Float8_E8M0FNU),   # MXFP8
                   (Float8_E5M2, Float8_E8M0FNU),     # MXFP8
                   (Float4_E2M1FN, Float8_E8M0FNU),   # MXFP4
                   (Float4_E2M1FN, Float8_E4M3FN)),   # NVFP4
        swizzle in (false, true)
        test_blockscaled_matmul(T, S, 512, 512, 768; swizzle)
    end
    # Partial output tiles and a partial last K tile.
    test_blockscaled_matmul(Float8_E4M3FN, Float8_E8M0FNU, 144, 176, 160; swizzle=false)
    test_blockscaled_matmul(Float4_E2M1FN, Float8_E4M3FN, 144, 176, 160; swizzle=false)
    test_blockscaled_matmul(Float4_E2M1FN, Float8_E4M3FN, 256, 384, 192)

    println("\n--- All block-scaled matmul examples completed ---")
end

if !isinteractive() && abspath(PROGRAM_FILE) == @__FILE__
    main()
end
