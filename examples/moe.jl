# Mixture of Experts example - Julia port of cuTile Python's MoE.py sample
#
# Data layout: Julia column-major shapes are reversed from Python's row-major so
# that both produce identical Tile IR. The fast-varying dimension is listed first:
#   Python A(num_tokens, K)    → Julia A(K, num_tokens)
#   Python B(experts, N, K)    → Julia B(K, N, experts)
#   Python C(total_tokens, N)  → Julia C(N, total_tokens)
#
# SPDX-License-Identifier: Apache-2.0

using CUDA, NVTX
using Random: randperm
using cuTile: cuTile
import cuTile as ct

#=============================================================================
 Helper: 2D swizzle (same pattern as matmul.jl)
=============================================================================#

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

#=============================================================================
 Kernels
=============================================================================#

# Fused MoE kernel: multiplies routed tokens by their assigned expert weights.
#
# A: (K, num_tokens) - input tokens/activations (K contiguous)
# B: (K, N, num_experts) - expert weight matrices (K contiguous)
# C: (N, total_tokens) - output (N contiguous)
# topk_weights: (total_tokens,) - flattened routing weights
# sorted_token_ids: (M_padded,) - 1-indexed token replica IDs, sorted by expert
# sorted_expert_ids: (num_blocks,) - 1-indexed expert ID per TILE_M block
function fused_moe_kernel(A::ct.TileArray{T, 2}, B::ct.TileArray{T, 3},
                          C::ct.TileArray{T, 2},
                          topk_weights::ct.TileArray{T, 1},
                          sorted_token_ids::ct.TileArray{Int32, 1},
                          sorted_expert_ids::ct.TileArray{Int32, 1},
                          num_token_replicas::Int, mul_routed_weight::Bool,
                          TILE_M::Int, TILE_N::Int, TILE_K::Int) where {T}
    # On sm_120, targeting two CTAs per SM is faster with the default tile sizes
    ct.@compiler_options occupancy=ct.ByTarget(v"12.0" => 2)
    M = size(sorted_token_ids, 1)
    K = size(B, 1)
    N = size(B, 2)

    bid = ct.bid(1)
    bid_m, bid_n = swizzle_2d(M, N, TILE_M, TILE_N, Int32(8), bid)

    # Gather 1-indexed token IDs for this block
    token_id_indices = (bid_m - Int32(1)) * Int32(TILE_M) .+ ct.arange(TILE_M)
    token_ids = ct.gather(sorted_token_ids, token_id_indices)

    # 1-indexed flat token_id → 1-indexed column in A. Each original token
    # has `num_token_replicas` consecutive ids; ceil-divide recovers it.
    a_tok_indices = cld.(token_ids, Int32(num_token_replicas))

    expert_id = sorted_expert_ids[bid_m]

    acc = zeros(Float32, TILE_N, TILE_M)
    num_k = cld(K, Int32(TILE_K))

    for k in Int32(1):num_k
        # 1-indexed row indices into A's K dimension
        a_k_indices = (k - Int32(1)) * Int32(TILE_K) .+ ct.arange(TILE_K)

        # A is (K, num_tokens): dim 1 = K, dim 2 = tokens
        a = ct.gather(A, (reshape(a_k_indices, (TILE_K, 1)),
                          reshape(a_tok_indices, (1, TILE_M))))  # (TILE_K, TILE_M)

        # B is (K, N, num_experts): load (TILE_N, TILE_K) slice for this expert
        # order=(2,1,3) folds the transpose into the load via dim_map, matching
        # Python cuTile's order=(0,2,1) and avoiding an explicit permute in Tile IR.
        b = ct.load(B; index=(bid_n, k, expert_id),
                    shape=(TILE_N, TILE_K, 1), order=(2, 1, 3),
                    padding_mode=ct.PaddingMode.Zero)
        b = reshape(b, (TILE_N, TILE_K))

        # acc(N,M) += b(N,K) @ a(K,M)
        acc = muladd(b, a, acc)
    end

    if mul_routed_weight
        moe_weight = convert(ct.Tile{Float32}, ct.gather(topk_weights, token_ids))
        acc = acc .* reshape(moe_weight, (1, TILE_M))
    end

    # Scatter result to C at token_id positions
    # C is (N, total_tokens): dim 1 = N, dim 2 = tokens
    c_n_indices = (bid_n - Int32(1)) * Int32(TILE_N) .+ ct.arange(TILE_N)  # 1-indexed
    output = convert(ct.Tile{T}, acc)
    ct.scatter(C, (reshape(c_n_indices, (TILE_N, 1)),
                   reshape(token_ids, (1, TILE_M))), output)

    return nothing
end


# Element-wise SiLU activation: computes SiLU(A) * B
# Arrays are (dim, total_tokens): each block processes one column (= one token).
function silu_and_mul_kernel(A::ct.TileArray{T, 2}, B::ct.TileArray{T, 2},
                             C::ct.TileArray{T, 2}, TILE_N::Int) where {T}
    bid_m = ct.bid(1)
    ta = convert(ct.Tile{Float32}, ct.load(A; index=(Int32(1), bid_m), shape=(TILE_N, 1)))
    tb = convert(ct.Tile{Float32}, ct.load(B; index=(Int32(1), bid_m), shape=(TILE_N, 1)))

    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    ct.@fpmode flush_to_zero=true begin
        denom = 1.0f0 .+ exp.(.-ta)
        sigmoid_ta = ct.@fpmode rounding_mode=ct.Rounding.Approx begin
            1.0f0 ./ denom
        end
        silu_ta = ta .* sigmoid_ta
        tc = silu_ta .* tb
    end

    ct.store(C; index=(Int32(1), bid_m), tile=convert(ct.Tile{T}, tc))
    return nothing
end


#=============================================================================
 Host-side helpers
=============================================================================#

"""
Sort, replicate, and pad token indices by expert so every expert processes
a TILE_M-aligned number of tokens.

`topk_ids` is (num_tokens, topk) with 1-indexed expert IDs.
Returns GPU arrays with 1-indexed values.
"""
function moe_align_tile_size(topk_ids::Matrix{Int}, tile_m::Int, num_experts::Int)
    num_tokens, topk = size(topk_ids)
    total_tokens = num_tokens * topk

    # Flatten in Python-style order (slot varies fastest within each token).
    # permutedims gives (topk, num_tokens); vec in column-major = slot-first ordering.
    flat_expert_ids = vec(permutedims(topk_ids))

    sorted_perm = sortperm(flat_expert_ids; stable=true)  # 1-indexed

    expert_token_counts = zeros(Int, num_experts)
    for eid in flat_expert_ids
        expert_token_counts[eid] += 1
    end
    expert_block_counts = cld.(expert_token_counts, tile_m)
    total_blocks = sum(expert_block_counts)

    # Sentinel value: total_tokens + 1 (out-of-bounds for 1-indexed arrays)
    sorted_token_ids = fill(Int32(total_tokens + 1), total_blocks * tile_m)
    sorted_expert_ids = zeros(Int32, total_blocks)

    current_block = 0
    current_token = 0
    for eid in 1:num_experts
        tc = expert_token_counts[eid]
        bc = expert_block_counts[eid]

        for i in 1:bc
            sorted_expert_ids[current_block + i] = Int32(eid)
        end

        start = current_block * tile_m + 1
        for i in 1:tc
            sorted_token_ids[start + i - 1] = Int32(sorted_perm[current_token + i])
        end

        current_token += tc
        current_block += bc
    end

    return CuArray(sorted_token_ids), CuArray(sorted_expert_ids)
end


# `topk_weights` are flattened in Python-style order (slot varies fastest), to match the
# token ids. `tile_m` is fixed by how the tokens were sorted and padded; the other tile
# sizes and the compiler hints are the ones tuning found for this GPU, or else the first
# of each: `tile_n` and `tile_k` as given, and the kernel's own hints. With
# `search=true`, a launch without a tuning record first tries every combination and
# records the fastest.
function invoke_fused_moe_kernel(A, B, C, topk_weights, sorted_token_ids, sorted_expert_ids;
                                 mul_routed_weight, num_token_replicas, tile_m, tile_n, tile_k,
                                 search=false)
    m = length(sorted_token_ids)
    n = size(B, 2)

    # C is 3D (dim, topk, num_tokens) → flatten last two dims to (dim, total_tokens)
    C_flat = reshape(C, size(C, 1), size(C, 2) * size(C, 3))

    # Both matmuls of `cutile_moe` launch from here, and tuning choices are remembered
    # per call site for the session: `key` tells them apart, by the constants that can
    # differ between calls and by the shapes.
    ct.@tuned(search=search, shipped=joinpath(@__DIR__, "tuning"),
              key=(mul_routed_weight, tile_m, size(A), size(B)),
              tile_n=unique((tile_n, 64, 128)), tile_k=unique((tile_k, 32, 64, 128)),
              hints=((;), (occupancy=1,), (occupancy=2,), (occupancy=4,),
                     (num_worker_warps=8,), (occupancy=2, num_worker_warps=8))) do (; tile_n, tile_k, hints)
        grid = cld(m, tile_m) * cld(n, tile_n)
        @cuda backend=cuTile blocks=grid hints... fused_moe_kernel(
            A, B, C_flat, topk_weights, sorted_token_ids, sorted_expert_ids, num_token_replicas,
            ct.Constant(mul_routed_weight), ct.Constant(tile_m), ct.Constant(tile_n),
            ct.Constant(tile_k))
    end
end


function invoke_silu_and_mul_kernel(AB, C)
    inter = size(C, 1)  # C is (intermediate, total_tokens)
    total = size(AB, 2)

    # Split AB(inter*2, total) into gate and up halves along dim 1 — mirrors
    # cuTile Python's `AB.chunk(2, dim=-1)`. Views are non-contiguous along
    # dim 2 but each block only loads a (TILE_N, 1) tile, so codegen is
    # unaffected.
    A_half = view(AB, 1:inter, :)
    B_half = view(AB, (inter + 1):(2 * inter), :)

    tile_n = nextpow(2, inter)
    @cuda backend=cuTile blocks=total silu_and_mul_kernel(A_half, B_half, C, ct.Constant(tile_n))
end


function cutile_moe(hidden_states::CuArray{T}, w1, w2, topk_weights, topk_ids,
                    tile_m, tile_n, tile_k; search::Bool=false) where {T}
    hidden_size, num_tokens = size(hidden_states)  # (hidden, num_tokens)
    intermediate_size = size(w2, 1)                # w2 is (inter, hidden, experts)
    num_experts = size(w1, 3)
    _, topk = size(topk_ids)
    total_tokens = num_tokens * topk

    # Intermediate caches: reversed from Python for column-major
    # Python (num_tokens, topk, dim) → Julia (dim, topk, num_tokens)
    cache1 = CUDA.zeros(T, intermediate_size * 2, topk, num_tokens)
    cache2 = CUDA.zeros(T, intermediate_size, total_tokens)
    cache3 = CUDA.zeros(T, hidden_size, topk, num_tokens)

    sorted_token_ids, sorted_expert_ids = moe_align_tile_size(
        Array(topk_ids), tile_m, num_experts)
    topk_weights_flat = vec(permutedims(topk_weights))

    # First matmul: hidden_states @ w1^T → gate+up projection
    invoke_fused_moe_kernel(
        hidden_states, w1, cache1,
        topk_weights_flat, sorted_token_ids, sorted_expert_ids;
        mul_routed_weight=false, num_token_replicas=topk,
        tile_m, tile_n, tile_k, search)

    # SiLU activation: SiLU(gate) * up
    # cache1 is (inter*2, topk, num_tokens) → flatten to (inter*2, total_tokens)
    cache1_flat = reshape(cache1, intermediate_size * 2, total_tokens)
    invoke_silu_and_mul_kernel(cache1_flat, cache2)

    # Second matmul: activated @ w2^T → down projection, with routing weights
    invoke_fused_moe_kernel(
        cache2, w2, cache3,
        topk_weights_flat, sorted_token_ids, sorted_expert_ids;
        mul_routed_weight=true, num_token_replicas=1,
        tile_m, tile_n, tile_k, search)

    # Sum over topk slots (second dimension) for each token
    # cache3 is (hidden, topk, num_tokens) → sum over topk
    return dropdims(sum(cache3; dims=2); dims=2)
end


#=============================================================================
 Reference implementation
=============================================================================#

function ref_moe(hidden_states, w1, w2, topk_weights, topk_ids)
    hs = Float32.(Array(hidden_states))     # (hidden_size, num_tokens)
    w1_cpu = Float32.(Array(w1))            # (hidden_size, intermediate_size*2, num_experts)
    w2_cpu = Float32.(Array(w2))            # (intermediate_size, hidden_size, num_experts)
    tw_cpu = Float32.(Array(topk_weights))  # (num_tokens, topk)
    ti_cpu = Array(topk_ids)                # (num_tokens, topk)

    hidden_size, num_tokens = size(hs)
    intermediate_size = size(w2_cpu, 1)
    num_experts = size(w1_cpu, 3)

    result = zeros(Float32, hidden_size, num_tokens)

    for eid in 1:num_experts
        positions = findall(==(eid), ti_cpu)
        isempty(positions) && continue

        token_indices = [p[1] for p in positions]
        slot_indices = [p[2] for p in positions]

        # hs is (hidden, num_tokens) → tokens are columns
        tokens = hs[:, token_indices]  # (hidden, count)

        w1e = w1_cpu[:, :, eid]  # (hidden, intermediate*2)
        gate_proj = w1e[:, 1:intermediate_size]           # (hidden, intermediate)
        up_proj = w1e[:, intermediate_size+1:end]         # (hidden, intermediate)

        gate_out = gate_proj' * tokens   # (intermediate, count)
        up_out = up_proj' * tokens       # (intermediate, count)
        silu_out = gate_out ./ (1.0f0 .+ exp.(.-gate_out)) .* up_out

        down_proj = w2_cpu[:, :, eid]   # (intermediate, hidden)
        expert_out = down_proj' * silu_out  # (hidden, count)

        for (i, (tok, slot)) in enumerate(zip(token_indices, slot_indices))
            result[:, tok] .+= expert_out[:, i] .* tw_cpu[tok, slot]
        end
    end

    return result
end


#=============================================================================
 Example harness
=============================================================================#

function prepare(; benchmark::Bool=false,
                  num_tokens::Int = benchmark ? 256 : 48,
                  hidden_size::Int = benchmark ? 1024 : 512,
                  num_experts::Int = benchmark ? 32 : 64,
                  intermediate_size::Int = benchmark ? 2048 : 1024,
                  topk::Int = 8,
                  T::DataType = Float16)
    # hidden_states is (hidden, num_tokens): hidden contiguous
    hidden_states = cuRAND.rand(T, hidden_size, num_tokens) .- T(0.5)
    w1 = (cuRAND.rand(T, hidden_size, intermediate_size * 2, num_experts) .- T(0.5)) .* T(0.2)
    w2 = (cuRAND.rand(T, intermediate_size, hidden_size, num_experts) .- T(0.5)) .* T(0.2)

    # Unique expert IDs per token (1-indexed)
    topk_ids = Matrix{Int}(undef, num_tokens, topk)
    for i in 1:num_tokens
        topk_ids[i, :] = randperm(num_experts)[1:topk]
    end

    # Softmax routing weights
    raw = rand(Float32, num_tokens, topk)
    raw_exp = exp.(raw)
    topk_weights = T.(raw_exp ./ sum(raw_exp; dims=2))

    return (;
        hidden_states,
        w1, w2,
        topk_weights = CuArray(topk_weights),
        topk_ids = CuArray(topk_ids),
        num_tokens, hidden_size, num_experts, intermediate_size, topk,
        tile_m = 128, tile_n = 128, tile_k = 64
    )
end


function run(data; search::Bool=false, nruns::Int=1, warmup::Int=0)
    (; hidden_states, w1, w2, topk_weights, topk_ids, tile_m, tile_n, tile_k) = data

    # the first call compiles, and searches if asked to
    out = cutile_moe(hidden_states, w1, w2, topk_weights, topk_ids, tile_m, tile_n, tile_k;
                     search)
    CUDA.@sync for _ in 1:warmup
        cutile_moe(hidden_states, w1, w2, topk_weights, topk_ids, tile_m, tile_n, tile_k;
                   search)
    end

    times = Float64[]
    NVTX.@range "cuTile" begin
        for i in 1:nruns
            NVTX.@range "run $i" begin
                t = CUDA.@elapsed begin
                    out = cutile_moe(hidden_states, w1, w2, topk_weights, topk_ids,
                                     tile_m, tile_n, tile_k; search)
                end
                push!(times, t * 1000)  # ms
            end
        end
    end

    return (; out, times)
end


function verify(data, result)
    expected = ref_moe(data.hidden_states, data.w1, data.w2, data.topk_weights, data.topk_ids)
    actual = Float32.(Array(result.out))
    @assert isapprox(actual, expected; rtol=1e-2, atol=1e-2) "MoE incorrect! max diff: $(maximum(abs.(actual .- expected)))"
end


function metric(data)
    nt = data.num_tokens
    topk = data.topk
    hs = data.hidden_size
    inter = data.intermediate_size
    return 2 * nt * topk * hs * inter * 3, "TFLOPS"
end


#=============================================================================
 Main
=============================================================================#

function test_moe(num_tokens, hidden_size, num_experts, intermediate_size, topk;
                  tile_m=128, tile_n=128, tile_k=64, T=Float16, name=nothing)
    name = something(name, "moe tokens=$num_tokens, hidden=$hidden_size, experts=$num_experts, " *
                           "inter=$intermediate_size, topk=$topk, $T")
    println("--- $name ---")
    data = prepare(; num_tokens, hidden_size, num_experts, intermediate_size, topk, T)
    result = run(data)
    verify(data, result)
    println("  passed")
end


function main()
    println("--- cuTile Mixture of Experts Examples ---\n")

    test_moe(48, 512, 64, 1024, 8)
    test_moe(128, 512, 32, 1024, 4)
    test_moe(64, 1024, 64, 2048, 8)

    println("\n--- All MoE examples completed ---")
end

if !isinteractive() && abspath(PROGRAM_FILE) == @__FILE__
    main()
end
