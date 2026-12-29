using PrecompileTools: @setup_workload, @compile_workload

# Load REPL so that interactive use doesn't invalidate cuTile.jl (REPL.jl's
# `OptimizationParams(::REPLInterpreter)` and other AbsInt methods cause
# invalidation of cuTileInterpreter versions)
import REPL

@setup_workload begin
    function vadd_1d(a::TileArray{T,1}, b::TileArray{T,1},
                     c::TileArray{T,1}, tile) where {T}
        bid = cuTile.bid(1)
        a_tile = cuTile.load(a; index=bid, shape=(tile,))
        b_tile = cuTile.load(b; index=bid, shape=(tile,))
        cuTile.store(c; index=bid, tile=a_tile + b_tile)
        return
    end

    function vadd_2d(a::TileArray{T,2}, b::TileArray{T,2},
                     c::TileArray{T,2}, tx, ty) where {T}
        bx = cuTile.bid(1); by = cuTile.bid(2)
        a_tile = cuTile.load(a; index=(bx, by), shape=(tx, ty))
        b_tile = cuTile.load(b; index=(bx, by), shape=(tx, ty))
        cuTile.store(c; index=(bx, by), tile=a_tile + b_tile)
        return
    end

    function vadd_gather(a::TileArray{T,1}, b::TileArray{T,1},
                         c::TileArray{T,1}, tile) where {T}
        bid = cuTile.bid(1)
        offsets = cuTile.arange(tile)
        base = cuTile.Tile((bid - Int32(1)) * Int32(tile))
        indices = cuTile.broadcast_to(base, (tile,)) .+ offsets
        a_tile = cuTile.gather(a, indices)
        b_tile = cuTile.gather(b, indices)
        cuTile.scatter(c, indices, a_tile + b_tile)
        return
    end

    # The kernels below cover the compiler paths that vec_add doesn't reach: loops,
    # branches, MMA, reductions, conversions and masking. Most of the compiler's
    # native code is the same for any kernel that uses these features, so a user's
    # first kernel doesn't have to compile it.
    function matmul(A::TileArray{T,2}, B::TileArray{T,2}, C::TileArray{T,2},
                    tm, tn, tk) where {T}
        bid = cuTile.bid(1)
        num_bid_m = cld(size(A, 1), Int32(tm))
        bid_m = rem(bid - Int32(1), num_bid_m) + Int32(1)
        bid_n = fld(bid - Int32(1), num_bid_m) + Int32(1)
        acc = zeros(Float32, tm, tn)
        for k in Int32(1):cuTile.num_tiles(A, 2, (tm, tk))
            a = cuTile.load(A; index=(bid_m, k), shape=(tm, tk),
                            padding_mode=cuTile.PaddingMode.Zero)
            b = cuTile.load(B; index=(k, bid_n), shape=(tk, tn),
                            padding_mode=cuTile.PaddingMode.Zero)
            if T === Float32
                a = convert(cuTile.Tile{cuTile.TFloat32}, a)
                b = convert(cuTile.Tile{cuTile.TFloat32}, b)
            end
            acc = muladd(a, b, acc)
        end
        cuTile.store(C; index=(bid_m, bid_n), tile=convert(cuTile.Tile{T}, acc))
        return
    end

    function softmax(out::TileArray{T,2}, inp::TileArray{T,2}, n::Int32,
                     tile) where {T}
        col = cuTile.bid(1)
        while col <= size(inp, 2)
            x = cuTile.load(inp; index=(Int32(1), col), shape=(tile, 1),
                            padding_mode=cuTile.PaddingMode.NegInf)
            x = convert(cuTile.Tile{Float32}, x)
            rows = reshape(cuTile.arange(tile), (tile, 1))
            x = ifelse.(rows .<= n, x, -Inf32)
            if n > Int32(0)
                cuTile.@fpmode flush_to_zero=true begin
                    x = exp2.((x .- maximum(x; dims=1)) .* 1.442695f0)  # log2(e)
                end
            end
            y = x ./ sum(x; dims=1)
            cuTile.store(out; index=(Int32(1), col), tile=convert(cuTile.Tile{T}, y))
            col += cuTile.num_blocks(1)
        end
        return
    end

    # Fused attention: 4D loads with a dimension order, causal masking, an online
    # softmax and two MMAs per iteration.
    function attention(Q::TileArray{T,4}, K::TileArray{T,4}, V::TileArray{T,4},
                       O::TileArray{T,4}, scale::Float32, D, H, TM, TN) where {T}
        bid_x = cuTile.bid(1)
        batch = cld(cuTile.bid(2), Int32(H))
        head = mod1(cuTile.bid(2), Int32(H))
        offs_m = reshape((bid_x - Int32(1)) * Int32(TM) .+ cuTile.arange(TM), (1, TM))
        offs_n = reshape(cuTile.arange(TN), (TN, 1))
        m_i = fill(-Inf32, (1, TM))
        l_i = zeros(Float32, (1, TM))
        acc = zeros(Float32, (D, TM))
        q = reshape(cuTile.load(Q; index=(Int32(1), bid_x, head, batch),
                                shape=(D, TM, 1, 1)), (D, TM))
        seqlen = size(K, 2)
        for j in Int32(0):cld(min(bid_x * Int32(TM), seqlen), Int32(TN)) - Int32(1)
            k = reshape(cuTile.load(K; index=(j + Int32(1), Int32(1), head, batch),
                                    shape=(TN, D, 1, 1), order=(2, 1, 3, 4),
                                    padding_mode=cuTile.PaddingMode.Zero), (TN, D))
            qk = muladd(k, q, zeros(Float32, (TN, TM)))
            offs_k = j * Int32(TN) .+ offs_n
            mask = (offs_k .<= offs_m) .& (offs_k .<= seqlen)
            qk = ifelse.(mask, qk, -Inf32)
            m_ij = max.(m_i, maximum(qk; dims=1) .* scale)
            cuTile.@fpmode flush_to_zero=true begin
                p = exp2.(qk .* scale .- m_ij)
                alpha = exp2.(m_i .- m_ij)
                l_i = l_i .* alpha .+ sum(p; dims=1)
                acc = acc .* alpha
            end
            v = reshape(cuTile.load(V; index=(Int32(1), j + Int32(1), head, batch),
                                    shape=(D, TN, 1, 1),
                                    padding_mode=cuTile.PaddingMode.Zero), (D, TN))
            acc = muladd(v, convert(cuTile.Tile{T}, p), acc)
            m_i = m_ij
        end
        cuTile.@fpmode rounding_mode=cuTile.Rounding.Approx begin
            acc = acc ./ l_i
        end
        cuTile.store(O; index=(Int32(1), bid_x, head, batch),
                     tile=reshape(convert(cuTile.Tile{T}, acc), (D, TM, 1, 1)))
        return
    end

    # Drive the host-side `compile_or_lookup` so the precompile workload reaches
    # `tileiras` → CUBIN without needing a CUDA context. The runtime path
    # tacks `link` on top to load the CUBIN onto the GPU.
    function precompile_kernel(@nospecialize(f), @nospecialize(tt))
        # Without `tileiras` (e.g. a pre-13.2 CUDA_Compiler_jll) kernels cannot
        # compile; still allow the package itself to precompile.
        tileiras_available() || return
        # The device isn't known here, but `sm_arch` is a runtime value, so the
        # compiler's native code is the same for every target. Blackwell accepts
        # the oldest bytecode version, so every supported `tileiras` can build it.
        compile_or_lookup(tile_job(f, tt; sm_arch=v"10.0"))
        return
    end

    @compile_workload begin
        precompile_kernel(identity, Tuple{Nothing})

        # 1D vec_add: load/add/store across float types.
        spec1d = ArraySpec{1}(16, true)
        for T in (Float32, Float16)
            tt = Tuple{TileArray{T, 1, Int32, spec1d},
                       TileArray{T, 1, Int32, spec1d},
                       TileArray{T, 1, Int32, spec1d},
                       Constant{Int, 1024}}
            precompile_kernel(vadd_1d, tt)
            # The launch path's generated functions, whose generators would
            # otherwise be compiled on the first launch.
            precompile(alias_groups, Tuple(tt.parameters))
            arr = CuArray{T, 1, CUDACore.DeviceMemory}
            kernel = TileKernel{typeof(vadd_1d), tt, typeof(vadd_1d)}
            precompile(Tuple{typeof(Core.kwcall), NamedTuple{(:blocks,), Tuple{Int}},
                             kernel, arr, arr, arr, Constant{Int, 1024}})
            precompile(launch_converted, (kernel, typeof(vadd_1d), Vector{Managed},
                                          NamedTuple{(:blocks,), Tuple{Int}}, tt.parameters...))
            # The kernel lookup `@cuda` makes. Its miss path depends only on which
            # options are passed, so this compiles it for every kernel launched
            # without any.
            precompile(Tuple{typeof(Core.kwcall), NamedTuple{(:alias_groups,), Tuple{Tuple{}}},
                             typeof(cufunction), typeof(vadd_1d), Type{tt}})
            # `@cuda`, whose generated functions' generators are shared by
            # every kernel with as many arguments.
            precompile(Tuple{typeof(Core.kwcall),
                             NamedTuple{(:launch_kwargs,), Tuple{NamedTuple{(:blocks,), Tuple{Int}}}},
                             typeof(CUDACore.kernel_pipeline), TileBackend, typeof(vadd_1d),
                             Val{true}, arr, arr, arr, Constant{Int, 1024}})
            precompile(compile_and_launch, (TileBackend, Vector{Managed}, Val{true},
                                            NamedTuple{(:blocks,), Tuple{Int}}, NamedTuple{(), Tuple{}},
                                            typeof(vadd_1d), typeof(vadd_1d), tt.parameters...))
        end

        # 2D vec_add: multi-dim block IDs and shapes.
        spec2d = ArraySpec{2}(16, true)
        let tt = Tuple{TileArray{Float32, 2, Int32, spec2d},
                       TileArray{Float32, 2, Int32, spec2d},
                       TileArray{Float32, 2, Int32, spec2d},
                       Constant{Int, 32}, Constant{Int, 32}}
            precompile_kernel(vadd_2d, tt)
        end

        # Gather/scatter path: arange, broadcast_to, gather, scatter, and
        # the contiguous_gather assume infrastructure.
        let tt = Tuple{TileArray{Float32, 1, Int32, spec1d},
                       TileArray{Float32, 1, Int32, spec1d},
                       TileArray{Float32, 1, Int32, spec1d},
                       Constant{Int, 1024}}
            precompile_kernel(vadd_gather, tt)
        end

        spec2d_tc = ArraySpec{2}(128, true)
        for T in (Float32, Float16)
            tt = Tuple{TileArray{T, 2, Int32, spec2d_tc},
                       TileArray{T, 2, Int32, spec2d_tc},
                       TileArray{T, 2, Int32, spec2d_tc},
                       Constant{Int, 64}, Constant{Int, 64}, Constant{Int, 32}}
            precompile_kernel(matmul, tt)
        end

        let tt = Tuple{TileArray{Float16, 2, Int32, spec2d_tc},
                       TileArray{Float16, 2, Int32, spec2d_tc},
                       Int32, Constant{Int, 128}}
            precompile_kernel(softmax, tt)
        end

        spec4d = ArraySpec{4}(128, true)
        let tt = Tuple{TileArray{Float16, 4, Int32, spec4d},
                       TileArray{Float16, 4, Int32, spec4d},
                       TileArray{Float16, 4, Int32, spec4d},
                       TileArray{Float16, 4, Int32, spec4d},
                       Float32, Constant{Int, 64}, Constant{Int, 8},
                       Constant{Int, 64}, Constant{Int, 64}}
            precompile_kernel(attention, tt)
        end
    end

    # Launching needs a GPU, which precompilation can't assume, but the launch
    # path's compilation entry point is the same for every kernel.
    precompile(cufunction_compile, (Any, Any, Union{Tuple, Nothing}, NamedTuple, UInt))
    precompile(Tuple{KernelLookup})
    precompile(add_tilearray_type!, (TileArrayTypes, Any, Val))
    precompile(array_leaves, (Core.SimpleVector,))

    # Converting the arrays most kernels take.
    for T in (Float32, Float16), N in 1:4
        precompile(cuTileconvert, (CuArray{T, N, CUDACore.DeviceMemory},))
        precompile(kernel_convert, (TileBackend, CuArray{T, N, CUDACore.DeviceMemory},
                                    Vector{Managed}))
    end

    # The generated functions of a broadcast, whose generators every broadcast
    # shares.
    let arr = CuArray{Float32, 1, CUDACore.DeviceMemory},
        ta = TileArray{Float32, 1, Int32, ArraySpec{1}(128, true)},
        bc = Broadcasted{TiledStyle{1}, Nothing, typeof(+), Tuple{Tiled{arr}, Tiled{arr}}}
        precompile(convert_and_broadcast, (Vector{Managed}, Tuple{NTuple{2, Tuple{Bool}}, Tuple{Int}, Tuple{}},
                                           Tuple{Int}, bc, arr, arr, arr))
        precompile(extrude, (Broadcasted{Nothing, Nothing, typeof(+), Tuple{Tiled{arr}, Tiled{arr}}},
                             Tuple{ta, ta}, Val{((true,), (true,))}, KernelAdaptor))
    end

    # Launching the parameters of up to four arrays of rank one or two, which
    # every kernel taking them shares (see `compile_and_launch`).
    for T in (Float32, Float16), N in 1:2, n in 1:4
        P = Tuple{Iterators.flatten(ntuple(_ -> (Ptr{T}, ntuple(_ -> Int32, 2N)...), n))...}
        precompile(Tuple{typeof(Core.kwcall), NamedTuple{(:blocks,), Tuple{Int}},
                         typeof(CUDACore.managed_kernel_launch), TileBackend, ParamsKernel, P,
                         Vector{Managed}})
    end
end
