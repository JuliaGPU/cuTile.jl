
import IRStructurizer

#=============================================================================
 Type Support
=============================================================================#

@testset "Type Support" begin
    spec = ct.ArraySpec{1}(16, true)

    @testset "Float32" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                ct.store(b, pid, tile)
                return
            end
        end
    end

    @testset "Float64" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float64,1,Int32,spec}, ct.TileArray{Float64,1,Int32,spec}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "addf"
                result = tile + tile
                ct.store(b, pid, result)
                return
            end
        end
    end

    @testset "Float16" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float16,1,Int32,spec}, ct.TileArray{Float16,1,Int32,spec}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "addf"
                result = tile + tile
                ct.store(b, pid, result)
                return
            end
        end
    end

    @testset "Int32" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}, ct.TileArray{Int32,1,Int32,spec}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "addi"
                result = tile + tile
                ct.store(b, pid, result)
                return
            end
        end
    end
end

#=============================================================================
 Rewrite Pipeline
=============================================================================#

@testset "comparison rewrite preserves the type of kernel arguments" begin
    sci, _ = only(IRStructurizer.code_structured(Tuple{Int,Int,Int}) do a::Int, b::Int, y::Int
        a + (b + 1) <= y
    end)

    ct.run_passes!(sci)

    addis = [inst for inst in IRStructurizer.instructions(sci.entry)
             if let call = IRStructurizer.resolve_call(sci.entry, inst)
                 call !== nothing && first(call) === ct.Intrinsics.addi
             end]
    @test length(addis) == 1
    @test IRStructurizer.value_type(only(addis)) === ct.Tile{Int,Tuple{}}

    cmpis = [inst for inst in IRStructurizer.instructions(sci.entry)
             if let call = IRStructurizer.resolve_call(sci.entry, inst)
                 call !== nothing && first(call) === ct.Intrinsics.cmpi
             end]
    @test length(cmpis) == 1
    _, operands = IRStructurizer.resolve_call(sci.entry, only(cmpis))
    @test operands[3] === ct.ComparisonPredicate.LessThan
end

#=============================================================================
 Integration Tests
=============================================================================#

# The compiler runs in the world cuTile was loaded in, before this was defined.
struct LateError <: Exception
    code::Int
end
Base.showerror(io::IO, err::LateError) = print(io, "LateError: code ", err.code)

struct LateOp end
Base.show(io::IO, ::LateOp) = print(io, "late operator")

@noinline spin(x::Int32) = spin(x)
signed_or_int32(x::Signed) = x == 77 ? throw(ArgumentError("Signed method")) : x
signed_or_int32(x::Int32) = x == 77 ? throw(ArgumentError("Int32 method")) : x

@testset "Integration" begin
    @testset "vector add kernel" begin
        spec = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, ct.Constant{Int,16}}) do a, b, c, tile
                @check "get_tile_block_id"
                bid = ct.bid(1)
                @check "load_view_tko"
                a_tile = ct.load(a, bid, (tile,))
                @check "load_view_tko"
                b_tile = ct.load(b, bid, (tile,))
                @check "addf"
                result = a_tile + b_tile
                @check "store_view_tko"
                ct.store(c, bid, result)
                @check "return"
                return
            end
        end
    end

    @testset "transpose kernel" begin
        spec = ct.ArraySpec{2}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Float32,2,Int32,spec}, ct.Constant{Int,32}, ct.Constant{Int,32}}) do x, y, tm, tn
                @check "get_tile_block_id"
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                @check "load_view_tko"
                input_tile = ct.load(x, (bidx, bidy), (tm, tn))
                @check "permute"
                transposed_tile = transpose(input_tile)
                @check "store_view_tko"
                ct.store(y, (bidy, bidx), transposed_tile)
                @check "return"
                return
            end
        end
    end

    @testset "matmul reduction loop" begin
        spec = ct.ArraySpec{2}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Float32,2,Int32,spec}, ct.Constant{Int,32}, ct.Constant{Int,32}, ct.Constant{Int,16}}) do A, B, C, tm, tn, tk
                bid = ct.bid(1)
                num_k = ct.num_tiles(A, 2, (tm, tk))
                acc = zeros(Float32, (tm, tn))
                @check "for"
                for k in Int32(1):num_k
                    @check "load_view_tko"
                    a = ct.load(A, (bid, k), (tm, tk); padding_mode=ct.PaddingMode.Zero)
                    @check "load_view_tko"
                    b = ct.load(B, (k, bid), (tk, tn); padding_mode=ct.PaddingMode.Zero)
                    @check "mma"
                    acc = muladd(a, b, acc)
                end
                @check "store_view_tko"
                ct.store(C, (bid, bid), acc)
                return
            end
        end
    end

    @testset "layernorm forward pattern (multiple sequential for loops)" begin
        # This test captures the pattern from layer_norm_fwd:
        # Multiple sequential for loops (mean accumulation, then output pass)
        spec = ct.ArraySpec{2}(16, true)
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Float32,2,Int32,spec},
                           ct.TileArray{Float32,1,Int32,spec1d}, ct.Constant{Int,16}}) do X, Y, Sum, TILE_N
                bid_m = ct.bid(1)
                num_tiles = ct.num_tiles(X, 2, (1, TILE_N))

                # First for loop: compute sum
                @check "for"
                acc = zeros(Float32, (1, TILE_N))
                for j in Int32(1):num_tiles
                    tx = ct.load(X, (bid_m, j), (1, TILE_N); padding_mode=ct.PaddingMode.Zero)
                    acc = acc .+ tx
                end
                @check "reduce"
                sum_val = sum(acc; dims=2)
                ct.store(Sum, bid_m, sum_val)

                # Second for loop: scale output by sum
                @check "for"
                for j in Int32(1):num_tiles
                    tx = ct.load(X, (bid_m, j), (1, TILE_N); padding_mode=ct.PaddingMode.Zero)
                    ty = tx .* sum_val
                    ct.store(Y, (bid_m, j), ty)
                end
                return
            end
        end
    end

    @testset "layernorm backward pattern (atomic spinloop)" begin
        # This test captures the actual pattern from layer_norm_bwd_dx_partial_dwdb:
        # A for loop iterating over tiles, with a spinloop inside for atomic accumulation
        spec = ct.ArraySpec{1}(16, true)
        spec2d = ct.ArraySpec{2}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d},
                           ct.TileArray{Int32,1,Int32,spec}, Int32, ct.Constant{Int,16}}) do DW, Partial, Locks, group_bid, TILE_N
                bid = ct.bid(1)
                num_tiles = ct.num_tiles(DW, 2, (1, TILE_N))

                @check "for"
                for j in Int32(1):num_tiles
                    # Load and compute partial result
                    partial = ct.load(Partial, (bid, j), (1, TILE_N); padding_mode=ct.PaddingMode.Zero)

                    @check "loop"
                    # Acquire spinlock (nested inside for loop)
                    while ct.atomic_cas(Locks, group_bid, Int32(0), Int32(1);
                                       memory_order=ct.MemoryOrder.Acquire) == Int32(1)
                        # spin
                    end

                    # Critical section: accumulate
                    @check "load_view_tko"
                    acc = ct.load(DW, (group_bid, j), (1, TILE_N); padding_mode=ct.PaddingMode.Zero)
                    @check "addf"
                    acc = acc .+ partial
                    @check "store_view_tko"
                    ct.store(DW, (group_bid, j), acc)

                    # Release spinlock
                    @check "atomic_rmw_tko"
                    ct.atomic_xchg(Locks, group_bid, Int32(0);
                                  memory_order=ct.MemoryOrder.Release)
                end
                return
            end
        end
    end

    @testset "nested spinloop uses correct loop index (regression test)" begin
        # This test catches a bug where nested while loops inside for loops
        # shadow the for loop's induction variable, causing incorrect indexing.
        # The bug: store uses (group_bid, group_bid) instead of (group_bid, loopIdx)
        spec = ct.ArraySpec{2}(16, true)
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            @check "for %loopIdx in"
            @check "loop iter_values"
            # The store MUST use a column index derived from loopIdx, not the spinloop result
            # After 1→0 index conversion, the store uses (loopIdx - 1)
            # With row-major Tile IR, indices are reversed: Julia (row, col) → TileIR [col, row]
            @check "[[IDX:%.+]] = subi %loopIdx"
            @check "store_view_tko{{.*}}[[[IDX]], %{{[^,]+}}]"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Int32,1,Int32,spec1d},
                           Int32, ct.Constant{Int,4}, ct.Constant{Int,4}}) do DB, Locks, num_iters, GROUP_SIZE_M, TILE_N
                bid_m = ct.bid(1)
                # group_bid_m: 1-indexed group ID
                group_bid_m = ((bid_m - Int32(1)) % Int32(GROUP_SIZE_M)) + Int32(1)

                for j in Int32(1):num_iters
                    # Nested spinloop - this must not shadow loopIdx
                    while ct.atomic_cas(Locks, group_bid_m, Int32(0), Int32(1);
                                       memory_order=ct.MemoryOrder.Acquire) == Int32(1)
                    end

                    val = fill(1.0f0, (1, TILE_N))
                    ct.store(DB, (group_bid_m, j), val)

                    ct.atomic_xchg(Locks, group_bid_m, Int32(0);
                                  memory_order=ct.MemoryOrder.Release)
                end
                return
            end
        end
    end

    @testset "nested spinloop captures correct outer variable (regression test)" begin
        # Regression test: nested while loops inside for loops must use the correct
        # outer variable (group_bid_m) for atomic_cas, not the for loop's induction
        # variable (%loopIdx).
        spec = ct.ArraySpec{2}(16, true)
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check "for %loopIdx in"
            @check "loop iter_values"
            # Between the inner loop header and atomic_cas, the address must NOT
            # be derived from %loopIdx (the for loop's IV). If the bug reappears,
            # offset would use %loopIdx instead of group_bid_m.
            @check_not "offset {{.*}}%loopIdx"
            @check "atomic_cas_tko"
            ct.code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Int32,1,Int32,spec1d},
                               Int32, ct.Constant{Int,4}, ct.Constant{Int,4}}) do DB, Locks, num_iters, GROUP_SIZE_M, TILE_N
                bid_m = ct.bid(1)
                # group_bid_m: 1-indexed group ID
                group_bid_m = ((bid_m - Int32(1)) % Int32(GROUP_SIZE_M)) + Int32(1)

                for j in Int32(1):num_iters
                    # Spinloop should use group_bid_m for the lock, not j
                    while ct.atomic_cas(Locks, group_bid_m, Int32(0), Int32(1);
                                       memory_order=ct.MemoryOrder.Acquire) == Int32(1)
                    end

                    val = fill(1.0f0, (1, TILE_N))
                    ct.store(DB, (group_bid_m, j), val)

                    ct.atomic_xchg(Locks, group_bid_m, Int32(0);
                                  memory_order=ct.MemoryOrder.Release)
                end
                return
            end
        end
    end

    @testset "nested while loops compile correctly (regression test)" begin
        # Regression test: Nested while loops must compile without errors.
        # Previously, nested WhileOp caused "operand index out of bounds" errors
        # during bytecode parsing due to value ID conflicts in nested regions.
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            @check "loop iter_values"
            @check "loop iter_values"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do Locks1, Locks2
                idx = ct.bid(1)

                # Outer spinloop
                while ct.atomic_cas(Locks1, idx, Int32(0), Int32(1);
                                   memory_order=ct.MemoryOrder.Acquire) == Int32(1)
                    # Inner spinloop
                    while ct.atomic_cas(Locks2, idx, Int32(0), Int32(1);
                                       memory_order=ct.MemoryOrder.Acquire) == Int32(1)
                    end
                end

                return
            end
        end
    end

    @testset "for loop with nested control flow (regression test)" begin
        # Regression test: A for loop should produce ForOp even when it
        # contains nested control flow (like inner spinloops).
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            @check "for %loopIdx in"
            @check "loop iter_values"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, Int32}) do Locks, num_iters
                idx = ct.bid(1)

                for j in Int32(1):num_iters
                    # Inner spinloop
                    while ct.atomic_cas(Locks, idx, Int32(0), Int32(1);
                                       memory_order=ct.MemoryOrder.Acquire) == Int32(1)
                    end
                end

                return
            end
        end
    end

    @testset "Multiple loop results (regression test)" begin
        # Regression test: A for loop with multiple iter_args must generate
        # different result indices for each result.
        # Previously, all loop results resolved to the same index, causing incorrect code.
        TILE_M = 32
        TILE_N = 1024

        # Use ArraySpec with shape_div_by to match real CuArray behavior.
        # The non-trivial stride_div_by lives on axis 2 (consistent with
        # contiguous=true on axis 1).
        spec2d = ct.ArraySpec{2}(128, true, (0, 4), (32, 32))
        spec1d = ct.ArraySpec{1}(128, true, (0,), (32,))

        @test @filecheck begin
            @check_label "entry"
            # The for loop should have multiple results
            @check "for %loopIdx in"
            # The two reduces must use different result indices (not the same one twice)
            @check "reduce [[R1:%.+]]#1"
            @check "reduce [[R2:%.+]]#0"
            code_tiled(Tuple{ct.TileArray{Float32, 2, Int32, spec2d}, ct.TileArray{Float32, 2, Int32, spec2d},
                           ct.TileArray{Float32, 1, Int32, spec1d}, ct.TileArray{Float32, 1, Int32, spec1d},
                           ct.Constant{Int, TILE_M}, ct.Constant{Int, TILE_N}}) do DW, DB, FINAL_DW, FINAL_DB, _TILE_M, _TILE_N
                bid_n = ct.bid(1)
                num_tiles = ct.num_tiles(DW, 2, (_TILE_N, _TILE_M))

                dw = zeros(Float32, (_TILE_N, _TILE_M))
                db = zeros(Float32, (_TILE_N, _TILE_M))
                for i in Int32(1):num_tiles
                    dw = dw .+ ct.load(DW, (bid_n, i), (_TILE_N, _TILE_M); padding_mode=ct.PaddingMode.Zero)
                    db = db .+ ct.load(DB, (bid_n, i), (_TILE_N, _TILE_M); padding_mode=ct.PaddingMode.Zero)
                end

                sum_dw = sum(dw; dims=2)
                sum_db = sum(db; dims=2)

                ct.store(FINAL_DW, bid_n, sum_dw)
                ct.store(FINAL_DB, bid_n, sum_db)
                return
            end
        end
    end

    @testset "sequential for loops with shared accumulator value" begin
        # Regression test: Two sequential for loops where the second loop both:
        # 1. Uses a value computed from the first loop's reduction
        # 2. Has its own accumulator (loop-carried value)
        #
        # This pattern appears in LayerNorm forward pass where:
        # - First loop computes mean/variance
        # - Second loop normalizes using those computed values while accumulating
        #
        # Test: Sequential for loops where the second loop uses a value computed from
        # the first loop's result AND has its own loop-carried accumulator.
        # This exercises correct SSA index storage across multiple ForOps.
        spec = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec},
                           ct.Constant{Int,16}}) do out, inp, TILE_N
                bid = ct.bid(1)
                num_tiles = ct.num_tiles(inp, 1, (TILE_N,))

                # First loop: accumulate and reduce
                @check "for"
                acc = zeros(Float32, (TILE_N,))
                for i in Int32(1):num_tiles
                    tile = ct.load(inp, i, (TILE_N,); padding_mode=ct.PaddingMode.Zero)
                    acc = acc .+ tile
                end
                @check "reduce"
                sum_val = sum(acc; dims=1)

                # Second loop: use sum_val AND accumulate
                @check "for"
                acc2 = zeros(Float32, (TILE_N,))
                for i in Int32(1):num_tiles
                    tile = ct.load(inp, i, (TILE_N,); padding_mode=ct.PaddingMode.Zero)
                    @check "subf"
                    acc2 = acc2 .+ (tile .- sum_val)  # Uses sum_val from first loop
                end
                @check "reduce"
                @check "store_view_tko"
                ct.store(out, bid, sum(acc2; dims=1))

                return
            end
        end
    end

    @testset "closure with non-inferrable capture (short-circuit && regression)" begin
        # Regression: when a closure captures a tile of unknown type (e.g. the
        # result of `iota` with a non-const shape), Julia inlines
        # `_typeof_captured_variable(t) = t isa Type && has_free_typevars(t) ?
        # typeof(t) : Typeof(t)` to materialize the closure type. The resulting
        # short-circuit `&&` CFG has a multi-pred merge tail (`Typeof`'s
        # implementation) that the structurizer must tail-duplicate. Before the
        # fix: `internal error: SSA values used but not defined: %21`.
        #
        # We stop at `code_structured` because the codegen step still rejects
        # the non-const `iota` shape — that's the upstream semantic error this
        # MWE was masking. The structurization itself must succeed.
        spec = ct.ArraySpec{1}(16, true)
        function k_closure_capture(out::ct.TileArray{UInt16, 1}, n::Int)
            pid = ct.bid(1)
            raw = ct.Intrinsics.iota((n,), UInt32)
            sh  = (n,)
            bcast() = ct.broadcast_to(ct.Tile(UInt32(8)), sh)
            shr()   = ct.Intrinsics.shri(raw, bcast(), ct.Signedness.Unsigned)
            a = ct.Intrinsics.trunci(raw,   UInt16)
            b = ct.Intrinsics.trunci(shr(), UInt16)
            t = cat(a, b; dims=1)
            ct.store(out, pid, t)
            return
        end
        @test ct.code_structured(k_closure_capture,
                                 Tuple{ct.TileArray{UInt16, 1, Int32, spec}, Int};
                                 optimize=false) isa Vector
    end

    @testset "loop-invariant load (manually hoisted)" begin
        # Test that a manually-hoisted loop-invariant load appears before the loop.
        # Pattern: Y[n, m] = X[n, m] * W[m], iterating over N-tiles.
        # W[bid_m] doesn't depend on the loop variable, so the user hoists it.
        spec2d = ct.ArraySpec{2}(16, true)
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            # W load must appear BEFORE the for loop
            @check "load_view_tko"
            @check "for %loopIdx in"
            # Inside the loop: only the X load
            @check "load_view_tko"
            @check "mulf"
            @check "store_view_tko"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d},
                           ct.TileArray{Float32,2,Int32,spec2d}, ct.Constant{Int,1024}}) do X, W, Y, TILE_N
                bid_m = ct.bid(1)
                num_tiles = ct.num_tiles(X, 1, (TILE_N, 1))
                # Hoisted: W load before loop
                w = ct.load(W; index=bid_m, shape=(1,))
                for j in Int32(1):num_tiles
                    x = ct.load(X; index=(j, bid_m), shape=(TILE_N, 1),
                                padding_mode=ct.PaddingMode.Zero)
                    y = x .* w
                    ct.store(Y; index=(j, bid_m), tile=y)
                end
                return
            end
        end
    end

    @testset "loop-invariant code that is unsafe to speculate" begin
        # Hoisting runs an operation even when the loop doesn't. Divisions by
        # a value that may be zero or -1, and loads without bounds checks, stay
        # in the loop; a division by another constant, and a checked view load,
        # don't.
        spec1d = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            @check "divi"
            @check "load_view_tko"
            @check_not "load_view_tko"
            @check "for %loopIdx in"
            @check "divi"
            @check "remi"
            @check "divi"
            @check "load_ptr_tko"
            @check "load_view_tko"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d},
                           Int32, Int32}) do a, b, n, m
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
        end
    end

    #=========================================================================
     Gather/Scatter Operations
    =========================================================================#
    @testset "gather/scatter" begin
        spec = ct.ArraySpec{1}(16, true)

        @testset "1D gather" begin
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                    pid = ct.bid(1)
                    # Create index tile (simple: just use arange)
                    @check "iota"
                    indices = ct.arange(16)
                    # Gather from array
                    @check "offset"
                    @check "load_ptr_tko"
                    tile = ct.gather(a, indices)
                    ct.store(b, pid, tile)
                    return
                end
            end
        end

        @testset "1D scatter" begin
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                    pid = ct.bid(1)
                    # Load tile
                    tile = ct.load(a, pid, (16,))
                    # Create index tile (simple: just use arange)
                    @check "iota"
                    indices = ct.arange(16)
                    # Scatter to array
                    @check "offset"
                    @check "store_ptr_tko"
                    ct.scatter(b, indices, tile)
                    return
                end
            end
        end

        @testset "1D gather with Int indices" begin
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                    pid = ct.bid(1)
                    # Use Int (Int64) to test type conversion
                    @check "iota"
                    indices = ct.arange(16; dtype=Int)
                    # Should convert to Int32 internally
                    @check "trunci"
                    @check "offset"
                    @check "load_ptr_tko"
                    tile = ct.gather(a, indices)
                    ct.store(b, pid, tile)
                    return
                end
            end
        end

        @testset "1D scatter with Int indices" begin
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    # Use Int (Int64) to test type conversion
                    @check "iota"
                    indices = ct.arange(16; dtype=Int)
                    # Should convert to Int32 internally
                    @check "trunci"
                    @check "offset"
                    @check "store_ptr_tko"
                    ct.scatter(b, indices, tile)
                    return
                end
            end
        end

        @testset "masked gather: shared 1-based index survives comparison rewrite" begin
            # `c` is used in both the mask comparison and the gather. The rewrite
            # rule `x + 1 ≤ y => x < y` must not mutate the shared addi,
            # otherwise the gather sees the wrong index
            @test @filecheck implicit_check_not="less_than_or_equal" begin
                @check_label "entry"
                @check "cmpi less_than [[C:%[^,]+]], {{[^,]+}}, signed"
                @check_not "subi [[C]],"
                @check "load_ptr_tko"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec},
                                 ct.TileArray{Float32,1,Int32,spec},
                                 Int32}) do a, b, lim
                    pid = ct.bid(1)
                    off = (pid - Int32(1)) * Int32(16)
                    c = off .+ ct.arange(16)
                    mask = c .≤ lim
                    tile = ct.gather(a, c; mask)
                    ct.store(b, pid, tile)
                    return
                end
            end
        end

        @testset "masked gather: decoy addi sharing an operand is not clobbered" begin
            # `d = s + s` shares operand `s` with the addi the comparison rule
            # matches (`c = s + arange`), and precedes it in the use index. A
            # rewrite of the mask comparison must leave `d` intact: the gather
            # must still index off `addi(s, s)`, not off the rewritten mask
            # operand `addi(s, iota)`.
            @test @filecheck implicit_check_not="less_than_or_equal" begin
                @check_label "entry"
                @check "[[S:%[^ ]+]] = addi [[U:%[^,]+]], [[U]] :"
                @check "[[D:%[^ ]+]] = addi [[S]], [[S]] :"
                @check_dag "cmpi less_than"
                @check_dag "subi [[D]],"
                @check "load_ptr_tko"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec},
                                 ct.TileArray{Float32,1,Int32,spec},
                                 Int32}) do a, b, lim
                    pid = ct.bid(1)
                    u = ct.arange(16)
                    s = u .+ u
                    d = s + s
                    c = s + ct.arange(16)
                    mask = c .≤ lim
                    tile = ct.gather(a, d; mask)
                    ct.store(b, pid, tile)
                    return
                end
            end
        end

        @testset "contiguous-axis stride folds out of 2D gather offset" begin
            spec_out = ct.ArraySpec{1}(16, true)

            # Contiguous 2D source: stride[1]=1 statically, the muli for axis-1
            # folds away. Exactly one muli (for axis-2 stride) survives.
            spec2d_c = ct.ArraySpec{2}(16, true)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d_c},
                                 ct.TileArray{Float32,1,Int32,spec_out}}) do a, b
                    pid = ct.bid(1)
                    i0 = ct.arange(16)
                    i1 = ct.arange(16)
                    tile = ct.gather(a, (i0, i1))
                    ct.store(b, pid, tile)
                    return
                end
                @check "muli"
                @check_not "muli"
            end

            # Sibling: non-contiguous keeps both stride multiplies.
            # Confirms the fold is gated on `Spec.contiguous`, not unconditional.
            spec2d_nc = ct.ArraySpec{2}(16, false)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d_nc},
                                 ct.TileArray{Float32,1,Int32,spec_out}}) do a, b
                    pid = ct.bid(1)
                    i0 = ct.arange(16)
                    i1 = ct.arange(16)
                    tile = ct.gather(a, (i0, i1))
                    ct.store(b, pid, tile)
                    return
                end
                @check "muli"
                @check "muli"
            end
        end
    end

    #=========================================================================
     Type Validation
    =========================================================================#
    @testset "type validation" begin
        spec = ct.ArraySpec{1}(16, true)

        @testset "binary op type mismatch errors in Julia" begin
            @test_throws ct.CodegenErrors code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                pid = ct.bid(1)  # Int32
                ct.Intrinsics.addi(pid, Int64(1))
                return
            end
        end
    end

    @testset "deferred error aggregation" begin
        spec = ct.ArraySpec{1}(16, true)
        trycompile(f, tt) = try
            code_tiled(f, tt)
            nothing
        catch e
            e
        end

        @testset "independent errors all reported, in program order" begin
            err = trycompile(Tuple{ct.TileArray{Float32,1,Int32,spec}, Int, Int}) do a, n, m
                pid = ct.bid(1)
                ct.store(a, pid, ct.fill(1f0, (n,)))
                ct.store(a, pid, ct.fill(2f0, (m,)))
                return
            end
            @test err isa ct.CodegenErrors
            @test length(err.errors) == 2
            @test all(e -> occursin("compile-time constant", e.msg), err.errors)
            # stacks are outermost→innermost; [1] is the kernel frame
            @test err.errors[1].stack[1].line < err.errors[2].stack[1].line
        end

        @testset "cascading errors suppressed" begin
            # Failures on values derived from an already-failed statement are
            # cascades; only the root cause is reported.
            err = trycompile(Tuple{ct.TileArray{Float32,1,Int32,spec}, Int}) do a, n
                pid = ct.bid(1)
                t = ct.fill(1f0, (n,))
                ct.store(a, pid, t + t)
                return
            end
            @test err isa ct.CodegenErrors
            @test length(err.errors) == 1
            @test occursin("compile-time constant", err.errors[1].msg)
        end

        @testset "duplicate reports from one kernel statement deduplicated" begin
            # The same problem hit on several inlined lines of a single kernel
            # statement is reported once.
            fill_twice(a, pid, n) = begin
                ct.store(a, pid, ct.fill(1f0, (n,)))
                ct.store(a, pid, ct.fill(2f0, (n,)))
                nothing
            end
            err = trycompile(Tuple{ct.TileArray{Float32,1,Int32,spec}, Int}) do a, n
                fill_twice(a, ct.bid(1), n)
                return
            end
            @test err isa ct.CodegenErrors
            @test length(err.errors) == 1
        end

        @testset "internal compiler errors retain their cause" begin
            cause = try
                error("deliberate internal error")
            catch err
                CapturedException(err, catch_backtrace())
            end
            err = ct.InternalCompilerError(ct.SourceLocation[], cause)
            rendered = sprint(showerror, err)
            @test occursin("deliberate internal error", rendered)
            @test occursin("Stacktrace:", rendered)
        end
    end

    @testset "Julia throws" begin
        @testset "conditional throw lowers to a runtime assertion" begin
            @test @filecheck begin
                @check "assert {{.*}}ArgumentError: x must be positive"
                code_tiled(Tuple{Int32}) do x
                    x > Int32(0) || throw(ArgumentError("x must be positive"))
                    return
                end
            end
        end

        @testset "conditional singleton exception uses showerror" begin
            @test @filecheck begin
                @check "assert {{.*}}DivideError: integer division error"
                code_tiled(Tuple{Int32}) do x
                    x != Int32(0) || throw(DivideError())
                    return
                end
            end
        end

        @testset "throw guarded by a bounds check" begin
            @test @filecheck begin
                @check "assert {{.*}}ArgumentError: out of range"
                code_tiled(Tuple{Int32}) do x
                    @inline function checked(y)
                        @boundscheck y > Int32(100) && throw(ArgumentError("out of range"))
                        return
                    end
                    checked(x)
                    return
                end
            end
        end

        @testset "exception type defined after loading cuTile" begin
            @test @filecheck begin
                @check "assert {{.*}}LateError: code 7"
                code_tiled(Tuple{Int32}) do x
                    x > Int32(0) || throw(LateError(7))
                    return
                end
            end
        end

        @testset "assertion in a foldable helper whose result is unused" begin
            # `:foldable` asserts that a function has no side effects, not that
            # it cannot throw, so the call must keep its assertion.
            @test @filecheck begin
                @check "assert {{.*}}x must be positive"
                code_tiled(Tuple{Int32}) do x
                    Base.@assume_effects :foldable function positive(y)
                        ct.@assert y > Int32(0) "x must be positive"
                        return y
                    end
                    positive(x)
                    return
                end
            end
        end

        @testset "message that interpolates constants" begin
            @test @filecheck begin
                @check "assert {{.*}}unsupported operator - for Float32"
                code_tiled(Tuple{Int32}) do x
                    x > Int32(0) || error("unsupported operator $(-) for $Float32")
                    return
                end
            end
        end

        @testset "message that interpolates a value with its own `show`" begin
            @test @filecheck begin
                @check "assert {{.*}}unsupported late operator"
                code_tiled(Tuple{Int32}) do x
                    x > Int32(0) || error("unsupported $(LateOp())")
                    return
                end
            end
        end

        @testset "runtime-dependent message falls back to the exception type" begin
            @test @filecheck begin
                @check "assert {{.*}}ArgumentError was thrown"
                code_tiled(Tuple{Int32}) do x
                    x > Int32(0) || throw(ArgumentError("invalid value $x"))
                    return
                end
            end
        end

        # Julia evaluates a call on constant arguments at compile time and, if
        # it throws, leaves the call typed `Union{}` followed by `unreachable`.
        @testset "call that throws on constant arguments" begin
            spec = ct.ArraySpec{1}(16, true)
            @test_throws "InexactError: trunc(Int8, 300)" code_tiled(
                    Tuple{ct.TileArray{Int8,1,Int32,spec}, ct.Constant{Int,300}}) do a, c
                t = ct.load(a, 1, (16,))
                ct.store(a, 1, map(x -> x + Int8(Int16(c)), t))
                return
            end

            # A constant kernel argument.
            @test_throws "InexactError: Int32(3.5f0)" code_tiled(
                    Tuple{ct.TileArray{Int32,1,Int32,spec}, ct.Constant{Float32,3.5f0}}) do a, c
                ct.store(a, 1, ct.load(a, 1, (16,)) .+ Int32(c))
                return
            end

            @test @filecheck begin
                @check "assert {{.*}}OverflowError: 2147483647 + 1 overflowed for type Int32"
                code_tiled(Tuple{Int32}) do x
                    if x < Int32(0)
                        Base.Checked.checked_add(typemax(Int32), Int32(1))
                    end
                    return
                end
            end

            # A builtin inferred `Union{}`, which can't be evaluated again here
            # (it takes the unresolved bounds-check flag).
            @test_throws "getfield(::Tuple{Int32, Int32}, ::Int64" code_tiled(Tuple{Int32}) do x
                (x, Int32(1))[4]
                return
            end

            # `Union{}` also covers calls that don't terminate, or that Julia
            # didn't evaluate: those remain unsupported.
            @test_throws "Unsupported function call during Tile IR compilation: spin" code_tiled(
                    Tuple{Int32}) do x
                x < Int32(0) && spin(x)
                return
            end
            @test_throws "Unsupported function call during Tile IR compilation: signed_or_int32" code_tiled(
                    Tuple{Int32}) do x
                x < Int32(0) && invoke(signed_or_int32, Tuple{Signed}, Int32(77))
                return
            end
        end
    end

    @testset "method error detection" begin
        spec = ct.ArraySpec{1}(16, true)

        isdefined(Core, :throw_methoderror) &&
        @testset "mismatched tile shapes with + produces MethodError" begin
            spec2d = ct.ArraySpec{2}(16, true)
            @test_throws "Unsupported function call during Tile IR compilation" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile_a = ct.load(a, pid, (4, 8))
                    tile_b = ct.load(a, pid, (8, 4))
                    Base.donotdelete(tile_a + tile_b)
                    return
                end
            end
        end

        isdefined(Core, :throw_methoderror) &&
        @testset "no matching method produces MethodError" begin
            only_ints(x::Int) = x
            @test_throws "Unsupported function call during Tile IR compilation" begin
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    tile = ct.load(a, ct.bid(1), (16,))
                    only_ints(tile)
                    return
                end
            end
        end

        # Without an error, the call and everything after it would be dropped (#385).
        @testset "intrinsic call without a matching method" begin
            TA = ct.TileArray{Float32,1,Int32,spec}

            # A wrong number of arguments.
            @test_throws r"Unsupported function call .*addf with argument types" code_tiled(
                    Tuple{TA}) do a
                ct.store(a, 1, ct.Intrinsics.addf(ct.load(a, 1, (16,))))
                return
            end
            @test_throws r"Unsupported function call .*maxf with argument types" code_tiled(
                    Tuple{TA}) do a
                t = ct.load(a, 1, (16,))
                ct.store(a, 1, ct.Intrinsics.maxf(t, t))
                return
            end

            # Neither the result nor the effects of the intrinsic hide the error.
            @test_throws r"Unsupported function call .*addf with argument types" code_tiled(
                    Tuple{TA}) do a
                t = ct.load(a, 1, (16,))
                ct.Intrinsics.addf(t)
                ct.store(a, 1, t)
                return
            end
            @test_throws r"Unsupported function call .*fpmode_begin" code_tiled(Tuple{}) do
                ct.Intrinsics.fpmode_begin()
                return
            end

            # Arguments of the wrong type.
            @test_throws r"Unsupported function call .*addi with argument types" code_tiled(
                    Tuple{TA}) do a
                t = ct.load(a, 1, (16,))
                ct.store(a, 1, ct.Intrinsics.addi(t, t))
                return
            end

            @test_throws r"Unsupported function call .*reduce with argument types" code_tiled(
                    Tuple{TA}) do a
                ct.Intrinsics.reduce((ct.load(a, 1, (16,)),), "axis")
                return
            end
            @test_throws r"Unsupported function call .*scan with argument types" code_tiled(
                    Tuple{TA}) do a
                ct.Intrinsics.scan((ct.load(a, 1, (16,)),), 0, +, (0f0,))
                return
            end

            # The function to reduce with isn't inferred, so it can't fail first.
            invalid_permute(x, y) = (ct.Intrinsics.permute(ct.arange(4), (1,)),)
            @test_throws r"Unsupported function call .*reduce with argument types" code_tiled(
                    Tuple{TA}) do a
                ct.Intrinsics.reduce((ct.load(a, 1, (16,)),), 0, invalid_permute)
                return
            end

            # In a branch, it is reported when it is reached.
            @test @filecheck begin
                @check "if"
                @check "assert {{.*}}Unsupported function call {{.*}}addf with argument types"
                code_tiled(Tuple{TA}) do a
                    t = ct.load(a, 1, (16,))
                    if ct.bid(1) > 2
                        ct.store(a, 1, ct.Intrinsics.addf(t))
                    end
                    return
                end
            end
        end

        @testset "unsupported function produces clear error" begin
            # `write(::IO, ::Tile)` resolves at Julia level (matches the
            # generic `write(::IO, ::Any)` method) but has no Tile IR
            # overlay — codegen surfaces "Unsupported function call".
            # `Base.devnull` is `const`, so it's usable as the IO arg
            # without pulling in a non-`const` global like `stdout`.
            @test_throws "Unsupported function call during Tile IR compilation" begin
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    tile = ct.load(a, ct.bid(1), (16,))
                    write(devnull, tile)
                    return
                end
            end
        end

        @testset "non-`const` global produces clear error" begin
            # Kernels can't dynamically read mutable host module
            # bindings — `emit_value!(::GlobalRef)` errors strictly
            # when the binding isn't statically known.
            @test_throws "non-`const` global" begin
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    tile = ct.load(a, ct.bid(1), (16,))
                    write(stdout, tile)
                    return
                end
            end
        end

        @testset "non-`const` global function broadcast over a tile" begin
            # Inference can't tell which function is called, so the types it
            # converts to are unknown to the analyses that run before codegen.
            mod = @eval module $(gensym())
                double(x) = x * Int32(2)
                increment(x) = x + Int32(1)
                f = rand() < 2 ? double : increment
                kernel(a) = ($ct.store(a, 1, f.($ct.load(a, 1, (16,)))); return)
            end
            excs = try
                code_tiled(mod.kernel, Tuple{ct.TileArray{Int32,1,Int32,spec}})
                []
            catch
                [entry.exception for entry in current_exceptions()]
            end
            # Only the diagnostics, not an exception that emission hit later.
            err = only(excs)
            @test err isa ct.CodegenErrors
            @test occursin(r"non-`const` global .*\.f is not supported", first(err.errors).msg)
        end
    end

    #=========================================================================
     Tile Shape Validation
    =========================================================================#
    @testset "tile shape validation" begin
        spec = ct.ArraySpec{1}(16, true)
        spec2d = ct.ArraySpec{2}(16, true)

        @testset "non-power-of-2 load shape rejected" begin
            @test_throws "load: tile dimension 1 must be a power of 2, got 3" begin
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    ct.load(a, ct.bid(1), (3,))
                end
            end
        end

        @testset "non-power-of-2 fill shape rejected" begin
            @test_throws "fill: tile dimension 1 must be a power of 2, got 5" begin
                code_tiled(Tuple{}) do
                    zeros(Float32, (5,))
                end
            end
        end

        @testset "non-power-of-2 arange shape rejected" begin
            @test_throws "iota: tile dimension 1 must be a power of 2, got 7" begin
                code_tiled(Tuple{}) do
                    ct.arange(7)
                end
            end
        end

        @testset "non-power-of-2 reshape target rejected" begin
            @test_throws "reshape: tile dimension 1 must be a power of 2, got 3" begin
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    tile = ct.load(a, ct.bid(1), (16,))
                    reshape(tile, (3,))
                end
            end
        end

        @testset "zero dimension rejected" begin
            @test_throws "load: tile dimension 1 must be positive, got 0" begin
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    ct.load(a, ct.bid(1), (0,))
                end
            end
        end

        @testset "negative dimension rejected" begin
            @test_throws "fill: tile dimension 1 must be positive, got -4" begin
                code_tiled(Tuple{}) do
                    zeros(Float32, (-4,))
                end
            end
        end

        @testset "valid power-of-2 shapes accepted" begin
            # These should not throw - test a few key sizes
            code_tiled(devnull, a -> (ct.store(a, ct.bid(1), ct.load(a, ct.bid(1), (16,))); return),
                       Tuple{ct.TileArray{Float32,1,Int32,spec}})
            code_tiled(devnull, a -> (ct.store(a, ct.bid(1), ct.load(a, ct.bid(1), (32,))); return),
                       Tuple{ct.TileArray{Float32,1,Int32,spec}})
            code_tiled(devnull, a -> (ct.store(a, ct.bid(1), ct.load(a, ct.bid(1), (128,))); return),
                       Tuple{ct.TileArray{Float32,1,Int32,spec}})
        end

        @testset "extract index out of bounds rejected" begin
            @test_throws "extract: slice index 3 out of bounds in dimension 2" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tile = ct.load(a, (ct.bid(1), 1), (4, 8))
                    ct.extract(tile, (2, 3), (2, 4))
                end
            end
        end

        @testset "extract index that does not fit in Int32 rejected" begin
            @test_throws "out of bounds in dimension 1" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tile = ct.load(a, (1, 1), (4, 8))
                    Base.donotdelete(ct.extract(tile, (4294967297, 1), (2, 4)))
                    return
                end
            end
        end

        @testset "constant extract index out of bounds rejected next to a run-time one" begin
            @test_throws "extract: slice index 3 out of bounds in dimension 2" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, Int32}) do a, i
                    tile = ct.load(a, (1, 1), (4, 8))
                    Base.donotdelete(ct.extract(tile, (i, 3), (2, 4)))
                    return
                end
            end
        end

        @testset "tile element index out of bounds rejected" begin
            @test_throws "slice index 5 out of bounds in dimension 1" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tile = ct.load(a, (1, 1), (4, 8))
                    Base.donotdelete(tile[5, 1])
                    return
                end
            end
            @test_throws "tile index 5 out of bounds in dimension 1" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tile = ct.load(a, (1, 1), (4, 8))
                    ct.store(a, (1, 1), Base.setindex(tile, 0f0, 5, 1))
                    return
                end
            end
            @test_throws "tile index 0 out of bounds in dimension 2" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, Int32}) do a, i
                    tile = ct.load(a, (1, 1), (4, 8))
                    ct.store(a, (1, 1), Base.setindex(tile, 0f0, i, 0))
                    return
                end
            end
        end

        @testset "extract shape not dividing input rejected" begin
            @test_throws "extract: input shape (4, 8) is not divisible by extract shape (4, 16)" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tile = ct.load(a, (ct.bid(1), 1), (4, 8))
                    ct.extract(tile, (1, 1), (4, 16))
                end
            end
        end

        @testset "multi-dim: all dimensions must be pow2" begin
            @test_throws "load: tile dimension 2 must be a power of 2, got 3" begin
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    ct.load(a, (ct.bid(1), 1), (4, 3))
                end
            end
        end
    end

    #=========================================================================
     Constant Folding
    =========================================================================#
    @testset "constant folding" begin
        spec = ct.ArraySpec{1}(16, true)

        # XXX: This test verifies that store() returns the tile to enable constant
        # folding. If this test fails after removing `return tile` from store(),
        # Julia's optimizer will emit subi operations for constant index math.
        # See operations.jl store() for the workaround.
        @testset "store with constant index folds subtraction" begin
            @test @filecheck begin
                @check_label "entry"
                @check "load_view_tko"
                # Verify no subi appears between load and store - constant 1-1 should fold to 0
                @check_not "subi"
                @check "store_view_tko"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    idx = Int32(1)
                    tile = ct.load(a, idx, (16,))
                    ct.store(a, idx, tile)
                    return
                end
            end
        end

        @testset "float constant addition folds through addf" begin
            @test @filecheck begin
                @check_label "entry"
                @check_not "addf"
                @check "constant <f32: 5"
                @check "mulf"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    scale = 2.0f0 + 3.0f0
                    Base.donotdelete(tile .* scale)
                    return
                end
            end
        end

        @testset "integer constant subtraction folds through subi" begin
            @test @filecheck begin
                @check_label "entry"
                @check_not "subi"
                @check "load_view"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    idx = Int32(5) - Int32(2)
                    tile = ct.load(a, idx, (16,))
                    Base.donotdelete(tile)
                    return
                end
            end
        end

        @testset "float constant multiplication folds through mulf" begin
            @test @filecheck begin
                @check_label "entry"
                @check "constant <f32: 6.000000e+00> : tile<16xf32>"
                @check "mulf"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    scale = 2.0f0 * 3.0f0
                    Base.donotdelete(tile .* scale)
                    return
                end
            end
        end
    end
end

#=============================================================================
 External Constants (GlobalRef handling)
=============================================================================#

# Constants defined outside the kernel (module-level `const`) appear as GlobalRef
# nodes in Julia IR. These must emit proper ConstantOp for numeric types,
# not ghost values (which produce nothing in the bytecode).

const _CODEGEN_TEST_FLOAT32 = Float32(1 / log(2))
const _CODEGEN_TEST_FLOAT64 = 3.14159

@testset "External Constants" begin
    spec1d = ct.ArraySpec{1}(16, true)

    @testset "external Float32 constant in arithmetic" begin
        # Bug 1: GlobalRef for Float32 must emit ConstantOp, not a ghost value.
        # Previously, emit_value!(ctx, ::GlobalRef) wrapped all values as ghosts,
        # causing MulFOp to receive `nothing` instead of a bytecode Value.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "constant <f32"
                @check "mulf"
                Base.donotdelete(tile * _CODEGEN_TEST_FLOAT32)
                return
            end
        end
    end

    @testset "external Float64 constant in arithmetic" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float64,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "constant <f64"
                @check "mulf"
                Base.donotdelete(tile * _CODEGEN_TEST_FLOAT64)
                return
            end
        end
    end

    @testset "external constant assigned to local variable" begin
        # Bug 2: a GlobalRef bound to a local variable was emitted as nothing.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                local_const = _CODEGEN_TEST_FLOAT32
                @check "constant <f32"
                @check "mulf"
                Base.donotdelete(tile * local_const)
                return
            end
        end
    end

    @testset "scalar arg multiplied by external constant" begin
        # Regression test for issue #77: scalar × global constant failed
        # because encode_MulFOp! received Nothing from the ghost-wrapped GlobalRef.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, scale
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "constant <f32"
                @check "mulf"
                total_scale = scale * _CODEGEN_TEST_FLOAT32
                @check "broadcast"
                @check "mulf"
                Base.donotdelete(tile .* total_scale)
                return
            end
        end
    end

    @testset "external constant as first operand in scalar addition" begin
        # Regression test for issue #77: global constant used in scalar arithmetic
        # must emit a ConstantOp, not a ghost value. Tests GlobalRef as the first
        # operand (LHS) to cover both operand positions.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, offset
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "constant <f32"
                @check "addf"
                total = _CODEGEN_TEST_FLOAT32 + offset
                @check "broadcast"
                @check "addf"
                Base.donotdelete(tile .+ total)
                return
            end
        end
    end
end

#=============================================================================
 Entry Hints (kernel-level optimization hints)
=============================================================================#

@testset "Entry Hints" begin
    # Common ArraySpecs for tests
    spec1d = ct.ArraySpec{1}(16, true)

    @testset "num_ctas only" begin
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 4}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas=4) do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "occupancy only" begin
        @test @filecheck begin
            @check "optimization_hints=<default = {occupancy = 8}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", occupancy=8) do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "both hints" begin
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 2, occupancy = 4}"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3", num_ctas=2, occupancy=4) do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "no hints" begin
        # sm_arch without hints still emits optimization_hints with an empty dict
        # (matching Python cuTile, which always emits the target architecture).
        @test @filecheck begin
            @check "optimization_hints=<default = {}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "legacy arch keying on v13.2" begin
        # Pre-13.3 bytecode keys hints by the resolved target architecture
        # instead of "default".
        @test @filecheck begin
            @check "optimization_hints=<sm_120 = {num_cta_in_cga = 4}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0",
                          num_ctas=4, bytecode_version=v"13.2") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t)
                return nothing
            end
        end

        @test @filecheck begin
            @check "load_view_tko"
            @check "optimization_hints = <sm_120 = {latency = 5}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0",
                          bytecode_version=v"13.2") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,); latency=5)
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "num_ctas validation" begin
        # Too small
        @test_throws "num_ctas must be" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas=0)
        end

        # Too large
        @test_throws "num_ctas must be" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas=17)
        end

        # Not power of 2
        @test_throws "num_ctas must be" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas=3)
        end

        @test_throws "num_ctas must be" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas=5)
        end

        # Valid values should succeed
        for num_ctas in [1, 2, 4, 8, 16]
            @test @filecheck begin
                @check "num_cta_in_cga = $(num_ctas)"
                ct.code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas)
            end
        end
    end

    @testset "occupancy validation" begin
        # Too small
        @test_throws "occupancy must be" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", occupancy=0)
        end

        # Too large
        @test_throws "occupancy must be" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", occupancy=33)
        end

        # Valid boundaries
        @test @filecheck begin
            @check "occupancy = 1"
            ct.code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", occupancy=1)
        end

        @test @filecheck begin
            @check "occupancy = 32"
            ct.code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.3", occupancy=32)
        end
    end

    @testset "num_worker_warps" begin
        @test_throws "num_worker_warps=2 requires Tile IR bytecode v13.5+" begin
            code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.4", num_worker_warps=2)
        end

        if ct.bytecode_version() >= v"13.5"
            @test @filecheck begin
                @check "num_worker_warps_per_cta = 1"
                ct.code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.5", num_worker_warps=1)
            end
            @test @filecheck begin
                @check "num_worker_warps_per_cta = 32"
                ct.code_tiled((a) -> nothing, Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"10.0", bytecode_version=v"13.5", num_worker_warps=32)
            end
        end
    end

    @testset "ct.@compiler_options" begin
        # Single kernel with multiple ByTarget hints to exercise all resolution paths
        function _kernel_hints(a::ct.TileArray{Float32,1})
            ct.@compiler_options num_ctas=ct.ByTarget(v"10.0" => 4; default=2) occupancy=ct.ByTarget(v"10.0" => 16)
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.store(a, pid, t)
            return nothing
        end

        argtypes = Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}

        # Matching arch: both ByTarget hints resolve
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 4, occupancy = 16}>"
            ct.code_tiled(_kernel_hints, argtypes; sm_arch=v"10.0", bytecode_version=v"13.3")
        end

        # Non-matching arch: num_ctas falls back to default=2, occupancy absent (no default)
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 2}>"
            @check_not "occupancy"
            ct.code_tiled(_kernel_hints, argtypes; sm_arch=v"12.0", bytecode_version=v"13.3")
        end

        # Explicit kwarg overrides @compiler_options meta
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 8, occupancy = 16}>"
            ct.code_tiled(_kernel_hints, argtypes; sm_arch=v"10.0", bytecode_version=v"13.3", num_ctas=8)
        end

        # Repeating an earlier call exercises cache reuse — if the cache returned
        # stale results from a different shard, FileCheck would catch the mismatch.
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 4, occupancy = 16}>"
            ct.code_tiled(_kernel_hints, argtypes; sm_arch=v"10.0", bytecode_version=v"13.3")
        end

        # Plain scalar hint (no ByTarget)
        function _kernel_plain_hint(a::ct.TileArray{Float32,1})
            ct.@compiler_options num_ctas=4
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.store(a, pid, t)
            return nothing
        end

        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 4}>"
            ct.code_tiled(_kernel_plain_hint, argtypes; sm_arch=v"10.0", bytecode_version=v"13.3")
        end

        # Plain scalar resolves the same on any arch
        @test @filecheck begin
            @check "optimization_hints=<default = {num_cta_in_cga = 4}>"
            ct.code_tiled(_kernel_plain_hint, argtypes; sm_arch=v"12.0", bytecode_version=v"13.3")
        end

        # ByTarget with only a default (no matching arch-specific entries)
        function _kernel_default_only(a::ct.TileArray{Float32,1})
            ct.@compiler_options occupancy=ct.ByTarget(v"99.0" => 1; default=12)
            pid = ct.bid(1)
            t = ct.load(a, pid, (16,))
            ct.store(a, pid, t)
            return nothing
        end

        @test @filecheck begin
            @check "optimization_hints=<default = {occupancy = 12}>"
            ct.code_tiled(_kernel_default_only, argtypes; sm_arch=v"10.0", bytecode_version=v"13.3")
        end

        @test @filecheck begin
            @check "optimization_hints=<default = {occupancy = 12}>"
            ct.code_tiled(_kernel_default_only, argtypes; sm_arch=v"12.0", bytecode_version=v"13.3")
        end
    end
end

#=============================================================================
 Load / Store Hints (operation-level optimization hints)
=============================================================================#

@testset "Load / Store Optimization Hints" begin
    # Common ArraySpecs for tests
    spec1d = ct.ArraySpec{1}(16, true)

    @testset "latency only on load" begin
        @test @filecheck begin
            @check "load_view_tko"
            @check "optimization_hints = <default = {latency = 5}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,); latency=5)
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "allow_tma=false only on load" begin
        @test @filecheck begin
            @check "load_view_tko"
            @check "optimization_hints = <default = {allow_tma = false}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,); allow_tma=false)
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "both hints on load" begin
        @test @filecheck begin
            @check "load_view_tko"
            @check "optimization_hints = <default = {allow_tma = false, latency = 7}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,); latency=7, allow_tma=false)
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "latency only on store" begin
        @test @filecheck begin
            @check "store_view_tko"
            @check "optimization_hints = <default = {latency = 3}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t; latency=3)
                return nothing
            end
        end
    end

    @testset "allow_tma=false only on store" begin
        @test @filecheck begin
            @check "store_view_tko"
            @check "optimization_hints = <default = {allow_tma = false}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t; allow_tma=false)
                return nothing
            end
        end
    end

    @testset "both hints on store" begin
        @test @filecheck begin
            @check "store_view_tko"
            @check "optimization_hints = <default = {allow_tma = false, latency = 2}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,))
                ct.store(a, pid, t; allow_tma=false, latency=2)
                return nothing
            end
        end
    end

    @testset "latency validation" begin
        @test_throws "latency must be between 1 and 10" begin
            code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                ct.load(a, pid, (16,); latency=11)
            end
        end

        @test @filecheck begin
            @check "optimization_hints = <default = {latency = 8}>"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a
                pid = ct.bid(1)
                t = ct.load(a, pid, (16,); latency=8)
                ct.store(a, pid, t)
                return nothing
            end
        end
    end

    @testset "multiple operations with mixed hints" begin
        @test @filecheck begin
            # First load with latency
            @check "load_view_tko"
            @check "optimization_hints = <default = {latency = 5}>"
            # Second load with allow_tma=false
            @check "load_view_tko"
            @check "optimization_hints = <default = {allow_tma = false}>"
            # Third load with no hints
            @check "load_view_tko"
            @check_not "optimization_hints"
            ct.code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d},
                               ct.TileArray{Float32, 1, Int32, spec1d},
                               ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a, b, c
                pid = ct.bid(1)
                t1 = ct.load(a, pid, (16,); latency=5)
                t2 = ct.load(b, pid, (16,); allow_tma=false)
                t3 = ct.load(c, pid, (16,))
                result = t1 + t2 + t3
                ct.store(a, pid, result)
                return nothing
            end
        end
    end

    # Pointer-based operations (gather/scatter) with latency hints
    @testset "gather with latency hint" begin
        @test @filecheck begin
            @check "load_ptr_tko"
            @check "optimization_hints = <default = {latency = 3}>"
            code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}, ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a, b
                pid = ct.bid(1)
                indices = ct.arange(16)
                tile = ct.gather(a, indices; latency=3)
                ct.store(b, pid, tile)
                return nothing
            end
        end
    end

    @testset "scatter with latency hint" begin
        @test @filecheck begin
            @check "store_ptr_tko"
            @check "optimization_hints = <default = {latency = 5}>"
            code_tiled(Tuple{ct.TileArray{Float32, 1, Int32, spec1d}, ct.TileArray{Float32, 1, Int32, spec1d}}; sm_arch=v"12.0", bytecode_version=v"13.3") do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                indices = ct.arange(16)
                ct.scatter(b, indices, tile; latency=5)
                return nothing
            end
        end
    end
end

#=============================================================================
 Ghost Type Arguments
=============================================================================#

@testset "Non-Constant Ghost Type Arguments" begin
    spec = ct.ArraySpec{1}(16, true)

    @testset "Nothing argument" begin
        @test @filecheck begin
            @check_label "entry"
            @check "load_view_tko"
            @check "store_view_tko"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, Nothing}) do a, b, _
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                ct.store(b, pid, tile)
                return
            end
        end
    end

    @testset "Val argument" begin
        @test @filecheck begin
            @check_label "entry"
            @check "load_view_tko"
            @check "store_view_tko"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, Val{16}}) do a, b, _
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                ct.store(b, pid, tile)
                return
            end
        end
    end

    @testset "function singleton argument" begin
        # Ghost function types (e.g. typeof(+)) passed as kernel arguments
        # must be registered in the codegen context so that get_constant can
        # resolve them.
        @test @filecheck begin
            @check_label "entry"
            @check "addf"
            function _ghost_op_kernel(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, op)
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(b, pid, (16,))
                result = op.(tile_a, tile_b)
                ct.store(a, pid, result)
                return
            end
            code_tiled(_ghost_op_kernel, Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, typeof(+)})
        end
    end
end

#=============================================================================
 Constant Type Arguments
=============================================================================#

@testset "Constant Type Arguments" begin
    spec = ct.ArraySpec{1}(16, true)

    function _type_param_kernel(a, b, tile_size::Int, ::Type{T}) where T
        pid = ct.bid(1)
        tile = ct.load(a, pid, (tile_size,)) + zeros(T, (tile_size,))
        ct.store(b, pid, tile)
        return
    end

    @testset "Type parameter used in kernel body" begin
        @test @filecheck begin
            @check_label "entry"
            @check "load_view_tko"
            @check "addf"
            @check "store_view_tko"
            code_tiled(_type_param_kernel,
                       Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec},
                             ct.Constant{Int,16}, Type{Float32}})
        end
    end
end

#=============================================================================
 For Loops
=============================================================================#

@testset "For Loops" begin
    spec = ct.ArraySpec{1}(16, true)

    @testset "simple accumulation with for loop" begin
        @test @filecheck begin
            @check_label "entry"
            @check "loop"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, Int32}) do data, out, n_iters
                pid = ct.bid(1)
                acc = zeros(Float32, (16,))
                for i in Int32(1):n_iters
                    acc = acc .+ ct.load(data, i, (16,))
                end
                ct.store(out, pid, acc)
                return
            end
        end
    end

    @testset "for loop with broadcast add in loop body" begin
        @test @filecheck begin
            @check_label "entry"
            @check "loop"
            @check "addf"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}, Int32}) do data, out, n_iters
                pid = ct.bid(1)
                acc = zeros(Float32, (16,))
                for i in Int32(1):n_iters
                    tile = ct.load(data, i, (16,))
                    acc = acc .+ tile
                end
                ct.store(out, pid, acc)
                return
            end
        end
    end
end
