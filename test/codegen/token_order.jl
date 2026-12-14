# Codegen tests for `token_order_pass!`, focused on the loop-parallel store
# optimization: a store whose index tuple contains a provably injective
# affine function of the induction variable — on an array that cannot alias
# itself internally — may consume the pre-loop token instead of a
# loop-carried one (iterations write disjoint memory, so no WAW ordering is
# needed). Every other store must keep iteration-ordering tokens, observable
# as `iter_values` token carries on the `for` and a `join_tokens` feeding
# the store.

spec1d = ct.ArraySpec{1}(16, true, (0,), (16,))
# Same layout facts, but distinct indices may map to the same memory
# (e.g. a zero stride) — parallel stores must be disabled.
spec1d_aliasing = ct.ArraySpec{1}(16, true, (0,), (16,), true)
AT = ct.TileArray{Float32, 1, Int32, spec1d}
AT_aliasing = ct.TileArray{Float32, 1, Int32, spec1d_aliasing}

@testset "token_order — load/store memory ordering" begin
    @test @filecheck begin
        @check_label "entry"
        @check "load_view_tko acquire device"
        @check "store_view_tko release device"
        code_tiled(Tuple{AT, AT}) do a, b
            tile = ct.load(a, 1, (16,); memory_order=ct.MemoryOrder.Acquire,
                           memory_scope=ct.MemScope.Device)
            ct.store(b, 1, tile; memory_order=ct.MemoryOrder.Release,
                     memory_scope=ct.MemScope.Device)
            return
        end
    end

    @test_throws "invalid memory order" code_tiled(Tuple{AT}) do a
        Base.donotdelete(ct.load(a, 1, (16,); memory_order=ct.MemoryOrder.Release,
                                 memory_scope=ct.MemScope.Device))
        return
    end
    @test_throws "requires a memory scope" code_tiled(Tuple{AT}) do a
        ct.store(a, 1, ct.load(a, 1, (16,)); memory_order=ct.MemoryOrder.Release)
        return
    end
    @test_throws "cannot specify a memory scope" code_tiled(Tuple{AT}) do a
        Base.donotdelete(ct.load(a, 1, (16,); memory_scope=ct.MemScope.Device))
        return
    end
end

@testset "token_order — tokens are joined in program order" begin
    # The order must not follow the hashes of the token map's keys, which change
    # whenever cuTile is compiled: tuning records are keyed by the emitted code.
    # The loop carries the tokens of its two loads in the order they come, and
    # the release store joins the tokens of all five loads in that order.
    @test @filecheck begin
        @check_label "entry"
        @check "[[ROOT:%.+]] = make_token"
        @check "[[A:%.+]] = join_tokens [[ROOT]], %result_token"
        @check "[[B:%.+]] = join_tokens [[ROOT]], %result_token"
        @check "[[C:%.+]] = join_tokens [[ROOT]], %result_token"
        @check ", [[LD:%[^ ]+]] = load_view_tko"
        @check ", [[LE:%[^ ]+]] = load_view_tko"
        @check "for"
        @check "join_tokens %iterArg1, [[LD]] :"
        @check "join_tokens %iterArg2, [[LE]] :"
        @check "join_tokens [[ROOT]], [[A]], [[B]], [[C]], %for#1, %for#2 :"
        code_tiled(Tuple{AT, AT, AT, AT, AT, AT, Int32}) do a, b, c, d, e, f, n
            t = ct.load(c, 1, (16,)) + ct.load(a, 1, (16,)) + ct.load(e, 1, (16,))
            for i in 1:n
                t = t + ct.load(d, 1, (16,)) + ct.load(b, 1, (16,))
            end
            ct.store(f, 1, t; memory_order=ct.MemoryOrder.Release,
                     memory_scope=ct.MemScope.Device)
            return
        end
    end
end

@testset "token_order — identity IV store is loop-parallel" begin
    # `store(b, i, _)` lowers the index as `subi(iv, 1)` — injective, so the
    # store consumes the pre-loop token and the loop carries no tokens.
    @test @filecheck begin
        @check_label "entry"
        @check "[[TOK:%.+]] = make_token"
        @check_not "iter_values"
        @check "store_view_tko{{.*}}token = [[TOK]] :"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in 1:n
                t = ct.load(a, i, (16,))
                ct.store(b, i, t + t)
            end
            return
        end
    end
end

@testset "token_order — injective affine IV store is loop-parallel" begin
    # Odd multiplication is injective even when fixed-width arithmetic wraps.
    @test @filecheck begin
        @check_label "entry"
        @check "[[TOK:%.+]] = make_token"
        @check_not "iter_values"
        @check "store_view_tko{{.*}}token = [[TOK]] :"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in 1:n
                t = ct.load(a, i, (16,))
                ct.store(b, 3i, t + t)
            end
            return
        end
    end
end

@testset "token_order — even IV multiplier keeps token carry" begin
    # `muli` returns the low half of the product, so `2i` is not injective
    # over the full fixed-width integer domain.
    @test @filecheck begin
        @check_label "entry"
        @check "make_token"
        @check "iter_values"
        @check "[[JOIN:%.+]] = join_tokens"
        @check "store_view_tko{{.*}}token = [[JOIN]] :"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in 1:n
                t = ct.load(a, i, (16,))
                ct.store(b, 2i, t + t)
            end
            return
        end
    end
end

@testset "token_order — non-injective IV store keeps token carry" begin
    # `(i + 1) ÷ 2` maps two consecutive iterations to the same tile: the
    # stores WAW-race unless the loop keeps carrying an ordering token.
    @test @filecheck begin
        @check_label "entry"
        @check "make_token"
        @check "iter_values"
        @check "[[JOIN:%.+]] = join_tokens"
        @check "store_view_tko{{.*}}token = [[JOIN]] :"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in 1:n
                t = ct.load(a, i, (16,))
                ct.store(b, (i + 1) ÷ 2, t + t)
            end
            return
        end
    end
end

@testset "token_order — internally-aliasing array keeps token carry" begin
    # Even an identity-IV store may overlap across iterations when the
    # array itself can map distinct indices to the same memory.
    @test @filecheck begin
        @check_label "entry"
        @check "make_token"
        @check "iter_values"
        @check "[[JOIN:%.+]] = join_tokens"
        @check "store_view_tko{{.*}}token = [[JOIN]] :"
        code_tiled(Tuple{AT, AT_aliasing, Int32}) do a, b, n
            for i in 1:n
                t = ct.load(a, i, (16,))
                ct.store(b, i, t + t)
            end
            return
        end
    end
end

@testset "token_order — two stores on one array keep token carries" begin
    # Two stores per iteration on the same alias set are never parallel,
    # regardless of their indices.
    @test @filecheck begin
        @check_label "entry"
        @check "make_token"
        @check "iter_values"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in 1:n
                t = ct.load(a, i, (16,))
                ct.store(b, i, t)
                ct.store(b, i, t + t)
            end
            return
        end
    end
end

struct ArrayPair{A,B}
    src::A
    dst::B
end

@testset "token_order — arrays in a tuple argument get their own alias sets" begin
    # Loads through a tuple argument must not order the store to another
    # argument: no token is carried through the loop or joined for the store.
    @test @filecheck begin
        @check_label "entry"
        @check "[[TOK:%.+]] = make_token"
        @check_not "join_tokens"
        @check "store_view_tko{{.*}}token = [[TOK]] :"
        code_tiled(Tuple{Tuple{AT, AT}, AT, Int32}) do xs, out, n
            acc = zeros(Float32, (16,))
            for i in 1:n
                acc = acc .+ ct.load(xs[1], i, (16,)) .+ ct.load(xs[2], i, (16,))
            end
            ct.store(out, 1, acc)
            return
        end
    end
end

mutable struct MutableArrayPair{A,B}
    src::A
    dst::B
end

@testset "token_order — arrays in a mutable struct argument get their own alias sets" begin
    # The launch checks arrays inside any struct, mutable or not.
    @test @filecheck begin
        @check_label "entry"
        @check "[[TOK:%.+]] = make_token"
        @check_not "join_tokens"
        @check "store_view_tko{{.*}}token = [[TOK]] :"
        code_tiled(Tuple{MutableArrayPair{AT, AT}, AT, Int32}) do p, out, n
            acc = zeros(Float32, (16,))
            for i in 1:n
                acc = acc .+ ct.load(p.src, i, (16,)) .+ ct.load(p.dst, i, (16,))
            end
            ct.store(out, 1, acc)
            return
        end
    end
end

@testset "token_order — nested struct field store is loop-parallel" begin
    # The stored array sits at a nested field path; its spec still proves it
    # cannot alias internally, so the store consumes the pre-loop token.
    @test @filecheck begin
        @check_label "entry"
        @check "[[TOK:%.+]] = make_token"
        @check_not "iter_values"
        @check "store_view_tko{{.*}}token = [[TOK]] :"
        code_tiled(Tuple{ArrayPair{AT, Tuple{AT}}, Int32}) do p, n
            for i in 1:n
                t = ct.load(p.src, i, (16,))
                ct.store(p.dst[1], i, t + t)
            end
            return
        end
    end
end

@testset "token_order — accesses to one struct field stay ordered" begin
    # A load from the field a preceding store wrote must wait for that store.
    @test @filecheck begin
        @check_label "entry"
        @check "[[ST:%.+]] = store_view_tko"
        @check "[[JOIN:%.+]] = join_tokens [[ST]]"
        @check "load_view_tko{{.*}}token = [[JOIN]] :"
        code_tiled(Tuple{ArrayPair{AT, AT}}) do p
            ct.store(p.src, 1, ct.load(p.dst, 1, (16,)))
            ct.store(p.dst, 2, ct.load(p.src, 1, (16,)))
            return
        end
    end
end

@testset "token_order — overlapping arrays share an alias set" begin
    # With `a` and `b` in one launch-time overlap group, the load and store
    # are two operations on one alias set: the store waits for the load and
    # is not loop-parallel.
    k(a, b, n) = (for i in 1:n; ct.store(b, i, ct.load(a, i, (16,))); end; nothing)
    @test @filecheck begin
        @check_label "entry"
        @check "iter_values"
        @check "[[LOAD:%[a-z_0-9]+]] = load_view_tko"
        @check "[[JOIN:%[0-9]+]] = join_tokens {{.*}}[[LOAD]]"
        @check "store_view_tko{{.*}}token = %{{[1-9][0-9]*}} :"
        @check "continue"
        code_tiled(k, Tuple{AT, AT, Int32}; alias_groups=(((2, ()), (3, ())),))
    end
end

@testset "token_order — raw pointer arguments stay ordered" begin
    # The launch cannot check raw pointers for overlap, so an array built from
    # one must stay ordered against accesses through any other: the load
    # through `q` waits for the store through `p`.
    function rawptr_store_then_load(p, q, out::A) where {A}
        ct.store(A(p, (Int32(16),), (Int32(1),)), 1, ct.load(out, 1, (16,)) .+ 1f0)
        ct.store(out, 1, ct.load(A(q, (Int32(16),), (Int32(1),)), 1, (16,)))
        return
    end
    @test @filecheck begin
        @check_label "entry"
        @check "[[ST:%[0-9]+]] = store_view_tko"
        @check "[[JOIN:%[0-9]+]] = join_tokens [[ST]]"
        @check "load_view_tko{{.*}}token = [[JOIN]] :"
        code_tiled(rawptr_store_then_load, Tuple{Ptr{Float32}, Ptr{Float32}, AT})
    end
end

struct PointersAndArray{A}
    dst::Ptr{Float32}
    src::Ptr{Float32}
    out::A
end

@testset "token_order — raw pointer fields stay ordered" begin
    # Unlike array fields, pointer fields are not checked for overlap at
    # launch, so they do not get alias sets of their own, even inside a
    # struct whose array field does.
    function rawptr_fields_store_then_load(p::PointersAndArray{A}) where {A}
        ct.store(A(p.dst, (Int32(16),), (Int32(1),)), 1, ct.load(p.out, 1, (16,)) .+ 1f0)
        ct.store(p.out, 1, ct.load(A(p.src, (Int32(16),), (Int32(1),)), 1, (16,)))
        return
    end
    @test @filecheck begin
        @check_label "entry"
        @check "[[ST:%[0-9]+]] = store_view_tko"
        @check "[[JOIN:%[0-9]+]] = join_tokens [[ST]]"
        @check "load_view_tko{{.*}}token = [[JOIN]] :"
        code_tiled(rawptr_fields_store_then_load, Tuple{PointersAndArray{AT}})
    end
end

@testset "token_order — LICM moves an invariant load past unrelated stores" begin
    # The tokens a loop's memory operations produce and join order them without touching
    # memory, so a load whose token comes from before the loop leaves it...
    @test @filecheck begin
        @check_label "entry"
        @check "load_view_tko"
        @check "for"
        @check_not "load_view_tko"
        @check "store_view_tko"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in Int32(1):n
                ct.store(b, i, ct.load(a, 1, (16,)))
            end
            return
        end
    end
    # ... but not when a store in the loop may write what it reads: its token is then
    # carried by the loop
    @test @filecheck begin
        @check_label "entry"
        @check_not "load_view_tko"
        @check "iter_values"
        @check "load_view_tko"
        @check "store_view_tko"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            for i in Int32(1):n
                ct.store(a, i + Int32(1), ct.load(a, 1, (16,)))
            end
            return
        end
    end
end

@testset "token_order — the effects RegionIR's passes read" begin
    # After token threading a load and a store take tokens, so their order is carried by
    # them (`:ordered`); the operations that make and join tokens touch no memory.
    ir = first(only(ct.code_structured(Tuple{AT, AT, Int32}) do a, b, n
        for i in Int32(1):n
            ct.store(b, i, ct.load(a, 1, (16,)))
        end
        return
    end))
    of(name) = only(op for op in all_ops(ir) if string(ct.R.kind(ir, op)) == name)
    load, store = of("tile.load_partition_view"), of("tile.store_partition_view")
    @test ct.R.effects(ir, load) ==
          (; removable = true, speculatable = true, repeatable = true, memory = :ordered)
    @test ct.R.effects(ir, store) ==
          (; removable = false, speculatable = false, repeatable = false, memory = :ordered)
    @test !ct.R.interferes(ir, load, store)
    for op in all_ops(ir)
        string(ct.R.kind(ir, op)) in ("tile.make_token", "tile.join_tokens", "tile.token_result") &&
            @test ct.R.effects(ir, op).memory === :none
    end
    # the load left the loop
    @test parent(ir, load) == ct.R.ROOT
end

@testset "alias_groups" begin
    ptr(addr) = reinterpret(Ptr{Float32}, UInt(addr))
    arr(addr, n, stride=1) = AT(ptr(addr), (Int32(n),), (Int32(stride),))
    @test ct.alias_groups(arr(4096, 16), arr(8192, 16)) == ()
    @test ct.alias_groups(arr(4096, 16), arr(4096, 16)) == (((2, ()), (3, ())),)
    # adjacent ranges do not overlap; one shared element does
    @test ct.alias_groups(arr(4096, 16), arr(4096 + 64, 16)) == ()
    @test ct.alias_groups(arr(4096, 16), arr(4096 + 60, 16)) == (((2, ()), (3, ())),)
    # empty arrays overlap nothing
    @test ct.alias_groups(arr(4096, 0), arr(4096, 16)) == ()
    # leaves inside tuples and structs, and transitively overlapping groups
    @test ct.alias_groups((arr(4096, 16), arr(8192, 16)), arr(4096 + 32, 16)) ==
          (((2, (1,)), (3, ())),)
    @test ct.alias_groups(arr(4096, 16), arr(4096 + 60, 16), arr(4096 + 120, 16),
                          arr(65536, 16)) == (((2, ()), (3, ()), (4, ())),)
    # interleaved strided views count as overlapping: ranges are conservative
    @test ct.alias_groups(arr(4096, 8, 2), arr(4100, 8, 2)) == (((2, ()), (3, ())),)

    # the per-launch labels allocate nothing, with or without overlap
    @test ct.overlap_labels(arr(4096, 16), arr(8192, 16), arr(4096 + 32, 16)) == (1, 0, 1)
    @test ct.overlap_labels((arr(4096, 16), arr(4096, 16)), arr(8192, 16)) == (1, 1, 0)
    # (positional arguments: on Julia 1.11, a varargs `measure` boxes its tuple)
    measure(a, b) = @allocated ct.overlap_labels(a, b)
    for (a, b) in ((arr(4096, 16), arr(8192, 16)), (arr(4096, 16), arr(4096 + 32, 16)))
        measure(a, b)
        @test measure(a, b) == 0
    end
end

if ct.bytecode_version() >= v"13.3"
@testset "token_order — StridedView stores keep token carry" begin
    # Tile indices are injective, but overlapping windows are not disjoint in
    # memory. `store_strided_view` therefore must never take the partition
    # store parallelization path.
    @test @filecheck begin
        @check_label "entry"
        @check "make_strided_view"
        @check "iter_values"
        @check "store_view_tko"
        code_tiled(Tuple{AT, AT, Int32}) do a, b, n
            windows = eachtile(b, (16,); step=(8,))
            for i in 1:n
                tile = ct.load(a, i, (16,))
                ct.store(windows, i, tile)
            end
            return
        end
    end
end
end

@testset "layout_may_alias_internally" begin
    lmai = ct.layout_may_alias_internally
    @test !lmai((Int32(4),), (Int32(1),))                        # contiguous 1-D
    @test lmai((Int32(4),), (Int32(0),))                         # zero stride
    @test !lmai((Int32(4), Int32(4)), (Int32(1), Int32(4)))      # column-major
    @test !lmai((Int32(4), Int32(4)), (Int32(4), Int32(1)))      # row-major
    @test !lmai((Int32(4), Int32(4)), (Int32(1), Int32(8)))      # padded rows
    @test lmai((Int32(4), Int32(4)), (Int32(1), Int32(2)))       # overlapping
    @test lmai((Int32(4), Int32(4)), (Int32(1), Int32(1)))       # repeated stride
    @test !lmai((Int32(1), Int32(4)), (Int32(0), Int32(1)))      # extent-1 dim ignored
    @test !lmai((Int32(3), Int32(4)), (Int32(-1), Int32(4)))     # negative stride, disjoint
    @test lmai((Int32(3), Int32(4)), (Int32(-1), Int32(2)))      # negative stride, overlapping

    # compute_array_spec derives the flag from the runtime layout
    ptr = reinterpret(Ptr{Float32}, C_NULL + 128)
    dense = ct.compute_array_spec(ptr, (Int32(4), Int32(4)), (Int32(1), Int32(4)))
    @test !dense.may_alias_internally
    broadcasted = ct.compute_array_spec(ptr, (Int32(4), Int32(4)), (Int32(1), Int32(0)))
    @test broadcasted.may_alias_internally

    # hand-written specs default to non-aliasing, matching upstream cuTile
    @test !ct.ArraySpec{2}(16, true).may_alias_internally
    @test spec1d_aliasing.may_alias_internally
end
