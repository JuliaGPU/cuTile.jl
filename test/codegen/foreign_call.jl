# Foreign calls (`cuda_tile.preview.call`). Code generation does not read the tile
# library, so any file stands in for one here; test/device/foreign_call.jl calls
# real libraries.

const LIB = ct.Tilelib(@__FILE__; version="1.0")
const LIB_OTHER = ct.Tilelib(joinpath(@__DIR__, "token_order.jl"); version="2.0")
const LIB_RENAMED = ct.Tilelib(@__FILE__; version="1.1")

spec1d = ct.ArraySpec{1}(16, true, (0,), (16,))
AT = ct.TileArray{Float32, 1, Int32, spec1d}
const T16 = ct.Tile{Float32, Tuple{16}}
const N16 = 16

simt(f, argtypes) = code_tiled(f, argtypes; bytecode_version=v"13.5")
simt_job(f, argtypes) = ct.tile_job(f, argtypes; bytecode_version=v"13.5")

@testset "Tilelib" begin
    lib = ct.Tilelib(joinpath(@__DIR__, "..", "codegen", "foreign_call.jl"); version="1.0")
    @test lib == LIB
    @test isabspath(lib.path)
    @test_throws "must not be empty" ct.Tilelib(@__FILE__; version="")
    @test_throws "is not a file" ct.Tilelib(joinpath(@__DIR__, "missing.tilelib"); version="1")
    @test_throws "is not a file" ct.Tilelib(@__DIR__; version="1")
    @test repr(LIB) == "Tilelib($(repr(LIB.path)); version=\"1.0\")"
end

@testset "encoding" begin
    # Shapes in Julia order become Tile IR shapes; parameters are passed as they are.
    @test @filecheck begin
        @check "[[R:%.+]]:2 = preview\$call @fft<[2, -1, \"lower\", f32]>({{.*}}) : (!cuda_tile.tile<1x16xf32>, !cuda_tile.token) -> (!cuda_tile.tile<1x16xf32>, !cuda_tile.token)"
        @check "reshape [[R]]#0"
        simt(Tuple{AT, AT}) do a, b
            t = reshape(ct.load(a, 1, (16,)), (16, 1))
            (y,) = ct.foreign_call(LIB, :fft, (2, -1, "lower", Float32),
                                   Tuple{ct.Tile{Float32, Tuple{16, 1}}}, t)
            ct.store(b, 1, reshape(y, (16,)))
            return
        end
    end

    # Integer parameters are 64-bit.
    @test @filecheck begin
        @check "preview\$call @f<[-9223372036854775808, 9223372036854775807]>"
        simt(Tuple{AT}) do a
            ct.foreign_call(LIB, :f, (typemin(Int64), UInt64(typemax(Int64))), Tuple{},
                            ct.load(a, 1, (16,)))
            return
        end
    end

    # Strings next to constants that are not folded into the tuple literal.
    @test @filecheck begin
        @check "preview\$call @f<[\"lower\", 16, f32]>"
        simt(Tuple{AT}) do a
            ct.foreign_call(LIB, :f, ("lower", N16, Float32), Tuple{},
                            ct.load(a, 1, (16,)))
            return
        end
    end

    # Without results, the call only produces a token, and is kept.
    @test @filecheck begin
        @check "preview\$call @f({{.*}}) : (!cuda_tile.tile<16xf32>, !cuda_tile.token) -> !cuda_tile.token"
        simt(Tuple{AT}) do a
            ct.foreign_call(LIB, "f", (), Tuple{}, ct.load(a, 1, (16,)))
            return
        end
    end

    # Several results, scalar inputs and 0-dimensional results.
    @test @filecheck begin
        @check "[[R:%.+]]:3 = preview\$call @g<[i32]>({{.*}}, %arg{{[0-9]+}}, {{.*}}) : (!cuda_tile.tile<16xf32>, !cuda_tile.tile<f32>, !cuda_tile.tile<i64>, !cuda_tile.token) -> (!cuda_tile.tile<16xf32>, !cuda_tile.tile<f32>, !cuda_tile.token)"
        @check "addf [[R]]#0"
        simt(Tuple{AT, AT, Float32}) do a, b, x
            u, s = ct.foreign_call((LIB,), :g, (Int32,),
                                   Tuple{T16, ct.Tile{Float32, Tuple{}}},
                                   ct.load(a, 1, (16,)), x, 3)
            ct.store(b, 1, u .+ s)
            return
        end
    end
end

@testset "memory ordering" begin
    # The call waits for earlier memory operations on any array, and later ones
    # wait for it.
    @test @filecheck begin
        @check "[[ROOT:%.+]] = make_token"
        @check "load_view_tko"
        @check "[[LOAD:%.+]] = join_tokens [[ROOT]], %result_token"
        @check "[[IN:%.+]] = join_tokens [[ROOT]], [[LOAD]]"
        @check "[[CALL:%.+]] = preview\$call @f({{.*}}, [[IN]])"
        @check "[[OUT:%.+]] = join_tokens [[ROOT]], [[CALL]]"
        @check "store_view_tko{{.*}} token = [[OUT]]"
        simt(Tuple{AT, AT}) do a, b
            t = ct.load(a, 1, (16,))
            ct.foreign_call(LIB, :f, (), Tuple{}, t)
            ct.store(b, 1, t)
            return
        end
    end

    # A store that is parallel across loop iterations still waits for a call
    # before the loop.
    @test @filecheck begin
        @check "[[CALL:%.+]] = preview\$call @f"
        @check "for"
        @check_not "iter_values"
        @check "[[IN:%.+]] = join_tokens {{.*}}[[CALL]]"
        @check "store_view_tko{{.*}} token = [[IN]]"
        simt(Tuple{AT, AT, Int32}) do a, b, n
            t = ct.load(a, 1, (16,))
            ct.foreign_call(LIB, :f, (), Tuple{}, t)
            for i in 1:n
                ct.store(b, i, t)
            end
            return
        end
    end

    # In a loop, a call keeps stores from being parallel, and its token is
    # carried out of the branch, into the store, and to the next iteration.
    @test @filecheck begin
        @check "for {{.*}} iter_values"
        @check "[[IF:%.+]]:3 = if {{.*}} -> (tile<16xf32>, token, token)"
        @check "[[CALL:%.+]]:2 = preview\$call @f"
        @check "yield [[CALL]]#0, [[CALL]]#1, [[CALL]]#1"
        @check "[[IN:%.+]] = join_tokens %iterArg{{[0-9]+}}, [[IF]]#1, [[IF]]#2"
        @check "[[STORE:%.+]] = store_view_tko{{.*}} token = [[IN]]"
        @check "continue [[IF]]#0, [[IF]]#1, [[STORE]], [[IF]]#2"
        simt(Tuple{AT, AT, Int32}) do a, b, n
            t = ct.load(a, 1, (16,))
            for i in 1:n
                if i > 2
                    (t,) = ct.foreign_call(LIB, :f, (), Tuple{T16}, t)
                end
                ct.store(b, i, t)
            end
            return
        end
    end
end

@testset "tile libraries" begin
    function two_calls(a)
        t = ct.load(a, 1, (16,))
        ct.foreign_call((LIB, LIB_OTHER), :f, (), Tuple{}, t)
        ct.foreign_call(LIB_OTHER, :g, (), Tuple{}, t)
        return
    end
    tile = ct.emit_tile(simt_job(two_calls, Tuple{AT}))
    @test tile.tilelibs == sort([LIB, LIB_OTHER]; by=lib -> lib.path)
    @test tile.bytecode[11] == 0x01

    # A kernel without foreign calls links nothing, also after one with them.
    function no_calls(a)
        ct.store(a, 1, ct.load(a, 1, (16,)))
        return
    end
    tile = ct.emit_tile(simt_job(no_calls, Tuple{AT}))
    @test isempty(tile.tilelibs)
    @test tile.bytecode[11] == 0x00

    # Only calls that are emitted count.
    function dead_call(a)
        t = ct.load(a, 1, (16,))
        if false
            ct.foreign_call(LIB, :f, (), Tuple{}, t)
        end
        ct.store(a, 1, t)
        return
    end
    tile = ct.emit_tile(simt_job(dead_call, Tuple{AT}))
    @test isempty(tile.tilelibs)
    @test tile.bytecode[11] == 0x00

    # The identity of the libraries is not part of the bytecode.
    function call_lib(a)
        ct.foreign_call(LIB, :f, (), Tuple{}, ct.load(a, 1, (16,)))
        return
    end
    function call_renamed(a)
        ct.foreign_call(LIB_RENAMED, :f, (), Tuple{}, ct.load(a, 1, (16,)))
        return
    end
    lib_job = ct.tile_job(call_lib, Tuple{AT}; bytecode_version=v"13.5", name="k")
    renamed_job = ct.tile_job(call_renamed, Tuple{AT}; bytecode_version=v"13.5", name="k")
    lib_tile = ct.emit_tile(lib_job; debuginfo=false)
    renamed_tile = ct.emit_tile(renamed_job; debuginfo=false)
    @test lib_tile.bytecode == renamed_tile.bytecode
    @test lib_tile.tilelibs != renamed_tile.tilelibs
    # ... so compiled kernels and tuning records are keyed by it too.
    fields(tile) = ct.cubin_cache_fields(tile.bytecode, v"12.0", 3, tile.tilelibs)
    @test fields(lib_tile) != fields(renamed_tile)
    @test ct.kernel_digest(lib_job) != ct.kernel_digest(renamed_job)
    @test ct.tileiras_args("k.tile", "k.cubin", v"12.0", 3, lib_tile.tilelibs)[end-2:end] ==
          ["--preview=simt", "-l", LIB.path]

    # The keys of kernels without foreign calls are unchanged.
    tile = ct.emit_tile(simt_job(no_calls, Tuple{AT}))
    @test ct.cubin_cache_fields(tile.bytecode, v"12.0", 3, tile.tilelibs) ==
          (ct.tileir_toolchain().compiler_identity, v"12.0", 3, tile.bytecode)
    @test "--preview=simt" ∉ ct.tileiras_args("k.tile", "k.cubin", v"12.0", 3, tile.tilelibs)
end

# Julia 1.12 and newer invalidate code that reads a redefined constant, which
# discards the compilation results attached to it.
VERSION >= v"1.12" && @testset "rebinding a tile library" begin
    @eval const LIB_REBOUND = ct.Tilelib(@__FILE__; version="1")
    function call_rebound(a)
        ct.foreign_call(LIB_REBOUND, :f, (), Tuple{}, ct.load(a, 1, (16,)))
        return
    end
    before = simt_job(call_rebound, Tuple{AT})
    @test only(ct.emit_tile(before).tilelibs).version == "1"
    @eval const LIB_REBOUND = ct.Tilelib(@__FILE__; version="2")
    after = simt_job(call_rebound, Tuple{AT})
    @test only(ct.emit_tile(after).tilelibs).version == "2"
    @test ct.cached_results(after) !== ct.cached_results(before)
    @test ct.kernel_digest(after) != ct.kernel_digest(before)
end

# Expect a foreign call with `args` and a loaded tile as input to be rejected.
macro rejects(msg, args...)
    call = :(ct.foreign_call($(args...), ct.load(a, 1, (16,))))
    esc(quote
        @test_throws $msg simt(Tuple{AT}) do a
            $call
            return
        end
    end)
end

@testset "errors" begin
    @test_throws "requires Tile IR v13.5" code_tiled(Tuple{AT}; bytecode_version=v"13.4") do a
        ct.foreign_call(LIB, :f, (), Tuple{}, ct.load(a, 1, (16,)))
        return
    end
    @test_throws "used with versions \"1.0\" and \"1.1\"" simt(Tuple{AT}) do a
        t = ct.load(a, 1, (16,))
        ct.foreign_call(LIB, :f, (), Tuple{}, t)
        ct.foreign_call(LIB_RENAMED, :f, (), Tuple{}, t)
        return
    end

    @rejects "expected a Tilelib" () :f () Tuple{}
    @rejects "expected a Tilelib" LIB.path :f () Tuple{}
    @rejects "non-empty Symbol or String" LIB "" () Tuple{}
    @rejects "expected a tuple of parameters" LIB :f 1 Tuple{}
    @rejects "parameter true is not" LIB :f (true,) Tuple{}
    @rejects "parameter 1.0 is not" LIB :f (1.0,) Tuple{}
    @rejects "parameter String is not" LIB :f (String,) Tuple{}
    @rejects "parameter 0x8000000000000000 is not a 64-bit integer" LIB :f (UInt64(1) << 63,) Tuple{}
    @test_throws "parameters must be a compile-time constant" simt(Tuple{AT, Int32}) do a, n
        ct.foreign_call(LIB, :f, (n,), Tuple{}, ct.load(a, 1, (16,)))
        return
    end

    @rejects "concrete Tuple type" LIB :f () T16
    @rejects "concrete Tuple type" LIB :f () Tuple{ct.Tile{Float32}}
    @rejects "write a scalar result as `Tile{Float32, Tuple{}}`" LIB :f () Tuple{Float32}
    @rejects "not a tile with a nonzero size" LIB :f () Tuple{ct.Tile{Float32, Tuple{0}}}
    @test_throws "input 1 is not a tile" simt(Tuple{AT}) do a
        ct.foreign_call(LIB, :f, (), Tuple{}, a)
        return
    end
    @test_throws "input 2 is a pointer" simt(Tuple{AT}) do a
        ct.foreign_call(LIB, :f, (), Tuple{}, ct.load(a, 1, (16,)), a.ptr)
        return
    end
    @rejects "holds pointers" LIB :f () Tuple{ct.Tile{Ptr{Float32}, Tuple{}}}

    # Tile IR allows no side effects in the body of a reduction.
    @test_throws "is not supported in the combiner of a reduction" simt(Tuple{AT}) do a
        t = ct.load(a, 1, (16,))
        r = reduce(t; dims=1, init=0.0f0) do x, y
            (z,) = ct.foreign_call(LIB, :f, (), Tuple{ct.Tile{Float32, Tuple{}}}, x + y)
            z
        end
        ct.store(a, 1, r)
        return
    end
end
