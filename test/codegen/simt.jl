# SIMT functions (`ct.simt`): the tile libraries generated for them, and the calls of
# their declarations. Generating a library compiles the function with CUDA.jl and
# packs it with tileiras 13.5, but needs no GPU; test/device/simt.jl runs them.

if !cuTile.is_simt_preview_version(ct.tileiras_version())
    @info "Skipping SIMT function tests: they need tileiras 13.5"
else

spec1d = ct.ArraySpec{1}(16, true, (0,), (16,))
AT = ct.TileArray{Float32, 1, Int32, spec1d}
spec2d = ct.ArraySpec{2}(16, true, (0, 4), (16, 16))
AT2 = ct.TileArray{Float32, 2, Int32, spec2d}

const SM_ARCH = v"12.0"
simt_code(f, argtypes) = code_tiled(f, argtypes; bytecode_version=v"13.5", sm_arch=SM_ARCH)
simt_job(f, argtypes) = ct.tile_job(f, argtypes; bytecode_version=v"13.5", sm_arch=SM_ARCH)

disassemble(bytes) = print(ct.disassemble_tileir(bytes, v"13.5"; preview=true))

elu(x) = x > 0f0 ? x : expm1(x)
struct SIMTOp{T} end
(::SIMTOp{T})(x) where {T} = T isa Int8 ? x - 1f0 : x + 1f0
const ELU = ct.simt(elu; returns=Float32)
scaled(s) = x -> s * x

@testset "simt" begin
    @test ELU isa ct.SIMTFunction{typeof(elu), Float32}
    @test_throws "`returns` must be a scalar type" ct.simt(elu; returns=Any)
    @test_throws "`returns` must be a scalar type" ct.simt(elu; returns=Tuple{})
    @test_throws "`returns` must be a scalar type" ct.simt(elu; returns=Tuple{Float32, Any})
    @test_throws "`returns` must be a scalar type" ct.simt(elu; returns=ComplexF32)

    # Captured values are the scalar leaves of the callable, in field order.
    @test ct.simt_captures(typeof(elu)) == []
    @test ct.simt_captures(typeof(scaled(1f0))) == [[1] => Float32]
    nested = let t = (1f0, (Int32(2), true)), n = nothing
        x -> x + t[1] + t[2][1] + something(n, 0)
    end
    @test ct.simt_captures(typeof(nested)) ==
          [[1, 1] => Float32, [1, 2, 1] => Int32, [1, 2, 2] => Bool]
    @test ct.simt_capture_values(nested) == (1f0, Int32(2), true)
    v = [1f0]
    @test_throws "captures a value of type Vector{Float32}" ct.simt(x -> v[1] * x; returns=Float32)
    boxed = let s = 1f0
        s += 1
        x -> s * x
    end
    @test_throws "captures a value of type Core.Box" ct.simt(boxed; returns=Float32)
    p = pointer(v)
    @test_throws "captures a value of type Ptr{Float32}" ct.simt(x -> unsafe_load(p) * x; returns=Float32)
end

@testset "generated modules" begin
    # One invocation per element: both tiles are distributed alike, so the order of
    # Tile IR's elements does not matter. A shared value is the same for every
    # invocation; Bools cross the boundary as bytes.
    call = ct.SIMTCall(Function, Float32, (Float32, Bool, Float32), (true, true, false),
                       (16, 8), SM_ARCH)
    interface, implementation = ct.simt_modules(call, "f")
    @test @filecheck begin
        @check "preview\$func extern @f(%arg0: tile<8x16xf32> {{.*}}<in>{{.*}}, %arg1: tile<8x16xi8> {{.*}}<in>{{.*}}, %arg2: tile<f32> {{.*}}<in>{{.*}}, %arg3: tile<8x16xf32> {{.*}}<out>{{.*}}) -> tile<8x16xf32>"
        disassemble(interface)
    end
    @test @filecheck begin
        @check "preview\$extern_impl @f_impl implements @f (%arg0: preview\$fragment<1xf32, local, mem_layout = <(1):(1)>, fragmap = <(128, 1, 1):(1, 0, 1)>> {cuda_tile.preview\$access = #cuda_tile<preview\$access<in>>}, %arg1: preview\$fragment<1xi8, local, mem_layout = <(1):(1)>, fragmap = <(128, 1, 1):(1, 0, 1)>> {cuda_tile.preview\$access = #cuda_tile<preview\$access<in>>}, %arg2: preview\$fragment<1xf32, local, mem_layout = <(1):(1)>, fragmap = <(128, 1, 1):(0, 0, 1)>> {cuda_tile.preview\$access = #cuda_tile<preview\$access<in>>}, %arg3: preview\$fragment<1xf32, local, mem_layout = <(1):(1)>, fragmap = <(128, 1, 1):(1, 0, 1)>> {cuda_tile.preview\$access = #cuda_tile<preview\$access<out>>}) arch = [\"sm120\"]"
        disassemble(implementation)
    end

    # Results of a tuple type are several destinations; a call on 0-dimensional
    # tiles is a single invocation.
    call = ct.SIMTCall(Function, Tuple{Int32, Bool}, (Float32,), (false,), (), SM_ARCH)
    interface, implementation = ct.simt_modules(call, "g")
    @test @filecheck begin
        @check "preview\$func extern @g(%arg0: tile<f32> {{.*}}<in>{{.*}}, %arg1: tile<i32> {{.*}}<out>{{.*}}, %arg2: tile<i8> {{.*}}<out>{{.*}}) -> (tile<i32>, tile<i8>)"
        disassemble(interface)
    end
    @test @filecheck begin
        @check "fragmap = <(1, 1, 1):(0, 0, 1)>"
        @check "fragmap = <(1, 1, 1):(1, 0, 1)>"
        @check "fragmap = <(1, 1, 1):(1, 0, 1)>"
        disassemble(implementation)
    end
end

@testset "calls" begin
    # The call names the generated declaration, takes a token that orders it after
    # nothing, and returns its result in a destination.
    @test @filecheck begin
        @check "make_token"
        @check "load_view_tko"
        @check "[[TOKEN:%.+]] = make_token"
        @check "[[R:%.+]]:2 = preview\$call @julia_simt_{{[0-9a-f]+}}(%{{.+}}, %{{.+}}, [[TOKEN]]) : (!cuda_tile.tile<16xf32>, !cuda_tile.tile<16xf32>, !cuda_tile.token) -> (!cuda_tile.tile<16xf32>, !cuda_tile.token)"
        @check "store_view_tko weak [[R]]#0"
        simt_code(Tuple{AT, typeof(ELU)}) do a, f
            ct.store(a, 1, f(ct.load(a, 1, (16,))))
            return
        end
    end

    # Captured values and scalar arguments are 0-dimensional operands; Bools are
    # converted from and to bytes.
    g = ct.simt((s, b, x) -> (b & (x > s), x * s); returns=Tuple{Bool, Float32})
    @test @filecheck begin
        @check "[[B:%.+]] = exti {{.*}} : tile<16x4xi1> -> tile<16x4xi8>"
        @check "[[R:%.+]]:3 = preview\$call @julia_simt_{{[0-9a-f]+}}(%{{.+}}, [[B]], %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}) : (!cuda_tile.tile<f32>, !cuda_tile.tile<16x4xi8>, !cuda_tile.tile<16x4xf32>, !cuda_tile.tile<16x4xi8>, !cuda_tile.tile<16x4xf32>, !cuda_tile.token) -> (!cuda_tile.tile<16x4xi8>, !cuda_tile.tile<16x4xf32>, !cuda_tile.token)"
        @check "cmpi not_equal [[R]]#0"
        simt_code(Tuple{AT2, Float32, typeof(g)}) do a, s, g
            t = ct.load(a, (1, 1), (4, 16))
            b, y = g(s, t .> 0f0, t)
            ct.store(a, (1, 1), ifelse.(b, y, t))
            return
        end
    end
    f = ct.simt(scaled(2f0); returns=Float32)
    @test @filecheck begin
        @check "preview\$call @julia_simt_{{[0-9a-f]+}}(%arg{{[0-9]+}}, %{{.+}}) : (!cuda_tile.tile<f32>, !cuda_tile.tile<16xf32>"
        simt_code(Tuple{AT, typeof(f)}) do a, f
            ct.store(a, 1, f(ct.load(a, 1, (16,))))
            return
        end
    end

    # On scalars only, a call is a single invocation, which returns a scalar.
    @test @filecheck begin
        @check "preview\$call @julia_simt_{{[0-9a-f]+}}(%arg{{[0-9]+}}, %{{.+}}, %{{.+}}) : (!cuda_tile.tile<f32>, !cuda_tile.tile<f32>, !cuda_tile.token) -> (!cuda_tile.tile<f32>, !cuda_tile.token)"
        simt_code(Tuple{AT, Float32, typeof(ELU)}) do a, x, f
            y = f(x)
            y isa Float32 || error("expected a scalar")
            ct.store(a, 1, fill(y, (16,)))
            return
        end
    end

    # The call is pure: unused, it is removed, and the same call is made once.
    @test @filecheck begin
        @check "preview\$call"
        @check_not "preview\$call"
        simt_code(Tuple{AT, typeof(ELU)}) do a, f
            t = ct.load(a, 1, (16,))
            f(t .+ 1f0)
            ct.store(a, 1, f(t) .+ f(t))
            return
        end
    end
end

@testset "libraries" begin
    function two_calls(a, f, g)
        t = ct.load(a, 1, (16,))
        ct.store(a, 1, f(t) .+ g(t) .+ f(t .* 2f0))
        return
    end
    g = ct.simt(scaled(2f0); returns=Float32)
    job = simt_job(two_calls, Tuple{AT, typeof(ELU), typeof(g)})
    tile = ct.emit_tile(job)
    # one library and dependency per distinct call
    @test length(tile.tilelibs) == 2
    @test length(tile.simt) == 2
    @test all(lib -> isfile(lib.path), tile.tilelibs)
    @test tile.simt[1].wrapper == ct.SIMTWrapper{typeof(elu), Float32, 0}
    @test tile.simt[2].wrapper == ct.SIMTWrapper{typeof(g.f), Float32, 1}
    # Libraries are content-addressed, so emitting again reuses them.
    @test ct.emit_tile(job).tilelibs == tile.tilelibs
    # The digest is that of the compiled code, emitted along with it.
    res = ct.compile_or_lookup(job)
    @test res.digest == ct.kernel_digest(job)
    @test res.simt == tile.simt

    function no_calls(a)
        ct.store(a, 1, ct.load(a, 1, (16,)))
        return
    end
    @test isempty(ct.emit_tile(simt_job(no_calls, Tuple{AT})).simt)

    # Callables of different types that print alike get symbols of their own.
    f, g = SIMTOp{1}(), SIMTOp{Int8(1)}()
    @test string(typeof(f)) == string(typeof(g))
    job = simt_job(two_calls, Tuple{AT, ct.SIMTFunction{typeof(f), Float32},
                                    ct.SIMTFunction{typeof(g), Float32}})
    tile = ct.emit_tile(job)
    @test length(unique(dep.name for dep in tile.simt)) == 2
    @test ct.compile_or_lookup(job).cubin !== nothing
end

@testset "operand limit" begin
    # 31 arguments and a result
    @test @filecheck begin
        @check "preview\$call"
        simt_code(Tuple{AT, typeof(ct.simt(+; returns=Float32))}) do a, f
            t = ct.load(a, 1, (16,))
            ct.store(a, 1, f(ntuple(_ -> t, Val(31))...))
            return
        end
    end
    @test_throws "more operands (captured values, arguments and results) than the 32 supported" simt_code(
            Tuple{AT, typeof(ct.simt(+; returns=Float32))}) do a, f
        t = ct.load(a, 1, (16,))
        ct.store(a, 1, f(ntuple(_ -> t, Val(32))...))
        return
    end
    # captured values and results count too
    f = ct.simt(let s = 1f0; (xs...) -> (s, +(xs...)); end; returns=Tuple{Float32, Float32})
    @test_throws "than the 32 supported" simt_code(Tuple{AT, typeof(f)}) do a, f
        t = ct.load(a, 1, (16,))
        _, y = f(ntuple(_ -> t, Val(30))...)
        ct.store(a, 1, y)
        return
    end
end

# Redefining the function, or one it calls, compiles the kernel again: its
# inference result doesn't depend on the function, so the compilation results
# attached to it record what CUDA.jl compiled.
simt_helper(x) = x + 1f0
simt_target(x) = simt_helper(x) * 2f0
const TARGET = ct.simt(simt_target; returns=Float32)
function call_target(a, f)
    ct.store(a, 1, f(ct.load(a, 1, (16,))))
    return
end

@testset "invalidation" begin
    lookup() = ct.compile_or_lookup(simt_job(call_target, Tuple{AT, typeof(TARGET)}))
    first_job = simt_job(call_target, Tuple{AT, typeof(TARGET)})
    first = lookup()
    @test only(first.simt).wrapper == ct.SIMTWrapper{typeof(simt_target), Float32, 0}
    first_lib = only(ct.emit_tile(first_job).tilelibs)

    # unrelated definitions don't
    @eval simt_unrelated(x::Int) = x
    @test lookup() === first

    @eval simt_helper(x) = x + 2f0
    second = lookup()
    @test second !== first
    @test only(second.simt).digest != only(first.simt).digest
    @test second.digest != first.digest
    @test only(ct.emit_tile(simt_job(call_target, Tuple{AT, typeof(TARGET)})).tilelibs) != first_lib

    # a more specific method of a callee
    @eval simt_helper(x::Float32) = x + 3f0
    third = lookup()
    @test third !== second && third !== first
    @test lookup() === third

    @eval simt_target(x) = simt_helper(x) * 10f0
    @test lookup() ∉ (first, second, third)

    # Jobs in the world of the first lookup still find its results.
    @test ct.compile_or_lookup(first_job) === first
end

@testset "errors" begin
    @test_throws "returns Float64 with CUDA.jl, but was declared to return Float32" simt_code(
            Tuple{AT, ct.SIMTFunction{typeof(sqrt), Float32}}) do a, f
        ct.store(a, 1, f(Float64.(ct.load(a, 1, (16,)))))
        return
    end
    # a global read by the function makes it type-unstable
    @eval simt_global = 2f0
    unstable = ct.simt(x -> simt_global * x; returns=Float32)
    @test_throws "returns Any with CUDA.jl" simt_code(Tuple{AT, typeof(unstable)}) do a, f
        ct.store(a, 1, f(ct.load(a, 1, (16,))))
        return
    end
    throws = ct.simt(x -> round(Int32, x); returns=Int32)
    @test_throws "may throw an exception, which SIMT functions cannot" simt_code(
            Tuple{AT, typeof(throws)}) do a, f
        ct.store(a, 1, Float32.(f(ct.load(a, 1, (16,)))))
        return
    end
    @test_throws "must be 0-dimensional or have the same shape, got (16,), (8,)" simt_code(
            Tuple{AT, typeof(ct.simt(+; returns=Float32))}) do a, f
        ct.store(a, 1, f(ct.load(a, 1, (16,)), ct.load(a, 1, (8,))))
        return
    end
    @test_throws "argument 1 is of type Ptr{Float32}" simt_code(
            Tuple{AT, typeof(ct.simt(identity; returns=Float32))}) do a, f
        ct.store(a, 1, f(a.ptr))
        return
    end
    @test_throws "require Tile IR bytecode v13.5" code_tiled(
            Tuple{AT, typeof(ELU)}; bytecode_version=v"13.4", sm_arch=SM_ARCH) do a, f
        ct.store(a, 1, f(ct.load(a, 1, (16,))))
        return
    end
end

end
