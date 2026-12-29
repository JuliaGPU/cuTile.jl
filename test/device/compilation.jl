using CUDA

ct.tileir_disassembler_available() && @testset "job reflection uses launch options" begin
    function hinted_kernel(a, n)
        ct.store(a, 1, fill(1.0f0, (n,)))
        return
    end
    a = CUDA.zeros(Float32, 16)
    converted = (ct.cuTileconvert(a), ct.Constant(16))
    tt = Tuple{map(Core.Typeof, converted)...}
    job = ct.tile_job(hinted_kernel, tt; occupancy=4, name="hinted_launch")

    # Populate the launch cache, then reflect the warm launch with the same options.
    ct.cufunction(hinted_kernel, tt; occupancy=4, name="hinted_launch")
    output = IOBuffer()
    ct.@device_code_tiled io=output @cuda backend=cuTile occupancy=4 name="hinted_launch" hinted_kernel(a, ct.Constant(16))
    @test occursin(sprint(ct.code_tiled, job), String(take!(output)))
    @test Array(a) == ones(Float32, 16)
end

@testset "launches target the device" begin
    function device_kernel(a)
        ct.store(a, 1, fill(1.0f0, (16,)))
        return
    end
    a = CUDA.zeros(Float32, 16)
    tt = Tuple{Core.Typeof(ct.cuTileconvert(a))}
    device_arch = ct.device_sm_arch()
    @test ct.cufunction(device_kernel, tt).fun ===
          ct.cufunction(device_kernel, tt; sm_arch=device_arch).fun
    # tileiras generates architecture-specific code, so other targets cannot run here.
    other_arch = device_arch == v"10.0" ? v"12.0" : v"10.0"
    @test_throws "Cannot execute" ct.cufunction(device_kernel, tt; sm_arch=other_arch)
end

@testset "launch options select their own kernel" begin
    function options_kernel(a)
        ct.store(a, 1, fill(1.0f0, (16,)))
        return
    end
    a = CUDA.zeros(Float32, 16)
    tt = Tuple{Core.Typeof(ct.cuTileconvert(a))}
    plain = ct.cufunction(options_kernel, tt)
    hinted = ct.cufunction(options_kernel, tt; occupancy=2)
    @test hinted.fun !== plain.fun
    @test ct.cufunction(options_kernel, tt).fun === plain.fun
    @test ct.cufunction(options_kernel, tt; occupancy=2).fun === hinted.fun
    # options of the same type, but other values
    lookup(occupancy) = ct.cufunction(options_kernel, tt; occupancy).fun
    @test lookup(4) !== hinted.fun
    @test lookup(2) === hinted.fun
end

@testset "resource usage queries" begin
    function resource_kernel(a)
        ct.store(a, 1, fill(1.0f0, (16,)))
        return
    end
    a = CUDA.zeros(Float32, 16)
    kernel = @cuda backend=cuTile launch=false resource_kernel(a)
    attr = CUDA.attributes(kernel.fun)
    @test CUDA.registers(kernel) === attr[CUDA.FUNC_ATTRIBUTE_NUM_REGS] > 0
    @test CUDA.memory(kernel) === (:local=>attr[CUDA.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES],
                                  shared=attr[CUDA.FUNC_ATTRIBUTE_SHARED_SIZE_BYTES],
                                  constant=attr[CUDA.FUNC_ATTRIBUTE_CONST_SIZE_BYTES])
end

@testset "linked kernels are cached per context" begin
    context_kernel() = nothing
    ctx = CUDA.context()
    job = ct.tile_job(context_kernel, Tuple{})
    res = ct.compile_or_lookup(job)
    cubin = res.cubin

    # All tasks must converge on the same linked kernel for this context.
    tasks = [Threads.@spawn CUDA.context!(ctx) do
        ct.cufunction(context_kernel)
    end for _ in 1:8]
    kernels = fetch.(tasks)
    kernel = first(kernels)
    @test all(k -> k.fun === kernel.fun, kernels)
    @test ct.cufunction(context_kernel).fun === kernel.fun
    kernel()
    CUDA.synchronize()

    exclusive = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COMPUTE_MODE) ==
                CUDA.COMPUTEMODE_EXCLUSIVE_PROCESS
    if !exclusive
        CUDA.CuContext(CUDA.device()) do other_ctx
            CUDA.context!(other_ctx) do
                other_kernel = ct.cufunction(context_kernel)
                @test other_kernel.fun !== kernel.fun
                @test ct.cufunction(context_kernel).fun === other_kernel.fun
                stream = CUDA.CuStream()
                try
                    other_kernel(; stream)
                    CUDA.synchronize(stream)
                finally
                    finalize(stream)
                    finalize(other_kernel.fun.mod)
                end
            end
        end
        @test ct.cufunction(context_kernel).fun === kernel.fun
        @test ct.compile_or_lookup(job).cubin === cubin
    end
end

@testset "mixed-backend reflection" begin
    function tile_kernel(a)
        ct.store(a, 1, fill(1.0f0, (16,)))
        return
    end
    function cuda_kernel(a)
        a[1] = 2.0f0
        return
    end
    a = CUDA.zeros(Float32, 16)

    # Warm both launch caches before inspecting the same expression.
    @cuda cuda_kernel(a)
    @cuda backend=cuTile tile_kernel(a)
    typed = CUDA.@device_code_typed begin
        @cuda cuda_kernel(a)
        @cuda backend=cuTile tile_kernel(a)
    end
    @test length(typed) == 2
    @test count(job -> job isa ct.TileJob, keys(typed)) == 1
    @test count(job -> job isa GPUCompiler.CompilerJob, keys(typed)) == 1

    warntype = sprint() do io
        CUDA.@device_code_warntype io=io begin
            @cuda cuda_kernel(a)
            @cuda backend=cuTile tile_kernel(a)
        end
    end
    @test occursin("cuda_kernel", warntype)
    @test occursin("tile_kernel", warntype)

    ptx = sprint() do io
        CUDA.@device_code_ptx io=io begin
            @cuda cuda_kernel(a)
            @cuda backend=cuTile tile_kernel(a)
        end
    end
    @test occursin("cuda_kernel", ptx)
    @test occursin("tile_kernel", ptx)

    if ct.tileir_disassembler_available()
        tiled = sprint() do io
            ct.@device_code_tiled io=io begin
                @cuda cuda_kernel(a)
                @cuda backend=cuTile tile_kernel(a)
            end
        end
        @test occursin("tile_kernel", tiled)
        @test !occursin("cuda_kernel", tiled)
        @test_throws "no kernels executed" ct.@device_code_tiled @cuda cuda_kernel(a)
    end
    CUDA.synchronize()
end

@testset "kernels called with other argument types launch a variant" begin
    # An offset view converts to a TileArray type with a smaller alignment;
    # the kernel compiled for the aligned array must not be launched with it.
    function copy_tiles(dst, src)
        i = ct.bid(1)
        ct.store(dst, i, ct.load(src, i, (256,)))
        return
    end
    n = 4096
    src = CuArray(Float32.(1:n+1))
    dst = CUDA.zeros(Float32, n)
    kernel = @cuda backend=cuTile launch=false copy_tiles(dst, view(src, 1:n))
    conv = ct.cuTileconvert
    @test typeof(conv(view(src, 2:n+1))) != typeof(conv(view(src, 1:n)))
    kernel(conv(dst), conv(view(src, 2:n+1)); blocks=n÷256)
    @test Array(dst) == Float32.(2:n+1)
end

@testset "calling a kernel converts host arguments" begin
    function copy_tiles(dst, src)
        i = ct.bid(1)
        ct.store(dst, i, ct.load(src, i, (256,)))
        return
    end
    n = 1024
    src = CuArray(Float32.(1:n+1))
    dst = CUDA.zeros(Float32, n)
    kernel = @cuda backend=cuTile launch=false copy_tiles(dst, view(src, 1:n))
    @test kernel(dst, view(src, 1:n); blocks=n÷256) === nothing
    @test Array(dst) == Float32.(1:n)
    # which may need another variant of the kernel
    kernel(dst, view(src, 2:n+1); blocks=n÷256)
    @test Array(dst) == Float32.(2:n+1)

    # types are arguments too
    fill_as(dst, T) = (ct.store(dst, 1, fill(Float32(typemax(T)), (16,))); nothing)
    kernel = @cuda backend=cuTile launch=false fill_as(dst, Int8)
    kernel(dst, Int8)
    @test Array(dst)[1:16] == fill(127f0, 16)
end

@testset "a kernel keeps the arrays it captures alive" begin
    copy_from(src) = function (dst)
        i = ct.bid(1)
        ct.store(dst, i, ct.load(src, i, (256,)))
        return
    end
    dst = CUDA.zeros(Float32, 256)
    @noinline function capturing_kernel()
        src = CUDA.ones(Float32, 256)
        kernel = @cuda backend=cuTile launch=false copy_from(src)(dst)
        return kernel, WeakRef(src)
    end
    kernel, src = capturing_kernel()
    GC.gc(true)
    @test src.value !== nothing
    kernel(dst)
    @test Array(dst) == ones(Float32, 256)
end

@testset "`@cuda` converts arguments with `KernelAdaptor` rules on every launch" begin
    # A rule may change values, not only types: each launch must use the values
    # its own conversion produced, also when it reuses a compiled kernel.
    struct Filler{A} <: Function
        dst::A
        value::Float32
    end
    ct.Adapt.adapt_structure(to, f::Filler) = Filler(ct.Adapt.adapt(to, f.dst), f.value)
    ct.Adapt.adapt_structure(to::ct.KernelAdaptor, f::Filler) =
        Filler(ct.Adapt.adapt(to, f.dst), 2 * f.value)
    (f::Filler)() = (ct.store(f.dst, 1, fill(f.value, (16,))); nothing)
    y = CUDA.zeros(Float32, 16)
    for gain in (0f0, 3f0, 5f0)
        k = @cuda backend=cuTile Filler(y, gain)()
        @test Array(y) == fill(2gain, 16)
        # calling the kernel converts the function as `@cuda` did, not once more
        fill!(y, 0f0)
        k()
        @test Array(y) == fill(2gain, 16)
    end

    # and for arguments, including a package's own kernel-side array type
    struct Wrapped{T, A<:AbstractVector{T}} <: AbstractVector{T}
        parent::A
        scale::Float32
    end
    Base.size(w::Wrapped) = size(w.parent)
    struct WrappedTileArray{T, A<:ct.TileArray{T, 1}} <: ct.AbstractTileArray{T, 1}
        parent::A
        scale::Float32
    end
    ct.Adapt.adapt_structure(to::ct.KernelAdaptor, w::Wrapped) =
        WrappedTileArray(ct.Adapt.adapt(to, w.parent), w.scale + 1f0)
    function scale_wrapped(dst, w::WrappedTileArray)
        ct.store(dst, 1, ct.load(w.parent, 1, (256,)) * w.scale)
        return
    end
    x = CUDA.rand(Float32, 257)
    y = CUDA.zeros(Float32, 256)
    for (src, scale) in ((view(x, 1:256), 1f0), (view(x, 2:257), 2f0), (view(x, 1:256), 4f0))
        @cuda backend=cuTile scale_wrapped(y, Wrapped(src, scale))
        @test Array(y) ≈ Array(src) .* (scale + 1f0)
    end

    # a rule that returns the same type applies once, however the kernel is launched
    struct Gain
        value::Float32
    end
    ct.Adapt.adapt_structure(::ct.KernelAdaptor, g::Gain) = Gain(2 * g.value)
    fill_gain(dst, g) = (ct.store(dst, 1, fill(g.value, (16,))); nothing)
    call = CUDA.CUDACore.KernelCall(fill_gain, y, Gain(3f0); backend=ct.TileBackend())
    kernel = CUDA.CUDACore.kernel_compile(call)
    for launch in (() -> kernel(y, Gain(3f0)), () -> CUDA.CUDACore.kernel_launch(kernel, call))
        fill!(y, 0f0)
        launch()
        @test Array(y)[1:16] == fill(6f0, 16)
    end
end

@testset "reshapes use the layout of the converted parent" begin
    # A rule can lay out its `TileArray` differently from the host array.
    struct Packed{T, A<:AbstractVector{T}} <: AbstractVector{T}
        host::A
        device::CuVector{T}
    end
    Base.size(p::Packed) = size(p.host)
    Base.strides(p::Packed) = strides(p.host)
    ct.Adapt.adapt_structure(::ct.KernelAdaptor, p::Packed) =
        ct.TileArray(p.device; index=Int64)
    host = view(Float32.(1:32), 1:2:32)
    converted = ct.cuTileconvert(reshape(Packed(host, CuArray(host)), 4, 4))
    @test converted.strides === (Int64(1), Int64(4))
end

@testset "`@cuda` records the memory of converted arrays" begin
    function copy_tiles(dst, src)
        i = ct.bid(1)
        ct.store(dst, i, ct.load(src, i, (256,)))
        return
    end
    src = CUDA.rand(Float32, 1025)
    dst = CUDA.zeros(Float32, 1024)
    call = CUDA.CUDACore.KernelCall(copy_tiles, dst, view(src, 2:1025);
                                    backend=ct.TileBackend())
    @test call.managed == [dst.data[], src.data[]]
    @test call.arguments[2].ptr == reinterpret(Ptr{Float32}, pointer(src, 2))
    call = CUDA.CUDACore.KernelCall(copy_tiles, dst, reshape(view(src, 2:2:1025), 256, 2);
                                    backend=ct.TileBackend())
    @test call.managed == [dst.data[], src.data[]]
    @test call.arguments[2].ptr == reinterpret(Ptr{Float32}, pointer(src, 2))
    copy_from(src) = dst -> copy_tiles(dst, src)
    call = CUDA.CUDACore.KernelCall(copy_from(src), dst; backend=ct.TileBackend())
    @test call.managed == [src.data[], dst.data[]]

    # a kernel launched with another call uses the arrays which that one captures
    kernel = CUDA.CUDACore.kernel_compile(call)
    other = CUDA.rand(Float32, 1025)
    call = CUDA.CUDACore.KernelCall(copy_from(other), dst; backend=ct.TileBackend())
    CUDA.CUDACore.kernel_launch(kernel, call; blocks=4)
    @test Array(dst) == Array(other)[1:1024]
end

@testset "`@cuda stream=...` orders the launch after other uses of its arrays" begin
    function copy_tiles(dst, src)
        i = ct.bid(1)
        ct.store(dst, i, ct.load(src, i, (256,)))
        return
    end
    function spin_then_fill(a, cycles)
        t0 = clock(UInt64)
        while clock(UInt64) - t0 < cycles end
        i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
        i <= length(a) && (a[i] = 1f0)
        return
    end
    function spin(cycles)
        t0 = clock(UInt64)
        while clock(UInt64) - t0 < cycles end
        return
    end
    cycles = UInt64(200_000_000)
    s = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    # Compiled up front, so that compiling during the test can't outlast the delay.
    a = CUDA.zeros(Float32, 256); b = CUDA.zeros(Float32, 256)
    @cuda threads=256 spin_then_fill(a, UInt64(0))
    @cuda spin(UInt64(0))
    @cuda backend=cuTile copy_tiles(b, a)

    copy_from(src) = dst -> copy_tiles(dst, src)
    function copy_with_kernel(b, a)
        kernel = @cuda backend=cuTile launch=false copy_tiles(b, a)
        kernel(b, a; stream=s)
    end
    function copy_with_capturing_kernel(b, a)
        kernel = @cuda backend=cuTile launch=false copy_from(a)(b)
        kernel(b; stream=s)
    end
    launches = [(b, a) -> @cuda(backend=cuTile, stream=s, copy_tiles(b, a)),
                (b, a) -> ct.launch(copy_tiles, 1, b, a; stream=s),
                copy_with_kernel, copy_with_capturing_kernel]
    for copy! in launches
        copy!(b, a)

        # written on the task's stream, read on `s`
        a = CUDA.zeros(Float32, 256); b = CUDA.zeros(Float32, 256)
        device_synchronize()
        @cuda threads=256 spin_then_fill(a, cycles)
        copy!(b, a)
        device_synchronize()
        @test all(==(1f0), Array(b))

        # written on `s` behind other work, read on the task's stream
        a = CUDA.ones(Float32, 256); b = CUDA.zeros(Float32, 256)
        device_synchronize()
        @cuda stream=s spin(cycles)
        copy!(b, a)
        @test all(==(1f0), Array(b))
    end
end
