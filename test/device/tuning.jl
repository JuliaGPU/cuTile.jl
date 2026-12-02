using CUDA

function tuning_copy(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, tile::Int)
    bid = ct.bid(1)
    ct.store(b; index=bid, tile=ct.load(a; index=bid, shape=(tile,)))
    return
end

function tuning_increment(a::ct.TileArray{Float32,1}, tile::Int)
    bid = ct.bid(1)
    ct.store(a; index=bid, tile=ct.load(a; index=bid, shape=(tile,)) .+ 1f0)
    return
end

const tuning_n = 2^16

# Runs `f` with its launches as dry runs, reporting their kernels to `observed` if
# given, as `tuned` does to identify a launch.
dry_run(f, observed=nothing) = with(f, cuTile.launch_mode => cuTile.LaunchMode(true, observed))
copy_launch(a, b, tile) =
    @cuda backend=cuTile blocks=cld(tuning_n, tile) tuning_copy(a, b, ct.Constant(tile))

@testset "product space" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    space = (tile=(256, 1024), occupancy=(1, 2))
    result = ct.autotune(space) do cfg
        @cuda backend=cuTile blocks=cld(tuning_n, cfg.tile) occupancy=cfg.occupancy tuning_copy(
            a, b, ct.Constant(cfg.tile))
    end
    @test [trial.config for trial in result.trials] ==
          [(tile=256, occupancy=1), (tile=1024, occupancy=1),
           (tile=256, occupancy=2), (tile=1024, occupancy=2)]
    @test result.best in [trial.config for trial in result.trials]
    @test all(trial -> trial.error === nothing && isfinite(trial.time) && trial.samples >= 1,
              result.trials)
    @test Array(b) == Array(a)
    @test occursin("best of 4 configurations", sprint(show, MIME"text/plain"(), result))
end

@testset "iterable space" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    space = ((; tile) for tile in (64, 128, 256, 512) if tile >= 128)
    result = ct.autotune(cfg -> copy_launch(a, b, cfg.tile), space; samples=3, strategy=:exhaustive)
    @test [trial.config.tile for trial in result.trials] == [128, 256, 512]
    @test result.best.tile in (128, 256, 512)
end

@testset "the default wins a tie" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    space = [(name=name, tile=1024) for name in (:a, :b, :c, :d)]
    # identical launches, so any difference is noise
    result = ct.autotune(cfg -> copy_launch(a, b, cfg.tile), space; tolerance=0.2)
    @test result.best.name === :a
end

@testset "failing candidates" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    result = ct.autotune((tile=(1024, 0),)) do cfg
        cfg.tile == 0 && error("no such tile")
        copy_launch(a, b, cfg.tile)
    end
    @test result.best == (tile=1024,)
    failed = result.trials[2]
    @test failed.error isa CapturedException
    @test failed.error.ex == ErrorException("no such tile")
    @test failed.samples == 0 && failed.time == Inf
    @test occursin("no such tile", sprint(show, MIME"text/plain"(), result))

    # a kernel that does not compile
    result = ct.autotune(cfg -> copy_launch(a, b, cfg.tile), (tile=(1024, 1000),); samples=1)
    @test result.best == (tile=1024,)
    @test result.trials[2].error !== nothing

    @test_throws "all 2 configurations failed" ct.autotune(cfg -> error("never"), (tile=(1, 2),))

    # a CUDA error may leave the context unusable, so it ends the search
    @test_throws "ILLEGAL_ADDRESS" ct.autotune((tile=(1024, 256),)) do cfg
        cfg.tile == 256 && throw(CuError(CUDA.ERROR_ILLEGAL_ADDRESS))
        copy_launch(a, b, cfg.tile)
    end
    # and no further candidates are started (more than there are workers)
    n = Sys.CPU_THREADS + 16
    started = Threads.Atomic{Int}(0)
    @test_throws "ILLEGAL_ADDRESS" ct.autotune((i=1:n,)) do cfg
        Threads.atomic_add!(started, 1)
        cfg.i == 2 && throw(CuError(CUDA.ERROR_ILLEGAL_ADDRESS))
        sleep(0.1)
    end
    @test started[] < n
end

@testset "candidates compile in the caller's context" begin
    ctx = CuContext(device())
    try
        context!(ctx) do
            a = CUDA.rand(Float32, tuning_n)
            b = CUDA.zeros(Float32, tuning_n)
            contexts = Channel{CuContext}(Inf)
            result = ct.autotune((tile=(256, 1024),); samples=1) do cfg
                put!(contexts, context())
                copy_launch(a, b, cfg.tile)
            end
            close(contexts)
            @test all(==(ctx), contexts)
            @test Array(b) == Array(a)
        end
    finally
        CUDA.unsafe_destroy!(ctx)
    end
end

@testset "setup runs before every sample" begin
    a = CUDA.zeros(Float32, tuning_n)
    # the value each `setup` call finds, i.e. how often the kernel ran since the last one
    seen = Float32[]
    setup = cfg -> begin
        push!(seen, only(unique(Array(a))))
        fill!(a, 0)
    end
    result = ct.autotune((tile=(256, 1024),); setup, samples=4) do cfg
        @cuda backend=cuTile blocks=cld(tuning_n, cfg.tile) tuning_increment(a, ct.Constant(cfg.tile))
    end
    # compiling the candidates launched nothing
    @test first(seen) == 0
    @test all(==(1), seen[2:end])
    # each candidate is launched once untimed, then once per sample
    @test length(seen) == sum(trial -> trial.samples + 1, result.trials)
end

@testset "dry run" begin
    a = CUDA.zeros(Float32, tuning_n)
    launch() = @cuda backend=cuTile blocks=cld(tuning_n, 1024) tuning_increment(a, ct.Constant(1024))
    dry_run() do
        launch()
    end
    @test all(iszero, Array(a))
    launch()
    @test all(==(1), Array(a))

    # the grid is still checked
    dry_run() do
        @test_throws "24-bit limit" @cuda backend=cuTile blocks=2^24 tuning_increment(a, ct.Constant(1024))
    end

    # nor do launches that take other routes submit their kernels
    CUDACore = CUDA.CUDACore
    call = CUDACore.KernelCall(tuning_increment, a, ct.Constant(1024); backend=ct.TileBackend())
    kernel = CUDACore.kernel_compile(call)
    other = CuStream()
    owner = a.data[].stream
    sums = CUDA.fill(-1f0, tuning_n)
    dry_run() do
        CUDACore.kernel_launch(kernel, call; blocks=cld(tuning_n, 1024), stream=other)
        ct.@. a = a + 1f0
        sum!(sums, ct.Tiled(a))
    end
    # nor take the arrays' memory for the launch's stream
    @test a.data[].stream == owner
    @test all(==(1), Array(a))
    @test all(==(-1), Array(sums))
    CUDACore.kernel_launch(kernel, call; blocks=cld(tuning_n, 1024))
    @test all(==(2), Array(a))
end

@testset "arguments" begin
    @test_throws "unknown search strategy :random" ct.autotune(identity, (tile=(1,),); strategy=:random)
    @test_throws "samples must be at least 1" ct.autotune(identity, (tile=(1,),); samples=0)
    @test_throws "tolerance must be nonnegative" ct.autotune(identity, (tile=(1,),); tolerance=-0.1)
end

@testset "launches are observed" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    conv = ct.cuTileconvert
    kernel = @cuda backend=cuTile launch=false tuning_copy(a, b, ct.Constant(1024))
    observed = ct.TileKernel[]
    dry_run(observed) do
        copy_launch(a, b, 1024)
        kernel(conv(a), conv(b), conv(ct.Constant(1024)); blocks=cld(tuning_n, 1024))
        copy_launch(a, b, 256)
    end
    @test length(observed) == 3
    digests = map(ct.kernel_digest, observed)
    @test digests[1] == digests[2] != digests[3]
    @test all(iszero, Array(b))

    # once per launch, whichever route it takes
    CUDACore = CUDA.CUDACore
    call = CUDACore.KernelCall(tuning_copy, a, b, ct.Constant(1024); backend=ct.TileBackend())
    kernel = CUDACore.kernel_compile(call)
    for launch in (() -> CUDACore.kernel_launch(kernel, call; blocks=cld(tuning_n, 1024)),
                   () -> (ct.@. b = a + 1f0),
                   () -> sum!(b, ct.Tiled(a)))
        observed = ct.TileKernel[]
        dry_run(launch, observed)
        @test length(observed) == 1
    end
    @test all(iszero, Array(b))

    # the digest is only computed when asked for, without compiling the kernel again
    a = CUDA.rand(Float32, tuning_n)
    observed = ct.TileKernel[]
    dry_run(() -> @cuda(backend=cuTile, blocks=cld(tuning_n, 128), tuning_increment(a, ct.Constant(128))),
            observed)
    tt = Tuple{map(Core.Typeof, (conv(a), conv(ct.Constant(128))))...}
    results = ct.cached_results(ct.tile_job(tuning_increment, tt))
    @test results.cubin !== nothing && results.digest === nothing
    @test_throws "no kernels executed" ct.@device_code_tiled io=devnull ct.kernel_digest(only(observed))
    @test results.digest !== nothing
end
