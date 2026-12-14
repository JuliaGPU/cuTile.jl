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

@testset "verify after warm-up" begin
    a = CUDA.zeros(Float32, tuning_n)
    checks = Float32[]
    references = Ref(0)
    function verify()
        references[] += 1
        return () -> begin
            value = first(Array(a))
            push!(checks, value)
            value == 1
        end
    end
    launch(cfg) = @cuda backend=cuTile blocks=cld(tuning_n, cfg.tile) tuning_increment(a, ct.Constant(cfg.tile))
    space = (tile=(256, 1024),)
    setup = cfg -> fill!(a, cfg.tile == 256 ? 1 : 0)
    result = ct.autotune(launch, space; setup, verify, samples=2)
    @test references[] == 1
    @test checks == [2, 1]
    @test result.best == (tile=1024,)
    failed = first(result.trials)
    @test failed.time == Inf && failed.samples == 0
    @test occursin("verification failed", sprint(showerror, failed.error))
    @test_throws "verification failed" ct.autotune(launch, space; verify=() -> () -> false)
    @test_throws "broken checker" ct.autotune(launch, space; verify=() -> () -> error("broken checker"))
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


## tuned call sites

# A launch of `tuning_copy`, as a call site does it.
copy_site(a, b; space=(tile=(1024, 256),), kwargs...) =
    ct.tuned(cfg -> copy_launch(a, b, cfg.tile), space; kwargs...)

# The record key of calling `f` on the configurations of `space`.
record_key(f, space; key=()) =
    cuTile.tuning_record_key(cuTile.observe(f, cuTile.first_configuration(space)),
                             cuTile.configurations(space), key, device())

# Write a record for `key` that names configuration `index`, `config`.
write_record(dir, key, config, index) =
    write(joinpath(dir, cuTile.record_name(key, device())),
          "config = \"$(repr(config))\"\nindex = $index\n")

@testset "without a record, the first configuration" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    seen = []
    seen_lock = ReentrantLock()
    site(miss) = ct.tuned(; store, miss, tile=(1024, 256)) do cfg
        # candidates are compiled concurrently
        Base.@lock seen_lock push!(seen, cfg)
        copy_launch(a, b, cfg.tile)
    end
    # a dry run to identify the kernel, then the launch
    site(:default)
    @test seen == [(tile=1024,), (tile=1024,)]
    @test Array(b) == Array(a)
    @test isempty(readdir(store))
    # then remembered, rather than looking for a record again
    key = record_key(cfg -> copy_launch(a, b, cfg.tile), (tile=(1024, 256),))
    write_record(store, key, (tile=256,), 2)
    empty!(seen)
    site(:default)
    @test seen == [(tile=1024,), (tile=1024,)]
    rm(joinpath(store, cuTile.record_name(key, device())))

    # searching is not prevented by having fallen back to the default
    empty!(seen)
    site(:search)
    @test length(seen) > 10
    @test length(readdir(store)) == 1
    record = cuTile.TOML.parsefile(joinpath(store, only(readdir(store))))
    @test record["config"] in ("(tile = 1024,)", "(tile = 256,)")
    @test record["kernels"] == "tuning_copy"
    @test record["device"] == CUDA.name(device())
    @test [entry["config"] for entry in record["fastest"]] ⊆ ["(tile = 1024,)", "(tile = 256,)"]
    @test length(record["fastest"]) == 2 && issorted(record["fastest"]; by=entry -> entry["time"])

    # after which the record is used
    empty!(seen)
    site(:search)
    site(:default)
    @test repr(seen[2]) == repr(seen[4]) == record["config"]
    @test length(seen) == 4

    @test_throws "unknown `miss` value :random" site(:random)
    @test_throws "unknown search strategy :random" ct.tuned(; store, strategy=:random, tile=(1,)) do cfg end
end

@testset "miss=:error" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store, shipped = mktempdir(), mktempdir()
    seen = []
    site(miss) = ct.tuned(; store, shipped, miss, tile=(1024, 256)) do cfg
        push!(seen, cfg)
        copy_launch(a, b, cfg.tile)
    end
    err = try site(:error); nothing catch err; err end
    @test err isa ErrorException
    @test occursin("tuning_copy", err.msg) && occursin(store, err.msg) && occursin(shipped, err.msg)
    # nothing was launched
    @test seen == [(tile=1024,)]
    @test all(iszero, Array(b))

    # what a call without a record remembered does not hide the miss
    site(:default)
    @test_throws "no tuning record applies" site(:error)

    # with a record, the call launches the configuration it names
    key = record_key(cfg -> copy_launch(a, b, cfg.tile), (tile=(1024, 256),))
    write_record(shipped, key, (tile=256,), 2)
    empty!(seen)
    site(:error)
    @test last(seen) == (tile=256,)
    @test Array(b) == Array(a)

    # demoted where a call would not search either: while a launch is identified, and
    # while `autotune` searches
    fresh = mktempdir()
    dry_run(() -> copy_site(a, b; store=fresh, miss=:error))
    result = ct.autotune((tile=(1024, 256),); samples=1) do cfg
        copy_site(a, b; store=fresh, space=(tile=(cfg.tile, 512),), miss=:error)
    end
    @test result.best.tile in (1024, 256)
end

@testset "the key identifies the code launched" begin
    source = """
        import cuTile as ct
        function tuning_kernel(a::ct.TileArray{T,1}, b::ct.TileArray{T,1}, tile::Int) where {T}
            bid = ct.bid(1)
            ct.store(b; index=bid, tile=ct.load(a; index=bid, shape=(tile,)) .* 2)
            return
        end
        """
    copies = map([("/one/place/kernels.jl", ""), ("/another/place/kernels.jl", "# a comment\n\n")]) do (path, prefix)
        mod = Module()
        Base.include_string(mod, prefix * source, path)
        Base.invokelatest(getglobal, mod, :tuning_kernel)
    end
    changed = let mod = Module()
        Base.include_string(mod, replace(source, ".* 2" => ".* 3"), "/one/place/kernels.jl")
        Base.invokelatest(getglobal, mod, :tuning_kernel)
    end
    launch(kernel, a, b) = cfg -> @cuda backend=cuTile blocks=cld(length(b), cfg.tile) kernel(
        a, b, ct.Constant(cfg.tile))

    a = CUDA.rand(Float32, tuning_n + 1)
    b = CUDA.zeros(Float32, tuning_n)
    space = (tile=(1024, 256),)
    key = record_key(launch(copies[1], a, b), space)
    @test record_key(launch(copies[2], a, b), space) == key
    @test record_key(launch(changed, a, b), space) != key
    @test record_key(launch(copies[1], a, b), (tile=(256, 1024),)) != key
    @test record_key(launch(copies[1], a, b), space; key=(1,)) != key
    @test record_key(launch(copies[1], Float16.(a), Float16.(b)), space) != key
    @test record_key(launch(copies[1], view(a, 2:tuning_n + 1), b), space) != key

    # every kernel launched counts, in order and as often as it is launched
    first_kernel = launch(copies[1], a, b)
    second_kernel = cfg -> copy_launch(a, b, cfg.tile)
    keys = [record_key(f, space) for f in (first_kernel, second_kernel,
                                          cfg -> (first_kernel(cfg); second_kernel(cfg)),
                                          cfg -> (second_kernel(cfg); first_kernel(cfg)),
                                          cfg -> (first_kernel(cfg); first_kernel(cfg)))]
    @test allunique(keys)

    # configurations that print alike, but have different types
    @test record_key(second_kernel, [(tile=1024,), (tile=Int32(256),)]) !=
          record_key(second_kernel, [(tile=1024,), (tile=256,)])

    # including a kernel compiled before
    kernel = @cuda backend=cuTile launch=false copies[1](a, b, ct.Constant(1024))
    conv = ct.cuTileconvert
    prebuilt = cfg -> kernel(conv(a), conv(b), conv(ct.Constant(1024)); blocks=cld(tuning_n, 1024))
    @test record_key(prebuilt, (tile=(1024,),)) == record_key(launch(copies[1], a, b), (tile=(1024,),))

    @test_throws "launches no cuTile kernel" ct.tuned(cfg -> nothing; store=mktempdir(), tile=(1,))
end

@testset "the session memo" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    # the same closure type and kernels, with spaces of the same type, of which only
    # one has a record
    seen = []
    site(space; store=store) =
        ct.tuned(cfg -> (push!(seen, cfg); copy_launch(a, b, cfg.tile)), space; store)
    recorded = mktempdir()
    write_record(recorded, record_key(cfg -> copy_launch(a, b, cfg.tile), (tile=(1024, 256),)),
                 (tile=256,), 2)
    spaces = ((tile=(1024, 512),), (tile=(1024, 256),), (tile=(1024, 512),))
    @test [(site(space; store=recorded); last(seen)) for space in spaces] ==
          [(tile=1024,), (tile=256,), (tile=1024,)]

    # a record saved meanwhile, which might be for this site, makes it look again
    site((tile=(1024, 512),))
    @test last(seen) == (tile=1024,)
    empty!(seen)
    ct.tuned(cfg -> copy_launch(a, b, cfg.tile), (tile=(1024, 512),); store, miss=:search)
    record = cuTile.TOML.parsefile(joinpath(store, only(readdir(store))))
    site((tile=(1024, 512),))
    @test seen[1] == (tile=1024,)
    @test length(seen) == 2 && repr(seen[2]) == record["config"]

    # the shipped records count
    shipped = [mktempdir(), mktempdir()]
    space = (tile=(1024, 512, 256),)
    key = record_key(cfg -> copy_launch(a, b, cfg.tile), space)
    for (dir, (config, index)) in zip(shipped, (((tile=512,), 2), ((tile=256,), 3)))
        write_record(dir, key, config, index)
    end
    empty!(seen)
    store = mktempdir()
    for dir in shipped
        ct.tuned(cfg -> (push!(seen, cfg); copy_launch(a, b, cfg.tile)), space; store, shipped=dir)
    end
    @test seen[[2, 4]] == [(tile=512,), (tile=256,)]
end

function tuning_scale(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, tile::Int,
                      factor::Int)
    bid = ct.bid(1)
    ct.store(b; index=bid, tile=ct.load(a; index=bid, shape=(tile,)) .* Float32(factor))
    return
end

@testset "only a search verifies candidates" begin
    a = CUDA.rand(Float32, tuning_n)
    b = similar(a)
    store = mktempdir()
    references = Ref(0)
    function verify()
        references[] += 1
        expected = Array(a)
        return () -> Array(b) == expected
    end
    # The last candidate skips a block. Without setup it would pass by leaving
    # the previous candidate's output in place.
    blocks = cld(tuning_n, 256)
    space = [(factor=2, blocks=blocks), (factor=1, blocks=blocks), (factor=1, blocks=blocks-1)]
    setup = cfg -> fill!(b, NaN32)
    function site(miss; verify=verify)
        ct.@tuned(space; store, miss, verify, setup) do cfg
            @cuda backend=cuTile blocks=cfg.blocks tuning_scale(
                a, b, ct.Constant(256), ct.Constant(cfg.factor))
        end
    end
    site(:default)
    @test references[] == 0
    @test Array(b) == 2 .* Array(a)
    @test_throws "verification failed" site(:search; verify=() -> () -> false)
    @test isempty(readdir(store))

    site(:search)
    record = cuTile.TOML.parsefile(only(readdir(store; join=true)))
    @test record["index"] == 2
    @test !haskey(record, "default_time")
    @test only(record["fastest"])["config"] == repr(space[2])
    for miss in (:default, :search, :error)
        fill!(b, 0)
        site(miss)
        @test Array(b) == Array(a)
    end
    @test references[] == 1
end

@testset "the memo tells launches of other code apart" begin
    a = CUDA.rand(Float32, tuning_n + 1)
    b = CUDA.zeros(Float32, tuning_n)
    space = (tile=(1024, 512, 256, 128, 64),)
    launch(x, y, factor) = cfg -> @cuda backend=cuTile blocks=cld(tuning_n, cfg.tile) tuning_scale(
        x, y, ct.Constant(cfg.tile), ct.Constant(factor))
    # arguments of the same types, so closures of the same type, that launch other code:
    # another `ct.Constant` value, another alignment, and aliased arrays
    whole = view(a, 1:tuning_n)
    variants = [(whole, view(b, :), 2), (whole, view(b, :), 3),
                (view(a, 2:tuning_n + 1), view(b, :), 2), (whole, whole, 2)]
    @test allequal(typeof(launch(variant...)) for variant in variants)
    store = mktempdir()
    keys = [record_key(launch(variant...), space) for variant in variants]
    @test allunique(keys)
    for (i, key) in enumerate(keys)
        write_record(store, key, (tile=space.tile[i + 1],), i + 1)
    end
    seen = []
    for _ in 1:2, (i, variant) in enumerate(variants)
        ct.tuned(cfg -> (push!(seen, cfg); launch(variant...)(cfg)), space; store)
        @test last(seen) == (tile=space.tile[i + 1],)
    end
end

@testset "a redefined kernel is launched as redefined" begin
    source(factor) = """
        import cuTile as ct
        function tuning_redefined(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1}, tile::Int)
            bid = ct.bid(1)
            ct.store(b; index=bid, tile=ct.load(a; index=bid, shape=(tile,)) .* $factor)
            return
        end
        """
    mod = Module()
    Base.include_string(mod, source(2), "kernels.jl")
    kernel = Base.invokelatest(getglobal, mod, :tuning_redefined)
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    space = (tile=(1024, 256),)
    launch = cfg -> @cuda backend=cuTile blocks=cld(tuning_n, cfg.tile) kernel(
        a, b, ct.Constant(cfg.tile))
    store = mktempdir()
    seen = []
    site() = ct.tuned(cfg -> (push!(seen, cfg); launch(cfg)), space; store)
    site()
    @test Array(b) ≈ 2 .* Array(a)
    @test last(seen) == (tile=1024,)

    Base.include_string(mod, source(3), "kernels.jl")
    write_record(store, record_key(launch, space), (tile=256,), 2)
    site()
    @test Array(b) ≈ 3 .* Array(a)
    @test last(seen) == (tile=256,)
end

@testset "nested call sites" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    inner_store = mktempdir()
    # whether each launch of the inner site's search was a dry run
    dry = Bool[]
    ct.tuned(; store=mktempdir(), tile=(1024, 256)) do cfg
        ct.tuned(inner -> copy_launch(a, b, inner.tile), (tile=(256, 1024),);
                 store=inner_store, miss=:search, setup=inner -> push!(dry, cuTile.is_dry_run()))
    end
    # it searched when the outer site launched, not while that was identified
    @test length(readdir(inner_store)) == 1
    @test !isempty(dry) && !any(dry)

    # nor while the outer site searches, even for the same record, which would mean
    # waiting for its own search
    space = (tile=(1024, 256),)
    inner_searches = Ref(0)
    outer = Threads.@spawn ct.tuned(space; store=mktempdir(), miss=:search) do cfg
        ct.tuned(inner -> copy_launch(a, b, inner.tile), space; store=mktempdir(), miss=:search,
                 setup=inner -> inner_searches[] += 1)
    end
    @test timedwait(() -> istaskdone(outer), 120) === :ok
    istaskdone(outer) && wait(outer)
    # the outer site's final launch is the first outside its search
    @test inner_searches[] > 0

    # one that has no record looks for one once, not on every launch of the search
    c = CUDA.zeros(Float32, tuning_n)
    inner_store = mktempdir()
    calls = Threads.Atomic{Int}(0)
    logs, _ = Test.collect_test_logs(; min_level=Base.CoreLogging.Debug) do
        ct.tuned(space; store=mktempdir(), miss=:search) do cfg
            Threads.atomic_add!(calls, 1)
            ct.tuned(; store=inner_store, miss=:search, tile=(1024, 256)) do inner
                @cuda backend=cuTile blocks=cld(tuning_n, inner.tile) tuning_increment(
                    c, ct.Constant(inner.tile))
            end
            copy_launch(a, b, cfg.tile)
        end
    end
    lookups = count(log -> occursin("No tuning record", log.message) &&
                           occursin("tuning_increment", log.message), logs)
    @test calls[] > 4
    @test lookups == 1
end

@testset "keys separate records" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    copy_site(a, b; store, miss=:search, key=(1,))
    copy_site(a, b; store, miss=:search, key=(2,))
    @test length(readdir(store)) == 2
end

@testset "setup before the launch" begin
    a = CUDA.zeros(Float32, tuning_n)
    resets = Ref(0)
    setup = cfg -> (resets[] += 1; fill!(a, 0))
    site() = ct.tuned(; store=mktempdir(), miss=:search, setup, tile=(256, 1024)) do cfg
        @cuda backend=cuTile blocks=cld(tuning_n, cfg.tile) tuning_increment(a, ct.Constant(cfg.tile))
    end
    site()
    # every launch but the last was undone
    @test all(==(1), Array(a))
    @test resets[] > 2
end

@testset "searching while capturing a graph" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    copy_site(a, b; store)
    @test_throws "capturing" CUDA.capture() do
        copy_site(a, b; store, miss=:search)
    end
    @test isempty(readdir(store))
end

@testset "records" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    space = (tile=(1024, 512, 256),)
    key = record_key(cfg -> copy_launch(a, b, cfg.tile), space)
    name = cuTile.record_name(key, device())
    write_record(dir, config, index; file=name) =
        write(joinpath(mkpath(dir), file), "config = \"$config\"\nindex = $(repr(index))\n")
    # which configuration the site launches, from the store, the shipped records, or neither
    function used(store, shipped)
        cuTile.clear_tuning!(mktempdir())
        seen = []
        ct.tuned(cfg -> (push!(seen, cfg); copy_launch(a, b, cfg.tile)), space; store, shipped)
        return last(seen).tile
    end

    store, shipped = mktempdir(), mktempdir()
    write_record(shipped, "(tile = 512,)", 2)
    @test used(store, shipped) == 512
    write_record(store, "(tile = 256,)", 3)
    @test used(store, shipped) == 256

    # a record from another GPU of the same compute capability, unless there is one
    # from the same
    store, shipped = mktempdir(), mktempdir()
    other = replace(name, r"\..*\.toml$" => ".Another_GPU.toml")
    write_record(store, "(tile = 256,)", 3; file=other)
    @test used(store, shipped) == 256
    write_record(shipped, "(tile = 512,)", 2)
    @test used(store, shipped) == 512

    # records that name no configuration of the space
    for (config, index) in (("(tile = 128,)", 2), ("(tile = 512,)", 4), ("(tile = 512,)", 1),
                            ("(tile = 512,)", true), ("(tile = 512,)", "2"))
        store = mktempdir()
        write_record(store, config, index)
        @test used(store, nothing) == 1024
    end
    store = mktempdir()
    write(joinpath(store, name), "not toml = = =")
    @test used(store, nothing) == 1024
end

@testset "search requires the current GPU model and tileiras" begin
    a = CUDA.rand(Float32, tuning_n)
    b = similar(a)
    space = (tile=(1024, 256),)
    key = record_key(cfg -> copy_launch(a, b, cfg.tile), space)
    name = ct.record_name(key, device())
    version = string(ct.tileiras_version())
    other = bytes2hex(key) * ".Another_GPU.$version.toml"
    stale = replace(name, version => "0.0.0")
    function record(dir, file, compiler)
        open(joinpath(dir, file), "w") do io
            ct.TOML.print(io, Dict("index" => 2, "config" => "(tile = 256,)",
                                   "tileiras" => compiler))
        end
    end

    for (file, compiler) in ((other, version), (stale, "0.0.0")), local_record in (true, false)
        store, shipped = mktempdir(), mktempdir()
        record(local_record ? store : shipped, file, compiler)
        setups = Ref(0)
        site(miss) = ct.tuned(space; store, shipped, miss, setup=cfg -> setups[] += 1) do cfg
            copy_launch(a, b, cfg.tile)
            cfg.tile
        end
        # A portable record, even when remembered, must not suppress a search.
        @test site(:default) == site(:error) == 256
        @test setups[] == 0
        tile = site(:search)
        @test setups[] > 0
        saved = ct.TOML.parsefile(joinpath(store, name))
        @test saved["tileiras"] == version
        @test saved["config"] == repr((; tile))
        @test isfile(joinpath(local_record ? store : shipped, file))
        setups[] = 0
        @test site(:default) == site(:search) == tile
        @test setups[] == 0
    end

    # An up-to-date shipped record suffices, even with a stale local one.
    store, shipped = mktempdir(), mktempdir()
    record(store, stale, "0.0.0")
    record(shipped, name, version)
    copy_site(a, b; store, shipped, miss=:search, setup=cfg -> error("unexpected search"))
end

@testset "an unwritable store" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = joinpath(tempname(), "store")
    touch(dirname(store))   # a file, so the store cannot be created
    @test_logs (:warn, r"Cannot save tuning records") match_mode=:any copy_site(a, b; store, miss=:search)
    # another site with the same kernels and space finds the record in memory
    # (`shipped` only so that the session does not remember the choice)
    seen = Ref(0)
    ct.tuned(cfg -> (seen[] += 1; copy_launch(a, b, cfg.tile)), (tile=(1024, 256),); store,
             shipped=mktempdir(), miss=:search)
    @test seen[] == 2

    # a module whose scratch space cannot be created still launches, with a shipped
    # record if there is one
    file = tempname()
    touch(file)
    cuTile.Scratch.with_scratch_directory(file) do
        shipped = mktempdir()
        launch = cfg -> copy_launch(a, b, cfg.tile)
        write_record(shipped, record_key(launch, (tile=(1024, 256),)), (tile=256,), 2)
        seen = []
        ct.tuned(cfg -> (push!(seen, cfg); launch(cfg)), (tile=(1024, 256),); store=Main, shipped,
                 miss=:error)
        @test last(seen) == (tile=256,)
        @test_logs (:warn, r"Cannot save tuning records") match_mode=:any ct.tuned(
            launch, (tile=(1024, 512),); store=Main, miss=:search)
        @test ct.clear_tuning!(Main) === nothing
        @test_throws "no record directory is available" ct.tuned(launch, (tile=(1024, 128),);
                                                                 store=Main, miss=:error)
    end
end

@testset "record contents" begin
    store = mktempdir()
    configs = [(tile=t,) for t in 1:8]
    times = [7e-3, 3e-3, Inf, 1e-3, 2e-3, 6e-3, 5e-3, 4e-3]
    trials = [cuTile.TuningTrial(config, time, isfinite(time) ? 10 : 0, nothing)
              for (config, time) in zip(configs, times)]
    result = cuTile.TuningResult(configs[4], trials, 0.0, 0.0)
    key = rand(UInt8, 32)
    Base.@lock cuTile.tuning_lock cuTile.save_record(store, key, device(), configs, 4, result,
                                                     [(f=tuning_copy,)])
    record = cuTile.TOML.parsefile(joinpath(store, cuTile.record_name(key, device())))
    @test record["config"] == "(tile = 4,)" && record["index"] == 4
    @test record["time"] == 1e-3 && record["default_time"] == 7e-3
    @test [entry["config"] for entry in record["fastest"]] ==
          ["(tile = $t,)" for t in (4, 5, 2, 8, 7)]
    @test !haskey(record, "trials")
end

@testset "concurrent searches" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    # candidates compiled, i.e. dry runs off the tasks that call the site
    compiled = Threads.Atomic{Int}(0)
    entered, resume = Channel{Nothing}(1), Channel{Nothing}(1)
    setups = Threads.Atomic{Int}(0)
    # the first sample of the search waits until resumed
    function setup(cfg)
        if Threads.atomic_add!(setups, 1) == 0
            put!(entered, nothing)
            take!(resume)
        end
    end
    site() = ct.tuned(; store, miss=:search, setup, tile=(1024, 256)) do cfg
        cuTile.is_dry_run() && !haskey(task_local_storage(), :caller) &&
            Threads.atomic_add!(compiled, 1)
        copy_launch(a, b, cfg.tile)
    end
    call() = task_local_storage(site, :caller, true)
    searcher = Threads.@spawn call()
    bind(entered, searcher)
    take!(entered)
    waiters = try
        waiters = [Threads.@spawn(call()) for _ in 1:3]
        searching = Base.@lock cuTile.tuning_lock only(values(cuTile.searches))
        @test timedwait(60) do
            Base.@lock cuTile.tuning_lock length(searching.waitq) == 3
        end === :ok
        waiters
    finally
        put!(resume, nothing)
    end
    tasks = [searcher; waiters]
    finished = timedwait(() -> all(istaskdone, tasks), 60) === :ok
    @test finished
    finished && foreach(wait, tasks)
    @test length(readdir(store)) == 1
    # one search
    @test compiled[] == 2
    @test isempty(cuTile.searches)
end

@testset "@tuned" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    launch = cfg -> copy_launch(a, b, cfg.tile)
    space = (tile=(1024, 256),)

    # outside a package, records go to the global scratch space, as with `@get_scratch!`
    @test ct.tuning_store(@__MODULE__) == ct.tuning_store(Main) ==
          cuTile.Scratch.scratch_dir("00000000-0000-0000-0000-000000000000", "tuning")
    @test ct.tuning_store(cuTile) ==
          cuTile.Scratch.scratch_dir(string(Base.PkgId(cuTile).uuid), "tuning")
    mktempdir() do dir
        cuTile.Scratch.with_scratch_directory(dir) do
            miss = :search
            ct.@tuned(miss=miss, tile=(1024, 256)) do cfg
                copy_launch(a, b, cfg.tile)
            end
            @test length(readdir(ct.tuning_store(Main))) == 1
            @test startswith(ct.tuning_store(Main), dir)
        end
    end

    # the call forms
    store = mktempdir()
    seen = []
    miss = :default
    kwargs = (; store, miss)
    record = cfg -> (push!(seen, cfg); launch(cfg))
    configs = [(tile=1024,), (tile=256,)]
    ct.@tuned(record; store, tile=(1024, 256))
    ct.@tuned(record, configs; store)
    ct.@tuned(record, configs, store=store)
    ct.@tuned(configs; store, miss) do cfg
        record(cfg)
    end
    ct.@tuned(configs, store=store, miss=:default) do cfg
        record(cfg)
    end
    ct.@tuned(; kwargs..., tile=(1024, 256)) do cfg
        record(cfg)
    end
    ct.@tuned(tile=(1024, 256); kwargs...) do (; tile)
        record((; tile))
    end
    @test length(seen) == 14 && all(==((tile=1024,)), seen)
    @test isempty(readdir(store))

    @test_throws "no search space" ct.@tuned(launch)
    @test_throws "either positionally or as keyword arguments" ct.@tuned(launch, configs; tile=(1,))
end

# A package whose kernel is compiled into its package image, and which tunes its launch.
const tuned_package = """
    module TunedKernels

    using CUDA, cuTile, PrecompileTools
    import cuTile as ct

    function copy_kernel(a, b, tile)
        bid = ct.bid(1)
        ct.store(b; index=bid, tile=ct.load(a; index=bid, shape=(tile,)))
        return
    end

    tuned_copy!(b, a; miss=:default) = ct.@tuned(miss=miss, tile=(1024, 256)) do cfg
        @cuda backend=cuTile blocks=cld(length(a), cfg.tile) copy_kernel(a, b, ct.Constant(cfg.tile))
    end

    @setup_workload begin
        a = CUDA.rand(Float32, $tuning_n); b = similar(a)
        @compile_workload begin
            @cuda backend=cuTile blocks=cld(length(a), 1024) copy_kernel(a, b, ct.Constant(1024))
        end
    end

    end
    """

const tuned_package_uuid = "4f5a3a1c-6a76-4d3e-9a9f-6f1d2b1b6c01"

const tuned_package_prelude = quote
    using CUDA, cuTile, Test, TunedKernels
    import cuTile as ct
    a = CUDA.rand(Float32, $tuning_n)
    b = CUDA.zeros(Float32, $tuning_n)
    # the launches of a call, through the observer that `tuned` uses
    function launches(f)
        observed = ct.TileKernel[]
        Base.ScopedValues.with(f, cuTile.launch_mode => cuTile.LaunchMode(false, observed))
        return observed
    end
end

function run_tuned_package(code, dir)
    script = joinpath(dir, "script.jl")
    write(script, string(tuned_package_prelude, "\n", code))
    project = dirname(Base.active_project())
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project $script`
    # a depot of its own for the package's image and scratch space, in front of ours
    env = ("JULIA_DEPOT_PATH" => join([joinpath(dir, "depot"); DEPOT_PATH], ":"),
           # the package's dependencies are found in environments up to its own
           "JULIA_LOAD_PATH" => join([project, joinpath(dir, "packages"), "@stdlib"], ":"))
    out = IOBuffer()
    ok = success(pipeline(ignorestatus(addenv(cmd, env...)); stdout=out, stderr=out))
    ok || println(stderr, "--- child output ---\n", String(take!(out)), "\n--- end ---")
    return ok
end

@testset "a package's records" begin
    mktempdir() do dir
        pkg = joinpath(dir, "packages", "TunedKernels")
        mkpath(joinpath(pkg, "src"))
        write(joinpath(pkg, "src", "TunedKernels.jl"), tuned_package)
        write(joinpath(pkg, "Project.toml"), """
            name = "TunedKernels"
            uuid = "$tuned_package_uuid"

            [deps]
            CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
            PrecompileTools = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
            cuTile = "0dea8319-8c4a-4662-a73d-20234d115b9a"
            """)

        # the kernel from the package image is observed with its digest, and a search
        # saves its record in the package's scratch space
        @test run_tuned_package(quote
            conv = ct.cuTileconvert
            tt = Tuple{map(Core.Typeof, (conv(a), conv(b), conv(ct.Constant(1024))))...}
            results = ct.cached_results(ct.tile_job(TunedKernels.copy_kernel, tt))
            @test results.cubin !== nothing && results.digest !== nothing
            @test ct.kernel_digest(only(launches(() -> TunedKernels.tuned_copy!(b, a)))) == results.digest

            @test length(launches(() -> TunedKernels.tuned_copy!(b, a; miss=:search))) > 2
            @test ct.tuning_store(TunedKernels) ==
                  joinpath($dir, "depot", "scratchspaces", $tuned_package_uuid, "tuning")
            @test length(readdir(ct.tuning_store(TunedKernels))) == 1
        end, dir)

        # another session finds the record
        @test run_tuned_package(quote
            @test length(launches(() -> TunedKernels.tuned_copy!(b, a; miss=:search))) == 1
        end, dir)
    end
end
