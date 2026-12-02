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
    result = ct.autotune(cfg -> copy_launch(a, b, cfg.tile), space; samples=3, search=:exhaustive)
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
    with(cuTile.dry_run => true) do
        launch()
    end
    @test all(iszero, Array(a))
    launch()
    @test all(==(1), Array(a))

    # the grid is still checked
    with(cuTile.dry_run => true) do
        @test_throws "24-bit limit" @cuda backend=cuTile blocks=2^24 tuning_increment(a, ct.Constant(1024))
    end
end

@testset "arguments" begin
    @test_throws "unknown search strategy :random" ct.autotune(identity, (tile=(1,),); search=:random)
    @test_throws ArgumentError ct.autotune(identity, (tile=(1,),); search=false)
    @test_throws "samples must be at least 1" ct.autotune(identity, (tile=(1,),); samples=0)
    @test_throws "tolerance must be nonnegative" ct.autotune(identity, (tile=(1,),); tolerance=-0.1)
end

@testset "launches are observed" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    conv = ct.cuTileconvert
    kernel = @cuda backend=cuTile launch=false tuning_copy(a, b, ct.Constant(1024))
    observed = ct.TileKernel[]
    with(cuTile.launch_observer => observed, cuTile.dry_run => true) do
        copy_launch(a, b, 1024)
        kernel(conv(a), conv(b), conv(ct.Constant(1024)); blocks=cld(tuning_n, 1024))
        copy_launch(a, b, 256)
    end
    @test length(observed) == 3
    digests = map(ct.kernel_digest, observed)
    @test digests[1] == digests[2] != digests[3]
    @test all(iszero, Array(b))
end


## tuned call sites

# A launch of `tuning_copy`, as a call site does it.
copy_site(a, b; space=(tile=(1024, 256),), kwargs...) =
    ct.tuned(cfg -> copy_launch(a, b, cfg.tile), space; kwargs...)

# The record key of calling `f` on the configurations of `space`.
record_key(f, space; key=()) = first(cuTile.identify(f, cuTile.configurations(space), key, device()))

@testset "without a record, the first configuration" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    seen = []
    seen_lock = ReentrantLock()
    site(search) = ct.tuned(; store, search, tile=(1024, 256)) do cfg
        # candidates are compiled concurrently
        Base.@lock seen_lock push!(seen, cfg)
        copy_launch(a, b, cfg.tile)
    end
    # a dry run to identify the kernel, then the launch
    site(false)
    @test seen == [(tile=1024,), (tile=1024,)]
    @test Array(b) == Array(a)
    @test isempty(readdir(store))
    # then remembered
    empty!(seen)
    site(false)
    @test seen == [(tile=1024,)]

    # searching is not prevented by having fallen back to the default
    empty!(seen)
    site(true)
    @test length(seen) > 10
    @test length(readdir(store)) == 1
    record = cuTile.TOML.parsefile(joinpath(store, only(readdir(store))))
    @test record["config"] in ("(tile = 1024,)", "(tile = 256,)")
    @test record["kernels"] == "tuning_copy"
    @test record["device"] == CUDA.name(device())
    @test length(record["trials"]) == 2

    # after which the record is used
    empty!(seen)
    site(true)
    site(false)
    @test length(seen) == 2

    @test_throws "unknown search strategy :random" site(:random)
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
    # the same closure type, with spaces of the same type
    seen = []
    site(space) = ct.tuned(cfg -> (push!(seen, cfg); copy_launch(a, b, cfg.tile)), space; store)
    site((tile=(1024, 512),))
    site((tile=(256, 128),))
    site((tile=(1024, 512),))
    @test unique(seen) == [(tile=1024,), (tile=256,)]

    # a redefinition makes it look again
    empty!(seen)
    site((tile=(1024, 512),))
    @eval tuning_redefined() = nothing
    site((tile=(1024, 512),))
    @test length(seen) == 3

    # and so does a record saved meanwhile, which might be for this site
    empty!(seen)
    ct.tuned(cfg -> copy_launch(a, b, cfg.tile), (tile=(1024, 512),); store, search=true)
    site((tile=(1024, 512),))
    @test length(seen) == 2

    # the shipped records count
    shipped = [mktempdir(), mktempdir()]
    space = (tile=(1024, 512, 256),)
    key = record_key(cfg -> copy_launch(a, b, cfg.tile), space)
    for (dir, (config, index)) in zip(shipped, (("(tile = 512,)", 2), ("(tile = 256,)", 3)))
        write(joinpath(dir, cuTile.record_name(key, device())),
              "config = \"$config\"\nindex = $(repr(index))\n")
    end
    empty!(seen)
    store = mktempdir()
    for dir in shipped
        ct.tuned(cfg -> (push!(seen, cfg); copy_launch(a, b, cfg.tile)), space; store, shipped=dir)
    end
    @test seen[[2, 4]] == [(tile=512,), (tile=256,)]
end

@testset "nested call sites" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    inner_store = mktempdir()
    # whether each launch of the inner site's search was a dry run
    dry = Bool[]
    ct.tuned(; store=mktempdir(), tile=(1024, 256)) do cfg
        ct.tuned(inner -> copy_launch(a, b, inner.tile), (tile=(256, 1024),);
                 store=inner_store, search=true, setup=inner -> push!(dry, cuTile.dry_run[]))
    end
    # it searched when the outer site launched, not while that was identified
    @test length(readdir(inner_store)) == 1
    @test !isempty(dry) && !any(dry)

    # nor while the outer site searches, even for the same record, which would mean
    # waiting for its own search
    space = (tile=(1024, 256),)
    inner_searches = Ref(0)
    outer = Threads.@spawn ct.tuned(space; store=mktempdir(), search=true) do cfg
        ct.tuned(inner -> copy_launch(a, b, inner.tile), space; store=mktempdir(), search=true,
                 setup=inner -> inner_searches[] += 1)
    end
    @test timedwait(() -> istaskdone(outer), 120) === :ok
    istaskdone(outer) && wait(outer)
    # the outer site's final launch is the first outside its search
    @test inner_searches[] > 0
end

@testset "keys separate records" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = mktempdir()
    copy_site(a, b; store, search=true, key=(1,))
    copy_site(a, b; store, search=true, key=(2,))
    @test length(readdir(store)) == 2
end

@testset "setup before the launch" begin
    a = CUDA.zeros(Float32, tuning_n)
    resets = Ref(0)
    setup = cfg -> (resets[] += 1; fill!(a, 0))
    site() = ct.tuned(; store=mktempdir(), search=true, setup, tile=(256, 1024)) do cfg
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
        copy_site(a, b; store, search=true)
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

@testset "an unwritable store" begin
    a = CUDA.rand(Float32, tuning_n)
    b = CUDA.zeros(Float32, tuning_n)
    store = joinpath(tempname(), "store")
    touch(dirname(store))   # a file, so the store cannot be created
    @test_logs (:warn, r"Cannot save tuning records") match_mode=:any copy_site(a, b; store, search=true)
    # another site with the same kernels and space finds the record in memory
    seen = Ref(0)
    ct.tuned(cfg -> (seen[] += 1; copy_launch(a, b, cfg.tile)), (tile=(1024, 256),); store, search=true)
    @test seen[] == 2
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
    site() = ct.tuned(; store, search=true, setup, tile=(1024, 256)) do cfg
        cuTile.dry_run[] && !haskey(task_local_storage(), :caller) &&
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
            search = true
            ct.@tuned(search=search, tile=(1024, 256)) do cfg
                copy_launch(a, b, cfg.tile)
            end
            @test length(readdir(ct.tuning_store(Main))) == 1
            @test startswith(ct.tuning_store(Main), dir)
        end
    end

    # the call forms
    store = mktempdir()
    seen = []
    search = false
    kwargs = (; store, search)
    record = cfg -> (push!(seen, cfg); launch(cfg))
    configs = [(tile=1024,), (tile=256,)]
    ct.@tuned(record; store, tile=(1024, 256))
    ct.@tuned(record, configs; store)
    ct.@tuned(record, configs, store=store)
    ct.@tuned(configs; store, search) do cfg
        record(cfg)
    end
    ct.@tuned(configs, store=store, search=false) do cfg
        record(cfg)
    end
    ct.@tuned(; kwargs..., tile=(1024, 256)) do cfg
        record(cfg)
    end
    ct.@tuned(tile=(1024, 256); kwargs...) do (; tile)
        record((; tile))
    end
    @test length(seen) == 13 && all(==((tile=1024,)), seen)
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

    tuned_copy!(b, a; search=false) = ct.@tuned(search=search, tile=(1024, 256)) do cfg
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
        Base.ScopedValues.with(f, cuTile.launch_observer => observed)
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

            @test length(launches(() -> TunedKernels.tuned_copy!(b, a; search=true))) > 2
            @test ct.tuning_store(TunedKernels) ==
                  joinpath($dir, "depot", "scratchspaces", $tuned_package_uuid, "tuning")
            @test length(readdir(ct.tuning_store(TunedKernels))) == 1
        end, dir)

        # another session finds the record
        @test run_tuned_package(quote
            @test length(launches(() -> TunedKernels.tuned_copy!(b, a; search=true))) == 1
        end, dir)
    end
end
