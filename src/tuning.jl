#=============================================================================
 Autotuning

 `autotune(f, space)` times a launch under every configuration of a search
 space and returns the fastest. A configuration is a `NamedTuple` that `f`
 interprets, so tile sizes, hints and grids are tuned the same way.
=============================================================================#

# A sample covers at least this much time: for short kernels, one call is
# dominated by launch overhead and timer resolution.
const SAMPLE_TIME = 1e-3

struct TuningTrial
    config::NamedTuple
    time::Float64
    samples::Int
    error::Union{Nothing, CapturedException}
end

"""
    TuningResult

The outcome of [`autotune`](@ref). Its fields are

- `best`: the chosen configuration;
- `trials`: one entry per configuration, in the order of the search space, each with
  the fields `config`, `time` (the fastest time per call observed, in seconds, where
  short calls are timed in batches; `Inf` for a configuration that failed), `samples` (how often it was timed) and `error` (a
  `CapturedException` with the error it threw while being compiled, or `nothing`);
- `prepare_time` and `measure_time`: the wall time spent compiling the candidates and
  timing them, in seconds.

Displaying a `TuningResult` shows the trials ranked by time.
"""
struct TuningResult
    best::NamedTuple
    trials::Vector{TuningTrial}
    prepare_time::Float64
    measure_time::Float64
end

"""
    autotune(f, space; samples=10, tolerance=0.02, setup=nothing, search=true) -> TuningResult

Find the fastest configuration of a launch by timing every configuration in `space`.
`f(config)` performs the launch, or several, for one configuration:

```julia
result = ct.autotune((tm=(128, 64, 256), tn=(128, 64, 256), occupancy=(2, 1, 4))) do cfg
    @cuda backend=cuTile blocks=cld(M, cfg.tm) * cld(N, cfg.tn) occupancy=cfg.occupancy matmul(
        A, B, C, ct.Constant(cfg.tm), ct.Constant(cfg.tn), ct.Constant(32))
end
result.best         # (tm = 128, tn = 128, occupancy = 2), for instance
```

`space` is either a `NamedTuple` of collections, meaning every combination of their
values (with the first field varying fastest), or any collection of `NamedTuple`s with
the same field names, taken as is. A generator with a condition expresses constraints:
`((; tm, tn) for tm in (64, 128), tn in (64, 128) if tm >= tn)`. The first configuration
is the default: it wins ties.

The search first compiles every configuration, concurrently, by calling `f` with
cuTile launches turned into no-ops that compile and load their kernel but do not run
it. A configuration whose launch throws is recorded with its error and left out; if
every configuration fails, `autotune` throws. Then it launches each remaining
configuration once more, untimed, and times them in turns, `samples` times each,
keeping each one's fastest time per call and dropping those that are far behind the
best (more than 2× after the first round, 1.25× after the third). Without `setup`, a
sample of a call that takes less than about a millisecond times a batch of calls. The result's `best` is the first configuration, in the order of
`space`, whose time is within a fraction `tolerance` of the fastest one, so that
measurement noise does not decide between configurations that perform alike.

`f` is called many times, so it should only compute on the host and launch cuTile
kernels on the task's stream. Other GPU work in it, such as a `copyto!` or a CUDA.jl
kernel, also runs while the candidates are compiled. A launch overwrites its outputs
on every call: for a kernel that also reads what it writes, pass `setup(config)`,
which is called before every call after the compilation to restore the inputs, or
tune on scratch data. An error after the compilation, for instance from a kernel that
faults, is not caught, and neither is a CUDA error during it.

`search` selects the search strategy. Only exhaustive search exists: `true` or
`:exhaustive`.
"""
function autotune(f, space; samples::Integer=10, tolerance::Real=0.02, setup=nothing,
                  search::Union{Bool, Symbol}=true)
    search === true || search === :exhaustive ||
        throw(ArgumentError("unknown search strategy $(repr(search)); only `true` or `:exhaustive` are supported"))
    samples >= 1 || throw(ArgumentError("samples must be at least 1, got $samples"))
    tolerance >= 0 || throw(ArgumentError("tolerance must be nonnegative, got $tolerance"))
    CUDACore.is_capturing() &&
        error("cannot autotune while capturing a CUDA graph, as that launches the kernels")

    configs = configurations(space)
    n = length(configs)

    t0 = time_ns()
    errors = prepare(f, configs)
    prepare_time = (time_ns() - t0) / 1e9

    alive = findall(isnothing, errors)
    isempty(alive) &&
        error("all $n configurations failed; the first, $(first(configs)), with:\n" *
              sprint(showerror, first(errors)))

    t0 = time_ns()
    times, counts, alive = measure(f, configs, alive, samples, setup)
    measure_time = (time_ns() - t0) / 1e9

    best = choose(times, alive, tolerance)
    trials = [TuningTrial(configs[i], times[i], counts[i], errors[i]) for i in 1:n]
    return TuningResult(configs[best], trials, prepare_time, measure_time)
end

# The configurations of a search space, in order.
function configurations(space::NamedTuple)
    configs = vec([NamedTuple{keys(space)}(vals) for vals in Iterators.product(values(space)...)])
    isempty(configs) && throw(ArgumentError("the search space is empty"))
    return configs
end
function configurations(space)
    configs = collect(space)
    isempty(configs) && throw(ArgumentError("the search space is empty"))
    names = nothing
    for config in configs
        config isa NamedTuple ||
            throw(ArgumentError("a configuration must be a NamedTuple, got $(repr(config))"))
        names = something(names, keys(config))
        keys(config) == names ||
            throw(ArgumentError("configurations $(configs[1]) and $config have different fields"))
    end
    return configs
end

# Call `f` on every configuration with launches only compiling, in concurrent tasks
# (`tileiras` runs as a subprocess, so even a single thread compiles concurrently).
# Returns the error of each configuration, or `nothing`. A CUDA error is rarely
# specific to one configuration, as no kernel runs, and may leave the context
# unusable: it ends the search, like an interrupt.
function prepare(f, configs)
    n = length(configs)
    errors = Vector{Union{Nothing, CapturedException}}(nothing, n)
    # New tasks start without CUDA state, i.e., on the default device.
    ctx = CUDACore.context()
    next = Threads.Atomic{Int}(1)
    work() = try
        CUDACore.context!(ctx) do
            with(dry_run => true) do
                while (i = Threads.atomic_add!(next, 1)) <= n
                    try
                        f(configs[i])
                    catch err
                        (err isa InterruptException || err isa CUDACore.CuError) && rethrow()
                        errors[i] = CapturedException(err, catch_backtrace())
                    end
                end
            end
        end
    catch
        next[] = n + 1
        rethrow()
    end
    workers = [Threads.@spawn work() for _ in 1:min(n, max(1, Sys.CPU_THREADS ÷ 2))]
    try
        foreach(wait, workers)
    finally
        # After a failure, or an interrupt of the caller, let the workers finish the
        # configurations they have started, but no others.
        next[] = n + 1
        for worker in workers
            try
                wait(worker)
            catch err
                err isa TaskFailedException || rethrow()
            end
        end
    end
    return errors
end

# Time the candidates `alive` (indices into `configs`), returning the fastest time
# per call and the number of samples of each, and the candidates that survived.
function measure(f, configs, alive, samples, setup)
    function timed(i, evals)
        setup === nothing || setup(configs[i])
        CUDACore.synchronize()
        t0 = time_ns()
        for _ in 1:evals
            f(configs[i])
        end
        CUDACore.synchronize()
        return (time_ns() - t0) / 1e9 / evals
    end

    evals = ones(Int, length(configs))
    for i in alive
        # The first launch of a kernel can be slower, e.g. with lazy module loading.
        timed(i, 1)
        if setup === nothing
            evals[i] = max(1, floor(Int, SAMPLE_TIME / timed(i, 1)))
        end
    end
    return race(i -> timed(i, evals[i]), alive, length(configs), samples)
end

# Sample the candidates `alive` in turns, `rounds` times, keeping the fastest time
# of each, and dropping the ones far behind the best after the first and third
# rounds. `sample(i)` times candidate `i` once.
function race(sample, alive, n, rounds)
    times = fill(Inf, n)
    counts = zeros(Int, n)
    alive = collect(alive)
    for round in 1:rounds
        for i in alive
            times[i] = min(times[i], sample(i))
            counts[i] += 1
        end
        factor = round == 1 ? 2.0 : round == 3 ? 1.25 : nothing
        if factor !== nothing
            cutoff = factor * minimum(i -> times[i], alive)
            filter!(i -> times[i] <= cutoff, alive)
        end
    end
    return times, counts, alive
end

# The first of the candidates `alive` within `tolerance` of the fastest of them.
function choose(times, alive, tolerance)
    cutoff = (1.0 + tolerance) * minimum(i -> times[i], alive)
    return minimum(i for i in alive if times[i] <= cutoff)
end

function Base.show(io::IO, result::TuningResult)
    print(io, "TuningResult(best=", result.best, ", ", length(result.trials), " trials)")
end

function Base.show(io::IO, ::MIME"text/plain", result::TuningResult)
    trials = result.trials
    failed = count(trial -> trial.error !== nothing, trials)
    print(io, "TuningResult: best of ", length(trials), " configurations is ", result.best)
    failed > 0 && print(io, " (", failed, " failed)")
    println(io)
    print(io, "compiled in ", round(result.prepare_time; digits=1), " s, timed in ",
          round(result.measure_time; digits=1), " s")

    fastest = minimum(trial -> trial.time, trials)
    ranked = sort(trials; by=trial -> trial.time)
    best = findfirst(trial -> trial.error === nothing && isequal(trial.config, result.best), ranked)
    rows = map(enumerate(ranked)) do (rank, trial)
        config = join(("$name = $(repr(value))" for (name, value) in pairs(trial.config)), ", ")
        if trial.error === nothing
            (string(round(trial.time * 1e3; sigdigits=4)),
             string(round(trial.time / fastest; digits=2), "×"), string(trial.samples),
             config, rank == best ? "  ← best" : "")
        else
            ("failed", "", "", config, "  " * error_summary(trial.error.ex))
        end
    end
    header = ("time (ms)", "", "samples", "configuration", "")
    widths = [maximum(textwidth, (header[c], (row[c] for row in rows)...)) for c in 1:3]
    for row in (header, rows...)
        println(io)
        print(io, "  ", lpad(row[1], widths[1]), "  ", lpad(row[2], widths[2]), "  ",
              lpad(row[3], widths[3]), "  ", row[4], row[5])
    end
end

# The message of `err` on one line, without the backtrace that some errors print.
function error_summary(err; limit=100)
    message = first(split(sprint(showerror, err), "\nStacktrace:"))
    message = join(split(message), ' ')
    return length(message) > limit ? first(message, limit - 1) * "…" : message
end


#=============================================================================
 Tuned call sites

 `tuned(f, space)` launches `f(config)` with the configuration a tuning record
 names, or with the first one when there is none. Records are found by what the
 first configuration launches, so they stop matching when the kernels change.
=============================================================================#

"""
    @tuned(f, [space]; axes..., key=(), search=false, setup=nothing, shipped=nothing)

Call [`tuned`](@ref) with the arguments given, keeping tuning records per package. They
go to a scratch space of the package that contains the call (see
[`tuning_store`](@ref)), or, for a call outside a package, to the scratch space
`Scratch.@get_scratch!` would use there. Passing `store` overrides that.

```julia
ct.@tuned(tm=(128, 64, 256), tn=(128, 64, 256), occupancy=(2, 1, 4)) do (; tm, tn, occupancy)
    @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) occupancy=occupancy matmul(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(32))
end
```
"""
macro tuned(args...)
    keyword(arg, name) = (Meta.isexpr(arg, :(=)) || Meta.isexpr(arg, :kw)) && arg.args[1] === name
    store_given = any(args) do arg
        keyword(arg, :store) || Meta.isexpr(arg, :parameters) &&
            any(param -> param === :store || keyword(param, :store), arg.args)
    end
    # A call takes its `;` keywords first and `name=value` as `kw`, while a macro
    # call with a `do` block puts the function first.
    params = [arg for arg in args if Meta.isexpr(arg, :parameters)]
    others = [Meta.isexpr(arg, :(=)) ? Expr(:kw, arg.args...) : arg
              for arg in args if !Meta.isexpr(arg, :parameters)]
    call = Expr(:call, GlobalRef(@__MODULE__, :tuned), params..., others...)
    # before any splatted keywords, which then take precedence
    store_given || push!(call.args, Expr(:kw, :store, __module__))
    return esc(call)
end

"""
    tuned(f, [space]; axes..., key=(), search=false, setup=nothing, store, shipped=nothing)

Call `f(config)` once, with the configuration of the search space that a tuning record
names, or else with the first configuration, and return its value. Call sites normally
use [`@tuned`](@ref), which picks `store`.

The space is given either as keyword arguments, each a collection of values for one
field of the configuration, meaning every combination of them as in
[`autotune`](@ref), or positionally as a collection of `NamedTuple`s.

Records are found by content. Calling `f` with the first configuration while launches
only compile (as `autotune` does) shows which kernels it launches; the record of the call
site is the one for those kernels' code, the search space, `key` and the GPU's compute
capability. A record therefore stops applying when the kernels change, and the closure's
argument types count, including the layout of its arrays, without being declared. What
the record does not see, such as a problem size that does not change the kernel code,
can be added with `key`: `key=(nextpow(2, N),)` keeps separate records for sizes of
different magnitudes. `key` should consist of numbers, strings, symbols and tuples of
them, as their printed form is what is hashed.

Without a record, `search=true` makes the call search the space with `autotune` first,
save the winner as a record, and launch it. With the default `search=false`, it launches
the first configuration. In the call that searches, `setup(config)` is called before
every launch of the search, and once more before the launch that the call performs, to
restore inputs that a kernel overwrites (see `autotune`). A call reached while another
`tuned` call identifies its launch or compiles its candidates does not search.

Records live as one TOML file each in the directory `store`, or in the scratch space of
`store` when it is a `Module`, as `@tuned` passes it. `shipped` names a directory of
records consulted after `store`, such as one committed to a package's repository; it is
only read. Of the records for the same key, one from a GPU with the same name is
preferred. Records found are remembered for the session per call site: the type of `f`
(which includes the types of the values it captures), `key`, the space (compared by
value), the device, `store` and `shipped` (as given, so a relative path or the active
project that a `Module` store depends on should not change during a session).

`f` is called more than once, so it must consist of host code without side effects and
cuTile launches on the task's stream, and which kernels it launches must not depend on
the results of earlier launches in the same call. A call that launches no cuTile kernel
is rejected.
"""
function tuned(f, space=nothing; key=(), search::Union{Bool, Symbol}=false, setup=nothing,
               store::Union{Module, AbstractString}, shipped::Union{Nothing, AbstractString}=nothing,
               axes...)
    search === false || search === true || search === :exhaustive ||
        throw(ArgumentError("unknown search strategy $(repr(search)); only `false`, `true` or `:exhaustive` are supported"))
    if space === nothing
        isempty(axes) && throw(ArgumentError("no search space given"))
        space = values(axes)
    elseif !isempty(axes)
        throw(ArgumentError("give the search space either positionally or as keyword arguments, not both"))
    end
    site = (key, space, CUDACore.device(), store, shipped)
    choice = remembered(f, site)
    if choice !== nothing && choice.world == Base.get_world_counter() &&
       (choice.recorded || search === false && choice.records == records_saved[])
        return f(choice.config)
    end
    return tune(f, site, search, setup)
end

# The configuration chosen for a call site, and whether a record named it.
struct Choice{C}
    config::C
    recorded::Bool
    # the world it was chosen in: redefinitions may change what the site launches
    world::UInt
    # for the first configuration, chosen for want of a record: how many records had
    # been saved, as a later one may be for this site
    records::Int
end

# The number of records saved in this session.
const records_saved = Threads.Atomic{Int}(0)

# The configurations chosen in this session, in a table per type of call site
# (closure and site key). Replaced rather than modified, so that a lookup
# takes no lock.
mutable struct Memo
    Base.@atomic tables::IdDict{Type, Any}
end
const memo = Memo(IdDict{Type, Any}())

# The (inferred) type of the configurations of `space`.
config_type(::Type{S}) where {S} = eltype(Base.promote_op(configurations, S))

function remembered(f::F, site::S) where {F, S}
    table = get(Base.@atomic(:acquire, memo.tables), Tuple{F, S}, nothing)
    table isa Dict{S, Choice{config_type(fieldtype(S, 2))}} || return nothing
    return get(table, site, nothing)
end

function remember!(f::F, site::S, choice::Choice) where {F, S}
    Base.@lock tuning_lock begin
        tables = copy(Base.@atomic memo.tables)
        table = get(tables, Tuple{F, S}, nothing)
        T = Dict{S, Choice{config_type(fieldtype(S, 2))}}
        table = table isa T ? copy(table) : T()
        table[site] = choice
        tables[Tuple{F, S}] = table
        Base.@atomic :release memo.tables = tables
    end
end

# Guards the memo's updates, the records of `unsaved_records` and `searches`.
const tuning_lock = ReentrantLock()

# The searches in progress, by record key, for others to wait for.
const searches = Dict{Vector{UInt8}, Threads.Condition}()

# Records that could not be written, by the path they belong at.
const unsaved_records = Dict{String, Dict{String, Any}}()

# Searches measure one at a time, so that their timings do not interfere.
const measure_lock = ReentrantLock()

# Set while `tuned` searches.
const in_search = ScopedValue(false)

@noinline function tune(f, site, search, setup)
    key, space, dev, store, shipped = site
    world = Base.get_world_counter()
    # A site reached while another one identifies its launch or compiles its
    # candidates would time launches that do nothing; one reached during another's
    # search could wait for that search, which waits for it.
    (dry_run[] || in_search[]) && (search = false)
    configs = configurations(space)
    record_key, observed = identify(f, configs, key, dev)
    index, recorded, searched, records = find_or_search(f, configs, record_key, observed, search,
                                                        setup, store, shipped, dev)
    recorded || @debug "No tuning record for a launch of $(kernel_label(observed)); using the first configuration"
    choice = Choice{config_type(typeof(space))}(configs[index], recorded, world, records)
    remember!(f, site, choice)
    searched && setup !== nothing && setup(choice.config)
    return f(choice.config)
end

# The key of the record for calling `f` with configurations `configs`, from the
# kernels that `f` launches with the first of them, and those kernels.
function identify(f, configs, key, dev)
    observed = TileKernel[]
    with(dry_run => true, launch_observer => observed) do
        f(first(configs))
    end
    isempty(observed) &&
        throw(ArgumentError("the function passed to `tuned` launches no cuTile kernel"))
    # with the types, which values of different types can print alike
    space_id = join((repr(config) * "::" * string(typeof(config)) for config in configs), '\n')
    record_key = ObjCache.keyhash(TUNING_RECORD_SCHEMA, map(kernel_digest, observed)...,
                                  space_id, repr(key), string(CUDACore.capability(dev)))
    return record_key, observed
end

# Bump when records stop identifying the same launches; no earlier record matches
# afterwards.
const TUNING_RECORD_SCHEMA = 1

# The index of the configuration to use, whether a record named it, whether this
# call searched for it, and the number of records saved when it looked. One task
# searches per record key; the others wait for it, and search themselves if it
# fails.
function find_or_search(f, configs, record_key, observed, search, setup, store, shipped, dev)
    lock(tuning_lock)
    try
        while true
            index = find_record(configs, record_key, store, shipped, dev)
            index === nothing || return index, true, false, records_saved[]
            search === false && return 1, false, false, records_saved[]
            searching = get(searches, record_key, nothing)
            searching === nothing && break
            wait(searching)
        end
        searching = Threads.Condition(tuning_lock)
        searches[record_key] = searching
        try
            unlock(tuning_lock)
            result = try
                Base.@lock measure_lock with(in_search => true) do
                    autotune(f, configs; setup, search)
                end
            finally
                # an interrupt here would leave us without the lock, unable to wake waiters
                Base.disable_sigint(() -> lock(tuning_lock))
            end
            index = findfirst(trial -> trial.config === result.best, result.trials)
            save_record(store, record_key, dev, configs, index, result, observed)
            return index, true, true, records_saved[]
        finally
            delete!(searches, record_key)
            notify(searching)
        end
    finally
        unlock(tuning_lock)
    end
end


## the store

"""
    tuning_store(mod::Module) -> String

The directory where [`@tuned`](@ref) calls in the package of `mod` keep their tuning
records: a scratch space of that package (see Scratch.jl), which goes away when the
package is removed. For a module outside a package, such as `Main`, it is the scratch
space that `Scratch.@get_scratch!` uses there: the active project's if that has a UUID,
and otherwise a global one. The directory is created when the first
record is saved.

A package can ship records by copying files from this directory into its repository,
and passing that directory as `shipped` (see [`tuned`](@ref)).
"""
tuning_store(mod::Module) = Scratch.scratch_path(Scratch.find_uuid(mod), "tuning")

store_path(store::Module) = tuning_store(store)
store_path(store::AbstractString) = store

create_store(store::Module) = Scratch.get_scratch!(store, "tuning")
create_store(store::AbstractString) = mkpath(store)

"""
    clear_tuning!(store=Main)

Delete the tuning records in `store`, a directory or a `Module` whose
[`tuning_store`](@ref) to use, and forget the configurations chosen in this session, so
that calls with `search=true` search again.
"""
function clear_tuning!(store::Union{Module, AbstractString}=Main)
    dir = store_path(store)
    Base.@lock tuning_lock begin
        if isdir(dir)
            for name in readdir(dir)
                is_record_file(name) && rm(joinpath(dir, name); force=true)
            end
        end
        filter!(((path, _),) -> dirname(path) != dir, unsaved_records)
        Base.@atomic :release memo.tables = IdDict{Type, Any}()
    end
    return
end

# Records are named after their key and the GPU they were made on, as more than one
# GPU can have the same compute capability.
record_name(record_key, dev) =
    bytes2hex(record_key) * "." * replace(CUDACore.name(dev), r"[^A-Za-z0-9]+" => "_") * ".toml"
is_record_file(name) = occursin(r"^[0-9a-f]{64}\..*\.toml$", name)

# The index of the configuration that a record for `record_key` names, preferring
# a record from the same GPU, then one in `store` over one in `shipped`. Creates
# nothing. Caller holds `tuning_lock`.
function find_record(configs, record_key, store, shipped, dev)
    dirs = shipped === nothing ? (store_path(store),) : (store_path(store), shipped)
    name = record_name(record_key, dev)
    for dir in dirs
        index = read_record(joinpath(dir, name), configs)
        index === nothing || return index
    end
    prefix = bytes2hex(record_key) * "."
    for dir in dirs
        names = try
            isdir(dir) ? readdir(dir) : String[]
        catch err
            err isa InterruptException && rethrow()
            @debug "Cannot list tuning records in $dir" exception=err
            String[]
        end
        for other in names
            startswith(other, prefix) && other != name || continue
            index = read_record(joinpath(dir, other), configs)
            index === nothing || return index
        end
    end
    return nothing
end

# The index of the configuration the record at `path` names, if it exists and names
# one of `configs`.
function read_record(path, configs)
    record = get(unsaved_records, path, nothing)
    if record === nothing
        record = try
            isfile(path) || return nothing
            TOML.parsefile(path)
        catch err
            err isa InterruptException && rethrow()
            @debug "Ignoring tuning record $path, which cannot be read" exception=err
            return nothing
        end
    end
    index = get(record, "index", nothing)
    if !(index isa Int64 && checkbounds(Bool, configs, index) &&
         get(record, "config", nothing) == repr(configs[index]))
        @debug "Ignoring tuning record $path, which names no configuration of the search space"
        return nothing
    end
    return Int(index)
end

# Caller holds `tuning_lock`.
function save_record(store, record_key, dev, configs, index, result, observed)
    trials = map(result.trials) do trial
        entry = Dict{String, Any}("config" => repr(trial.config), "samples" => trial.samples)
        isfinite(trial.time) && (entry["time"] = trial.time)
        trial.error === nothing || (entry["error"] = error_summary(trial.error.ex))
        entry
    end
    record = Dict{String, Any}(
        "config" => repr(configs[index]),
        "index" => index,
        "time" => result.trials[index].time,
        "default_time" => result.trials[1].time,
        "kernels" => kernel_label(observed),
        "capability" => string(CUDACore.capability(dev)),
        "device" => CUDACore.name(dev),
        "date" => Libc.strftime("%Y-%m-%dT%H:%M:%S", time()),
        "cutile" => string(pkgversion(@__MODULE__)),
        "tileiras" => string(tileiras_version()),
        "trials" => trials)
    isfinite(record["default_time"]) || delete!(record, "default_time")

    path = joinpath(store_path(store), record_name(record_key, dev))
    temp = nothing
    try
        dir = create_store(store)
        temp = tempname(dir; cleanup=false)
        open(io -> TOML.print(io, record; sorted=true), temp, "w")
        # replaces an earlier record at once, where `mv` would delete it first
        Base.Filesystem.rename(temp, path)
    catch err
        err isa InterruptException && rethrow()
        temp === nothing || try rm(temp; force=true) catch end
        @warn "Cannot save tuning records in $(dirname(path)); keeping them for this session" exception=err maxlog=1
        unsaved_records[path] = record
    end
    Threads.atomic_add!(records_saved, 1)
    return
end

kernel_label(observed) =
    join(unique(string(kernel.f isa Function ? nameof(kernel.f) : nameof(typeof(kernel.f)))
                for kernel in observed), ", ")
