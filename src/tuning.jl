#=============================================================================
 Autotuning

 `autotune(f, space)` times a launch under every configuration of a search
 space and returns the fastest. A configuration is a `NamedTuple` that `f`
 interprets, so tile sizes, hints and grids are tuned the same way.
=============================================================================#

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
  the fields `config`, `time` (the fastest GPU time per call observed, in seconds; `Inf`
  for a configuration that failed), `samples` (how often it was timed) and `error` (a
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
    autotune(f, space; samples=10, tolerance=0.02, setup=nothing, strategy=:exhaustive) -> TuningResult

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
best (more than 2× after the first round, 1.25× after the third). A sample is timed on
the GPU with CUDA events, after a short kernel that keeps the GPU busy while the host
launches the calls being timed: as long as `f` queues its work without waiting for the
GPU, the time is that of the GPU work, without the host's launch overhead, so that
kernels shorter than that overhead can be told apart. Without `setup`, a sample of a
call that takes less than about a millisecond times a batch of calls, run back to back;
with `setup`, it times one call, which the events resolve to a few microseconds. The GPU's L2 cache is not flushed between
calls, as for repeated launches in an application. The result's `best` is the first
configuration, in the order of `space`, whose time is within a fraction `tolerance` of
the fastest one, so that measurement noise does not decide between configurations that
perform alike.

`f` is called many times, so it should only compute on the host and launch cuTile
kernels on the task's stream. Other GPU work in it, such as a `copyto!` or a CUDA.jl
kernel, also runs while the candidates are compiled. A launch overwrites its outputs
on every call: for a kernel that also reads what it writes, pass `setup(config)`,
which is called before every call after the compilation to restore the inputs, or
tune on scratch data. An error after the compilation, for instance from a kernel that
faults, is not caught, and neither is a CUDA error during it.

`strategy` selects how the space is searched. Only `:exhaustive`, which times every
configuration, exists.
"""
function autotune(f, space; samples::Integer=10, tolerance::Real=0.02, setup=nothing,
                  strategy::Symbol=:exhaustive)
    check_strategy(strategy)
    samples >= 1 || throw(ArgumentError("samples must be at least 1, got $samples"))
    tolerance >= 0 || throw(ArgumentError("tolerance must be nonnegative, got $tolerance"))
    CUDACore.is_capturing() &&
        error("cannot autotune while capturing a CUDA graph, as that launches the kernels")

    configs = configurations(space)
    # `tuned` call sites reached from `f` do not search themselves (see `tuned`)
    with(in_search => true) do
        tune_configurations(f, configs, samples, tolerance, setup)
    end
end

function tune_configurations(f, configs, samples, tolerance, setup)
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

check_strategy(strategy) = strategy === :exhaustive ||
    throw(ArgumentError("unknown search strategy $(repr(strategy)); only `:exhaustive` is supported"))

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
            with(launch_mode => LaunchMode(true, launch_mode[].observed)) do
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
    # One worker per CPU thread available to the process, at most 16, much like Julia's
    # parallel precompilation, as a compilation mostly waits for `tileiras`.
    # `EFFECTIVE_CPU_THREADS` (Julia 1.13 and later) respects cgroup limits.
    nthreads = @static isdefined(Sys, :EFFECTIVE_CPU_THREADS) ? Sys.EFFECTIVE_CPU_THREADS::Int : Sys.CPU_THREADS
    workers = [Threads.@spawn work() for _ in 1:min(n, nthreads, 16)]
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
#
# A sample is timed on the GPU with events, behind a kernel that keeps the GPU busy
# while the host launches the calls of the sample, so that they run back to back and
# the time leaves out the host's launch overhead, which can exceed the time of a short
# kernel. Events resolve a few microseconds (2 µs on an RTX 5080), so a sample of a
# short call times a batch of calls. The L2 cache is not flushed between calls: in a
# batch, that would need a flush before each call, outside of the time measured.
function measure(f, configs, alive, samples, setup)
    stream = CUDACore.stream()
    start, stop = CUDACore.CuEvent(), CUDACore.CuEvent()
    delay = delay_function()
    # The least host time per call seen, by candidate, which the delay must cover. The
    # least, as a call that waits for the GPU, for instance on a full launch queue,
    # takes longer when the delay is longer.
    host = fill(Inf, length(configs))
    function timed(i, calls)
        setup === nothing || setup(configs[i])
        wait = isfinite(host[i]) ? 2 * calls * host[i] : 0.0
        CUDACore.cudacall(delay, Tuple{UInt64}, round(UInt64, 1e9 * min(MIN_DELAY + wait, MAX_DELAY));
                          stream)
        CUDACore.record(start, stream)
        t0 = time_ns()
        for _ in 1:calls
            f(configs[i])
        end
        CUDACore.record(stop, stream)
        host[i] = min(host[i], (time_ns() - t0) / 1e9 / calls)
        CUDACore.synchronize(stop)
        return CUDACore.elapsed(start, stop) / calls
    end

    calls = ones(Int, length(configs))
    for i in alive
        # The first launch of a kernel can be slower, e.g. with lazy module loading.
        timed(i, 1)
        setup === nothing || continue
        # Find how many calls take about `SAMPLE_TIME`, starting from a batch long
        # enough for the events to resolve, and no more than the delay covers.
        covered() = min((MAX_DELAY - MIN_DELAY) / (2 * host[i]), MAX_CALLS)
        n = 1
        while (t = timed(i, n)) * n < SAMPLE_TIME / 10 && 10n <= covered()
            n *= 10
        end
        calls[i] = max(1, floor(Int, min(t > 0 ? SAMPLE_TIME / t : Inf, covered())))
    end
    return race(i -> timed(i, calls[i]), alive, length(configs), samples)
end

# A sample of a short call times a batch of calls that take about this long on the GPU
# altogether, and at most this many.
const SAMPLE_TIME = 1e-3
const MAX_CALLS = 1000

# The delay before a sample: at least long enough for the host to record the event
# that starts it, and at most this long, as a kernel that runs for long can be stopped
# by a watchdog on GPUs that drive a display.
const MIN_DELAY = 20e-6
const MAX_DELAY = 10e-3

# A kernel that waits for a number of nanoseconds, without touching memory.
const DELAY_PTX = """
    .version 6.0
    .target sm_50
    .address_size 64

    .visible .entry delay(.param .u64 duration)
    {
        .reg .pred %p;
        .reg .u64 %duration, %start, %now;
        ld.param.u64 %duration, [duration];
        mov.u64 %start, %globaltimer;
    wait:
        mov.u64 %now, %globaltimer;
        sub.u64 %now, %now, %start;
        setp.lt.u64 %p, %now, %duration;
        @%p bra wait;
        ret;
    }
    """

delay_function() = CuFunction(CuModule(DELAY_PTX), "delay")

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
        # unless the fastest time is below what the timer resolves
        if factor !== nothing && (fastest = minimum(i -> times[i], alive)) > 0
            filter!(i -> times[i] <= factor * fastest, alive)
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
    @tuned(f, [space]; axes..., key=(), miss=:default, strategy=:exhaustive, setup=nothing, shipped=nothing)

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
    tuned(f, [space]; axes..., key=(), miss=:default, strategy=:exhaustive, setup=nothing, store,
          shipped=nothing)

Call `f(config)` once, with the configuration of the search space that a tuning record
names, or else with the first configuration, and return its value. Call sites normally
use [`@tuned`](@ref), which picks `store`.

The space is given either as keyword arguments, each a collection of values for one
field of the configuration, meaning every combination of them as in
[`autotune`](@ref), or positionally as a collection of `NamedTuple`s.

Records are found by content. Every call first calls `f` with the first configuration
while launches only compile (as `autotune` does), which shows which kernels it launches;
the record of the call site is the one for those kernels' code, the search space, `key`
and the GPU's compute capability. A record therefore stops applying when the kernels
change, and the values passed as `ct.Constant`, the element types and the layout of the
arrays count without being declared. What the record does not see, such as a problem size that does not change the kernel code,
can be added with `key`: `key=(nextpow(2, N),)` keeps separate records for sizes of
different magnitudes. `key` should consist of numbers, strings, symbols and tuples of
them, as their printed form is what is hashed.

`miss` says what a call does when no record applies:

- `:default`, the default: it launches the first configuration;
- `:search`: it searches the space with `autotune`, using `strategy`, saves the winner
  as a record, and launches it. In the call that searches, `setup(config)` is called
  before every launch of the search, and once more before the launch that the call
  performs, to restore inputs that a kernel overwrites (see `autotune`);
- `:error`: it throws an error that names the kernels and the directories searched, for
  instance so that a package's tests notice when its shipped records stopped applying
  (with an empty `store`, so that only the shipped records count).

A call reached while another `tuned` call identifies its launch, or while `autotune`
searches, acts as with `miss=:default`.

Records live as one TOML file each in the directory `store`, or in the scratch space of
`store` when it is a `Module`, as `@tuned` passes it. `shipped` names a directory of
records consulted after `store`, such as one committed to a package's repository; it is
only read. Of the records for the same key, one from a GPU with the same name is
preferred. The configuration chosen is remembered for the session, by the compiled
kernels that the first configuration launches, `key`, the space (compared by value), the
device, `store` and `shipped` (as given, so a relative path or the active project that a
`Module` store depends on should not change during a session). Calls that launch other
code, because of another `ct.Constant` value, element type or array layout, or after a
kernel was redefined, therefore look up their own record.

`f` is called more than once, so it must consist of host code without side effects and
cuTile launches on the task's stream, and which kernels it launches must not depend on
the results of earlier launches in the same call. It must launch from its own task:
launches from tasks that it spawns are not supported. A call that launches no cuTile
kernel is rejected.

A kernel compiled ahead with `@cuda launch=false` and kept across a redefinition of the
kernel function still runs the code it was compiled from, but its record is looked up
for the code of the current definition.
"""
function tuned(f, space=nothing; key=(), miss::Symbol=:default, strategy::Symbol=:exhaustive,
               setup=nothing, store::Union{Module, AbstractString},
               shipped::Union{Nothing, AbstractString}=nothing, axes...)
    miss === :default || miss === :search || miss === :error ||
        throw(ArgumentError("unknown `miss` value $(repr(miss)); expected `:default`, `:search` or `:error`"))
    check_strategy(strategy)
    if space === nothing
        isempty(axes) && throw(ArgumentError("no search space given"))
        space = values(axes)
    elseif !isempty(axes)
        throw(ArgumentError("give the search space either positionally or as keyword arguments, not both"))
    end
    # A site reached while another one identifies its launch or compiles its
    # candidates would time launches that do nothing; one reached during another's
    # search could wait for that search, which waits for it. Demoted before the memo
    # is consulted, which a search without a record would pass by.
    miss === :default || (is_dry_run() || in_search[]) && (miss = :default)
    site = (key, space, CUDACore.device(), store, shipped)
    observed = observe(f, first_configuration(space))
    choice = remembered(observed, site)
    # A first configuration chosen for want of a record only stands for `:default`, and
    # only until a record is saved.
    if choice !== nothing && (choice.recorded || miss === :default && choice.records == records_saved[])
        return f(choice.config)
    end
    return tune(f, site, observed, miss, strategy, setup)
end

# The configuration chosen for a call site, and whether a record named it.
struct Choice{C}
    config::C
    recorded::Bool
    # for the first configuration, chosen for want of a record: how many records had
    # been saved, as a later one may be for this site
    records::Int
end

# The number of records saved in this session.
const records_saved = Threads.Atomic{Int}(0)

# The configurations chosen in this session, by the functions that the first
# configuration launches and the rest of the call site, in a table per type of the
# latter. Replaced rather than modified, so that a lookup takes no lock.
mutable struct Memo
    Base.@atomic tables::IdDict{Type, Any}
end
const memo = Memo(IdDict{Type, Any}())

# The (inferred) type of the configurations of `space`.
config_type(::Type{S}) where {S} = eltype(Base.promote_op(configurations, S))

memo_table_type(::Type{S}) where {S} =
    Dict{Tuple{Vector{CuFunction}, S}, Choice{config_type(fieldtype(S, 2))}}

# The compiled functions of the kernels `observed`, which are the same exactly when
# the kernels' code and the facts it was compiled for (constants, element types,
# array layout and aliasing) are, and differ after a redefinition.
launched_functions(observed::Vector{TileKernel}) = CuFunction[kernel.fun for kernel in observed]

function remembered(observed::Vector{TileKernel}, site::S) where {S}
    table = get(Base.@atomic(:acquire, memo.tables), S, nothing)
    table isa memo_table_type(S) || return nothing
    return get(table, (launched_functions(observed), site), nothing)
end

function remember!(observed::Vector{TileKernel}, site::S, choice::Choice) where {S}
    Base.@lock tuning_lock begin
        tables = copy(Base.@atomic memo.tables)
        table = get(tables, S, nothing)
        T = memo_table_type(S)
        table = table isa T ? copy(table) : T()
        table[(launched_functions(observed), site)] = choice
        tables[S] = table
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

# Set while `autotune` searches.
const in_search = ScopedValue(false)

@noinline function tune(f, site, observed, miss, strategy, setup)
    key, space, dev, store, shipped = site
    configs = configurations(space)
    record_key = tuning_record_key(observed, configs, key, dev)
    index, recorded, searched, records = find_or_search(f, configs, record_key, observed, miss,
                                                        strategy, setup, store, shipped, dev)
    recorded || @debug "No tuning record for a launch of $(kernel_label(observed)); using the first configuration"
    choice = Choice{config_type(typeof(space))}(configs[index], recorded, records)
    remember!(observed, site, choice)
    searched && setup !== nothing && setup(choice.config)
    return f(choice.config)
end

# The first configuration of `space`, as `configurations` would return it, without
# collecting the others.
function first_configuration(space::NamedTuple)
    any(isempty, values(space)) && throw(ArgumentError("the search space is empty"))
    return map(first, space)
end
function first_configuration(space)
    isempty(space) && throw(ArgumentError("the search space is empty"))
    config = first(space)
    config isa NamedTuple ||
        throw(ArgumentError("a configuration must be a NamedTuple, got $(repr(config))"))
    return config
end

# The kernels that `f(config)` launches, from a dry run.
function observe(f, config)
    observed = TileKernel[]
    with(launch_mode => LaunchMode(true, observed)) do
        f(config)
    end
    isempty(observed) &&
        throw(ArgumentError("the function passed to `tuned` launches no cuTile kernel"))
    return observed
end

# The key of the record for a call site with configurations `configs` whose first
# configuration launches the kernels `observed`.
function tuning_record_key(observed, configs, key, dev)
    # with the types, which values of different types can print alike
    space_id = join((repr(config) * "::" * string(typeof(config)) for config in configs), '\n')
    return ObjCache.keyhash(TUNING_RECORD_SCHEMA, map(kernel_digest, observed)...,
                            space_id, repr(key), string(CUDACore.capability(dev)))
end

# Bump when records stop identifying the same launches; no earlier record matches
# afterwards.
const TUNING_RECORD_SCHEMA = 1

# The index of the configuration to use, whether a record named it, whether this
# call searched for it, and the number of records saved when it looked. One task
# searches per record key; the others wait for it, and search themselves if it
# fails.
function find_or_search(f, configs, record_key, observed, miss, strategy, setup, store, shipped,
                        dev)
    lock(tuning_lock)
    try
        while true
            index = find_record(configs, record_key, store, shipped, dev)
            index === nothing || return index, true, false, records_saved[]
            miss === :default && return 1, false, false, records_saved[]
            if miss === :error
                dirs = record_dirs(store, shipped)
                error("no tuning record applies to a launch of $(kernel_label(observed)); ",
                      isempty(dirs) ? "no record directory is available" :
                      "looked for $(bytes2hex(record_key)).*.toml in $(join(dirs, " and "))")
            end
            searching = get(searches, record_key, nothing)
            searching === nothing && break
            wait(searching)
        end
        searching = Threads.Condition(tuning_lock)
        searches[record_key] = searching
        try
            unlock(tuning_lock)
            result = try
                Base.@lock measure_lock autotune(f, configs; setup, strategy)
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
and otherwise a global one. The directory is created if it does not exist.

A package can ship records by copying files from this directory into its repository,
and passing that directory as `shipped` (see [`tuned`](@ref)).
"""
tuning_store(mod::Module) = Scratch.get_scratch!(mod, "tuning")

store_path(store::Module) = tuning_store(store)
store_path(store::AbstractString) = store

# The directory of `store`, or `nothing` when it cannot be had, such as the scratch
# space of a module in a read-only depot, so that launches go ahead without it.
function store_dir(store)
    try
        return store_path(store)
    catch err
        err isa InterruptException && rethrow()
        @debug "Cannot use the tuning store of $store" exception=err
        return nothing
    end
end

"""
    clear_tuning!(store=Main)

Delete the tuning records in `store`, a directory or a `Module` whose
[`tuning_store`](@ref) to use, and forget the configurations chosen in this session, so
that calls with `miss=:search` search again.
"""
function clear_tuning!(store::Union{Module, AbstractString}=Main)
    dir = store_dir(store)
    Base.@lock tuning_lock begin
        if dir !== nothing
            if isdir(dir)
                for name in readdir(dir)
                    is_record_file(name) && rm(joinpath(dir, name); force=true)
                end
            end
            filter!(((path, _),) -> dirname(path) != dir, unsaved_records)
        end
        Base.@atomic :release memo.tables = IdDict{Type, Any}()
    end
    return
end

function record_dirs(store, shipped)
    dirs = String[]
    dir = store_dir(store)
    dir === nothing || push!(dirs, dir)
    shipped === nothing || push!(dirs, shipped)
    return dirs
end

# Records are named after their key and the GPU they were made on, as more than one
# GPU can have the same compute capability.
record_name(record_key, dev) =
    bytes2hex(record_key) * "." * replace(CUDACore.name(dev), r"[^A-Za-z0-9]+" => "_") * ".toml"
is_record_file(name) = occursin(r"^[0-9a-f]{64}\..*\.toml$", name)

# The index of the configuration that a record for `record_key` names, preferring
# a record from the same GPU, then one in `store` over one in `shipped`. Caller holds
# `tuning_lock`.
function find_record(configs, record_key, store, shipped, dev)
    dirs = record_dirs(store, shipped)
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
            startswith(other, prefix) && other != name && is_record_file(other) || continue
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

# The number of configurations whose times a record lists.
const RECORDED_TRIALS = 5

# Caller holds `tuning_lock`.
function save_record(store, record_key, dev, configs, index, result, observed)
    # the fastest few, to show how close the choice was
    ranked = sort(filter(trial -> isfinite(trial.time), result.trials); by=trial -> trial.time)
    fastest = map(first(ranked, RECORDED_TRIALS)) do trial
        Dict{String, Any}("config" => repr(trial.config), "time" => trial.time,
                          "samples" => trial.samples)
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
        "fastest" => fastest)
    isfinite(record["default_time"]) || delete!(record, "default_time")

    dir = store_dir(store)
    if dir === nothing
        # the memo still holds the choice for this session
        @warn "Cannot save tuning records for $store" maxlog=1
    else
        path = joinpath(dir, record_name(record_key, dev))
        temp = nothing
        try
            temp = tempname(mkpath(dir); cleanup=false)
            open(io -> TOML.print(io, record; sorted=true), temp, "w")
            # replaces an earlier record at once, where `mv` would delete it first
            Base.Filesystem.rename(temp, path)
        catch err
            err isa InterruptException && rethrow()
            temp === nothing || try rm(temp; force=true) catch end
            @warn "Cannot save tuning records in $dir; keeping them for this session" exception=err maxlog=1
            unsaved_records[path] = record
        end
    end
    Threads.atomic_add!(records_saved, 1)
    return
end

kernel_label(observed) =
    join(unique(string(kernel.f isa Function ? nameof(kernel.f) : nameof(typeof(kernel.f)))
                for kernel in observed), ", ")
