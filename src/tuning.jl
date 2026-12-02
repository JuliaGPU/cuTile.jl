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

The search compiles configurations concurrently by calling `f` with cuTile launches
disabled. Each launch compiles and loads its kernel. A configuration that fails to
compile is skipped. CUDA errors and interrupts propagate. If every configuration
fails, `autotune` throws.

After a warm-up, the search times candidates in rounds, up to `samples` times each.
It drops candidates more than twice as slow as the fastest after the first round and
more than 25% slower after the third. Of the survivors, the first within `tolerance`
of the fastest wins. The default tolerance is 2%.

CUDA events measure time on the GPU. A short delay kernel lets the host queue the
launches before timing starts. Keep `f` to host calculations and asynchronous cuTile
launches on the task's stream. Other GPU work, such as a `copyto!` or CUDA.jl kernel,
runs even during concurrent compilation.

By default, short calls run in batches of about a millisecond without flushing L2.
For kernels that read what they write, pass `setup(config)` to restore the inputs
before each launch after compilation. With `setup`, each sample times a single call,
which CUDA events resolve to a few microseconds.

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
            with(launch_mode => LaunchMode(true, nothing)) do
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
    # Each worker can start a tileiras process. Bound their number even on Julia
    # versions before 1.13, where CPU_THREADS ignores cgroup limits.
    nthreads = @static isdefined(Sys, :EFFECTIVE_CPU_THREADS) ? Sys.EFFECTIVE_CPU_THREADS::Int : Sys.CPU_THREADS
    workers = [Threads.@spawn work() for _ in 1:min(n, nthreads, 32)]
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
