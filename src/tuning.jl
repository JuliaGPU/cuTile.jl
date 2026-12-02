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
