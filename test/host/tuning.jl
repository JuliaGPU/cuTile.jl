@testset "search spaces" begin
    # a product varies its first field fastest
    @test cuTile.configurations((a=(1, 2), b=(:x, :y, :z))) ==
          [(a=1, b=:x), (a=2, b=:x), (a=1, b=:y), (a=2, b=:y), (a=1, b=:z), (a=2, b=:z)]
    @test cuTile.configurations((a=[1, 2],)) == [(a=1,), (a=2,)]

    # other collections are taken as is
    @test cuTile.configurations(((; a, b) for a in 1:3, b in 1:3 if a > b)) ==
          [(a=2, b=1), (a=3, b=1), (a=3, b=2)]
    @test cuTile.configurations([(a=2,), (a=1,), (a=2,)]) == [(a=2,), (a=1,), (a=2,)]

    @test_throws "empty" cuTile.configurations((a=(), b=(1, 2)))
    @test_throws "empty" cuTile.configurations(NamedTuple[])
    @test_throws "different fields" cuTile.configurations([(a=1,), (b=1,)])
    @test_throws "different fields" cuTile.configurations([(a=1, b=1), (b=1, a=1)])
    @test_throws "must be a NamedTuple" cuTile.configurations([(a=1,), 2])
end

@testset "racing and choosing" begin
    # synthetic times: candidate i always takes times[i]
    times = [1.0, 1.01, 1.2, 1.5, 3.0]
    best, counts, alive = cuTile.race(i -> times[i], 1:5, 5, 10)
    @test best == times
    # more than 2× behind after the first round, more than 1.25× after the third
    @test counts == [10, 10, 10, 3, 1]
    @test alive == [1, 2, 3]

    # the earliest candidate within the tolerance of the fastest
    @test cuTile.choose([1.01, 1.0, 1.5], [1, 2, 3], 0.02) == 1
    @test cuTile.choose([1.01, 1.0, 1.5], [1, 2, 3], 0.0) == 2
    @test cuTile.choose([1.0, 1.0], [1, 2], 0.0) == 1
    @test cuTile.choose([0.5, 1.0, 1.01], [2, 3], 0.02) == 2

    # the minimum of noisy samples
    samples = Dict(1 => [3.0, 1.0, 2.0], 2 => [2.0, 2.0, 2.0])
    best, counts, alive = cuTile.race(i -> popfirst!(samples[i]), [1, 2], 2, 3)
    @test best == [1.0, 2.0]

    # a time below the timer's resolution does not drop the others
    best, counts, alive = cuTile.race(i -> [0.0, 1e-6][i], 1:2, 2, 3)
    @test alive == [1, 2]
end

@testset "display" begin
    trials = [cuTile.TuningTrial((tm=64, occupancy=1), 2e-3, 10, nothing),
              cuTile.TuningTrial((tm=128, occupancy=1), 1e-3, 10, nothing),
              cuTile.TuningTrial((tm=256, occupancy=1), Inf, 0,
                                 CapturedException(ErrorException("out of registers"), []))]
    result = cuTile.TuningResult(trials[2].config, trials, 1.5, 0.25)
    shown = sprint(show, MIME"text/plain"(), result)
    @test occursin("best of 3 configurations is (tm = 128, occupancy = 1) (1 failed)", shown)
    lines = split(shown, '\n')
    # ranked by time, failures last
    @test occursin("tm = 128, occupancy = 1  ← best", lines[4])
    @test occursin("2.0×", lines[5])
    @test occursin("failed", lines[6]) && occursin("out of registers", lines[6])
    @test sprint(show, result) == "TuningResult(best=(tm = 128, occupancy = 1), 3 trials)"

    # the winner is marked once, on its fastest row, even when the space repeats it
    trials = [cuTile.TuningTrial((x=missing,), 3e-3, 1, nothing),
              cuTile.TuningTrial((x=missing,), 1e-3, 10, nothing)]
    shown = sprint(show, MIME"text/plain"(), cuTile.TuningResult((x=missing,), trials, 0.0, 0.0))
    @test count("← best", shown) == 1
    @test occursin("1.0×       10  x = missing  ← best", shown)
end
