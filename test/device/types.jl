# tests for different data types

using CUDA

@testset "Float64" begin
    function vadd_f64(a::ct.TileArray{Float64,1}, b::ct.TileArray{Float64,1},
                      c::ct.TileArray{Float64,1})
        pid = ct.bid(1)
        tile_a = ct.load(a, pid, (16,))
        tile_b = ct.load(b, pid, (16,))
        ct.store(c, pid, tile_a + tile_b)
        return
    end

    n = 1024
    tile_size = 16
    a = CUDA.rand(Float64, n)
    b = CUDA.rand(Float64, n)
    c = CUDA.zeros(Float64, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) vadd_f64(a, b, c)

    @test Array(c) ≈ Array(a) + Array(b)
end

@testset "Float16" begin
    function vadd_f16(a::ct.TileArray{Float16,1}, b::ct.TileArray{Float16,1},
                      c::ct.TileArray{Float16,1})
        pid = ct.bid(1)
        tile_a = ct.load(a, pid, (16,))
        tile_b = ct.load(b, pid, (16,))
        ct.store(c, pid, tile_a + tile_b)
        return
    end

    n = 1024
    tile_size = 16
    a = CUDA.rand(Float16, n)
    b = CUDA.rand(Float16, n)
    c = CUDA.zeros(Float16, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) vadd_f16(a, b, c)

    @test Array(c) ≈ Array(a) + Array(b)
end

@testset "BFloat16" begin
    function vadd_bf16(a::ct.TileArray{ct.BFloat16,1}, b::ct.TileArray{ct.BFloat16,1},
                      c::ct.TileArray{ct.BFloat16,1})
        pid = ct.bid(1)
        tile_a = ct.load(a, pid, (16,))
        tile_b = ct.load(b, pid, (16,))
        ct.store(c, pid, tile_a + tile_b)
        return
    end

    n = 1024
    tile_size = 16
    a = CUDA.rand(ct.BFloat16, n)
    b = CUDA.rand(ct.BFloat16, n)
    c = CUDA.zeros(ct.BFloat16, n)

    @cuda backend=cuTile blocks=cld(n, tile_size) vadd_bf16(a, b, c)

    @test Array(c) ≈ Array(a) + Array(b)

    # Broadcast goes through BFloat16s' `-(::T,::T) = Base.sub_float(x, y)`,
    # which Julia inlines as a literal IntrinsicFunction in args[1] (rather
    # than a GlobalRef like the IEEEFloat path). Exercises canonicalize's
    # intrinsic lowering on that callee form.
    function vsub_bf16_bcast(a::ct.TileArray{ct.BFloat16,1}, b::ct.TileArray{ct.BFloat16,1},
                             c::ct.TileArray{ct.BFloat16,1})
        pid = ct.bid(1)
        tile_a = ct.load(a, pid, (16,))
        tile_b = ct.load(b, pid, (16,))
        ct.store(c, pid, tile_a .- tile_b)
        return
    end

    d = CUDA.zeros(ct.BFloat16, n)
    @cuda backend=cuTile blocks=cld(n, tile_size) vsub_bf16_bcast(a, b, d)

    @test Array(d) ≈ Array(a) .- Array(b)
end

function round_f64_f32(a::ct.TileArray{Float64,1}, b::ct.TileArray{Float32,1},
                       mode::Base.Rounding.RoundingMode)
    tile = ct.load(a, ct.bid(1), (2,))
    ct.store(b, ct.bid(1), Float32.(tile, mode))
    return
end

function round_f32_tf32(a::ct.TileArray{Float32,1}, b::ct.TileArray{Float32,1})
    tile = ct.load(a, ct.bid(1), (2,))
    ct.store(b, ct.bid(1), Float32.(ct.TFloat32.(tile, RoundNearestTiesAway)))
    return
end

function round_scalar_f64_f32(x::Float64, b::ct.TileArray{Float32,1})
    ct.store(b, Int32(1), Float32(x, RoundDown))
    return
end

@testset "conversion rounding" begin
    low = 1.0f0
    high = nextfloat(low)
    value = Float64(low) + Float64(high - low) * 0.6
    a = CuArray([-value, value])
    b = CUDA.zeros(Float32, 2)

    # Round-to-nearest is the default mode, supported on every bytecode version.
    @cuda backend=cuTile round_f64_f32(a, b, ct.Constant(RoundNearest))
    @test Array(b) == Float32[-high, high]

    # The directed modes and ties-away need v13.4.
    if ct.bytecode_version() >= v"13.4"
        for (mode, expected) in ((RoundDown, Float32[-high, low]),
                                 (RoundUp, Float32[-low, high]),
                                 (RoundToZero, Float32[-low, low]))
            @cuda backend=cuTile round_f64_f32(a, b, ct.Constant(mode))
            @test Array(b) == expected
        end

        tie = Float32(1 + 2.0^-11)
        @cuda backend=cuTile round_f32_tf32(CuArray([-tie, tie]), b)
        @test Array(b) == Float32[-(1 + 2.0^-10), 1 + 2.0^-10]

        scalar = CUDA.zeros(Float32, 1)
        @cuda backend=cuTile round_scalar_f64_f32(value, scalar)
        @test Array(scalar) == Float32[low]
    end
end

function int_rem(a::ct.TileArray{S,1}, b::ct.TileArray{D,1}) where {S,D}
    ct.store(b, 1, ct.load(a, 1, (32,)) .% D)
    return
end

function int_rem_scalar(x::Integer, b::ct.TileArray{D,1}) where {D}
    ct.store(b, Int32(1), x % D)
    return
end

function int_convert(a::ct.TileArray{S,1}, b::ct.TileArray{D,1},
                     c::ct.TileArray{D,1}) where {S,D}
    tile = ct.load(a, 1, (32,))
    ct.store(b, 1, D.(tile))
    ct.store(c, 1, tile)
    return
end

function int_convert_scalar(x::Integer, b::ct.TileArray{D,1},
                            c::ct.TileArray{D,1}) where {D}
    ct.store(b, Int32(1), D(x))
    ct.store(c, Int32(1), convert(D, x))
    return
end

function converts_exactly(a::ct.TileArray{S,1}, ::ct.TileArray{D,1},
                          ok::ct.TileArray{Bool,1}) where {S,D}
    ct.store(ok, 1, ct.converts_exactly.(D, ct.load(a, 1, (32,))))
    return
end

# Whether Julia's conversion keeps the value, which the kernel must assert.
julia_converts(::Type{D}, x) where {D} = try D(x); true catch e; e isa InexactError || rethrow(); false end

const IntTypes = (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64)

@testset "integer conversion" begin
    # The edges of every integer type that the source can represent.
    edges = Int128[0, 1, -1]
    for bits in (8, 16, 32, 64)
        half = Int128(2)^(bits - 1)
        append!(edges, (half - 1, half, 2half - 1, 2half, -half, -half - 1))
    end
    pad(values, T) = CuArray([values; zeros(T, 32 - length(values))])

    for S in IntTypes, D in IntTypes
        S === D && continue
        values = unique(S[x for x in edges if typemin(S) <= x <= typemax(S)])
        a = pad(values, S)

        b = CUDA.zeros(D, 32)
        @cuda backend=cuTile int_rem(a, b)
        @test Array(b) == Array(a) .% D
        for x in values
            b = CUDA.zeros(D, 1)
            @cuda backend=cuTile int_rem_scalar(x, b)
            @test Array(b) == [x % D]
        end

        # The check the conversions assert matches Julia's at every edge.
        ok = CUDA.zeros(Bool, 32)
        @cuda backend=cuTile converts_exactly(a, CUDA.zeros(D, 1), ok)
        @test Array(ok) == julia_converts.(D, Array(a))

        # Values that fit convert without tripping it.
        exact = pad(filter(x -> julia_converts(D, x), values), S)
        b, c = CUDA.zeros(D, 32), CUDA.zeros(D, 32)
        @cuda backend=cuTile int_convert(exact, b, c)
        @test Array(b) == D.(Array(exact))
        @test Array(c) == D.(Array(exact))
        for x in values
            julia_converts(D, x) || continue
            b, c = CUDA.zeros(D, 1), CUDA.zeros(D, 1)
            @cuda backend=cuTile int_convert_scalar(x, b, c)
            @test Array(b) == [D(x)]
            @test Array(c) == [D(x)]
        end
    end
end

# A failed assertion crashes the CUDA context, so a launch that trips one runs
# in a subprocess. Returns the process' exit code and output.
function run_failing(script)
    script = "using CUDA, cuTile\nimport cuTile as ct\n" * script * "\nCUDA.synchronize()\n"
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    output = Pipe()
    proc = run(pipeline(ignorestatus(cmd); stdout=output, stderr=output); wait=false)
    close(output.in)
    reader = @async read(output, String)
    wait(proc)
    return proc.exitcode, fetch(reader)
end

# The tile positions that report `message`.
failed_positions(output, message) =
    sort!([parse(Int, m[1]) for m in eachmatch(Regex("position: \\[(\\d+)\\]: \\Q$message\\E"), output)])

@testset "integer conversion that does not fit" begin
    cases = [
        # narrowing
        """
        function k(a, b)
            ct.store(b, 1, Int8.(ct.load(a, 1, (8,))))
            return
        end
        @cuda backend=cuTile k(CuArray(Int16[0, 127, 128, -128, -129, 300, -1, 5]), CUDA.zeros(Int8, 8))
        """ => ("InexactError: Int8(::Int16)", [2, 4, 5]),
        # an equal-width change of signedness, converting a tile on store
        """
        function k(a, b)
            ct.store(b, 1, ct.load(a, 1, (4,)))
            return
        end
        @cuda backend=cuTile k(CuArray(UInt32[0, typemax(Int32), 0x80000000, typemax(UInt32)]), CUDA.zeros(Int32, 4))
        """ => ("InexactError: Int32(::UInt32)", [2, 3]),
        # into an unsigned type
        """
        function k(a, b)
            ct.store(b, 1, convert(ct.Tile{UInt64}, ct.load(a, 1, (4,))))
            return
        end
        @cuda backend=cuTile k(CuArray(Int8[0, -1, 127, -128]), CUDA.zeros(UInt64, 4))
        """ => ("InexactError: UInt64(::Int8)", [1, 3]),
        # a scalar conversion whose result is unused
        """
        function k(x, b)
            Int32(x)
            b[1] = Int32(1)
            return
        end
        @cuda backend=cuTile k(Int64(2)^31, CUDA.zeros(Int32, 1))
        """ => ("InexactError: Int32(::Int64)", nothing),
    ]
    results = asyncmap(((script, _),) -> run_failing(script), cases)
    for ((_, (message, positions)), (code, output)) in zip(cases, results)
        @test code != 0
        @test contains(output, message)
        positions === nothing || @test failed_positions(output, message) == positions
    end
end

function int_convert_constant(b::ct.TileArray{Int8,1}, x::Int16)
    b[1] = Int8(x)
    return
end

@testset "integer conversion of a constant" begin
    b = CUDA.fill(Int8(-7), 1)
    @cuda backend=cuTile int_convert_constant(b, ct.Constant(Int16(100)))
    @test Array(b) == [100]

    # Julia evaluates the conversion of a constant at compile time and finds it
    # throws, which is a compile-time error.
    @test_throws "InexactError: trunc(Int8, 300)" begin
        @cuda backend=cuTile int_convert_constant(b, ct.Constant(Int16(300)))
    end
end

function float_convert(a::ct.TileArray{F,1}, b::ct.TileArray{I,1},
                       c::ct.TileArray{I,1}) where {F,I}
    tile = ct.load(a, 1, (32,))
    ct.store(b, 1, I.(tile))
    ct.store(c, 1, tile)
    return
end

function float_trunc(a::ct.TileArray{F,1}, b::ct.TileArray{I,1},
                     c::ct.TileArray{I,1}) where {F,I}
    tile = ct.load(a, 1, (32,))
    ct.store(b, 1, trunc.(I, tile))
    ct.store(c, 1, map(x -> round(I, x, RoundToZero), tile))
    return
end

function float_checks(a::ct.TileArray{F,1}, ::ct.TileArray{I,1},
                      exact::ct.TileArray{Bool,1}, into::ct.TileArray{Bool,1}) where {F,I}
    tile = ct.load(a, 1, (32,))
    ct.store(exact, 1, ct.converts_exactly.(I, tile))
    ct.store(into, 1, ct.truncates_into.(I, tile))
    return
end

julia_truncates(::Type{I}, x) where {I} =
    try trunc(I, x); true catch e; e isa InexactError || rethrow(); false end

@testset "float to integer conversion" begin
    for F in (Float16, ct.BFloat16, Float32, Float64), I in IntTypes
        # Special values, fractions, and the floats around each bound of `I`.
        values = F[NaN, Inf, -Inf, 0, -0.0, 0.5, -0.5, 1, -1, 1.5, -1.5]
        for bound in (typemin(I), typemax(I)), v in (big(bound) - 1, big(bound), big(bound) + 1)
            x = F(Float64(v))
            push!(values, x, prevfloat(x), nextfloat(x))
        end
        values = unique(values)
        @assert length(values) <= 32
        pad(values) = CuArray([values; zeros(F, 32 - length(values))])
        a = pad(values)

        # Compare with the exact conversion through `Float32`: BFloat16s'
        # `UInt16(::BFloat16)` accepts 65536 and wraps it, and before Julia 1.13
        # `trunc(Int32, -Inf16)` returns `typemin(Int32)`.
        reference(x) = x isa Union{ct.BFloat16, Float16} ? Float32(x) : x

        exact, into = CUDA.zeros(Bool, 32), CUDA.zeros(Bool, 32)
        @cuda backend=cuTile float_checks(a, CUDA.zeros(I, 1), exact, into)
        @test Array(exact) == julia_converts.(I, reference.(Array(a)))
        @test Array(into) == julia_truncates.(I, reference.(Array(a)))

        fits = pad(filter(x -> julia_converts(I, reference(x)), values))
        b, c = CUDA.zeros(I, 32), CUDA.zeros(I, 32)
        @cuda backend=cuTile float_convert(fits, b, c)
        @test Array(b) == I.(reference.(Array(fits)))
        @test Array(c) == I.(reference.(Array(fits)))

        # `trunc` also accepts fractions.
        fits = pad(filter(x -> julia_truncates(I, reference(x)), values))
        b, c = CUDA.zeros(I, 32), CUDA.zeros(I, 32)
        @cuda backend=cuTile float_trunc(fits, b, c)
        @test Array(b) == trunc.(I, reference.(Array(fits)))
        @test Array(c) == trunc.(I, reference.(Array(fits)))
    end

    # `TFloat32` values are `Float32` values with a shorter mantissa.
    function tf32_convert(a::ct.TileArray{Float32,1}, b::ct.TileArray{Int32,1})
        ct.store(b, 1, Int32.(convert(ct.Tile{ct.TFloat32}, ct.load(a, 1, (4,)))))
        return
    end
    b = CUDA.zeros(Int32, 4)
    @cuda backend=cuTile tf32_convert(CuArray(Float32[0, 1, -2, 1024]), b)
    @test Array(b) == [0, 1, -2, 1024]
end

@testset "float to integer conversion that does not fit" begin
    cases = [
        """
        function k(a, b)
            ct.store(b, 1, Int32.(ct.load(a, 1, (8,))))
            return
        end
        @cuda backend=cuTile k(CuArray(Float32[1, 3.5, NaN, 2f0^31, -2f0^31, -Inf, -0.0, 0.5]), CUDA.zeros(Int32, 8))
        """ => ("InexactError: Int32(::Float32)", [1, 2, 3, 5, 7]),
        # `trunc` only fails out of range
        """
        function k(a, b)
            ct.store(b, 1, trunc.(UInt8, ct.load(a, 1, (4,))))
            return
        end
        @cuda backend=cuTile k(CuArray(Float16[255.5, 256, -0.5, -1]), CUDA.zeros(UInt8, 4))
        """ => ("InexactError: trunc(UInt8, ::Float16)", [1, 3]),
        # converting a tile on store
        """
        function k(a, b)
            ct.store(b, 1, ct.load(a, 1, (4,)))
            return
        end
        @cuda backend=cuTile k(CuArray([0, -2.0^63, 2.0^63, prevfloat(2.0^63)]), CUDA.zeros(Int64, 4))
        """ => ("InexactError: Int64(::Float64)", [2]),
    ]
    results = asyncmap(((script, _),) -> run_failing(script), cases)
    for ((_, (message, positions)), (code, output)) in zip(cases, results)
        @test code != 0
        @test contains(output, message)
        @test failed_positions(output, message) == positions
    end
end

function float_convert_constant(b::ct.TileArray{Int32,1}, x::Float32)
    b[1] = Int32(x)
    return
end

@testset "float to integer conversion of a constant" begin
    b = CUDA.fill(Int32(-7), 1)
    @cuda backend=cuTile float_convert_constant(b, ct.Constant(3f0))
    @test Array(b) == [3]

    @test_throws "InexactError: Int32(3.5f0)" begin
        @cuda backend=cuTile float_convert_constant(b, ct.Constant(3.5f0))
    end
end
