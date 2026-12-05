using Microfloats: Float8_E4M3FN, Float8_E5M2, Float8_E8M0FNU, Float4_E2M1FN, Float8_E5M3FNU

spec1d = ct.ArraySpec{1}(16, true)
spec2d = ct.ArraySpec{2}(16, true)

@testset "Microfloats codegen" begin

@testset "ftof" begin
    # Float32 -> Float8_E4M3FN (always available; 13.1+)
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            @check "ftof"
            converted = convert(ct.Tile{Float8_E4M3FN}, tile)
            ct.store(b, pid, convert(ct.Tile{Float32}, converted))
            return
        end
    end

    # Float32 -> Float8_E5M2 (always available; 13.1+)
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            @check "ftof"
            converted = convert(ct.Tile{Float8_E5M2}, tile)
            ct.store(b, pid, convert(ct.Tile{Float32}, converted))
            return
        end
    end

    # Float32 -> Float8_E8M0FNU conversion requires bytecode 13.3.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}};
                   bytecode_version=v"13.3") do a, b
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            @check "ftof"
            converted = convert(ct.Tile{Float8_E8M0FNU}, tile)
            ct.store(b, pid, convert(ct.Tile{Float32}, converted))
            return
        end
    end

    # Float32 -> Float8_E8M0FNU supports round-up from bytecode 13.3.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                         ct.TileArray{Float32,1,Int32,spec1d}};
                   bytecode_version=v"13.3") do a, b
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            @check "rounding<positive_inf>"
            converted = Float8_E8M0FNU.(tile, RoundUp)
            ct.store(b, pid, Float32.(converted))
            return
        end
    end

    # The type exists in 13.2, but the default round-to-zero conversion does not.
    let kernel = (a, b) -> begin
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            converted = convert(ct.Tile{Float8_E8M0FNU}, tile)
            ct.store(b, pid, convert(ct.Tile{Float32}, converted))
            return
        end
        @test_throws "requires Tile IR bytecode v13.3" code_tiled(devnull, kernel,
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}};
            bytecode_version=v"13.2")
    end

    # Float4_E2M1FN requires bytecode 13.3 — rejected at 13.2 with a clear error
    let kernel = (a, b) -> begin
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            converted = convert(ct.Tile{Float4_E2M1FN}, tile)
            ct.store(b, pid, convert(ct.Tile{Float32}, converted))
            return
        end
        @test_throws "v13.3+" code_tiled(devnull, kernel,
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}};
            bytecode_version=v"13.2")
    end
end

@testset "reinterpret" begin
    # Whole-tile `reinterpret` between UInt8 and Float4_E2M1FN packs/unpacks two
    # FP4 per byte: a `Tile{UInt8,(8,)}` unpacks to a `Tile{Float4_E2M1FN,(16,)}`,
    # lowering to `cuda_tile.unpack` (13.3+).
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{UInt8,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}};
                   bytecode_version=v"13.3") do a, b
            pid = ct.bid(1)
            bytes = ct.load(a, pid, (8,))            # Tile{UInt8,(8,)}
            @check "unpack"
            fp4 = reinterpret(Float4_E2M1FN, bytes)  # Tile{Float4_E2M1FN,(16,)}
            ct.store(b, pid, convert(ct.Tile{Float32}, fp4))
            return
        end
    end

    # And the reverse packs FP4 back into bytes via `cuda_tile.pack` (13.3+).
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{UInt8,1,Int32,spec1d}};
                   bytecode_version=v"13.3") do a, b
            pid = ct.bid(1)
            vals = ct.load(a, pid, (16,))
            fp4 = convert(ct.Tile{Float4_E2M1FN}, vals)  # Tile{Float4_E2M1FN,(16,)}
            @check "pack"
            ct.store(b, pid, reinterpret(UInt8, fp4))    # Tile{UInt8,(8,)}
            return
        end
    end
end

@testset "mma" begin
    # f8e4m3fn operands with an f32 accumulator lower to `mmaf` (13.1+).
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E4M3FN,2,Int32,spec2d},
                         ct.TileArray{Float32,2,Int32,spec2d}}) do a, b, c
            ta = ct.load(a, (1, 1), (16, 16))
            tb = ct.load(b, (1, 1), (16, 16))
            @check "mmaf"
            ct.store(c, (1, 1), muladd(ta, tb, zeros(Float32, (16, 16))))
            return
        end
    end

    # f8e5m2 operands with an f16 accumulator also lower to `mmaf`.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float8_E5M2,2,Int32,spec2d}, ct.TileArray{Float8_E5M2,2,Int32,spec2d},
                         ct.TileArray{Float16,2,Int32,spec2d}}) do a, b, c
            ta = ct.load(a, (1, 1), (16, 16))
            tb = ct.load(b, (1, 1), (16, 16))
            @check "mmaf"
            ct.store(c, (1, 1), muladd(ta, tb, zeros(Float16, (16, 16))))
            return
        end
    end

    # A disallowed accumulator dtype for f8 (only f16/f32 are valid) is rejected
    # with a clear error rather than producing an mmaf op tileiras would reject.
    @test_throws "tileiras requires acc" code_tiled(
        Tuple{ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E4M3FN,2,Int32,spec2d},
              ct.TileArray{Float64,2,Int32,spec2d}}) do a, b, c
        ta = ct.load(a, (1, 1), (16, 16))
        tb = ct.load(b, (1, 1), (16, 16))
        acc = zeros(Float64, (16, 16))
        Base.donotdelete(ct.Intrinsics.mma(ta, tb, acc))
        return
    end
end

@testset "fast_acc" begin
    # `fast_acc=true` on f8 operands still lowers to `mmaf` (the hint rides on
    # the op as a flag); requires bytecode 13.3.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E4M3FN,2,Int32,spec2d},
                         ct.TileArray{Float32,2,Int32,spec2d}};
                   bytecode_version=v"13.3") do a, b, c
            ta = ct.load(a, (1, 1), (16, 16))
            tb = ct.load(b, (1, 1), (16, 16))
            @check "mmaf"
            ct.store(c, (1, 1), muladd(ta, tb, zeros(Float32, (16, 16)); fast_acc=true))
            return
        end
    end

    # `fast_acc` is an FP8-only hint: requesting it for f16 inputs is rejected.
    @test_throws "only supported for fp8" code_tiled(
        Tuple{ct.TileArray{Float16,2,Int32,spec2d}, ct.TileArray{Float16,2,Int32,spec2d},
              ct.TileArray{Float32,2,Int32,spec2d}}; bytecode_version=v"13.3") do a, b, c
        ta = ct.load(a, (1, 1), (16, 16))
        tb = ct.load(b, (1, 1), (16, 16))
        ct.store(c, (1, 1), muladd(ta, tb, zeros(Float32, (16, 16)); fast_acc=true))
        return
    end

    # `fast_acc` requires bytecode 13.3 — rejected at 13.2 with a clear error.
    let kernel = (a, b, c) -> begin
            ta = ct.load(a, (1, 1), (16, 16))
            tb = ct.load(b, (1, 1), (16, 16))
            ct.store(c, (1, 1), muladd(ta, tb, zeros(Float32, (16, 16)); fast_acc=true))
            return
        end
        @test_throws "13.3" code_tiled(devnull, kernel,
            Tuple{ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E4M3FN,2,Int32,spec2d},
                  ct.TileArray{Float32,2,Int32,spec2d}}; bytecode_version=v"13.2")
    end
end

@testset "mma_scaled" begin
    # MXFP8: f8 operands (M,K)/(K,N) with f8e8m0fnu block scales (M,K_s)/(K_s,N)
    # accumulate into f32. Block size B = K ÷ K_s = 64 ÷ 2 = 32.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E8M0FNU,2,Int32,spec2d},
                         ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E8M0FNU,2,Int32,spec2d},
                         ct.TileArray{Float32,2,Int32,spec2d}};
                   bytecode_version=v"13.3") do x, x_scale, y, y_scale, z
            xt  = ct.load(x,       (1, 1), (16, 64))
            xst = ct.load(x_scale, (1, 1), (16, 2))
            yt  = ct.load(y,       (1, 1), (64, 16))
            yst = ct.load(y_scale, (1, 1), (2, 16))
            @check "mmaf_scaled"
            result = ct.muladd_scaled(xt, xst, yt, yst, zeros(Float32, (16, 16)))
            ct.store(z, (1, 1), result)
            return
        end
    end

    # NVFP4: f4e2m1fn operands with f8e4m3fn scales, B = 16. Operands enter as
    # unpacked FP4 tiles; `mmaf_scaled` accepts them too.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float8_E4M3FN,2,Int32,spec2d},
                         ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float8_E4M3FN,2,Int32,spec2d},
                         ct.TileArray{Float32,2,Int32,spec2d}};
                   bytecode_version=v"13.3") do x, x_scale, y, y_scale, z
            xt  = convert(ct.Tile{Float4_E2M1FN}, ct.load(x, (1, 1), (16, 64)))
            xst = ct.load(x_scale, (1, 1), (16, 4))
            yt  = convert(ct.Tile{Float4_E2M1FN}, ct.load(y, (1, 1), (64, 16)))
            yst = ct.load(y_scale, (1, 1), (4, 16))
            @check "mmaf_scaled"
            result = ct.muladd_scaled(xt, xst, yt, yst, zeros(Float32, (16, 16)))
            ct.store(z, (1, 1), result)
            return
        end
    end

    # mma_scaled requires bytecode 13.3 — rejected at 13.2 with a clear error.
    let kernel = (x, x_scale, y, y_scale, z) -> begin
            xt  = ct.load(x,       (1, 1), (16, 64))
            xst = ct.load(x_scale, (1, 1), (16, 2))
            yt  = ct.load(y,       (1, 1), (64, 16))
            yst = ct.load(y_scale, (1, 1), (2, 16))
            ct.store(z, (1, 1), ct.muladd_scaled(xt, xst, yt, yst, zeros(Float32, (16, 16))))
            return
        end
        @test_throws "13.3" code_tiled(devnull, kernel,
            Tuple{ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E8M0FNU,2,Int32,spec2d},
                  ct.TileArray{Float8_E4M3FN,2,Int32,spec2d}, ct.TileArray{Float8_E8M0FNU,2,Int32,spec2d},
                  ct.TileArray{Float32,2,Int32,spec2d}}; bytecode_version=v"13.2")
    end
end

# Float8_E5M3FNU is a Rubin (sm_107) block-scale type that needs bytecode 13.4.
@testset "Float8_E5M3FNU" begin
    f32_to_f32 = Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}
    roundtrip = (a, b) -> begin
        pid = ct.bid(1)
        tile = ct.load(a, pid, (16,))
        converted = convert(ct.Tile{Float8_E5M3FNU}, tile)
        ct.store(b, pid, convert(ct.Tile{Float32}, converted))
        return
    end

    # Rejected below 13.4 with a clear error.
    @test_throws "v13.4+" code_tiled(devnull, roundtrip, f32_to_f32;
                                     sm_arch=v"10.7", bytecode_version=v"13.3")

    # Its type tag (130) is the first that needs two varint bytes.
    let job = ct.tile_job(roundtrip, f32_to_f32; sm_arch=v"10.7", bytecode_version=v"13.4")
        @test findfirst(UInt8[0x82, 0x01], cuTile.emit_tile(job).bytecode) !== nothing
    end

    # tileiras accepts that encoding, but only for sm_107.
    if ct.bytecode_version() >= v"13.4"
        let job = ct.tile_job(roundtrip, f32_to_f32; sm_arch=v"10.7", bytecode_version=v"13.4")
            @test ct.compile(job)[1:4] == b"\x7fELF"
        end
        let job = ct.tile_job(roundtrip, f32_to_f32; sm_arch=v"10.0", bytecode_version=v"13.4")
            @test_throws "unsupported type" ct.compile(job)
        end
    end

    # Conversions to it only round to nearest-even.
    for mode in (RoundToZero, RoundDown, RoundUp, RoundNearestTiesAway)
        kernel = (a, b) -> begin
            pid = ct.bid(1)
            converted = Float8_E5M3FNU.(ct.load(a, pid, (16,)), mode)
            ct.store(b, pid, Float32.(converted))
            return
        end
        @test_throws "is not supported for conversion from Float32 to Float8_E5M3FNU" code_tiled(
            devnull, kernel, f32_to_f32; sm_arch=v"10.7", bytecode_version=v"13.4")
    end

    # Conversions from it to Float16 take no directed rounding except toward zero.
    let tt = Tuple{ct.TileArray{Float8_E5M3FNU,1,Int32,spec1d}, ct.TileArray{Float16,1,Int32,spec1d}}
        for mode in (RoundDown, RoundUp, RoundNearestTiesAway)
            kernel = (a, b) -> begin
                pid = ct.bid(1)
                ct.store(b, pid, Float16.(ct.load(a, pid, (16,)), mode))
                return
            end
            @test_throws "is not supported for conversion from Float8_E5M3FNU to Float16" code_tiled(
                devnull, kernel, tt; sm_arch=v"10.7", bytecode_version=v"13.4")
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "ftof {{.*}}xf32> -> tile<16x{{.*}}E5M3FNU>"
        @check "ftof {{.*}}E5M3FNU> -> tile<16xf32>"
        code_tiled(roundtrip, f32_to_f32; sm_arch=v"10.7", bytecode_version=v"13.4")
    end

    # Directed rounding from it to Float32 and Float16 (toward zero).
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float8_E5M3FNU,1,Int32,spec1d},
                         ct.TileArray{Float32,1,Int32,spec1d},
                         ct.TileArray{Float16,1,Int32,spec1d}};
                   sm_arch=v"10.7", bytecode_version=v"13.4") do a, b, c
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            @check "rounding<negative_inf>"
            ct.store(b, pid, Float32.(tile, RoundDown))
            @check "rounding<zero>"
            ct.store(c, pid, Float16.(tile, RoundToZero))
            return
        end
    end

    # FP4 operands with f8e5m3fnu scales, at B = 32 (K_s = 2) and B = 16 (K_s = 4).
    fp4_scaled = Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float8_E5M3FNU,2,Int32,spec2d},
                       ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float8_E5M3FNU,2,Int32,spec2d},
                       ct.TileArray{Float32,2,Int32,spec2d}}
    @test @filecheck begin
        @check_label "entry"
        code_tiled(fp4_scaled; sm_arch=v"10.7", bytecode_version=v"13.4") do x, x_scale, y, y_scale, z
            xt  = convert(ct.Tile{Float4_E2M1FN}, ct.load(x, (1, 1), (16, 64)))
            xst = ct.load(x_scale, (1, 1), (16, 2))
            yt  = convert(ct.Tile{Float4_E2M1FN}, ct.load(y, (1, 1), (64, 16)))
            yst = ct.load(y_scale, (1, 1), (2, 16))
            @check "mmaf_scaled {{.*}}tile<16x2x{{.*}}E5M3FNU>, tile<2x16x{{.*}}E5M3FNU>"
            ct.store(z, (1, 1), ct.muladd_scaled(xt, xst, yt, yst, zeros(Float32, (16, 16))))
            return
        end
    end
    @test @filecheck begin
        @check_label "entry"
        code_tiled(fp4_scaled; sm_arch=v"10.7", bytecode_version=v"13.4") do x, x_scale, y, y_scale, z
            xt  = convert(ct.Tile{Float4_E2M1FN}, ct.load(x, (1, 1), (16, 64)))
            xst = ct.load(x_scale, (1, 1), (16, 4))
            yt  = convert(ct.Tile{Float4_E2M1FN}, ct.load(y, (1, 1), (64, 16)))
            yst = ct.load(y_scale, (1, 1), (4, 16))
            @check "mmaf_scaled {{.*}}tile<16x4x{{.*}}E5M3FNU>, tile<4x16x{{.*}}E5M3FNU>"
            ct.store(z, (1, 1), ct.muladd_scaled(xt, xst, yt, yst, zeros(Float32, (16, 16))))
            return
        end
    end
end

@testset "scalar literals" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}};
                   sm_arch=v"9.0", bytecode_version=v"13.3") do out
            @check "constant <f8E4M3FN:"
            ct.store(out, 1, convert(ct.Tile{Float32}, fill(Float8_E4M3FN(1.5f0), (16,))))
            return
        end
    end

    # identical fills are deduplicated
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}};
                   sm_arch=v"10.0", bytecode_version=v"13.3") do out
            a = fill(Float8_E8M0FNU(2.0f0), (16,))
            b = fill(Float8_E8M0FNU(2.0f0), (16,))
            @check "constant <f8E8M0FNU:{{.*}}tile<16xf8E8M0FNU>"
            @check_not "constant <f8E8M0FNU:{{.*}}tile<16xf8E8M0FNU>"
            ct.store(out, 1, convert(ct.Tile{Float32}, a) .+ convert(ct.Tile{Float32}, b))
            return
        end
    end
end

# Microfloats are restricted floats: storage / tensor-core operand formats
# without general arithmetic. Microfloats' scalar fallbacks would otherwise let
# the broadcast path compile into a silent ftof/op/ftof round-trip, and the
# direct tile operators into an `addf` the tileiras verifier rejects.
@testset "restricted arithmetic" begin
    AT = ct.TileArray{Float8_E4M3FN,1,Int32,spec1d}

    # broadcast (upstream's Float32 round-trip fallback)
    @test_throws "restricted float" code_tiled(devnull,
        (a, b, c) -> begin
            pid = ct.bid(1)
            ct.store(c, pid, ct.load(a, pid, (16,)) .+ ct.load(b, pid, (16,)))
            return
        end, Tuple{AT, AT, AT})

    # direct tile operator (previously an MLIR verifier failure)
    @test_throws "restricted float" code_tiled(devnull,
        (a, b, c) -> begin
            pid = ct.bid(1)
            ct.store(c, pid, ct.load(a, pid, (16,)) + ct.load(b, pid, (16,)))
            return
        end, Tuple{AT, AT, AT})

    # unary math via broadcast
    @test_throws "restricted float" code_tiled(devnull,
        (a, b) -> begin
            pid = ct.bid(1)
            ct.store(b, pid, sqrt.(ct.load(a, pid, (16,))))
            return
        end, Tuple{AT, AT})

    # tile × scalar (the mixed-arithmetic guard)
    @test_throws "restricted float" code_tiled(devnull,
        (a, b) -> begin
            pid = ct.bid(1)
            ct.store(b, pid, ct.load(a, pid, (16,)) * 2.0f0)
            return
        end, Tuple{AT, AT})

    # The gate is trait-based (`is_restricted_float`, registered for the whole
    # `Microfloat` supertype), so every variant is covered with no per-type
    # code — not just the two FP8 types DLFP8Types also provides.
    F4 = ct.TileArray{Float4_E2M1FN,1,Int32,spec1d}
    @test_throws "restricted float" code_tiled(devnull,
        (a, b, c) -> begin
            pid = ct.bid(1)
            ct.store(c, pid, ct.load(a, pid, (16,)) .* ct.load(b, pid, (16,)))
            return
        end, Tuple{F4, F4, F4}; bytecode_version=v"13.3")

    # Comparisons stay allowed: the gate upcasts the operands to Float32, which
    # is lossless without a result to round, so they lower to `ftof` + `cmpf`.
    # cuTile Python's frontend accepts them too, but has no such upcast and dies
    # in tileiras — Tile IR cannot compare fp8 natively.
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{AT, AT, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b, c
            ta = ct.load(a, ct.bid(1), (16,))
            tb = ct.load(b, ct.bid(1), (16,))
            @check "ftof"
            @check "ftof"
            @check "cmpf"
            ct.store(c, ct.bid(1), ifelse.(ta .< tb, Int32(1), Int32(0)))
            return
        end
    end

    # The gate only applies inside kernels, so host arithmetic is untouched.
    @test Float8_E4M3FN(1.0f0) + Float8_E4M3FN(1.0f0) == Float8_E4M3FN(2.0f0)
    @test -Float8_E4M3FN(1.0f0) == Float8_E4M3FN(-1.0f0)
    @test sqrt(Float8_E4M3FN(4.0f0)) == Float8_E4M3FN(2.0f0)
end

end
