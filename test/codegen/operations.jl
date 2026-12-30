# Common ArraySpecs for tests
spec1d = ct.ArraySpec{1}(16, true)
spec2d = ct.ArraySpec{2}(16, true)
spec3d = ct.ArraySpec{3}(16, true)
spec4d = ct.ArraySpec{4}(16, true)

#=========================================================================
 8.3 Core
=========================================================================#
@testset "Core" begin
    # TODO: cat - tile concatenation
    # TODO: extract - extract subtile
    # TODO: get_global - global variable access
    # TODO: global - global variable definition
    # TODO: pack - pack tiles
    # TODO: unpack - unpack tiles
    @testset "offset" begin
        spec = ct.ArraySpec{1}(16, true)
        # Reject float offsets at the intrinsic boundary so direct callers
        # don't slip past the integer-only requirement.
        @test_throws "integer" code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}}) do a
            base_ptr = ct.Tile(a.ptr)
            float_offs = Float32.(ct.Intrinsics.iota((16,), Int32))
            Base.donotdelete(ct.Intrinsics.offset(base_ptr, float_offs))
            return
        end
    end
    @testset "scan" begin
        # Forward scan - float and integer types
        for (T, spec, op_check) in [
            (Float32, spec1d, "addf"),
            (Int32, spec1d, "addi"),
        ]
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{T,1,Int32,spec}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    @check "scan"
                    @check op_check
                    Base.donotdelete(cumsum(tile; dims=1))
                    return
                end
            end
        end

        # 2D scan along different axes
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "scan"
                Base.donotdelete(cumsum(tile; dims=1))
                @check "scan"
                Base.donotdelete(cumsum(tile; dims=2))
                return
            end
        end

        # Reverse scan
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "scan"
                Base.donotdelete(cumsum(tile; dims=1, rev=true))
                return
            end
        end

        # cumsum convenience
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "scan"
                Base.donotdelete(cumsum(tile; dims=2))
                return
            end
        end

        # cumprod
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "scan"
                @check "mulf"
                Base.donotdelete(cumprod(tile; dims=2))
                return
            end
        end

        # Only vectors have a default dimension
        for scan in (cumsum, cumprod, t -> accumulate(+, t))
            @test_throws "keyword argument `dims` not assigned" code_tiled(
                Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                Base.donotdelete(scan(ct.load(a, ct.bid(1), (4, 8))))
                return
            end
        end

        @test_throws "operator `-`" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            Base.donotdelete(accumulate(-, ct.load(a, ct.bid(1), (16,))))
            return
        end

        # A combiner that returns from inside a branch: the branch yields the
        # returned value, and is flattened into a select.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, ct.bid(1), (16,))
                @check "scan"
                @check_not "= if"
                @check "addf"
                @check "[[SEL:%[0-9]+]] = select"
                @check "yield [[SEL]]"
                r = accumulate(tile; dims=1, init=0.0f0) do acc, elem
                    elem > 100.0f0 && return acc
                    return acc + elem
                end
                Base.donotdelete(r)
                return
            end
        end

        # The same, with code where the two edges join.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, ct.bid(1), (16,))
                @check "scan"
                @check_dag "mulf"
                @check_dag "[[RESULT:%[0-9]+]] = {{if|select}}{{.*}}tile<f32>"
                @check "yield [[RESULT]]"
                r = accumulate(tile; dims=1, init=0.0f0) do acc, elem
                    if isnan(elem) || elem <= acc
                        return acc * 2.0f0
                    end
                    return elem
                end
                Base.donotdelete(r)
                return
            end
        end

        # Non-commutative combiner pins down the (acc, elem) convention.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "scan"
                @check "([[ELEM:%[^:]+]]: tile<f32>, [[ACC:%[^:]+]]: tile<f32>)"
                @check "subf [[ACC]], [[ELEM]]"
                Base.donotdelete(accumulate((acc, elem) -> acc - elem, tile; dims=1, init=0.0f0))
                return
            end
        end

        # Tile IR rejects side effects in a scan body.
        @test_throws "an assertion (\"negative\") is not supported in the combiner of a scan" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            tile = ct.load(a, ct.bid(1), (16,))
            r = accumulate(tile; dims=1, init=0.0f0) do acc, elem
                ct.@assert elem >= 0.0f0 "negative"
                acc + elem
            end
            ct.store(a, ct.bid(1), r)
            return
        end
        @test_throws "a loop is not supported in the combiner of a scan" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            tile = ct.load(a, ct.bid(1), (16,))
            r = accumulate(tile; dims=1, init=0.0f0) do acc, elem
                while elem > 1.0f0
                    elem *= 0.5f0
                end
                acc + elem
            end
            ct.store(a, ct.bid(1), r)
            return
        end
    end
    # TODO: unpack - unpack tiles

    @testset "reshape" begin
        # 2D -> 1D reshape (direct, no permutes with row-major Tile IR)
        @test @filecheck begin
            @check_label "entry"
            @check_not "permute"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "reshape"
                reshaped = reshape(tile, (32,))
                ct.store(b, pid, reshaped)
                return
            end
        end

        # 1D -> 2D reshape (direct, no permutes)
        @test @filecheck begin
            @check_label "entry"
            @check_not "permute"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (64,))
                @check "reshape"
                reshaped = reshape(tile, (8, 8))
                ct.store(b, pid, reshaped)
                return
            end
        end

        # 3D -> 2D reshape (direct, no permutes)
        @test @filecheck begin
            @check_label "entry"
            @check_not "permute"
            code_tiled(Tuple{ct.TileArray{Float32,3,Int32,spec3d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (2, 4, 8))
                @check "reshape"
                reshaped = reshape(tile, (2, 32))
                ct.store(b, pid, reshaped)
                return
            end
        end

        # 1D -> 1D same-shape reshape is a no-op
        @test @filecheck begin
            @check_label "entry"
            @check_not "permute"
            @check_not "reshape"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (32,))
                reshaped = reshape(tile, (32,))
                ct.store(a, pid, reshaped)
                return
            end
        end

        # 2D -> 2D reshape (different shape, direct, no permutes)
        @test @filecheck begin
            @check_label "entry"
            @check_not "permute"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "reshape"
                reshaped = reshape(tile, (8, 4))
                ct.store(a, pid, reshaped)
                return
            end
        end
    end

    @testset "dropdims" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, (pid, 1), (1, 8))
                @check "reshape"
                squeezed = dropdims(tile; dims=1)
                ct.store(b, pid, squeezed)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, (1, pid), (8, 1))
                @check "reshape"
                squeezed = dropdims(tile; dims=2)
                ct.store(b, pid, squeezed)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tile = ct.load(a, (1, 1), (1, 1))
                @check "reshape"
                Base.donotdelete(dropdims(tile; dims=(2, 1)))
                return
            end
        end

        @test_throws "dropped dims must be unique" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, (1, 1), (1, 1))
            Base.donotdelete(dropdims(tile; dims=(1, 1)))
            return
        end
    end

    @testset "permutedims" begin
        @test_throws "axis order must be a permutation" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            Base.donotdelete(permutedims(a, Val((1, 1))))
            return
        end

        @test_throws "axis order must be a permutation" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            Base.donotdelete(ct.load(a, (1, 1), (4, 8); order=(1, 1)))
            return
        end

        @test_throws "axis order must be a permutation" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, (1, 1), (4, 8))
            Base.donotdelete(permutedims(tile, (1, 1)))
            return
        end

        # 2D permutedims with explicit perm (same as transpose)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "permute"
                permuted = permutedims(tile, (2, 1))
                ct.store(b, pid, permuted)
                return
            end
        end

        # 3D permutedims
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,3,Int32,spec3d}, ct.TileArray{Float32,3,Int32,spec3d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (2, 4, 8))
                @check "permute"
                # (2,4,8) with perm (3,1,2) -> (8,2,4)
                permuted = permutedims(tile, (3, 1, 2))
                ct.store(b, pid, permuted)
                return
            end
        end

        # 3D identity permutedims
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,3,Int32,spec3d}, ct.TileArray{Float32,3,Int32,spec3d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (2, 4, 8))
                @check "permute"
                # (2,4,8) with perm (1,2,3) -> (2,4,8) (identity)
                permuted = permutedims(tile, (1, 2, 3))
                ct.store(b, pid, permuted)
                return
            end
        end

        # 2D permutedims with no-arg (defaults to transpose)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "permute"
                permuted = permutedims(tile)  # defaults to (2, 1)
                ct.store(b, pid, permuted)
                return
            end
        end

        # 1D permutedims (reshape to row)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (32,))
                @check "reshape"
                row = permutedims(tile)  # (32,) -> (1, 32)
                ct.store(b, pid, row)
                return
            end
        end
    end

    @testset "extract" begin
        @test_throws "requires Tile IR v13.4+" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}; bytecode_version=v"13.3") do a
            tile = ct.load(a, (1, 1), (4, 8))
            value = ct.extract(tile, (1, 1), (2, 4))
            Base.donotdelete(ct.insert(tile, (2, 2), value))
            return
        end

        # Extract slice from 2D tile
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 8))
                @check "extract"
                # Extract slice (2, 2) of the 2x2 slice grid (1-indexed)
                extracted = ct.extract(tile, (2, 2), (2, 4))
                ct.store(b, pid, extracted)
                return
            end
        end

        if ct.bytecode_version() >= v"13.4"
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 8))
                    @check "extract"
                    extracted = ct.extract(tile, (2, 2), (2, 4))
                    @check "insert"
                    ct.store(b, pid, ct.insert(tile, (1, 1), extracted))
                    return
                end
            end
        end

        # A run-time index is not checked, so converting it to `i32` must not
        # leave an assertion behind.
        @testset "run-time $I index" for I in (Int32, Int64)
            @test @filecheck implicit_check_not="assert" begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}, I}) do a, b, i
                    tile = ct.load(a, (1, 1), (4, 8))
                    # Tile IR's row-major order puts the run-time index last
                    @check "[[I:%.+]] = $(I === Int32 ? "subi" : "select")"
                    @check "extract %{{.+}}[%{{.+}}, [[I]]]"
                    ct.store(b, (1, 1), ct.extract(tile, (i, 2), (2, 4)))
                    return
                end
            end

            if ct.bytecode_version() >= v"13.4"
                @test @filecheck implicit_check_not="assert" begin
                    @check_label "entry"
                    code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}, I}) do a, b, i
                        tile = ct.load(a, (1, 1), (4, 8))
                        value = ct.load(b, (1, 1), (2, 4))
                        @check "[[I:%.+]] = $(I === Int32 ? "subi" : "select")"
                        @check "insert %{{.+}}, %{{.+}}[%{{.+}}, [[I]]]"
                        ct.store(a, (1, 1), ct.insert(tile, (i, 2), value))
                        return
                    end
                end
            end
        end

        # Scalar tile getindex
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (8,))
                @check "extract"
                # extract produces tile<1xf32>, reshape to scalar tile<f32>
                @check "tile<1xf32> -> tile<f32>"
                scalar = tile[3]
                ct.store(a, 1, ct.broadcast_to(ct.Tile(scalar), (8,)))
                return
            end
        end

        # Scalar tile setindex (functional)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (8,))
                @check "iota"
                @check "select"
                new_tile = Base.setindex(tile, 0.0f0, 3)
                ct.store(a, 1, new_tile)
                return
            end
        end

        @testset "setindex at a run-time $I index" for I in (Int32, Int64)
            @test @filecheck implicit_check_not="assert" begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, I}) do a, i
                    tile = ct.load(a, (1, 1), (4, 8))
                    @check "iota"
                    @check "select {{.*}}tile<32xf32>"
                    ct.store(a, (1, 1), Base.setindex(tile, 0f0, i, i))
                    return
                end
            end
        end

        # Extract slice from 3D tile (FFT real/imag pattern)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,3,Int32,spec3d}, ct.TileArray{Float32,3,Int32,spec3d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (2, 4, 2))  # (batch, N, real/imag)
                @check "extract"
                # Extract real component (index 1 in last dimension, 1-indexed)
                real_part = ct.extract(tile, (1, 1, 1), (2, 4, 1))
                ct.store(b, pid, real_part)
                return
            end
        end
    end

    @testset "unchecked view access requires v13.4" begin
        @test_throws "check_bounds=false requires Tile IR v13.4+" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}; bytecode_version=v"13.3") do a
            tile = ct.load(a, 1, (16,); check_bounds=false)
            ct.store(a, 1, tile)
            return
        end
        @test_throws "check_bounds=false requires Tile IR v13.4+" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}; bytecode_version=v"13.3") do a
            tile = ct.load(a, 1, (16,))
            ct.store(a, 1, tile; check_bounds=false)
            return
        end

        if ct.bytecode_version() >= v"13.4"
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                    pid = ct.bid(1)
                    @check "load_view{{.*}}inbounds = [true]"
                    tile = ct.load(a, pid, (16,); check_bounds=false)
                    @check "store_view{{.*}}inbounds = [true]"
                    ct.store(a, pid, tile; check_bounds=false)
                    return
                end
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                @check "load_view"
                @check_not "inbounds"
                tile = ct.load(a, pid, (16,))
                ct.store(a, pid, tile)
                return
            end
        end
    end

    @testset "cat" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile1 = ct.load(a, pid, (4, 4))
                tile2 = ct.load(b, pid, (4, 4))
                @check "cat"
                combined = cat(tile1, tile2; dims=2)
                ct.store(a, pid, combined)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile1 = ct.load(a, pid, (4, 8))
                tile2 = ct.load(b, pid, (4, 8))
                @check "cat"
                combined = cat(tile1, tile2; dims=1)
                ct.store(a, pid, combined)
                return
            end
        end

        # Exercise validation at the intrinsic boundary.
        @test_throws "ranks differ" code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d},
                                                     ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
            pid = ct.bid(1)
            tile1 = ct.load(a, pid, (4, 8))
            tile2 = ct.load(b, pid, (16,))
            Base.donotdelete(ct.Intrinsics.cat((tile1, tile2), 1))
            return
        end

        @test_throws "element types differ" code_tiled(
                Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Int32,2,Int32,spec2d}}) do a, b
            pid = ct.bid(1)
            tile1 = ct.load(a, pid, (4, 8))
            tile2 = ct.load(b, pid, (4, 8))
            Base.donotdelete(ct.Intrinsics.cat((tile1, tile2), 1))
            return
        end

        # Differ on the non-cat axis to trigger the shape-mismatch check.
        @test_throws "non-cat dimension" code_tiled(
                Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
            pid = ct.bid(1)
            tile1 = ct.load(a, pid, (4, 8))
            tile2 = ct.load(b, pid, (8, 8))  # 8 vs 4 on Julia axis 0
            Base.donotdelete(ct.Intrinsics.cat((tile1, tile2), 1))
            return
        end
    end

    @testset "broadcast" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (1, 16))
                @check "broadcast"
                expanded = ct.broadcast_to(tile, (32, 16))
                ct.store(b, pid, expanded)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check "constant <f32: [{{\\[}}1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00], [1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]]> : tile<2x4xf32>"
            code_tiled(Tuple{}) do
                Base.donotdelete(ct.broadcast_to(Float32[1, 2, 3, 4], (4, 2)))
                return
            end
        end
    end

    @testset "literal pow" begin
        # `x .^ 2` lowers through Base.literal_pow with `^` and `Val(2)` in
        # Ref-wrapped argument position (broadcastable fallback); the Refs
        # must vanish before codegen and the pow reduce to a multiply.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "mulf"
                ct.store(b, pid, tile .^ 2)
                return
            end
        end

    end

    @testset "cmpf" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b, c
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(b, pid, (16,))
                @check "cmpf"
                mask = tile_a .< tile_b
                result = ifelse.(mask, tile_a, tile_b)
                ct.store(c, pid, result)
                return
            end
        end
    end

    @testset "cmpi" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b, c
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(b, pid, (16,))
                @check "cmpi"
                mask = tile_a .< tile_b
                result = ifelse.(mask, tile_a, tile_b)
                ct.store(c, pid, result)
                return
            end
        end
    end

    @testset "float != is NaN-correct" begin
        # `Base.:(!=)` overlay must emit `cmpf(NotEqual, Unordered)` so that
        # `NaN != NaN` returns true (matching IEEE 754 / cuTile Python).
        for T in (Float16, ct.BFloat16, Float32, Float64)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{T,1,Int32,spec1d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    @check "cmpf not_equal unordered"
                    Base.donotdelete(tile .!= tile)
                    return
                end
            end
        end
    end

    @testset "float identity comparison" begin
        # `===` on floats compares bits.
        @test @filecheck begin
            @check_label "entry"
            @check "bitcast {{.*}} -> tile<16xi32>"
            @check "cmpi equal"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, (x -> ifelse(x === -0f0, 1f0, x)).(tile))
                return
            end
        end
    end

    @testset "mixed-type integer comparison" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int64,1,Int32,spec1d}}) do out
                a = ct.arange(16; dtype=Int64)
                b = ct.arange(16)
                # Should promote Int32 to Int64 and compare
                @check "exti"
                @check "cmpi"
                @check "select"
                result = a .< b
                # Use same-typed operands for where to avoid Union type
                b_promoted = convert(ct.Tile{Int64}, b)
                selected = ifelse.(result, a, b_promoted)
                ct.store(out, Int32(0), selected)
                return
            end
        end
    end

    @testset "tuple comparison" begin
        # Tuple equality and lexicographic comparison work via the Base
        # recursive definitions, lowering to scalar cmpi chains (the
        # equivalent of cuTile Python ebaa570's tuple compare support).
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, n
                x = (ct.bid(1), Int32(2))
                y = (n, Int32(2))
                @check "cmpi"
                if x == y
                    ct.store(a, 1, ct.load(a, 1, (16,)) .+ 1f0)
                end
                @check "cmpi"
                if x < y
                    ct.store(a, 1, ct.load(a, 1, (16,)) .* 2f0)
                end
                return
            end
        end
    end

    @testset "u16 + u64 promotes to u64" begin
        # Pin promote_type(UInt16, UInt64) == UInt64 so the narrower operand
        # is widened with `exti` (zero-extend) before `addi` rather than
        # narrowing the wider one or going through a signed path.
        @test promote_type(UInt16, UInt64) === UInt64
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{UInt64,1,Int32,spec1d}}) do out
                a = ct.arange(16; dtype=UInt16)
                b = ct.arange(16; dtype=UInt64)
                @check "exti"
                @check "addi"
                result = a .+ b
                ct.store(out, Int32(0), result)
                return
            end
        end
    end

    @testset "constant" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                @check "constant"
                tile = zeros(Float32, (16,))
                ct.store(a, pid, tile)
                return
            end
        end
    end

    @testset "constant with runtime value" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, val
                pid = ct.bid(1)
                @check "itof"
                @check "reshape"
                @check "broadcast"
                tile = fill(Float32(val), (16,))
                ct.store(a, pid, tile)
                return
            end
        end
    end

    @testset "get_num_tile_blocks" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                @check "get_num_tile_blocks"
                nb = ct.num_blocks(1)
                Base.donotdelete(nb)
                return
            end
        end
    end

    @testset "get_tile_block_id" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                @check "get_tile_block_id"
                pid = ct.bid(1)
                Base.donotdelete(pid)
                return
            end
        end
    end

    @testset "CUDA.jl indexing functions" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{}) do
                @check "get_tile_block_id"
                Base.donotdelete(blockIdx().x)
                @check "get_num_tile_blocks"
                Base.donotdelete(gridDim().x)
                return
            end
        end

        for f in (threadIdx, blockDim)
            @test_throws "$f() is not supported in tile kernels" code_tiled(Tuple{}) do
                f()
                return
            end
        end
    end

    @testset "iota" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                @check "iota"
                tile = ct.arange(16)
                ct.store(a, pid, tile)
                return
            end
        end

        # iota is restricted to 1-D integer tiles; reject the rest cleanly.
        @test_throws "1-dimensional" code_tiled(Tuple{ct.TileArray{Int32,2,Int32,spec2d}}) do a
            Base.donotdelete(ct.Intrinsics.iota((4, 4), Int32))
            return
        end

        @test_throws "integer" code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            Base.donotdelete(ct.Intrinsics.iota((16,), Float32))
            return
        end
    end

    @testset "arange start and step" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do out
                @check "iota"
                @check "muli"
                @check "addi"
                ct.store(out, 1, ct.arange(16; start=3, step=2))
                return
            end
        end
    end

    @testset "mmaf" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b, c
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                tile_a = ct.load(a, bidx, (32, 16))
                tile_b = ct.load(b, bidy, (16, 32))
                acc = zeros(Float32, (32, 32))
                @check "mma"
                result = muladd(tile_a, tile_b, acc)
                ct.store(c, (bidx, bidy), result)
                return
            end
        end
    end

    @testset "mmai" begin
        # i8 × i8 → i32 with signedness derived from the Julia element type.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int8,2,Int32,spec2d},
                             ct.TileArray{Int8,2,Int32,spec2d},
                             ct.TileArray{Int32,2,Int32,spec2d}}) do a, b, c
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                tile_a = ct.load(a, bidx, (32, 16))
                tile_b = ct.load(b, bidy, (16, 32))
                acc = zeros(Int32, (32, 32))
                @check "mmai"
                @check "signed signed"
                result = muladd(tile_a, tile_b, acc)
                ct.store(c, (bidx, bidy), result)
                return
            end
        end

        # Mixed signedness: UInt8 × Int8 → Int32 should emit `unsigned signed`.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{UInt8,2,Int32,spec2d},
                             ct.TileArray{Int8,2,Int32,spec2d},
                             ct.TileArray{Int32,2,Int32,spec2d}}) do a, b, c
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                tile_a = ct.load(a, bidx, (32, 16))
                tile_b = ct.load(b, bidy, (16, 32))
                acc = zeros(Int32, (32, 32))
                @check "mmai"
                # _muladd swaps lhs/rhs for row-major, so the signedness
                # attributes also swap: rhs=UInt8 (unsigned), lhs=Int8 (signed).
                @check "signed unsigned"
                result = muladd(tile_a, tile_b, acc)
                ct.store(c, (bidx, bidy), result)
                return
            end
        end
    end

    @testset "bf16 matmul uses f32 acc and downcasts" begin
        # BFloat16 × BFloat16 should pick a Float32 accumulator (the only
        # tileiras-allowed acc dtype for bf16) and emit a final
        # downcast back to BFloat16. Result element type is BFloat16.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{ct.BFloat16,2,Int32,spec2d},
                             ct.TileArray{ct.BFloat16,2,Int32,spec2d},
                             ct.TileArray{ct.BFloat16,2,Int32,spec2d}}) do a, b, c
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                tile_a = ct.load(a, bidx, (32, 16))
                tile_b = ct.load(b, bidy, (16, 32))
                @check "constant <f32"
                @check "mmaf"
                @check "tile<32x32xf32>"
                @check "ftof"
                result = tile_a * tile_b
                ct.store(c, (bidx, bidy), result)
                return
            end
        end
    end

    @testset "mma rejects mismatched float acc dtype" begin
        # Direct Intrinsics.mma with bf16 inputs and bf16 acc must error
        # with the tileiras-allowed-acc message rather than producing a
        # mmaf op tileiras would later reject.
        @test_throws "tileiras requires acc" code_tiled(
            Tuple{ct.TileArray{ct.BFloat16,2,Int32,spec2d},
                  ct.TileArray{ct.BFloat16,2,Int32,spec2d},
                  ct.TileArray{ct.BFloat16,2,Int32,spec2d}}) do a, b, c
            bidx = ct.bid(1)
            bidy = ct.bid(2)
            tile_a = ct.load(a, bidx, (32, 16))
            tile_b = ct.load(b, bidy, (16, 32))
            acc = zeros(ct.BFloat16, (32, 32))
            Base.donotdelete(ct.Intrinsics.mma(tile_a, tile_b, acc))
            return
        end
    end

    @testset "vec-mat outer product" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b, c
                bidx = ct.bid(1)
                tile_a = ct.load(a, bidx, (16,))
                tile_b = ct.load(b, bidx, (1, 16))
                # vec-mat: reshape + mma
                @check "reshape"
                @check "mma"
                result = tile_a * tile_b
                ct.store(c, bidx, result)
                return
            end
        end
    end

    @testset "mat-vec" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b, c
                bidx = ct.bid(1)
                tile_a = ct.load(a, bidx, (32, 16))
                tile_b = ct.load(b, bidx, (16,))
                # mat-vec: reshape + mma + reshape
                @check "reshape"
                @check "mma"
                result = tile_a * tile_b
                ct.store(c, bidx, result)
                return
            end
        end
    end

    @testset "batched matmul with trailing batch dims" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,3,Int32,spec3d}, ct.TileArray{Float32,3,Int32,spec3d}, ct.TileArray{Float32,3,Int32,spec3d}}) do a, b, c
                bidx = ct.bid(1)
                tile_a = ct.load(a, bidx, (32, 16, 1))
                tile_b = ct.load(b, bidx, (16, 32, 4))
                # batched: broadcast + reshape + mma (no permutes with row-major Tile IR)
                @check "broadcast"
                @check "mma"
                result = tile_a * tile_b
                ct.store(c, bidx, result)
                return
            end
        end
    end

    @testset "vec-vec throws error" begin
        err = try
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                bidx = ct.bid(1)
                tile_a = ct.load(a, bidx, (16,))
                tile_b = ct.load(b, bidx, (16,))
                tile_a * tile_b
                return
            end
            nothing
        catch e
            e
        end
        @test err isa cuTile.CodegenErrors
        @test only(err.errors).msg ==
            "ArgumentError: Vector-vector multiplication is not supported. Use dot(a, b) for inner products, or reshape explicitly."
    end

    @testset "4D batched matmul (2 batch dims)" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,4,Int32,spec4d}, ct.TileArray{Float32,4,Int32,spec4d}, ct.TileArray{Float32,4,Int32,spec4d}}) do a, b, c
                bidx = ct.bid(1)
                tile_a = ct.load(a, bidx, (16, 8, 2, 4))
                tile_b = ct.load(b, bidx, (8, 16, 2, 4))
                @check "mma"
                result = tile_a * tile_b
                ct.store(c, bidx, result)
                return
            end
        end
    end

    @testset "permute" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                tile = ct.load(a, (bidx, bidy), (32, 64))
                @check "permute"
                transposed = transpose(tile)
                ct.store(b, (bidy, bidx), transposed)
                return
            end
        end
    end

    @testset "reduce" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "addf"
                sums = sum(tile; dims=2)
                ct.store(b, pid, sums)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "maxf"
                maxes = maximum(tile; dims=2)
                ct.store(b, pid, maxes)
                return
            end
        end

        # minimum
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "minf"
                mins = minimum(tile; dims=2)
                ct.store(b, pid, mins)
                return
            end
        end

        # prod
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "mulf"
                Base.donotdelete(prod(tile; dims=2))
                return
            end
        end

        # Integer/unsigned reduce
        for (T, op, op_check) in [
            (Int32,  tile -> sum(tile; dims=2), "addi"),
            (Int32,  tile -> maximum(tile; dims=2), "maxi"),
            (UInt32, tile -> sum(tile; dims=2), "addi"),
            (UInt32, tile -> maximum(tile; dims=2), "maxi"),
        ]
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{T,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "reduce"
                    @check op_check
                    Base.donotdelete(op(tile))
                    return
                end
            end
        end

        # Generic reduce with explicit function
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "addf"
                Base.donotdelete(reduce(+, tile; dims=2, init=0.0f0))
                return
            end
        end

        # Reduce with custom combiner (lambda)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "addf"
                Base.donotdelete(reduce((a, b) -> a + b, tile; dims=2, init=0.0f0))
                return
            end
        end

        # Non-commutative combiner pins down the (acc, elem) convention by
        # capturing the block-arg names and asserting subf's operand order.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "reduce"
                @check "[[ELEM:%[^:]+]]: tile<f32>, [[ACC:%[^:]+]]: tile<f32>"
                @check "subf [[ACC]], [[ELEM]]"
                Base.donotdelete(reduce((acc, elem) -> acc - elem, tile; dims=2, init=0.0f0))
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check "reduce {{.*}} dim=1"
            @check "reduce {{.*}} dim=0"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                Base.donotdelete(sum(tile; dims=(2, 1, 2)))
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check_count 4 "reduce"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                Base.donotdelete(sum(tile; dims=1:2))
                Base.donotdelete(sum(tile; dims=:))
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check_not "reduce"
                Base.donotdelete(sum(tile; dims=()))
                Base.donotdelete(sum(tile; dims=3))
                Base.donotdelete(sum(tile; dims=(3, 4)))
                return
            end
        end

        # A combiner that returns from inside a branch: the branch yields the
        # returned value, and nested branches are flattened into selects.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tile = ct.load(a, ct.bid(1), (4, 16))
                @check "reduce"
                @check_not "= if"
                @check "addf"
                @check "[[INNER:%[0-9]+]] = select"
                @check "[[OUTER:%[0-9]+]] = select %{{[0-9]+}}, [[INNER]],"
                @check "yield [[OUTER]]"
                r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                    if elem > 0.0f0
                        elem > 100.0f0 && return acc
                        return acc + elem
                    end
                    return acc
                end
                Base.donotdelete(r)
                return
            end
        end

        # A short-circuit condition sends two edges to the same return. The
        # result is chosen after the branches, between `acc` and the `v` that
        # only one of them computes.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tile = ct.load(a, ct.bid(1), (4, 16))
                @check "reduce"
                @check "addf"
                @check "[[RESULT:%[0-9]+]] = {{if|select}}{{.*}}tile<f32>"
                @check "yield [[RESULT]]"
                r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                    if elem > 0.0f0 || (v = acc + elem) > 1.0f0
                        return acc
                    end
                    return v
                end
                Base.donotdelete(r)
                return
            end
        end

        # A combiner over several operands that returns a tuple from either
        # arm: the branch yields each element.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d},
                             ct.TileArray{Int32,2,Int32,spec2d}}) do a, b
                vals = ct.load(a, ct.bid(1), (4, 16))
                idxs = ct.load(b, ct.bid(1), (4, 16))
                @check "reduce"
                @check_not "= if"
                @check "[[VAL:%[0-9]+]] = select {{.*}} tile<f32>"
                @check "[[IDX:%[0-9]+]] = select {{.*}} tile<i32>"
                @check "yield [[VAL]], [[IDX]]"
                r = mapreduce(identity, (x, y) -> x[1] >= y[1] ? x : y, vals, idxs;
                              dims=2, init=(-Inf32, Int32(0)))
                Base.donotdelete(r)
                return
            end
        end

        @test_throws "region dimension(s) must be ≥ 1, got 0" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, pid, (4, 16))
            Base.donotdelete(sum(tile; dims=0))
            return
        end

        @test_throws "region dimension(s) must be ≥ 1, got 0" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, pid, (4, 16))
            Base.donotdelete(sum(tile; dims=(0,)))
            return
        end

        @test_throws "reduced dimension(s) must be integers" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, pid, (4, 16))
            Base.donotdelete(sum(tile; dims=(1.0,)))
            return
        end

        @test_throws "region dimension(s) must be ≥ 1, got 0" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, pid, (4, 16))
            Base.donotdelete(ct.Intrinsics.reduce((tile,), -1, +, (0.0f0,)))
            return
        end

        @test_throws "reduce() dimension must be in 1:2; got 3" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, pid, (4, 16))
            Base.donotdelete(ct.Intrinsics.reduce((tile,), 2, +, (0.0f0,)))
            return
        end

        @test_throws "operator `-`" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, pid, (4, 16))
            Base.donotdelete(reduce(-, tile; dims=2))
            return
        end

        # Reducing several tiles simultaneously takes any combiner, so there is no default
        @test_throws "keyword argument `init` not assigned" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(mapreduce(identity, (x, y) -> x .+ y, tile, tile; dims=2))
            return
        end

        # `count` returns an Int32, also for a tile of a single element
        @test last(only(ct.code_typed(x -> count(isfinite, ct.Tile(x)), Tuple{Float32}))) === Int32

        # Only vectors have a scalar index
        for f in (argmax, argmin)
            @test_throws "keyword argument `dims` not assigned" code_tiled(
                Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                Base.donotdelete(f(ct.load(a, ct.bid(1), (4, 16))))
                return
            end
        end

        add3(x, y) = (x[1] + y[1], x[2] + y[2], x[3] + y[3])
        for (msg, f) in [
            ("scan() direction must be a compile-time constant", t -> cumsum(t; dims=1, rev=ct.bid(1) == 1)),
            ("scan() dimension must be in 1:2; got 0", t -> cumsum(t; dims=0)),
            ("scan() dimension must be in 1:2; got -1", t -> accumulate(+, t; dims=-1)),
            ("needs an identity for each of the 3 tiles; got 2",
             t -> mapreduce(identity, add3, t, t, t; dims=1, init=(0.0f0, 0.0f0))),
            ("needs an identity for each of the 2 tiles; got 3",
             t -> mapreduce(identity, (x, y) -> x .+ y, t, t; dims=1, init=(0.0f0, 0.0f0, 0.0f0))),
        ]
            @test_throws msg code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                Base.donotdelete(f(ct.load(a, ct.bid(1), (4, 16))))
                return
            end
        end

        # `dims` can be any integer type
        for f in (cumsum, argmax, argmin), dim in (Int32(1), UInt64(1))
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.Constant{typeof(dim),dim}}) do a, d
                    @check "{{scan|reduce}} {{.*}} dim=1"
                    Base.donotdelete(f(ct.load(a, ct.bid(1), (4, 16)); dims=d))
                    return
                end
            end
        end

        # An operator that widens the elements reduces them in the wider type.
        for (T, f, ext, op) in [
            (Bool, tile -> sum(tile; dims=2), "exti {{.*}} unsigned", "reduce"),
            (Bool, tile -> sum(tile), "exti {{.*}} unsigned", "reduce"),
            (Bool, tile -> reduce(+, tile; dims=2, init=false), "exti {{.*}} unsigned", "reduce"),
            (Bool, tile -> reduce((x, y) -> x + y, tile; dims=2, init=0), "exti {{.*}} unsigned", "reduce"),
            (Bool, tile -> cumsum(tile; dims=2), "exti {{.*}} unsigned", "scan"),
            (Bool, tile -> accumulate(+, tile; dims=2, init=false), "exti {{.*}} unsigned", "scan"),
            (Int8, tile -> reduce(Base.add_sum, tile; dims=2), "exti {{.*}} signed", "reduce"),
        ]
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{T,2,Int32,spec2d}}) do a
                    tile = ct.load(a, ct.bid(1), (4, 16))
                    @check ext * "{{.*}} -> tile<16x4xi64>"
                    @check op * " {{.*}}tile<16x4xi64>"
                    @check "addi {{.*}} tile<i64>"
                    Base.donotdelete(f(tile))
                    return
                end
            end
        end
        # One that doesn't reduces them as they are.
        for (T, f, op) in [
            (Bool, tile -> prod(tile; dims=2), "reduce {{.*}} tile<16x4xi1>"),
            (Bool, tile -> maximum(tile; dims=2), "reduce {{.*}} tile<16x4xi1>"),
            (Bool, tile -> cumprod(tile; dims=2), "scan {{.*}} tile<16x4xi1>"),
            (Int8, tile -> sum(tile; dims=2), "reduce {{.*}} tile<16x4xi8>"),
        ]
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{T,2,Int32,spec2d}}) do a
                    tile = ct.load(a, ct.bid(1), (4, 16))
                    @check_not "exti"
                    @check op
                    Base.donotdelete(f(tile))
                    return
                end
            end
        end

        # Without anything to reduce, the type is the same.
        for (T, R) in [(Bool, Int), (Int8, Int8)], f in [sum, t -> sum(t; dims=:)]
            @test last(only(ct.code_typed(x -> f(ct.Tile(x)), Tuple{T}))) === R
        end
        for f in [t -> sum(t; dims=()), t -> sum(t; dims=3), t -> cumsum(t; dims=3)]
            @test last(only(ct.code_typed(x -> f(ct.Tile(x)), Tuple{Bool}))) === ct.Tile{Int,Tuple{}}
        end

        # Elements that the wider type can't all represent, or for which the operator
        # returns yet another type, aren't converted.
        @test_throws "the combiner of a reduction returns UInt32 where the elements are Int32" code_tiled(
            Tuple{ct.TileArray{Int32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(reduce((x, y) -> (x + y) % UInt32, tile; dims=2, init=0))
            return
        end
        @test_throws "the combiner of a reduction returns Int64 where the elements are Int32" code_tiled(
            Tuple{ct.TileArray{Int32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(reduce(widemul, tile; dims=2, init=1))
            return
        end
        @test_throws "the combiner of a reduction returns Int128 where the elements are Int64" code_tiled(
            Tuple{ct.TileArray{Int64,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(reduce((x, y) -> Int128(x) + Int128(y), tile; dims=2, init=0))
            return
        end
        bool_only(x::Bool, y::Bool) = Int(x) + Int(y)
        @test_throws "the combiner of a reduction returns Int64 where the elements are Bool" code_tiled(
            Tuple{ct.TileArray{Bool,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(reduce(bool_only, tile; dims=2, init=false))
            return
        end

        # Tile IR needs the combiner to return the type of the elements.
        @test_throws "the combiner of a reduction returns Bool where the elements are Float32" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(reduce(<, tile; dims=2, init=0.0f0))
            return
        end
        @test_throws "the combiner of a scan returns Bool where the elements are Float32" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(accumulate(<, tile; dims=2, init=0.0f0))
            return
        end
        @test_throws "returns Tuple{Float32, Int64} where the elements are Tuple{Float32, Bool}" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            Base.donotdelete(mapreduce(identity, (x, y) -> (x[1] + y[1], x[2] + y[2]),
                                       tile, tile .> 0.0f0; dims=2, init=(0.0f0, false)))
            return
        end

        # A 0-D tile stands for a scalar there.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,2,Int32,spec2d}}) do a
                tile = ct.load(a, ct.bid(1), (4, 16))
                @check "reduce"
                Base.donotdelete(reduce((x, y) -> ct.Tile(x + y), tile; dims=2, init=0))
                return
            end
        end

        # Tile IR rejects side effects in a reduce body.
        @test_throws "an assertion (\"negative\") is not supported in the combiner of a reduction" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                ct.@assert elem >= 0.0f0 "negative"
                acc + elem
            end
            ct.store(a, ct.bid(1), r)
            return
        end
        @test_throws "an assertion (\"negative\") is not supported in the combiner of a reduction" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                if elem > 0.0f0
                    ct.@assert acc >= 0.0f0 "negative"
                    return acc + elem
                end
                return acc
            end
            ct.store(a, ct.bid(1), r)
            return
        end
        @test_throws "a throw (ArgumentError: negative) is not supported in the combiner of a reduction" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                elem < 0.0f0 && throw(ArgumentError("negative"))
                acc + elem
            end
            ct.store(a, ct.bid(1), r)
            return
        end
        @test_throws "printing is not supported in the combiner of a reduction" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                println(elem)
                acc + elem
            end
            ct.store(a, ct.bid(1), r)
            return
        end
        # Its verifier rejects a loop there too, even one without side effects,
        # and tileiras 13.3 also rejects a branch, so the branch is flattened
        # into a select.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tile = ct.load(a, ct.bid(1), (4, 16))
                @check "reduce"
                @check_not "= if"
                @check "select"
                r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                    if elem > acc
                        y = acc * 2.0f0 + elem
                    else
                        y = acc - elem * 3.0f0
                    end
                    y
                end
                ct.store(a, ct.bid(1), r)
                return
            end
        end
        @test_throws "a loop is not supported in the combiner of a reduction" code_tiled(
            Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tile = ct.load(a, ct.bid(1), (4, 16))
            r = reduce(tile; dims=2, init=0.0f0) do acc, elem
                for _ in 1:4
                    elem *= 0.5f0
                end
                acc + elem
            end
            ct.store(a, ct.bid(1), r)
            return
        end

        # any
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                mask = tile .> 0.0f0
                @check_count 2 "reduce"
                @check "ori"
                Base.donotdelete(any(mask; dims=(1, 2)))
                return
            end
        end

        # all
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                mask = tile .> 0.0f0
                @check_count 2 "reduce"
                @check "andi"
                Base.donotdelete(all(mask; dims=(1, 2)))
                return
            end
        end

        # count
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "exti"
                @check_count 2 "reduce"
                @check "addi"
                Base.donotdelete(count(tile .> 0.0f0; dims=(1, 2)))
                return
            end
        end

        # reduce identity values (zigzag-encoded in bytecode)
        @testset "identities" begin
            # Float32: sum → 0.0, maximum → -Inf (0xFF800000), minimum → +Inf (0x7F800000)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[0.000000e+00 : f32]"
                    Base.donotdelete(sum(tile; dims=2))
                    return
                end
            end
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[0xFF800000 : f32]"
                    Base.donotdelete(maximum(tile; dims=2))
                    return
                end
            end
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[0x7F800000 : f32]"
                    Base.donotdelete(minimum(tile; dims=2))
                    return
                end
            end

            # Float64: the sign bit must survive the 64-bit encoding
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float64,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[0xFFF0000000000000 : f64]"
                    Base.donotdelete(maximum(tile; dims=2))
                    return
                end
            end
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float64,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[-1.500000e+00]"
                    Base.donotdelete(reduce(max, tile; dims=2, init=-1.5))
                    return
                end
            end

            # an explicit `init` replaces the default
            for f in (sum, prod, maximum, minimum)
                @test @filecheck begin
                    @check_label "entry"
                    code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                        pid = ct.bid(1)
                        tile = ct.load(a, pid, (4, 16))
                        @check_count 2 "identities=[-1.500000e+00 : f32]"
                        Base.donotdelete(f(tile; dims=2, init=-1.5f0))
                        Base.donotdelete(f(abs, tile; dims=2, init=-1.5f0))
                        return
                    end
                end
            end

            # Float16: maximum → -Inf (0xFC00), minimum → +Inf (0x7C00)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float16,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[0xFC00 : f16]"
                    Base.donotdelete(maximum(tile; dims=2))
                    return
                end
            end
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float16,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[0x7C00 : f16]"
                    Base.donotdelete(minimum(tile; dims=2))
                    return
                end
            end

            # Int32: maximum → typemin (zigzag of -2147483648)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Int32,2,Int32,spec2d}}) do a
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (4, 16))
                    @check "identities=[-2147483648"
                    Base.donotdelete(maximum(tile; dims=2))
                    return
                end
            end
        end

        # argmax
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "iota"
                @check "reduce"
                @check "cmpf"
                @check "select"
                Base.donotdelete(argmax(tile; dims=2))
                return
            end
        end

        # argmin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "iota"
                @check "reduce"
                @check "cmpi"
                @check "select"
                Base.donotdelete(argmin(tile; dims=2))
                return
            end
        end
    end

    @testset "map" begin
        # map(abs, tile) should emit AbsFOp with correct shaped type
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "absf"
                Base.donotdelete(map(abs, tile))
                return
            end
        end

        # map(x -> x * x, tile) should emit MulFOp
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "mulf"
                Base.donotdelete(map(x -> x * x, tile))
                return
            end
        end

        # A result that uses no tile argument fills a tile of their shape.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "constant <f32: 2.000000e+00> : tile<16x4xf32>"
                Base.donotdelete(map(x -> 2f0, tile))
                return
            end
        end

        # mapreduce(abs, +, tile) should emit AbsFOp then ReduceOp
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "absf"
                @check "reduce"
                @check "addf"
                Base.donotdelete(mapreduce(abs, +, tile; dims=2, init=0.0f0))
                return
            end
        end

        # mapreduce(x -> x * x, +, tile) should emit MulFOp then ReduceOp
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (4, 16))
                @check "mulf"
                @check "reduce"
                @check "addf"
                Base.donotdelete(mapreduce(x -> x * x, +, tile; dims=2, init=0.0f0))
                return
            end
        end
    end

    @testset "select" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b, c
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(b, pid, (16,))
                mask = tile_a .> tile_b
                @check "select"
                result = ifelse.(mask, tile_a, tile_b)
                ct.store(c, pid, result)
                return
            end
        end
    end
end

@testset "invalid zero-volume intrinsic results" begin
    for f in (
        a -> (ct.load(a, ct.bid(1), (0,)); nothing),
        a -> ct.load(a, ct.bid(1), (0,)),
    )
        @test_throws "tile dimension 1 must be positive" code_tiled(
            f, Tuple{ct.TileArray{Float32,1,Int32,spec1d}})
    end
end

@testset "argument field without a Tile IR type" begin
    # the launch passes the field, so the kernel can't leave out its parameter
    @test_throws "Unsupported Julia type for Tile IR: Char" code_tiled(
        devnull, x -> nothing, Tuple{Tuple{Char, Int32}})
end

@testset "zero-volume tile boundaries" begin
    @test_throws "kernel return has no Tile IR representation" code_tiled(
        devnull, () -> Float32[], Tuple{})

    @test_throws "kernel argument 2 has no Tile IR representation" code_tiled(
        devnull, x -> nothing, Tuple{ct.Tile{Float32, Tuple{0}}})

    code_tiled(devnull, c -> begin
        Base.donotdelete(c ? Float32[] : Float32[])
        nothing
    end, Tuple{Bool})

    code_tiled(devnull, c -> begin
        empty, index = c ? (Float32[], ct.bid(1)) : (Float32[], ct.bid(1))
        Base.donotdelete(empty)
        Base.donotdelete(index)
        nothing
    end, Tuple{Bool})
end

#=========================================================================
 8.4 Conversions
=========================================================================#
@testset "Conversions" begin
    @testset "bitcast" begin
        # Int32 -> UInt32 (same Tile IR type I32): no bitcast op emitted
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, ct.TileArray{UInt32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check_not "bitcast"
                ct.store(b, pid, reinterpret.(UInt32, tile))
                return
            end
        end

        # Float32 -> Int32 (different Tile IR types): bitcast op emitted
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "bitcast"
                ct.store(b, pid, reinterpret.(Int32, tile))
                return
            end
        end

        # Int32 -> Float32 (different Tile IR types): bitcast op emitted
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "bitcast"
                ct.store(b, pid, reinterpret.(Float32, tile))
                return
            end
        end
    end

    @testset "reinterpret (whole-tile)" begin
        # Equal width, different Tile IR dtype (Float16 -> Int16): whole-tile
        # reinterpret is a plain bitcast — no pack/unpack, shape preserved.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float16,1,Int32,spec1d}, ct.TileArray{Int16,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "bitcast"
                @check_not "pack"
                ct.store(b, pid, reinterpret(Int16, tile))
                return
            end
        end

        if ct.bytecode_version() >= v"13.3"
            # Widen UInt8 -> UInt16 (1D): lowers to a single unpack, identity
            # reshapes folded away.
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{UInt8,1,Int32,spec1d}, ct.TileArray{UInt16,1,Int32,spec1d}}) do a, b
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    @check "unpack"
                    ct.store(b, pid, reinterpret(UInt16, tile))
                    return
                end
            end

            # Narrow UInt16 -> UInt8 (1D): lowers to a single pack.
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{UInt16,1,Int32,spec1d}, ct.TileArray{UInt8,1,Int32,spec1d}}) do a, b
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (8,))
                    @check "pack"
                    ct.store(b, pid, reinterpret(UInt8, tile))
                    return
                end
            end
        end

        # pack/unpack require v13.3 — older bytecode rejects with a clear error.
        # (`literal` since the `+` in the message is a regex metachar to FileCheck.)
        @test @filecheck throws=ct.CodegenErrors begin
            @check literal=true "v13.3+"
            code_tiled(Tuple{ct.TileArray{UInt8,1,Int32,spec1d}, ct.TileArray{UInt16,1,Int32,spec1d}};
                       bytecode_version=v"13.2") do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                ct.store(b, pid, reinterpret(UInt16, tile))
                return
            end
        end

        @test_throws "reinterpret does not support Bool" code_tiled(
            Tuple{ct.TileArray{UInt8,1,Int32,spec1d}}) do a
            Base.donotdelete(reinterpret(Bool, ct.load(a, 1, (16,))))
            return
        end
        @test_throws "reinterpret does not support Bool" code_tiled(
            Tuple{ct.TileArray{Bool,1,Int32,spec1d}}) do a
            Base.donotdelete(reinterpret(UInt8, ct.load(a, 1, (16,))))
            return
        end

        # Rank-1 scaled: one UInt8 (8 bits) can't fill a UInt16; caught by unpack.
        # (Explicit `bytecode_version`: the shape validation being tested must not
        # be masked by the pack/unpack version gate on older toolchains.)
        @test @filecheck throws=ct.CodegenErrors begin
            @check "do not evenly divide"
            code_tiled(Tuple{ct.TileArray{UInt8,1,Int32,spec1d}, ct.TileArray{UInt16,1,Int32,spec1d}};
                       bytecode_version=v"13.3") do a, b
                pid = ct.bid(1)
                Base.donotdelete(reinterpret(UInt16, ct.load(a, pid, (1,))))
                return
            end
        end

        # reshape-widen: leading dim must equal the ratio (2); 1 fails the final reshape.
        @test @filecheck throws=ct.CodegenErrors begin
            @check "same number of elements"
            code_tiled(Tuple{ct.TileArray{UInt8,2,Int32,spec2d}, ct.TileArray{UInt16,2,Int32,spec2d}};
                       bytecode_version=v"13.3") do a, b
                pid = ct.bid(1)
                Base.donotdelete(reinterpret(reshape, UInt16, ct.load(a, pid, (1, 4))))
                return
            end
        end
    end

    # TODO: itof - integer to float
    # TODO: int_to_ptr - integer to pointer
    # TODO: ptr_to_int - pointer to integer
    # TODO: ptr_to_ptr - pointer cast

    @testset "exti and trunci between signednesses" begin
        # Widening extends by the source's signedness, whatever the target's.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{UInt8,1,Int32,spec1d}, ct.TileArray{Int64,1,Int32,spec1d}}) do a, b
                tile = ct.load(a, 1, (16,))
                @check "exti {{.*}} unsigned : tile<16xi8> -> tile<16xi64>"
                ct.store(b, 1, Int64.(tile))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int8,1,Int32,spec1d}, ct.TileArray{UInt32,1,Int32,spec1d}}) do a, b
                tile = ct.load(a, 1, (16,))
                @check "exti {{.*}} signed : tile<16xi8> -> tile<16xi32>"
                ct.store(b, 1, tile .% UInt32)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int16,1,Int32,spec1d}, ct.TileArray{UInt8,1,Int32,spec1d}}) do a, b
                tile = ct.load(a, 1, (16,))
                @check "trunci {{.*}} : tile<16xi16> -> tile<16xi8>"
                ct.store(b, 1, tile .% UInt8)
                return
            end
        end

        # Equal widths share a signless Tile IR type, so nothing is emitted.
        @test @filecheck begin
            @check_label "entry"
            @check_not "exti"
            @check_not "trunci"
            @check_not "bitcast"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, ct.TileArray{UInt32,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, ct.load(a, 1, (16,)) .% UInt32)
                return
            end
        end
    end

    @testset "checked integer conversion" begin
        # A narrowing conversion asserts that the value lies within the target's
        # range before truncating.
        @test @filecheck begin
            @check_label "entry"
            @check "cmpi less_than_or_equal {{.*}} signed"
            @check "cmpi less_than_or_equal {{.*}} signed"
            @check "andi"
            @check "assert {{.*}}\"InexactError: Int8(::Int16)\""
            @check "trunci {{.*}} : tile<16xi16> -> tile<16xi8>"
            code_tiled(Tuple{ct.TileArray{Int16,1,Int32,spec1d}, ct.TileArray{Int8,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, Int8.(ct.load(a, 1, (16,))))
                return
            end
        end

        # An equal-width change of signedness only tests the sign.
        @test @filecheck begin
            @check_label "entry"
            @check "cmpi less_than_or_equal {{.*}} unsigned"
            @check_not "andi"
            @check "assert {{.*}}\"InexactError: Int32(::UInt32)\""
            @check_not "trunci"
            code_tiled(Tuple{ct.TileArray{UInt32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, ct.load(a, 1, (16,)))
                return
            end
        end

        # A lossless conversion and the wrapping `%` check nothing.
        @test @filecheck begin
            @check_label "entry"
            @check_not "assert"
            code_tiled(Tuple{ct.TileArray{Int16,1,Int32,spec1d}, ct.TileArray{Int64,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, Int64.(ct.load(a, 1, (16,))))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            @check_not "assert"
            code_tiled(Tuple{ct.TileArray{Int16,1,Int32,spec1d}, ct.TileArray{Int8,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, ct.load(a, 1, (16,)) .% Int8)
                return
            end
        end

        # The check stays when the conversion's result is unused.
        @test @filecheck begin
            @check_label "entry"
            @check "assert {{.*}}\"InexactError: Int32(::Int64)\""
            code_tiled(Tuple{Int64}) do x
                Int32(x)
                return
            end
        end
    end

    @testset "checked float to integer conversion" begin
        # The constructor requires an integer within range.
        @test @filecheck begin
            @check_label "entry"
            @check "cmpf"
            @check "cmpf"
            @check "floor"
            @check "cmpf"
            @check "assert {{.*}}\"InexactError: Int32(::Float32)\""
            @check "[[X:%[^ ]+]] = select"
            @check "ftoi [[X]]"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, Int32.(ct.load(a, 1, (16,))))
                return
            end
        end

        # `trunc` only requires a value within range.
        @test @filecheck begin
            @check_label "entry"
            @check_not "floor"
            @check "assert {{.*}}\"InexactError: trunc(Int32, ::Float32)\""
            @check "[[X:%[^ ]+]] = select"
            @check "ftoi [[X]]"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, trunc.(Int32, ct.load(a, 1, (16,))))
                return
            end
        end

        # `unsafe_trunc` checks nothing.
        @test @filecheck begin
            @check_label "entry"
            @check_not "assert"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                ct.store(b, 1, unsafe_trunc.(Int32, ct.load(a, 1, (16,))))
                return
            end
        end
    end

    @testset "ftof" begin
        # Float32 -> Float16
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float16,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                converted = convert(ct.Tile{Float16}, tile)
                ct.store(b, pid, converted)
                return
            end
        end

        # Float32 -> TFloat32
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                converted = convert(ct.Tile{ct.TFloat32}, tile)
                ct.store(b, pid, convert(ct.Tile{Float32}, converted))
                return
            end
        end

        # Float32 -> BFloat16
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                converted = convert(ct.Tile{ct.BFloat16}, tile)
                ct.store(b, pid, convert(ct.Tile{Float32}, converted))
                return
            end
        end

        # Broadcasting syntax: Float16.(tile)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float16,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                ct.store(b, pid, Float16.(tile))
                return
            end
        end

        # Broadcasting syntax: BFloat16.(tile)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                @check "ftof"
                ct.store(b, pid, Float32.(ct.BFloat16.(tile)))
                return
            end
        end

        # Broadcasting syntax: TFloat32.(tile)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                @check "ftof"
                ct.store(b, pid, Float32.(ct.TFloat32.(tile)))
                return
            end
        end

        # Directed rounding needs a disassembler that understands v13.4.
        for (mode, attr) in ((RoundToZero, "zero"),
                             (RoundDown, "negative_inf"),
                             (RoundUp, "positive_inf"))
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float64,1,Int32,spec1d},
                                 ct.TileArray{Float32,1,Int32,spec1d}};
                           bytecode_version=v"13.4") do a, b
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    @check "ftof"
                    @check "rounding<$attr>"
                    ct.store(b, pid, Float32.(tile, mode))
                    return
                end
            end
        end

        # Explicit nearest-even and nearest-away through map and scalar conversion.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float64,1,Int32,spec1d},
                             ct.TileArray{Float32,1,Int32,spec1d}, Float32};
                       bytecode_version=v"13.4") do a, b, x
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                mapped = map(y -> Float32(y, RoundNearest), tile)
                @check "rounding<nearest_away>"
                Base.donotdelete(ct.TFloat32(x, RoundNearestTiesAway))
                ct.store(b, pid, mapped)
                return
            end
        end

        # Same-type conversions are identities, including with an explicit mode.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, ct.bid(1), (16,))
                Base.donotdelete(Float32.(tile, RoundDown))
                @check_not "ftof"
                return
            end
        end

        let tt = Tuple{ct.TileArray{Float64,1,Int32,spec1d},
                       ct.TileArray{Float32,1,Int32,spec1d}},
            convert_with = mode -> (a, b) -> begin
                pid = ct.bid(1)
                ct.store(b, pid, Float32.(ct.load(a, pid, (16,)), mode))
                return
            end
            @test_throws "requires Tile IR bytecode v13.4" code_tiled(
                devnull, convert_with(RoundDown), tt; bytecode_version=v"13.3")
            @test_throws "NearestAway is not supported" code_tiled(
                devnull, convert_with(RoundNearestTiesAway), tt; bytecode_version=v"13.4")
            @test_throws "NearestTiesUp" code_tiled(
                devnull, convert_with(RoundNearestTiesUp), tt; bytecode_version=v"13.4")
        end

        @test_throws "only supported for float-to-float" code_tiled(
            Tuple{ct.TileArray{Int32,1,Int32,spec1d},
                  ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
            pid = ct.bid(1)
            ct.store(b, pid, Float32.(ct.load(a, pid, (16,)), RoundDown))
            return
        end
    end

    @testset "Type broadcasting" begin
        # convert.(Float16, tile) — Type arg via Ref{Type{Float16}}
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float16,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                ct.store(b, pid, convert.(Float16, tile))
                return
            end
        end

        # convert.(Float32, float16_tile) — upcast via Type arg
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float16,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftof"
                ct.store(b, pid, convert.(Float32, tile))
                return
            end
        end

        # unsafe_trunc.(Int32, float32_tile) — ftoi via Type arg
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "ftoi"
                ct.store(b, pid, unsafe_trunc.(Int32, tile))
                return
            end
        end

    end
end

#=========================================================================
 8.5 Control Flow
=========================================================================#
@testset "Control Flow" begin
    @testset "@assert with message" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                @check "cmpi"
                ct.@assert bid > Int32(0) "bid must be positive"
                @check "assert"
                @check "bid must be positive"
                tile = ct.load(a, bid, (16,))
                ct.store(a, bid, tile)
                return
            end
        end
    end

    @testset "conversion intrinsics on a tile" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check "ftoi {{.*}} -> tile<16xi32>"
                i32 = ct.Intrinsics.ftoi(tile, Int32, ct.Signedness.Signed)
                @check "trunci {{.*}} -> tile<16xi16>"
                i16 = ct.Intrinsics.trunci(i32, Int16)
                @check "exti {{.*}} -> tile<16xi64>"
                i64 = ct.Intrinsics.exti(i16, Int64, ct.Signedness.Signed)
                @check "itof {{.*}} -> tile<16xf64>"
                f64 = ct.Intrinsics.itof(i64, Float64, ct.Signedness.Signed)
                @check "ftof {{.*}} -> tile<16xf32>"
                ct.store(a, 1, ct.Intrinsics.ftof(f64, Float32))
                return
            end
        end
    end

    @testset "@assert on a tile" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check "[[COND:%.+]] = cmpf {{.*}} -> tile<16xi1>"
                @check "assert [[COND]], \"negative\""
                ct.@assert tile .>= 0.0f0 "negative"
                return
            end
        end
    end

    @testset "@assert without message" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                @check "cmpi"
                ct.@assert bid > Int32(0)
                @check "assert"
                # Auto-generated message from the expression
                @check "bid > Int32(0)"
                tile = ct.load(a, bid, (16,))
                ct.store(a, bid, tile)
                return
            end
        end
    end

    @testset "if with empty branch" begin
        # Empty if branches must emit YieldOp to satisfy MLIR block terminator requirements
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int,1,Int32,spec1d}, ct.TileArray{Int,1,Int32,spec1d}}) do counter, lock
                result = ct.atomic_cas(lock, 1, 0, 1)
                @check "if"
                if result == 0
                    ct.atomic_add(counter, 1, 1)
                else
                    # Empty else - must still emit YieldOp
                end
                return
            end
        end
    end

    @testset "if yielding a tuple" begin
        # Julia leaves a tuple that is used whole as one branch result; the
        # branch yields each element instead, also of a nested tuple.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, n
                tile = ct.load(a, ct.bid(1), (16,))
                @check "if {{.*}} -> (tile<16xf32>, tile<16xf32>, tile<i32>)"
                p = n > Int32(0) ? ((tile, tile .+ 1f0), n) : ((tile .* 2f0, tile), Int32(1))
                Base.donotdelete(p)
                return
            end
        end
    end

    @testset "loop carrying a tuple" begin
        # Julia keeps a loop-carried tuple whole when it starts from a tuple
        # argument; the loop carries each element instead, also of a nested
        # tuple.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Int32,
                             Tuple{Float32,Float32}}) do a, n, p
                # The loop's guard is removed: its elements are read once.
                @check_not "if {{.*}}tile<f32>"
                @check "for {{.*}} -> (tile<f32>, tile<f32>)"
                @check_not "yield"
                for i in Int32(1):n
                    p = (p[1] * 2f0, p[2] + 1f0)
                end
                tile = ct.load(a, ct.bid(1), (16,))
                ct.store(a, ct.bid(1), tile .* p[1] .+ p[2])
                return
            end
        end
        # A carry whose next value is another carry. IRStructurizer does not
        # make a `for` of such a loop, with or without tuples (the same happens
        # to `x, y = y, x + y`), so this only checks the per-element carries.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Int32,
                             Tuple{Float32,Float32}}) do a, n, p
                @check "iter_values({{.*}}) : tile<i32>, tile<f32>, tile<f32>"
                for i in Int32(1):n
                    p = (p[2], p[1] + p[2])
                end
                tile = ct.load(a, ct.bid(1), (16,))
                ct.store(a, ct.bid(1), tile .* p[1] .+ p[2])
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Float32,
                             Tuple{Tuple{Float32,Float32},Float32}}) do a, x, p
                @check "loop iter_values({{.*}}) : tile<f32>, tile<f32>, tile<f32> ->"
                while p[1][1] < x
                    p = ((p[1][1] + p[2], p[1][2]), p[2] + 1f0)
                end
                Base.donotdelete(p)
                return
            end
        end
    end

    @testset "for" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, b, n
                pid = ct.bid(1)
                acc = zeros(Float32, (16,))
                # The range's stop is clamped, but the loop isn't nested in the
                # check for an empty range: a `for` doesn't run when lb >= ub.
                @check "= if"
                @check_not "= if"
                @check "for %loopIdx in (%cst_1_i32"
                for k in Int32(1):n
                    tile = ct.load(a, (pid - Int32(1)) * n + k, (16,))
                    acc = acc + tile
                end
                ct.store(b, pid, acc)
                return
            end
        end
    end

    @testset "for in a branch that does more than guard it" begin
        # Work besides the loop in the guarded arm.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, b, n
                acc = zeros(Float32, (16,))
                @check "= if"
                @check "store_view_tko"
                @check "for"
                @check "} else {"
                if n >= Int32(1)
                    ct.store(b, 2, acc)
                    k = Int32(1)
                    while k <= n
                        acc = acc + ct.load(a, k, (16,))
                        k += Int32(1)
                    end
                end
                ct.store(b, 1, acc)
                return
            end
        end
        # An else-arm that yields something else than the loop's initial value.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, b, n
                acc = zeros(Float32, (16,))
                other = ct.load(a, 1, (16,))
                @check "= if"
                @check "for"
                @check "} else {"
                if n >= Int32(1)
                    k = Int32(1)
                    while k <= n
                        acc = acc + ct.load(a, k, (16,))
                        k += Int32(1)
                    end
                else
                    acc = other
                end
                ct.store(b, 1, acc)
                return
            end
        end
    end

    @testset "for whose index escapes" begin
        # Without the guard, `last` would be 1 for an empty range, not 0.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do b, n
                last = Int32(0)
                @check "= if"
                @check "for"
                @check "} else {"
                for k in Int32(1):n
                    last = k
                end
                ct.store(b, 1, fill(Float32(last), (16,)))
                return
            end
        end
    end

    @testset "for with step (StepRange)" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, b, n
                pid = ct.bid(1)
                acc = zeros(Float32, (16,))
                # The upper bound is `last + step`, so the emptiness check
                # (`last < start`) doesn't make the loop empty.
                @check "= if"
                @check "for"
                @check "} else {"
                for k in Int32(1):Int32(2):n
                    tile = ct.load(a, k, (16,))
                    acc = acc + tile
                end
                ct.store(b, pid, acc)
                return
            end
        end
    end

    @testset "for with decrement (StepRange)" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Int32}) do a, b, n
                pid = ct.bid(1)
                acc = zeros(Float32, (16,))
                # Decrementing StepRange compiles to a generic loop (not ForOp)
                @check "loop"
                for k in n:Int32(-1):Int32(1)
                    tile = ct.load(a, k, (16,))
                    acc = acc + tile
                end
                ct.store(b, pid, acc)
                return
            end
        end
    end

    @testset "loop" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do locks, data
                bid = ct.bid(1)
                @check "loop"
                # Spinloop - unbounded iteration
                while ct.atomic_cas(locks, bid, 0, 1;
                                   memory_order=ct.MemoryOrder.Acquire) == 1
                end
                tile = ct.load(data, bid, (16,))
                ct.store(data, bid, tile)
                ct.atomic_xchg(locks, bid, 0;
                              memory_order=ct.MemoryOrder.Release)
                return
            end
        end
    end

    @testset "return" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                @check "return"
                return
            end
        end
    end
end

#=========================================================================
 8.6 Memory
=========================================================================#
@testset "Memory" begin
    # TODO: join_tokens - join multiple memory tokens
    # TODO: load_ptr_tko - direct pointer load (vs view-based)
    # TODO: store_ptr_tko - direct pointer store (vs view-based)

    @testset "TileArray load/store" begin
        # 1D
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                @check "load_view_tko"
                tile = ct.load(a, pid, (16,))
                @check "store_view_tko"
                ct.store(b, pid, tile)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check "ftof"
            @check "store_view_tko"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                             ct.TileArray{Float16,1,Int32,spec1d}}) do a, b
                ct.store(b; index=1, tile=ct.load(a, 1, (16,)))
                return
            end
        end

        # 2D
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                @check "load_view_tko"
                tile = ct.load(a, (bidx, bidy), (32, 32))
                @check "store_view_tko"
                ct.store(b, (bidx, bidy), tile)
                return
            end
        end
    end

    @testset "make_token" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                # DCE removes unused make_token in empty kernels
                @check_not "make_token"
                return
            end
        end
    end
end

#=========================================================================
 8.7 Floating Point
=========================================================================#
@testset "Floating Point" begin
    @testset "unary float math" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "absf"
                Base.donotdelete(abs.(tile))
                @check "ceil"
                Base.donotdelete(ceil.(tile))
                @check "cos"
                Base.donotdelete(cos.(tile))
                @check "cosh"
                Base.donotdelete(cosh.(tile))
                @check "floor"
                Base.donotdelete(floor.(tile))
                @check "sin"
                Base.donotdelete(sin.(tile))
                @check "sinh"
                Base.donotdelete(sinh.(tile))
                @check "tan"
                Base.donotdelete(tan.(tile))
                @check "tanh"
                Base.donotdelete(tanh.(tile))
                @check "sqrt"
                Base.donotdelete(sqrt.(tile))
                @check "rsqrt"
                Base.donotdelete(ct.rsqrt.(tile))
                @check "exp"
                Base.donotdelete(exp.(tile))
                @check "exp2"
                Base.donotdelete(exp2.(tile))
                @check "log"
                Base.donotdelete(log.(tile))
                @check "log2"
                Base.donotdelete(log2.(tile))
                @check "cmpf"
                Base.donotdelete(isnan.(tile))
                return
            end
        end
    end

    @testset "rounding to an integral value" begin
        # Tile IR has `floor` and `ceil`; `trunc` and `round` choose between them.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, ct.bid(1), (16,))
                @check "[[X:%.+]], {{.*}} = load_view_tko"
                @check "[[F:%.+]] = floor [[X]]"
                @check "assert"
                @check "[[FI:%[^ ]+]] = select {{.*}}, [[F]], "
                @check "ftoi [[FI]]"
                Base.donotdelete(floor.(Int32, tile))
                @check "[[C:%.+]] = ceil [[X]]"
                @check "assert"
                @check "[[CI:%[^ ]+]] = select {{.*}}, [[C]], "
                @check "ftoi [[CI]]"
                Base.donotdelete(ceil.(Int32, tile))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, ct.bid(1), (16,))
                @check "[[X:%.+]], {{.*}} = load_view_tko"
                @check "[[NEG:%.+]] = cmpf less_than {{.*}}[[X]]"
                @check "[[C:%.+]] = ceil [[X]]"
                @check "[[F:%.+]] = floor [[X]]"
                @check "select [[NEG]], [[C]], [[F]]"
                Base.donotdelete(trunc.(tile))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, ct.bid(1), (16,))
                @check "[[X:%.+]], {{.*}} = load_view_tko"
                @check "[[LO:%.+]] = floor [[X]]"
                @check "[[HI:%.+]] = ceil [[X]]"
                @check "subf [[X]], [[LO]]"
                @check "subf [[HI]], [[X]]"
                @check "select"
                Base.donotdelete(round.(tile))
                return
            end
        end
    end

    @testset "tanh rounding_mode honoured under @fpmode" begin
        # On v13.2+ the active @fpmode rounding_mode is forwarded to TanHOp.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}};
                       bytecode_version=v"13.2") do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                ct.@fpmode rounding_mode=ct.Rounding.Approx begin
                    @check "tanh"
                    @check "rounding<approx>"
                    Base.donotdelete(tanh.(tile))
                end
                return
            end
        end
    end

    @testset "fma" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b, c, d
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(b, pid, (16,))
                tile_c = ct.load(c, pid, (16,))
                @check "fma"
                result = fma.(tile_a, tile_b, tile_c)
                ct.store(d, pid, result)
                return
            end
        end
    end

    @testset "multi-arg map" begin
        # Binary map → addf
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(a, pid, (16,))
                @check "addf"
                result = map(+, tile_a, tile_b)
                ct.store(a, pid, result)
                return
            end
        end

        # Broadcasting via .+ → broadcast + addf
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                pid = ct.bid(1)
                row = ct.load(a, pid, (1, 16))
                col = ct.load(a, pid, (32, 1))
                @check "broadcast"
                @check "addf"
                result = row .+ col
                Base.donotdelete(result)
                return
            end
        end

        # Ternary map → fma
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(a, pid, (16,))
                tc = ct.load(a, pid, (16,))
                @check "fma"
                result = map(fma, ta, tb, tc)
                ct.store(a, pid, result)
                return
            end
        end

        # map(max, ...) → maxf
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(a, pid, (16,))
                @check "maxf"
                result = map(max, ta, tb)
                ct.store(a, pid, result)
                return
            end
        end
    end

    @testset "nested broadcast" begin
        # Reusing the product must keep the multiply separate.
        @test @filecheck begin
            @check_label "entry"
            @check "mulf"
            @check_not "fma"
            @check "addf"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                product = tile .* tile
                ct.store(a, 1, product .+ product)
                return
            end
        end

        # a .+ b .* c → fma (fused by fma_fusion_pass!)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(a, pid, (16,))
                tc = ct.load(a, pid, (16,))
                @check "fma"
                result = ta .+ tb .* tc
                ct.store(a, pid, result)
                return
            end
        end

        # a .- b .* c → fma(negf(b), c, a)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(a, pid, (16,))
                tc = ct.load(a, pid, (16,))
                @check "negf"
                @check "fma"
                result = ta .- tb .* tc
                ct.store(a, pid, result)
                return
            end
        end

        # Literals inside the broadcast function stay 0-D: `2 - 3v` fuses into
        # fma(negf(3), v, 2), whose scalar operands are broadcast to the
        # product's shape.
        @test @filecheck begin
            @check_label "entry"
            @check "constant <f32: -3.000000e+00> : tile<f32>"
            @check "constant <f32: 2.000000e+00> : tile<f32>"
            @check "broadcast {{.*}} -> tile<16xf32>"
            @check "broadcast {{.*}} -> tile<16xf32>"
            @check "fma {{.*}} : tile<16xf32>"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, (v -> 2 - 3v).(tile))
                return
            end
        end
    end

    @testset "scalar operands in broadcast functions" begin
        # The scalar is broadcast to the tile's shape, and the result keeps the
        # tile's dimension order.
        @test @filecheck begin
            @check_label "entry"
            @check "mulf {{.*}} : tile<4x64xf32>"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tile = ct.load(a, (1, 1), (64, 4))
                ct.store(a, (1, 1), (x -> 2x).(tile))
                return
            end
        end
    end

    @testset "branches in broadcast functions" begin
        # A branch on a per-element condition executes both arms and selects.
        @test @filecheck begin
            @check_label "entry"
            @check_not "if"
            @check "sqrt"
            @check "select"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                f(x) = isinf(x) ? Inf32 : sqrt(x * x + 1f0)
                ct.store(a, 1, f.(tile))
                return
            end
        end

        # A throw in such a branch asserts that no element takes it.
        @test @filecheck begin
            @check_label "entry"
            @check_not "if"
            @check "assert {{.*}}, \"DomainError"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                g(x) = x < 0f0 ? throw(DomainError(x)) : sqrt(x)
                ct.store(a, 1, g.(tile))
                return
            end
        end

        # A division in an arm also runs for lanes it is undefined for, so it
        # divides by 1 for those.
        @test @filecheck begin
            @check_label "entry"
            @check_not "if"
            @check "[[DIVISOR:%.+]] = select"
            @check "divi {{.*}}, [[DIVISOR]] signed"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                d(x) = x != Int32(0) ? Int32(100) ÷ x : Int32(0)
                ct.store(a, 1, d.(tile))
                return
            end
        end

        # So does one in the arm that continues past a throw, also in control
        # flow that arm keeps: a failed assertion may let the lanes that took
        # the throw run on.
        @test @filecheck begin
            @check_label "entry"
            @check_not "if"
            @check "[[DIVISOR:%.+]] = select"
            @check "divi {{.*}}, [[DIVISOR]] signed"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                d(x) = x != Int32(0) ? Int32(100) ÷ x : throw(DivideError())
                ct.store(a, 1, d.(tile))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            @check "if"
            @check "[[DIVISOR:%.+]] = select"
            @check "divi {{.*}}, [[DIVISOR]] signed"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, Bool}) do a, c
                tile = ct.load(a, 1, (16,))
                d(x) = x == Int32(0) ? throw(DivideError()) : c ? Int32(100) ÷ x : x
                ct.store(a, 1, d.(tile))
                return
            end
        end

        # A `@boundscheck` in an arm is folded before flattening.
        @test @filecheck begin
            @check_label "entry"
            @check_not "if"
            @check "select"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @inline function checked(x)
                    @boundscheck x > 100f0 && throw(ArgumentError("out of range"))
                    2f0 * x
                end
                f(x) = x > 0f0 ? checked(x) : 0f0
                ct.store(a, 1, f.(tile))
                return
            end
        end

        # A branch that yields a tuple used whole selects each element, or
        # keeps the branch on a uniform condition.
        @test @filecheck begin
            @check_label "entry"
            @check_not "= if"
            @check "select"
            @check "select"
            @check "addf"
            @check_not "= if"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                             Tuple{Float32,Int32}, Tuple{Float32,Int32}}) do a, l, r
                tile = ct.load(a, 1, (16,))
                function s(x)
                    p = x > 0f0 ? l : r
                    Base.donotdelete(p)
                    p[1] + 1f0
                end
                ct.store(a, 1, s.(tile))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            @check "if {{.*}} -> (tile<16xf32>, tile<f32>"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, c
                tile = ct.load(a, 1, (16,))
                function u(x)
                    p = c > 0f0 ? (x, 1f0) : (-x, -1f0)
                    Base.donotdelete(p)
                    p[1] * p[2]
                end
                ct.store(a, 1, u.(tile))
                return
            end
        end

        # A branch that cannot be flattened is reported, not passed to tileiras.
        @test_throws "Cannot branch on a per-element condition" code_tiled(
                Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            tile = ct.load(a, 1, (16,))
            h(x) = (for i in 1:4; x > Float32(i) || return Float32(i); end; 0f0)
            ct.store(a, 1, h.(tile))
            return
        end
        # Neither is a load, which lanes not taking the arm may not be allowed
        # to perform.
        @test_throws "Cannot branch on a per-element condition" code_tiled(
                Tuple{ct.TileArray{Int32,1,Int32,spec1d},
                      ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
            tile = ct.load(a, 1, (16,))
            l(x) = x > Int32(0) ? sum(ct.load(b, 1, (16,); check_bounds=false)) : Int32(0)
            ct.store(a, 1, l.(tile))
            return
        end
    end

    @testset "loops in broadcast functions" begin
        # A carry that takes the element's value is a tile throughout the loop,
        # its scalar initial value filled to the tile's shape.
        @test @filecheck begin
            @check_label "entry"
            @check "for {{.*}} iter_values({{.*}}) -> (tile<16xi32>)"
            @check "addi {{.*}} : tile<16xi32>"
            @check "continue {{.*}} : tile<16xi32>"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, map(v -> (s = Int32(0); for i in Int32(1):Int32(3); s += v; end; s), tile))
                return
            end
        end

        # A per-element throw becomes an assertion, and the loop after it runs
        # for the whole tile (#403).
        guarded(x, n) = begin
            x == Int32(0) && throw(DivideError())
            s = Int32(0)
            for i in Int32(1):n
                s += Int32(100) ÷ x
            end
            s
        end
        @test @filecheck begin
            @check_label "entry"
            @check "assert {{.*}}, \"DivideError"
            @check "for {{.*}} iter_values({{.*}}) -> (tile<16xi32>)"
            @check "continue {{.*}} : tile<16xi32>"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}, Int32}) do a, n
                ct.store(a, 1, guarded.(ct.load(a, 1, (16,)), Ref(n)))
                return
            end
        end

        # Broadcasting makes a tile of a scalar argument, and so of the trip
        # count it determines (#403).
        guarded_while(x, n) = begin
            x == Int32(0) && throw(DivideError())
            s = Int32(0); i = Int32(0)
            while i < n
                s += x; i += Int32(1)
            end
            s
        end
        @test_throws ["Cannot loop over per-element bounds", "pass `Ref(n)`"] code_tiled(
                Tuple{ct.TileArray{Int32,1,Int32,spec1d}, Int32}) do a, n
            ct.store(a, 1, guarded_while.(ct.load(a, 1, (16,)), n))
            return
        end

        # A loop whose trip count depends on the element's value is reported,
        # not passed to tileiras.
        @test_throws "Cannot loop on a per-element condition" code_tiled(
                Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
            tile = ct.load(a, 1, (16,))
            ct.store(a, 1, map(v -> (s = v; while s * s < Int32(20); s += Int32(1); end; s), tile))
            return
        end
        @test_throws "Cannot loop over per-element bounds" code_tiled(
                Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
            pid = ct.bid(1)
            tile = ct.load(a, 1, (16,))
            ct.store(a, 1, map(v -> (s = v; while s < Int32(20); s += pid; end; s), tile))
            return
        end
    end

    @testset "log1p and expm1 divide approximately" begin
        # Their quotients only correct larger terms; IEEE division would check
        # its range and call a slow path for every element.
        @test @filecheck begin
            @check_label "entry"
            @check "divf {{.*}} rounding<approx>"
            @check "divf {{.*}} rounding<approx>"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, log1p.(tile))
                return
            end
        end
        @test @filecheck begin
            @check_label "entry"
            @check "divf {{.*}} rounding<approx>"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, expm1.(tile))
                return
            end
        end
    end

    @testset "scalar literal promotion" begin
        @test @filecheck begin
            @check_label "entry"
            @check "addf {{.*}} : tile<16xf16>"
            code_tiled(Tuple{ct.TileArray{Float16,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, tile .+ 2.5)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check "addi {{.*}} : tile<16xi32>"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, tile .+ 1)
                return
            end
        end

        # A sub-expression over scalars only is evaluated once in its own type,
        # then converted to the tile's like a scalar argument.
        @test @filecheck begin
            @check_label "entry"
            @check "mulf {{.*}} : tile<f32>"
            @check "ftof {{.*}} : tile<f32> -> tile<f16>"
            @check "addf {{.*}} : tile<16xf16>"
            code_tiled(Tuple{ct.TileArray{Float16,1,Int32,spec1d}, Float32, Float32}) do a, x, y
                tile = ct.load(a, 1, (16,))
                ct.store(a, 1, tile .+ x .* y)
                return
            end
        end

        # Operands that Julia does not promote together keep their own type.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{UInt8,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check "shli {{.*}} : tile<16xi64>"
                Base.donotdelete(1 .<< tile)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float16,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check "ori {{.*}} : tile<16xi64>"
                Base.donotdelete(copysign.(0.1, tile))
                @check "xori {{.*}} : tile<16xi64>"
                Base.donotdelete(flipsign.(0.1, tile))
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int8,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check "exti {{.*}} : tile<16xi8> -> tile<16xi64>"
                Base.donotdelete(oftype.(1, tile))
                return
            end
        end

        # `oftype` converts its second operand to the tile's type anyway, so a
        # scalar there is narrowed as usual rather than truncated in the kernel.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int8,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check_not "trunci"
                Base.donotdelete(oftype.(tile, 1))
                @check "return"
                return
            end
        end
    end

    @testset "remf" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b, c
                pid = ct.bid(1)
                tile_a = ct.load(a, pid, (16,))
                tile_b = ct.load(b, pid, (16,))
                @check "remf"
                result = rem.(tile_a, tile_b)
                ct.store(c, pid, result)
                return
            end
        end
    end

    @testset "binary float math" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(b, pid, (16,))
                @check "addf"
                Base.donotdelete(ta + tb)
                @check "subf"
                Base.donotdelete(ta - tb)
                @check "mulf"
                Base.donotdelete(ta .* tb)
                @check "divf"
                Base.donotdelete(ta ./ tb)
                return
            end
        end
    end

    @testset "float floordiv" begin
        # `fld(x, y)` on floats lowers to floor(divf).
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(b, pid, (16,))
                @check "divf"
                @check "floor"
                Base.donotdelete(fld.(ta, tb))
                return
            end
        end
    end

    @testset "scalar broadcast" begin
        # Distinct constants per line so CSE doesn't fold them. Constant
        # scalars broadcast as shaped splat ConstantOps, not BroadcastOps.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "constant <f32: 1.000000e+00> : tile<16xf32>"
                @check "addf"
                Base.donotdelete(tile .+ 1.0f0)
                @check "constant <f32: 1.500000e+00> : tile<16xf32>"
                @check "subf"
                Base.donotdelete(1.5f0 .- tile)
                @check "constant <f32: 2.000000e+00> : tile<16xf32>"
                @check "mulf"
                Base.donotdelete(tile .* 2.0f0)
                @check "constant <f32: 3.000000e+00> : tile<16xf32>"
                @check "divf"
                Base.donotdelete(tile ./ 3.0f0)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check "constant <f32: 0.000000e+00> : tile<4xf32>"
            @check "constant <f32: 1.000000e+00> : tile<4xf32>"
            @check "addf {{.*}} : tile<4xf32>"
            code_tiled(Tuple{}) do
                Base.donotdelete(zeros(Float32, (4,)) + ones(Float32, (4,)))
                return
            end
        end
    end

    @testset "atan2" begin
        # atan2 is available from Tile IR v13.2.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                             ct.TileArray{Float32,1,Int32,spec1d}};
                       bytecode_version=v"13.2") do y, x
                pid = ct.bid(1)
                ty = ct.load(y, pid, (16,))
                tx = ct.load(x, pid, (16,))
                @check "atan2"
                Base.donotdelete(atan.(ty, tx))
                return
            end
        end

        # Older toolchains must reject the op cleanly.
        @test_throws "v13.2" code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                                              ct.TileArray{Float32,1,Int32,spec1d}};
                                        sm_arch=v"10.0", bytecode_version=v"13.1") do y, x
            pid = ct.bid(1)
            ty = ct.load(y, pid, (16,))
            tx = ct.load(x, pid, (16,))
            Base.donotdelete(atan.(ty, tx))
            return
        end
    end

    @testset "power operations" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "pow"
                Base.donotdelete(tile .^ tile)
                return
            end
        end

        # scalar exponent (pow(x, 2) is strength-reduced to mulf(x, x))
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "mulf"
                @check_not "pow"
                Base.donotdelete(tile .^ 2.0f0)
                return
            end
        end

        # pow2 strength reduction works for Float64 too
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float64,1,Int32,spec1d}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "mulf"
                @check_not "pow"
                Base.donotdelete(tile .^ 2.0)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                             ct.TileArray{Int32,1,Int32,spec1d}}) do a, e
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                exponent = ct.load(e, pid, (16,))
                @check "itof"
                @check "pow"
                @check_not "fpowi"
                @check "andi"
                @check "select"
                Base.donotdelete(tile .^ exponent)
                return
            end
        end

        if ct.bytecode_version() >= v"13.4"
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                                 ct.TileArray{Int32,1,Int32,spec1d}}) do a, e
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    exponent = ct.load(e, pid, (16,))
                    @check "fpowi"
                    Base.donotdelete(ct.Intrinsics.powi(tile, exponent))
                    return
                end
            end
        end

        @test_throws "cuda_tile.fpowi requires Tile IR v13.4+" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}};
            bytecode_version=v"13.3") do a, e
            pid = ct.bid(1)
            tile = ct.load(a, pid, (16,))
            exponent = ct.load(e, pid, (16,))
            Base.donotdelete(ct.Intrinsics.powi(tile, exponent))
            return
        end

        if ct.bytecode_version() >= v"13.4"
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                                 ct.TileArray{UInt16,1,Int32,spec1d}}) do a, e
                    pid = ct.bid(1)
                    tile = ct.load(a, pid, (16,))
                    exponent = ct.load(e, pid, (16,))
                    @check "exti"
                    @check "fpowi"
                    Base.donotdelete(ct.Intrinsics.powi(tile, exponent))
                    return
                end
            end
        end

        for T in (Int64, UInt32, UInt64)
            @test_throws "does not support $T exponents" code_tiled(
                Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{T,1,Int32,spec1d}}) do a, e
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                exponent = ct.load(e, pid, (16,))
                Base.donotdelete(ct.Intrinsics.powi(tile, exponent))
                return
            end
        end
    end

    @testset "scalar math functions" begin
        # Test scalar math functions via overlays (sin, exp, sqrt, etc. on scalars)
        # Note: We pass scalar args to avoid constant folding at compile time
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, b, x
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "sin"
                scale = sin(x)
                @check "broadcast"
                @check "mulf"
                result = tile .* scale
                ct.store(b, pid, result)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, b, x
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "exp"
                scale = exp(x)
                @check "broadcast"
                result = tile .* scale
                ct.store(b, pid, result)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, b, x
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "sqrt"
                scale = sqrt(x)
                @check "broadcast"
                result = tile .* scale
                ct.store(b, pid, result)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, b, x
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "rsqrt"
                scale = ct.rsqrt(x)
                @check "broadcast"
                result = tile .* scale
                ct.store(b, pid, result)
                return
            end
        end
    end

    # TFloat32 is a restricted float: a tensor-core operand format the
    # elementwise float ops do not accept. The direct tile operators used to
    # emit `addf`/`subf`/`negf`/`mulf`/`divf` on it anyway, which failed the
    # tileiras verifier; they now reject it up front.
    @testset "restricted float arithmetic" begin
        spec_tf32 = ct.ArraySpec{1}(16, true)
        AT = ct.TileArray{ct.TFloat32,1,Int32,spec_tf32}

        @test_throws "restricted float" code_tiled(devnull,
            (a, b, c) -> begin
                pid = ct.bid(1)
                ct.store(c, pid, ct.load(a, pid, (16,)) + ct.load(b, pid, (16,)))
                return
            end, Tuple{AT, AT, AT})

        @test_throws "restricted float" code_tiled(devnull,
            (a, b, c) -> begin
                pid = ct.bid(1)
                ct.store(c, pid, ct.load(a, pid, (16,)) - ct.load(b, pid, (16,)))
                return
            end, Tuple{AT, AT, AT})

        @test_throws "restricted float" code_tiled(devnull,
            (a, b) -> begin
                pid = ct.bid(1)
                ct.store(b, pid, -ct.load(a, pid, (16,)))
                return
            end, Tuple{AT, AT})

        # tile × scalar and tile / scalar take the mixed-arithmetic path
        @test_throws "restricted float" code_tiled(devnull,
            (a, b) -> begin
                pid = ct.bid(1)
                ct.store(b, pid, ct.load(a, pid, (16,)) * 2.0f0)
                return
            end, Tuple{AT, AT})

        @test_throws "restricted float" code_tiled(devnull,
            (a, b) -> begin
                pid = ct.bid(1)
                ct.store(b, pid, ct.load(a, pid, (16,)) / 2.0f0)
                return
            end, Tuple{AT, AT})

        # The broadcast path is gated before scalar dispatch, so it reports the
        # same error as the direct operators (it used to fall through to Base's
        # `no_op_err`, TFloat32 having no scalar `+` to begin with).
        @test_throws "restricted float" code_tiled(devnull,
            (a, b, c) -> begin
                pid = ct.bid(1)
                ct.store(c, pid, ct.load(a, pid, (16,)) .+ ct.load(b, pid, (16,)))
                return
            end, Tuple{AT, AT, AT})
    end
end

#=========================================================================
 8.8 Integer
=========================================================================#
@testset "Integer" begin
    spec_i32 = ct.ArraySpec{1}(16, true)

    @testset "unary" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec_i32}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "absi"
                Base.donotdelete(abs.(tile))
                @check "addi"
                Base.donotdelete(tile + tile)
                return
            end
        end
    end

    @testset "binary" begin
        spec_u32 = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{UInt32,1,Int32,spec_u32},
                             ct.TileArray{UInt32,1,Int32,spec_u32}}) do a, b
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(b, pid, (16,))
                @check "mulhii"
                Base.donotdelete(ct.mul_hi.(ta, tb))
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec_i32}, ct.TileArray{Int32,1,Int32,spec_i32}}) do a, b
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(b, pid, (16,))
                @check "maxi"
                Base.donotdelete(max.(ta, tb))
                @check "mini"
                Base.donotdelete(min.(ta, tb))
                return
            end
        end
    end

    # mulhii is unsigned-only; signed mul_hi must surface as a clean error
    # rather than silently emitting an unsigned multiply.
    @testset "mul_hi rejects signed integers" begin
        @test_throws "signed" code_tiled(
                Tuple{ct.TileArray{Int32,1,Int32,spec_i32}, ct.TileArray{Int32,1,Int32,spec_i32}}) do a, b
            pid = ct.bid(1)
            ta = ct.load(a, pid, (16,))
            tb = ct.load(b, pid, (16,))
            Base.donotdelete(ct.mul_hi.(ta, tb))
            return
        end
    end

    # TODO: divi, remi tests need tile-level operations to avoid DCE
    # The scalar intrinsics work but their results get eliminated if unused.
end

#=========================================================================
 8.9 Bitwise
=========================================================================#
@testset "Bitwise" begin
    spec_i32 = ct.ArraySpec{1}(16, true)

    @testset "andi, ori, xori" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec_i32}, ct.TileArray{Int32,1,Int32,spec_i32}}) do a, b
                pid = ct.bid(1)
                ta = ct.load(a, pid, (16,))
                tb = ct.load(b, pid, (16,))
                @check "andi"
                Base.donotdelete(map(&, ta, tb))
                @check "ori"
                Base.donotdelete(map(|, ta, tb))
                @check "xori"
                Base.donotdelete(map(xor, ta, tb))
                return
            end
        end
    end

    @testset "shli, shri" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec_i32}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "shli"
                Base.donotdelete(map(x -> x << Int32(4), tile))
                @check "shri"
                Base.donotdelete(map(x -> x >> Int32(8), tile))
                return
            end
        end
    end
    @testset "shifts by a constant count" begin
        # A count of another type than the shifted value, or a negative one,
        # still lowers to the one instruction.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec_i32}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check_not "{{cmpi|select|mini|shri}}"
                @check "shli"
                Base.donotdelete(map(x -> x << 4, tile))
                @check_not "{{cmpi|select|mini|sh[lr]i}}"
                @check "shri"
                Base.donotdelete(map(x -> x >> 0x08, tile))
                @check_not "{{cmpi|select|mini|sh[lr]i}}"
                @check "shri"
                Base.donotdelete(map(x -> x << -4, tile))
                @check_not "{{cmpi|select|mini|sh[lr]i}}"
                @check "return"
                return
            end
        end
    end
    @testset "bitwise NOT (~)" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec_i32}}) do a
                pid = ct.bid(1)
                tile = ct.load(a, pid, (16,))
                @check "xori"
                Base.donotdelete(map(~, tile))
                return
            end
        end
    end
end

#=========================================================================
 8.10 Atomics
=========================================================================#
@testset "Atomics" begin
    @testset "atomic_cas_tko" begin
        spec = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do locks
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_cas_tko"
                old = ct.atomic_cas(locks, bid, Int32(0), Int32(1);
                                    memory_order=ct.MemoryOrder.Acquire)
                return
            end
        end
    end

    @testset "atomic_rmw_tko" begin
        spec = ct.ArraySpec{1}(16, true)
        # xchg
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do locks
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_xchg(locks, bid, Int32(0);
                              memory_order=ct.MemoryOrder.Release)
                return
            end
        end

        # add
        spec_f32 = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec_f32}}) do counters
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_add(counters, bid, 1.0f0)
                return
            end
        end

        # max
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_max(arr, bid, Int32(0))
                return
            end
        end

        # min
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_min(arr, bid, Int32(0))
                return
            end
        end

        # or
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_or(arr, bid, Int32(1))
                return
            end
        end

        # and
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_and(arr, bid, Int32(-1))
                return
            end
        end

        # xor
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                bid = ct.bid(1)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_xor(arr, bid, Int32(1))
                return
            end
        end
    end

    @testset "tile-indexed atomic_cas_tko" begin
        spec = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                @check "iota"
                indices = ct.arange(16; dtype=Int)
                @check "offset"
                @check "atomic_cas_tko"
                ct.atomic_cas(arr, indices, Int32(0), Int32(1))
                return
            end
        end
    end

    @testset "tile-indexed 3D atomic_add" begin
        spec3d = ct.ArraySpec{3}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,3,Int32,spec3d}}) do arr
                @check "iota"
                i = ct.arange(4; dtype=Int)
                j = ct.arange(4; dtype=Int)
                k = ct.arange(4; dtype=Int)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_add(arr, (i, j, k), Int32(1))
                return
            end
        end
    end

    @testset "tile-indexed atomic_rmw_tko" begin
        spec = ct.ArraySpec{1}(16, true)
        # xchg
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                @check "iota"
                indices = ct.arange(16; dtype=Int)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_xchg(arr, indices, Int32(42))
                return
            end
        end

        # add (integer)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                @check "iota"
                indices = ct.arange(16; dtype=Int)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_add(arr, indices, Int32(1))
                return
            end
        end

        # add (float)
        spec_f32 = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec_f32}}) do arr
                @check "iota"
                indices = ct.arange(16; dtype=Int)
                @check "offset"
                @check "atomic_rmw_tko"
                ct.atomic_add(arr, indices, 1.5f0)
                return
            end
        end

        spec_bf16 = ct.ArraySpec{1}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(
                    Tuple{ct.TileArray{ct.BFloat16,1,Int32,spec_bf16}};
                    sm_arch=v"9.0",
                    bytecode_version=v"13.3") do arr
                indices = ct.arange(16; dtype=Int)
                @check "atomic_rmw_tko{{.*}}addf"
                ct.atomic_add(arr, indices, ct.BFloat16(1))
                return
            end
        end
        @test_throws "requires Hopper (sm_90) or newer, got sm_80" code_tiled(
                Tuple{ct.TileArray{ct.BFloat16,1,Int32,spec_bf16}};
                sm_arch=v"8.0",
                bytecode_version=v"13.3") do arr
            indices = ct.arange(16; dtype=Int)
            ct.atomic_add(arr, indices, ct.BFloat16(1))
            return
        end
        @test_throws "BFloat16 requires Tile IR bytecode ≥ 13.3" code_tiled(
                Tuple{ct.TileArray{ct.BFloat16,1,Int32,spec_bf16}};
                sm_arch=v"10.0",
                bytecode_version=v"13.2") do arr
            indices = ct.arange(16; dtype=Int)
            ct.atomic_add(arr, indices, ct.BFloat16(1))
            return
        end
    end

    @testset "masked atomics" begin
        spec = ct.ArraySpec{1}(16, true)

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                indices = ct.arange(16; dtype=Int32)
                user_mask = indices .<= ct.Tile(Int32(8))
                @check "[[BOUNDS:%[^ ]+]] = andi"
                @check "[[MASK:%[^ ]+]] = andi [[BOUNDS]],"
                @check "atomic_rmw_tko{{.*}}, [[MASK]] token="
                ct.atomic_add(arr, indices, 1; mask=user_mask)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                indices = ct.arange(16; dtype=Int32)
                @check "[[MASK:%[^ ]+]] = cmpi less_than"
                user_mask = indices .<= ct.Tile(Int32(8))
                @check_not "less_than_or_equal"
                @check "atomic_rmw_tko{{.*}}, [[MASK]] token="
                ct.atomic_add(arr, indices, Int32(1);
                              mask=user_mask, check_bounds=false)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check_not "tile<16xi1>"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                indices = ct.arange(16; dtype=Int32)
                @check "atomic_rmw_tko"
                ct.atomic_add(arr, indices, Int32(1); check_bounds=false)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                indices = ct.arange(16; dtype=Int32)
                user_mask = indices .<= ct.Tile(Int32(8))
                @check "[[BOUNDS:%[^ ]+]] = andi"
                @check "[[MASK:%[^ ]+]] = andi [[BOUNDS]],"
                @check "atomic_cas_tko{{.*}}, [[MASK]] token="
                ct.atomic_cas(arr, indices, 0, 1; mask=user_mask)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
                @check "[[MASK:%[^ ]+]] = constant <i1: false>"
                @check "atomic_rmw_tko{{.*}}, [[MASK]] token="
                ct.atomic_add(arr, 1, Int32(1); mask=false)
                return
            end
        end
    end

    if ct.bytecode_version() >= v"13.3"
    @testset "atomic_red_view_tko" begin
        spec2d = ct.ArraySpec{2}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tiles = ct.eachtile(a, (16, 16))
                val = ct.broadcast_to(ct.Tile(1.0f0), (16, 16))
                @check "make_partition_view"
                @check "atomic_red_view_tko relaxed device{{.*}}addf"
                ct.atomic_store_add(tiles, (1, 1), val)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                val = ct.broadcast_to(ct.Tile(Int32(1)), (16,))
                @check "atomic_red_view_tko relaxed device{{.*}}, add,"
                ct.atomic_store_add(a, bid, val)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tiles = ct.eachtile(a, (16,); step=(8,))
                val = ct.broadcast_to(ct.Tile(1.0f0), (16,))
                @check "make_strided_view"
                @check "atomic_red_view_tko relaxed device{{.*}}addf"
                ct.atomic_store_add(tiles, 1, val)
                return
            end
        end

        # Atomic views ignore TiledView padding.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tiles = ct.eachtile(a, (16,); padding_mode=ct.PaddingMode.Zero)
                val = ct.broadcast_to(ct.Tile(1.0f0), (16,))
                @check "make_partition_view"
                @check "atomic_red_view_tko relaxed device{{.*}}addf"
                ct.atomic_store_add(tiles, 1, val)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tiles = ct.eachtile(
                    a, (16,); step=(8,), padding_mode=ct.PaddingMode.Zero)
                val = ct.broadcast_to(ct.Tile(1.0f0), (16,))
                @check "make_strided_view"
                @check "atomic_red_view_tko relaxed device{{.*}}addf"
                ct.atomic_store_add(tiles, 1, val)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{UInt32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                val = ct.broadcast_to(ct.Tile(UInt32(1)), (16,))
                @check "atomic_red_view_tko relaxed device{{.*}}umax"
                ct.atomic_store_max(a, bid, val)
                return
            end
        end

        spec_bf16 = ct.ArraySpec{1}(16, true)
        @test_throws "requires Hopper (sm_90) or newer, got sm_80" code_tiled(
                Tuple{ct.TileArray{ct.BFloat16,1,Int32,spec_bf16}};
                sm_arch=v"8.0",
                bytecode_version=v"13.3") do a
            val = ct.broadcast_to(ct.Tile(ct.BFloat16(1)), (16,))
            ct.atomic_store_add(a, 1, val)
            return
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                tile = ct.load(a, bid, (16,))
                @check "store_view_tko{{.*}}token = [[TOK:%[^ ]+]]"
                ct.store(a, bid, tile)
                @check "atomic_red_view_tko{{.*}}token ="
                ct.atomic_store_add(a, bid, tile)
                return
            end
        end

        @test_throws "exactly match" code_tiled(Tuple{ct.TileArray{Int64,1,Int32,spec1d}}) do a
            bid = ct.bid(1)
            val = ct.broadcast_to(ct.Tile(Int32(1)), (16,))  # Int32 into Int64
            ct.atomic_store_or(a, bid, val)
            return
        end

        @test_throws "expected" code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            tiles = ct.eachtile(a, (16, 16))
            val = ct.broadcast_to(ct.Tile(1.0f0), (16, 16))
            ct.atomic_store_add(tiles, (1, 1, 1), val)  # 3 indices for a 2D view
            return
        end

        @test_throws "check_bounds=false requires Tile IR v13.5+" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}; bytecode_version=v"13.4") do a
            val = ct.broadcast_to(ct.Tile(1.0f0), (16,))
            ct.atomic_store_add(a, ct.bid(1), val; check_bounds=false)
            return
        end

        if ct.bytecode_version() >= v"13.5"
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tiles = ct.eachtile(a, (16, 16))
                    val = ct.broadcast_to(ct.Tile(1.0f0), (16, 16))
                    @check "atomic_red_view_tko"
                    ct.atomic_store_add(tiles, (1, 1), val)
                    @check_not "inbounds"
                    @check "atomic_red_view_tko{{.*}}inbounds = [true, true]"
                    ct.atomic_store_add(tiles, (1, 1), val; check_bounds=false)
                    return
                end
            end

            # The scalar-update and integer-index overloads forward the keyword.
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                    @check "atomic_red_view_tko{{.*}}inbounds = [true]"
                    ct.atomic_store_xor(a, ct.bid(1), Int32(3); check_bounds=false)
                    return
                end
            end
        end
    end
    end

    @testset "@atomic macro" begin
        spec2d = ct.ArraySpec{2}(16, true)

        if ct.bytecode_version() >= v"13.3"
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                    tiles = ct.eachtile(a, (16, 16))
                    v = ct.broadcast_to(ct.Tile(1.0f0), (16, 16))
                    @check "atomic_red_view_tko relaxed device{{.*}}addf"
                    ct.@atomic tiles[1, 1] += v
                    return
                end
            end
        end

        @test @filecheck begin
            @check_label "entry"
            @check_not "atomic_red_view_tko"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                @check "atomic_rmw_tko acq_rel"
                ct.@atomic :acquire_release a[bid] += Int32(1)
                return
            end
        end

        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                @check "atomic_rmw_tko"
                pair = ct.@atomic a[bid] + Int32(3)
                Base.donotdelete(pair.first)
                Base.donotdelete(pair.second)
                return
            end
        end

        @test_throws "sequentially_consistent" macroexpand(@__MODULE__,
            :(ct.@atomic :sequentially_consistent a[1] += 1))
        @test_throws "indexed reference" macroexpand(@__MODULE__,
            :(ct.@atomic a += 1))
        @test_throws "must reference" macroexpand(@__MODULE__,
            :(ct.@atomic a[1] = min(b[1], 2)))
        @test_throws "first argument" macroexpand(@__MODULE__,
            :(ct.@atomic a[1] = 2 - a[1]))
        @test_throws "plain" macroexpand(@__MODULE__,
            :(ct.@atomic a[1] = 2))
    end

    @testset "unsigned atomic_max/min modes" begin
        for T in (UInt32, UInt64)
            @test @filecheck begin
                @check_label "entry"
                code_tiled(Tuple{ct.TileArray{T,1,Int32,spec1d}}) do arr
                    bid = ct.bid(1)
                    @check "atomic_rmw_tko{{.*}}umax"
                    ct.atomic_max(arr, bid, zero(eltype(arr)))
                    @check "atomic_rmw_tko{{.*}}umin"
                    ct.atomic_min(arr, bid, zero(eltype(arr)))
                    return
                end
            end
        end
        @test @filecheck begin
            @check_label "entry"
            @check_not "umax"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do arr
                bid = ct.bid(1)
                @check "atomic_rmw_tko{{.*}}max"
                ct.atomic_max(arr, bid, Int32(0))
                return
            end
        end
    end

    @testset "reject bitwise atomic dtype mismatch" begin
        @test_throws "exactly match" code_tiled(Tuple{ct.TileArray{Int64,1,Int32,spec1d}}) do arr
            bid = ct.bid(1)
            ct.atomic_or(arr, bid, Int32(1))  # Int32 update into Int64 array
            return
        end
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int64,1,Int32,spec1d}}) do arr
                bid = ct.bid(1)
                @check "atomic_rmw_tko"
                ct.atomic_add(arr, bid, Int32(1))
                return
            end
        end
    end

    # `weak` ordering is not supported on atomics; reject at the boundary.
    @testset "reject MemoryOrder.Weak" begin
        spec = ct.ArraySpec{1}(16, true)
        @test_throws "Weak" code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do locks
            bid = ct.bid(1)
            ct.atomic_cas(locks, bid, Int32(0), Int32(1);
                          memory_order=ct.MemoryOrder.Weak)
            return
        end
        @test_throws "Weak" code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec}}) do arr
            bid = ct.bid(1)
            ct.atomic_xchg(arr, bid, Int32(0); memory_order=ct.MemoryOrder.Weak)
            return
        end
    end
end

#=========================================================================
 8.11 Views
=========================================================================#
@testset "Views" begin
    # TODO: get_index_space_shape - get partition index space shape
    # TODO: get_tensor_shape - get tensor shape

    @testset "load_view_tko / store_view_tko" begin
        spec = ct.ArraySpec{1}(16, true)
        # 1D
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                pid = ct.bid(1)
                @check "load_view_tko"
                tile = ct.load(a, pid, (16,))
                @check "store_view_tko"
                ct.store(b, pid, tile)
                return
            end
        end

        # 2D
        spec2d = ct.ArraySpec{2}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                @check "load_view_tko"
                tile = ct.load(a, (bidx, bidy), (32, 32))
                @check "store_view_tko"
                ct.store(b, (bidx, bidy), tile)
                return
            end
        end

        # 4D (requires TileArray with explicit sizes since grid only provides 3D)
        # Mixed Int32/Int64 indices are promoted to Int64 by _sub1
        spec4d = ct.ArraySpec{4}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,4,Int32,spec4d}, ct.TileArray{Float32,4,Int32,spec4d}}) do a, b
                bidx = ct.bid(1)
                bidy = ct.bid(2)
                bidz = ct.bid(3)
                @check "load_view_tko"
                tile = ct.load(a, (bidx, bidy, bidz, 1), (2, 4, 4, 4))
                @check "store_view_tko"
                ct.store(b, (bidx, bidy, bidz, 1), tile)
                return
            end
        end

        # with padding_mode
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, ct.TileArray{Float32,1,Int32,spec}}) do a, b
                pid = ct.bid(1)
                @check "load_view_tko"
                tile = ct.load(a, pid, (16,); padding_mode=ct.PaddingMode.Zero)
                ct.store(b, pid, tile)
                return
            end
        end

        # with order (dim_map)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                @check "dim_map=[1, 0]"
                @check "load_view_tko"
                tile = ct.load(a, (pid, 1), (4, 8); order=(2, 1))
                @check "dim_map=[1, 0]"
                @check "store_view_tko"
                ct.store(b, (pid, 1), tile; order=(2, 1))
                return
            end
        end

        # default order has no dim_map in output
        @test @filecheck begin
            @check_label "entry"
            @check_not "dim_map"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                tile = ct.load(a, (pid, 1), (4, 8))
                ct.store(b, (pid, 1), tile)
                return
            end
        end
    end

    @testset "rank mismatch load/store" begin
        # 1D shape on 2D array: should pad shape to (16, 1) internally
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}, ct.TileArray{Float32,2,Int32,spec2d}}) do a, b
                pid = ct.bid(1)
                @check "load_view_tko"
                tile = ct.load(a, (pid, 1), (16,))
                @check "store_view_tko"
                ct.store(b, (pid, 1), tile)
                return
            end
        end
    end

    @testset "TileArray scalar getindex" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Float32,1,Int32,spec1d}}) do lengths, out
                bid = ct.bid(1)
                @check "make_partition_view"
                @check "load_view_tko"
                @check "reshape"
                len = lengths[bid]
                ct.store(out, bid, ct.broadcast_to(ct.Tile(len), (16,)))
                return
            end
        end
    end

    @testset "num_tiles helper" begin
        spec = ct.ArraySpec{2}(16, true)
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec}, ct.TileArray{Float32,2,Int32,spec}}) do a, b
                @check "make_tensor_view"
                @check "make_partition_view"
                @check "get_index_space_shape"
                num = ct.num_tiles(a, 1, (32, 32))
                # Use num as a tile index to prevent DCE
                @check "load_view_tko"
                tile = ct.load(a, (num, Int32(0)), (32, 32))
                @check "store_view_tko"
                ct.store(b, (Int32(0), Int32(0)), tile)
                return
            end
        end
    end
end

#=========================================================================
 8.12 Miscellaneous
=========================================================================#
# TODO: assume - optimization hint

@testset "print_tko" begin
    @testset "print constant string" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                @check "print_tko"
                @check "hello\n"
                print("hello\n")
                tile = ct.load(a, bid, (16,))
                ct.store(a, bid, tile)
                return
            end
        end
    end

    @testset "print with float tile" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                tile = ct.load(a, bid, (16,))
                @check "print_tko"
                @check "value: %f"
                print("value: ", tile)
                ct.store(a, bid, tile)
                return
            end
        end
    end

    @testset "print constant tile" begin
        @test @filecheck begin
            @check_label "entry"
            @check "constant <f32: 0.000000e+00> : tile<4xf32>"
            @check "print_tko \"%f\"{{.*}}tile<4xf32>"
            code_tiled(Tuple{}) do
                print(zeros(Float32, (4,)))
                return
            end
        end
    end

    @testset "println with tile" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                tile = ct.load(a, bid, (16,))
                @check "print_tko"
                @check "value: %f\n"
                println("value: ", tile)
                ct.store(a, bid, tile)
                return
            end
        end
    end

    @testset "print integer tile" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Int32,1,Int32,spec1d}}) do a
                bid = ct.bid(1)
                tile = ct.load(a, bid, (16,))
                @check "print_tko"
                @check "%d"
                print(tile)
                ct.store(a, bid, tile)
                return
            end
        end
    end

    @testset "print accepts tuples" begin
        # Tuple constants (e.g. `size(tile)`) expand inline as `(a, b, c)`
        # in the format string, mirroring cuTile Python's print behaviour.
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
                tile = ct.load(a, (1, 1), (4, 16))
                @check "print_tko"
                @check "shape=(4, 16)"
                print("shape=", size(tile))
                ct.store(a, (1, 1), tile)
                return
            end
        end
        # 1-element tuples render `(x,)` not `(x)` (matches Julia/Python).
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
                tile = ct.load(a, 1, (16,))
                @check "print_tko"
                @check "shape=(16,)"
                print("shape=", size(tile))
                ct.store(a, 1, tile)
                return
            end
        end
    end

    @testset "format specifier widths" begin
        for (T, spec) in [
            (Int8,    "%d"),
            (Int16,   "%d"),
            (Int32,   "%d"),
            (Int64,   "%lld"),
            (UInt8,   "%u"),
            (UInt16,  "%u"),
            (UInt32,  "%u"),
            (UInt64,  "%llu"),
            (Float16, "%f"),
            (Float32, "%f"),
            (Float64, "%lf"),
        ]
            @test cuTile.infer_format_specifier(T) == spec
        end
        @test cuTile.infer_format_specifier(Bool) == "%d"
    end

    @testset "print multiple tiles" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, ct.TileArray{Int32,1,Int32,spec1d}}) do a, b
                bid = ct.bid(1)
                ta = ct.load(a, bid, (16,))
                tb = ct.load(b, bid, (16,))
                @check "print_tko"
                @check "x=%f y=%d"
                print("x=", ta, " y=", tb)
                ct.store(a, bid, ta)
                ct.store(b, bid, tb)
                return
            end
        end
    end

    # v13.1's PrintOp has no token result, so prints cannot be ordered there.
    if ct.bytecode_version() >= v"13.2"
    @testset "prints are globally ordered" begin
        @test @filecheck begin
            @check_label "entry"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                             ct.TileArray{Float32,1,Int32,spec1d}}) do a, b
                ta = ct.load(a, 1, (16,))
                tb = ct.load(b, 1, (16,))
                @check "[[FIRST:%[^ ]+]] = print_tko"
                print(ta)
                @check "[[JOIN:%[^ ]+]] = join_tokens [[FIRST]]"
                @check "print_tko{{.*}}token=[[JOIN]]"
                print(tb)
                return
            end
        end
    end
    end

    # On v13.1 we forward print_tko's input token; a second make_token here
    # would mean we synthesised a disconnected one (the bug we're guarding).
    @testset "v13.1 reuses input token for print_tko" begin
        @test @filecheck begin
            @check_label "entry"
            @check_count 1 "make_token"
            code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}};
                       sm_arch=v"10.0", bytecode_version=v"13.1") do a
                bid = ct.bid(1)
                tile = ct.load(a, bid, (16,))
                @check "print_tko"
                print("value: ", tile)
                @check "store_view_tko"
                ct.store(a, bid, tile)
                return
            end
        end
    end
end

@testset "array construction" begin
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float64,1,Int32,spec1d}, Float64}) do a, x
            @check "cat {{.*}}-> tile<4xf64>"
            ct.store(a, ct.bid(1), [x, 2, 3, 4])
            return
        end
    end

    # All-constant literals fold to one dense ConstantOp. [a b; c d] lists
    # row-major; dense data is column-major (Tile IR row-major over the
    # reversed shape).
    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            @check "constant <f32: [{{\\[}}1.000000e+00, 3.000000e+00, 5.000000e+00, 7.000000e+00], [2.000000e+00, 4.000000e+00, 6.000000e+00, 8.000000e+00]]> : tile<2x4xf32>"
            ct.store(a, ct.bid(1), Float32[1 2; 3 4; 5 6; 7 8])
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <f64: [1.000000e+00, 2.500000e+00, 3.000000e+00, 4.000000e+00]> : tile<4xf64>"
        code_tiled(Tuple{}) do
            Base.donotdelete([1, 2.5, 3, 4])
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <i32: [{{\\[\\[}}1, 3], [2, 4]], {{\\[\\[}}5, 7], [6, 8]]]> : tile<2x2x2xi32>"
        code_tiled(Tuple{}) do
            Base.donotdelete(Int32[1 2; 3 4;;; 5 6; 7 8])
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <i1: [true, false, false, true]> : tile<4xi1>"
        @check_not "cat"
        code_tiled(Tuple{}) do
            Base.donotdelete(Bool[true, false, false, true])
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <f32: 0.000000e+00> : tile<4xf32>"
        code_tiled(Tuple{}) do
            Base.donotdelete(vcat(zeros(Float32, (2,)), zeros(Float32, (2,))))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <f32: 0.000000e+00> : tile<2x4xf32>"
        @check_not "broadcast"
        code_tiled(Tuple{}) do
            tile = vcat(zeros(Float32, (2,)), zeros(Float32, (2,)))
            Base.donotdelete(ct.Intrinsics.constant((4, 2), tile, Float32))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}, Float32}) do a, x
            @check "cat {{.*}}-> tile<4xf32>"
            t = ct.load(a, ct.bid(1), (2,))
            ct.store(a, ct.bid(1), cat(t, x, x; dims=1))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d},
                         ct.TileArray{Float32,3,Int32,spec3d}}) do a, b
            t = ct.load(a, ct.bid(1), (2, 2))
            @check "cat {{.*}}-> tile<2x4x2xf32>"
            ct.store(b, ct.bid(1), [t t;;; t t])
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            t = ct.load(a, ct.bid(1), (2, 2))
            @check "cat {{.*}}-> tile<4x4xf32>"
            Base.donotdelete(cat(t, t; dims=(1, 2)))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <i32: 0> : tile<8x8xi32>"
        code_tiled(Tuple{}) do
            Base.donotdelete(cat(zeros(Int32, (1, 1)), zeros(Int32, (1, 1)),
                                  zeros(Int32, (2, 2)), zeros(Int32, (4, 4));
                                  dims=(2, 1)))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "constant <f32: 0.000000e+00> : tile<4x4xf32>"
        code_tiled(Tuple{}) do
            Base.donotdelete(cat(zeros(Float32, (2, 2)), zeros(Float32, (2, 2));
                                  dims=1:2))
            return
        end
    end

    @test_throws "positive integers" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
        t = ct.load(a, ct.bid(1), (2,))
        Base.donotdelete(cat(t, t; dims=0))
        return
    end

    for f in (() -> hvncat(0, 1.0f0),
              () -> Base.typed_hvncat(Float32, 0, 1))
        @test only(ct.code_typed(f, Tuple{}))[2] == ct.Tile{Float32,Tuple{}}
        code_tiled(devnull, () -> (Base.donotdelete(f()); nothing), Tuple{})
    end

    @test_throws "exactly one element" code_tiled(Tuple{}) do
        Base.donotdelete(hvncat(0, 1, 2))
        return
    end

    @test @filecheck begin
        @check_label "entry"
        @check_not "cat "
        code_tiled(Tuple{ct.TileArray{Float32,2,Int32,spec2d}}) do a
            t = ct.load(a, ct.bid(1), (2, 2))
            Base.donotdelete(hvncat(0, t))
            return
        end
    end

    @test_throws "cannot infer an element type" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
        Base.donotdelete([])
        return
    end

    @test_throws "concatenation syntax" code_tiled(
            Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
        t = ct.load(a, ct.bid(1), (4,))
        Base.donotdelete([t, t])
        return
    end
end

@testset "empty array construction" begin
    empty_cases = (
        (() -> vcat(Float32[], Float32[]), ct.Tile{Float32,Tuple{0}}),
        (() -> hcat(Float32[], Float32[]), ct.Tile{Float32,Tuple{0,2}}),
        (() -> hcat(Float32[], Float32[], Float32[]), ct.Tile{Float32,Tuple{0,3}}),
        (() -> cat(Float32[], Float32[]; dims=2), ct.Tile{Float32,Tuple{0,2}}),
        (() -> cat(Float32[], Float32[]; dims=(1, 2)), ct.Tile{Float32,Tuple{0,2}}),
        (() -> [Float32[];;; Float32[]], ct.Tile{Float32,Tuple{0,1,2}}),
    )
    for (f, T) in empty_cases
        @test only(ct.code_typed(f, Tuple{}))[2] == T
        ct.code_tiled(devnull, () -> (Base.donotdelete(f()); nothing), Tuple{})
    end

    @test @filecheck begin
        @check_label "entry"
        @check_not "cat "
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            t = ct.load(a, ct.bid(1), (4,))
            ct.store(a, ct.bid(1), vcat(Float32[], t, Float32[]))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check "ftof {{.*}}tile<4xf32> -> tile<4xf64>"
        @check_not "cat "
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d},
                         ct.TileArray{Float64,1,Int32,spec1d}}) do input, output
            t = ct.load(input, ct.bid(1), (4,))
            ct.store(output, ct.bid(1), vcat(Float64[], t))
            return
        end
    end

    @test @filecheck begin
        @check_label "entry"
        @check_not "cat "
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec1d}}) do a
            t = ct.load(a, ct.bid(1), (4,))
            ct.store(a, ct.bid(1), Float32[Float64[]; t])
            return
        end
    end

    @test_throws "mismatch in dimension 1" code_tiled(Tuple{}) do
        Base.donotdelete(hcat(Float32[], Float32[1]))
        return
    end
end
