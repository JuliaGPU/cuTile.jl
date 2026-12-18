make_builder(version) = let strings = cuTile.StringTable(), constants = cuTile.ConstantTable()
    types = cuTile.TypeTable(; version)
    cuTile.CodeBuilder(strings, constants, types)
end

@testset "Tile IR v13.3 GatherScatterView encodings" begin
    tt = cuTile.TypeTable(; version=v"13.3")
    tensor_view = cuTile.TypeId(7)
    view = cuTile.gather_scatter_view_type!(
        tt, cuTile.RowMajorShape([4, 8]), tensor_view, 1, cuTile.PaddingValue.Zero)
    @test view == cuTile.TypeId(2)
    @test last(cuTile.items(tt)).first == UInt8[
        0x14, 0x01,
        0x02, 0x04, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
        0x07, 0x01, 0x00,
    ]
    @test_throws "v13.3+" cuTile.gather_scatter_view_type!(
        cuTile.TypeTable(; version=v"13.2"), cuTile.RowMajorShape([4]),
        tensor_view, 0, cuTile.PaddingValue.Missing)

    cb = make_builder(v"13.3")
    @test cuTile.encode_MakeGatherScatterViewOp!(cb, cuTile.TypeId(5), cuTile.Value(2)) == cuTile.Value(0)
    @test cb.buf == UInt8[115, 5, 2]
    @test_throws "v13.3+" cuTile.encode_MakeGatherScatterViewOp!(
        make_builder(v"13.2"), cuTile.TypeId(5), cuTile.Value(2))
end

@testset "Tile IR v13.4 encodings" begin
    @test v"13.4" in cuTile.SUPPORTED_BYTECODE_VERSIONS
    @test_throws ArgumentError cuTile.TypeTable(; version=v"13.6")

    tt33 = cuTile.TypeTable(; version=v"13.3")
    tt34 = cuTile.TypeTable(; version=v"13.4")
    cuTile.pointer_type!(tt33, cuTile.I32(tt33))
    cuTile.pointer_type!(tt34, cuTile.I32(tt34))
    @test last(cuTile.items(tt33)).first == UInt8[0x0c, 0x01]
    @test last(cuTile.items(tt34)).first == UInt8[0x0c, 0x00, 0x01]

    cb33 = make_builder(v"13.3")
    cb34 = make_builder(v"13.4")
    cuTile.encode_FToIOp!(cb33, cuTile.TypeId(1), cuTile.Value(0))
    cuTile.encode_FToIOp!(cb34, cuTile.TypeId(1), cuTile.Value(0))
    @test cb33.buf == UInt8[43, 1, 1, 6, 0]
    @test cb34.buf == UInt8[43, 1, 0, 1, 6, 0]

    cb33 = make_builder(v"13.3")
    cb34 = make_builder(v"13.4")
    args = (cuTile.TypeId(1), cuTile.TypeId(2), cuTile.Value(3),
            [cuTile.Value(4), cuTile.Value(5)])
    cuTile.encode_LoadViewTkoOp!(cb33, args...)
    cuTile.encode_LoadViewTkoOp!(cb34, args...; inbounds=[true, true])
    @test cb33.buf == UInt8[62, 2, 1, 2, 0, 0, 3, 2, 4, 5]
    @test cb34.buf == UInt8[62, 2, 1, 2, 0, 0, 2, 1, 1, 3, 2, 4, 5]
    @test_throws "requires Tile IR v13.4+" begin
        cb = make_builder(v"13.3")
        cuTile.encode_LoadViewTkoOp!(cb, args...; inbounds=[true, true])
    end

    cb = make_builder(v"13.4")
    result = cuTile.encode_InsertOp!(cb, cuTile.TypeId(1), cuTile.Value(0),
                                    cuTile.Value(1), [cuTile.Value(2), cuTile.Value(3)])
    @test result == cuTile.Value(0)
    @test cb.buf == UInt8[118, 1, 1, 4, 0, 1, 2, 3]
    @test_throws "requires Tile IR v13.4+" begin
        cb = make_builder(v"13.3")
        cuTile.encode_InsertOp!(cb, cuTile.TypeId(1), cuTile.Value(0),
                               cuTile.Value(1), cuTile.Value[])
    end

    cb = make_builder(v"13.4")
    @test cuTile.encode_GdcLaunchDependentsTkoOp!(cb, cuTile.TypeId(1)) == cuTile.Value(0)
    @test cuTile.encode_GdcWaitTkoOp!(cb, cuTile.TypeId(1); token=cuTile.Value(7)) == cuTile.Value(1)
    @test cb.buf == UInt8[119, 1, 0, 120, 1, 1, 7]
    @test_throws "requires Tile IR v13.4+" cuTile.encode_GdcLaunchDependentsTkoOp!(
        make_builder(v"13.3"), cuTile.TypeId(1))
    @test_throws "requires Tile IR v13.4+" cuTile.encode_GdcWaitTkoOp!(
        make_builder(v"13.3"), cuTile.TypeId(1))

    # Released 13.4 uses opcode 121; the development encoding used 130.
    cb = make_builder(v"13.4")
    @test cuTile.encode_FPowIOp!(cb, cuTile.TypeId(1), cuTile.Value(2),
                               cuTile.Value(3)) == cuTile.Value(0)
    @test cb.buf == UInt8[121, 1, 2, 3]
    for version in (v"13.1", v"13.2", v"13.3")
        @test_throws "requires Tile IR v13.4+" cuTile.encode_FPowIOp!(
            make_builder(version), cuTile.TypeId(1), cuTile.Value(2), cuTile.Value(3))
    end
end

@testset "Tile IR v13.5 encodings" begin
    @test v"13.5" in cuTile.SUPPORTED_BYTECODE_VERSIONS

    args = (cuTile.TypeId(1), cuTile.Value(2), [cuTile.Value(3)], cuTile.Value(4))
    cb34 = make_builder(v"13.4")
    cb35 = make_builder(v"13.5")
    cuTile.encode_AtomicRedViewTkoOp!(cb34, args...)
    cuTile.encode_AtomicRedViewTkoOp!(cb35, args...; inbounds=[true])
    @test cb34.buf == UInt8[117, 1, 1, 0, 1, 1, 3, 2, 1, 3, 4]
    @test cb35.buf == UInt8[117, 1, 1, 0, 1, 1, 3, 1, 1, 2, 1, 3, 4]
    @test_throws "check_bounds=false requires Tile IR v13.5+" cuTile.encode_AtomicRedViewTkoOp!(
        make_builder(v"13.4"), args...; inbounds=[true])

    # Entry points: no hints flag bit (0x04 now marks an extern impl), hints always
    # present. Every function ends its header with an empty arg_attrs array.
    function function_bytes(version; is_entry)
        writer = cuTile.BytecodeWriter(; version)
        buf = UInt8[]
        cuTile.add_function!(writer, buf, "k", cuTile.TypeId[], cuTile.TypeId[]; is_entry)
        buf
    end
    @test function_bytes(v"13.4"; is_entry=true)[3:end] == UInt8[0x02, 1]
    @test function_bytes(v"13.5"; is_entry=true)[3:end] == UInt8[0x02, 1, 0x0b, 0, 0x06, 0]
    @test function_bytes(v"13.4"; is_entry=false)[3:end] == UInt8[0x00, 1]
    @test function_bytes(v"13.5"; is_entry=false)[3:end] == UInt8[0x00, 1, 0x06, 0]

    # DISubprogram gained a trailing flags varint.
    for (version, len) in ((v"13.4", 7), (v"13.5", 8))
        table = cuTile.DebugAttrTable(cuTile.StringTable(); version)
        file = cuTile.file!(table, "f.jl", ".")
        cuTile.subprogram!(table, file, 1, "f", "f", cuTile.compile_unit!(table, file), 1)
        @test length(last(cuTile.items(table)).first) == len
    end
end

@testset "SIMT preview call encoding" begin
    cb = make_builder(v"13.5")
    results = cuTile.encode_PreviewCallOp!(
        cb, [cuTile.TypeId(3), cuTile.TypeId(4)], [cuTile.Value(1), cuTile.Value(2)],
        "fft", (2, -1, "lower", Float32))
    @test results == [cuTile.Value(0), cuTile.Value(1)]
    f32 = cuTile.lookup_dtype!(cb.type_table, Float32)
    @test cb.buf == UInt8[
        0x82, 0x80, 0x01,           # opcode 16386
        2, 3, 4,                    # result types: data, token
        0,                          # flags: no argument or result attributes
        0,                          # callee (string 0)
        4,                          # constant parameters:
        0xd1, 0x01, 0x04,           #   2
        0xd1, 0x01, 0x01,           #   -1, zigzagged
        0xe4, 0x01, 1,              #   "lower" (string 1)
        0xdb, 0x01, f32.id,         #   Float32
        2, 1, 2,                    # operands: input, token
    ]
    @test cb.uses_preview[]

    # Without data results, the call only produces its token.
    cb = make_builder(v"13.5")
    @test cuTile.encode_PreviewCallOp!(cb, [cuTile.TypeId(4)], [cuTile.Value(1)],
                                       "f", ()) == [cuTile.Value(0)]
    @test cb.buf == UInt8[0x82, 0x80, 0x01, 1, 4, 0, 0, 0, 1, 1]

    @test_throws "requires Tile IR v13.5" cuTile.encode_PreviewCallOp!(
        make_builder(v"13.4"), [cuTile.TypeId(4)], [cuTile.Value(1)], "f", ())
    # Integer parameters are 64-bit.
    @test_throws InexactError cuTile.encode_PreviewCallOp!(
        make_builder(v"13.5"), [cuTile.TypeId(4)], [cuTile.Value(1)], "f", (UInt64(1) << 63,))

    # The header's version tag marks bytecode with a preview operation.
    function module_bytes(preview)
        cuTile.write_bytecode!(1; version=v"13.5") do writer, func_buf
            cb = cuTile.add_function!(writer, func_buf, "k", cuTile.TypeId[], cuTile.TypeId[])
            if preview
                token = cuTile.encode_MakeTokenOp!(cb, cuTile.Token(writer.type_table))
                cuTile.encode_PreviewCallOp!(cb, [cuTile.Token(writer.type_table)],
                                             [token], "f", ())
            end
            cuTile.finalize_function!(func_buf, cb, writer.debug_info)
        end
    end
    @test module_bytes(false)[9:12] == UInt8[13, 5, 0x00, 0x00]
    @test module_bytes(true)[9:12] == UInt8[13, 5, 0x01, 0x00]
end

# The encoding matches NVIDIA Warp's writer; test/codegen/simt.jl disassembles
# complete modules.
@testset "SIMT tile library modules" begin
    tt = cuTile.TypeTable(; version=v"13.5")
    f32 = cuTile.F32(tt)
    fragment = cuTile.fragment_type!(tt, f32, [1];
                                     mem_layout=cuTile.PreviewLayout([1], [1]),
                                     fragmap=cuTile.PreviewLayout([128, 1, 1], [0, 0, 1]))
    @test last(cuTile.items(tt)) == (UInt8[
        0xd2, 0x01,                             # fragment
        0xd8, 0x01, 1, 0xd1, 0x01, 2,           # shape (1), symbolically
        1, 1, 0, 0, 0, 0, 0, 0, 0,              # and concretely
        f32.id,
        0,                                      # registers
        0xd9, 0x01,                             # memory layout (1):(1)
        1, 0xd1, 0x01, 2,
        1, 0xd1, 0x01, 2,
        0xd9, 0x01,                             # fragment map (128, 1, 1):(0, 0, 1)
        3, 0xd1, 0x01, 0x80, 0x02, 0xd1, 0x01, 2, 0xd1, 0x01, 2,
        3, 0xd1, 0x01, 0, 0xd1, 0x01, 0, 0xd1, 0x01, 2,
        0xd1, 0x01, 2,                          # alignment 1
    ] => fragment)
    @test_throws "as many strides" cuTile.PreviewLayout([1, 2], [1])

    In, Out = cuTile.PreviewAccess.In, cuTile.PreviewAccess.Out
    bytes = cuTile.write_preview_module(2) do writer, func_buf
        tile = cuTile.tile_type!(writer.type_table, cuTile.F32(writer.type_table),
                                 cuTile.RowMajorShape([16]))
        cuTile.declare_extern!(writer, func_buf, "f", [tile, tile], [tile], [In, Out])
        cuTile.declare_extern!(writer, func_buf, "g", [tile], cuTile.TypeId[], [In])
    end
    # preview bytecode of v13.5, with two entries
    @test bytes[9:12] == UInt8[13, 5, 0x01, 0x00]
    @test_throws "one access mode per parameter" cuTile.write_preview_module(1) do writer, func_buf
        cuTile.declare_extern!(writer, func_buf, "f", cuTile.TypeId[], cuTile.TypeId[], [In])
    end
    @test_throws "Expected 2 functions, got 1" cuTile.write_preview_module(2) do writer, func_buf
        cuTile.declare_extern!(writer, func_buf, "f", cuTile.TypeId[], cuTile.TypeId[],
                               cuTile.PreviewAccess.T[])
    end
end

@testset "Multi-byte simple type tags" begin
    # F8E5M3FNU's tag (130) is varint-encoded over two bytes.
    tt = cuTile.TypeTable(; version=v"13.4")
    f8 = cuTile.F8E5M3FNU(tt)
    @test last(cuTile.items(tt)).first == UInt8[0x82, 0x01]
    @test cuTile.simple_type_tag(tt, f8) == cuTile.SimpleType.F8E5M3FNU
    @test cuTile.simple_type_tag(tt, cuTile.F32(tt)) == cuTile.SimpleType.F32
    tile = cuTile.tile_type!(tt, f8, cuTile.RowMajorShape([16]))
    @test cuTile.tile_eltype_id(tt, tile) == f8
    @test_throws "not a simple type" cuTile.simple_type_tag(tt, tile)
    @test_throws "v13.4+" cuTile.F8E5M3FNU(cuTile.TypeTable(; version=v"13.3"))
end

@testset "Tile IR v13.3 StridedView encodings" begin
    tt = cuTile.TypeTable(; version=v"13.3")
    tensor_view = cuTile.TypeId(7)
    strided = cuTile.strided_view_type!(
        tt, cuTile.RowMajorShape([4, 8]), cuTile.RowMajorShape([2, 3]),
        tensor_view, [0, 1], cuTile.PaddingValue.Zero)
    @test strided == cuTile.TypeId(2)
    @test last(cuTile.items(tt)).first == UInt8[
        0x15, 0x01,
        0x02, 0x04, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
        0x02, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        0x07,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x00,
    ]
    @test_throws "v13.3+" cuTile.strided_view_type!(
        cuTile.TypeTable(; version=v"13.2"), cuTile.RowMajorShape([4]),
        cuTile.RowMajorShape([2]), tensor_view, [0], cuTile.PaddingValue.Missing)

    cb = make_builder(v"13.3")
    @test cuTile.encode_MakeStridedViewOp!(cb, cuTile.TypeId(5), cuTile.Value(2)) == cuTile.Value(0)
    @test cb.buf == UInt8[116, 5, 2]
    @test_throws "v13.3+" cuTile.encode_MakeStridedViewOp!(
        make_builder(v"13.2"), cuTile.TypeId(5), cuTile.Value(2))
end

@testset "Signed varint encoding" begin
    enc(x) = cuTile.encode_signed_varint!(UInt8[], x)
    @test enc(0) == UInt8[0x00]
    @test enc(-1) == UInt8[0x01]
    @test enc(1) == UInt8[0x02]
    # zigzag needs one bit more than the input type has
    @test enc(typemax(Int64)) == UInt8[0xfe; fill(0xff, 8); 0x01]
    @test enc(typemin(Int64)) == UInt8[fill(0xff, 9); 0x01]
    @test enc(typemin(Int64) + 1) == UInt8[0xfd; fill(0xff, 8); 0x01]
    @test enc(typemax(Int32)) == UInt8[0xfe, 0xff, 0xff, 0xff, 0x0f]
end

@testset "Float attribute encoding" begin
    function enc(value, T)
        cb = make_builder(v"13.3")
        id = cuTile.FloatIdentityVal(value, cuTile.TypeId(3), T)
        cuTile.encode_tagged_float!(cb, id)
        @test cb.buf[1:2] == UInt8[0x02, 0x03]
        cb.buf[3:end]
    end
    # A 64-bit word is zigzagged as a signed int64 (cf. cuTile Python's
    # test_encode_f64_max_identity): -Inf is -2^52, zigzagging to 2^53 - 1.
    @test enc(-Inf, Float64) == UInt8[fill(0xff, 7); 0x0f]
    @test enc(Inf, Float64) == UInt8[fill(0x80, 7); 0xf0; 0xff; 0x01]
    @test enc(-0.0, Float64) == UInt8[fill(0xff, 9); 0x01]
    @test enc(0.0, Float64) == UInt8[0x00]
    # Narrower floats zigzag their unsigned bit pattern.
    @test enc(-Inf, Float32) == UInt8[0x80, 0x80, 0x80, 0xf8, 0x1f]
    @test enc(-Inf, Float16) == UInt8[0x80, 0xf0, 0x07]
end
