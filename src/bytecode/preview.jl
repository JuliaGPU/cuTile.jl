# Modules of SIMT tile libraries (Tile IR SIMT preview)
#
# `tileiras --preview-create-tile-lib` packs native code with two zero-function
# bytecode modules: an interface holding the `preview$func extern` declarations that
# kernels call, and an implementation whose `preview$extern_impl` entries bind those
# declarations to native symbols, describing how each operand's tile is distributed
# over the invocations of the native function. NVIDIA documents the operations
# (cuda-tile's `PreviewOps.td` and `Types.td`), but neither their encoding nor the
# packer; both follow NVIDIA Warp's writer (`warp/_src/cutile_bytecode.py`, Warp 1.20).

module PreviewTag
    # composite type
    const Fragment = 0xd2
    # attributes
    const LayoutTuple = 0xd8
    const Layout = 0xd9
    const Access = 0xdf
end

"""
    PreviewAccess

How a function of a tile library accesses an operand: it reads `In` operands and
writes `Out` operands, which are the destinations of its results.
"""
@enumx PreviewAccess begin
    In = 0
    Out = 1
    InOut = 2
end

const PREVIEW_ACCESS_ATTR = "cuda_tile.preview\$access"

# Bits of the flags of an extern implementation, marking the optional fields present.
module ExternImplFlags
    const Access = 1 << 2
    const Arch = 1 << 6
end

"""
    PreviewLayout(shape, strides)

A layout `(shape):(strides)` with constant extents, as in
`#cuda_tile.preview\$layout<(128, 1, 1):(1, 0, 1)>`.
"""
struct PreviewLayout
    shape::Vector{Int}
    strides::Vector{Int}
    function PreviewLayout(shape, strides)
        length(shape) == length(strides) ||
            throw(ArgumentError("a layout needs as many strides as extents"))
        new(collect(Int, shape), collect(Int, strides))
    end
end

function encode_preview_expr!(buf::Vector{UInt8}, x::Integer)
    encode_varint!(buf, AttributeTag.PreviewExprInt)
    encode_signed_varint!(buf, x)
end

function encode_preview_layout!(buf::Vector{UInt8}, layout::PreviewLayout)
    encode_varint!(buf, PreviewTag.Layout)
    for values in (layout.shape, layout.strides)
        encode_varint!(buf, length(values))
        foreach(x -> encode_preview_expr!(buf, x), values)
    end
end

"""
    fragment_type!(table, dtype, shape; mem_layout, fragmap, alignment=1) -> TypeId

`!cuda_tile.preview\$fragment`: the part of a tile that one invocation of a native
function sees, a register buffer of `shape` elements laid out as `mem_layout`.
`fragmap` maps `(invocation, participant, element)` to the index of the element in
the tile; `alignment` is in elements.
"""
function fragment_type!(table::TypeTable, dtype::TypeId, shape::Vector{Int};
                        mem_layout::PreviewLayout, fragmap::PreviewLayout,
                        alignment::Int=1)
    buf = UInt8[]
    encode_varint!(buf, PreviewTag.Fragment)
    # the shape, symbolically and concretely
    encode_varint!(buf, PreviewTag.LayoutTuple)
    encode_varint!(buf, length(shape))
    foreach(x -> encode_preview_expr!(buf, x), shape)
    encode_int_list!(buf, shape, 8)
    encode_varint!(buf, dtype.id)
    encode_varint!(buf, 0)  # memory space: registers
    encode_preview_layout!(buf, mem_layout)
    encode_preview_layout!(buf, fragmap)
    encode_preview_expr!(buf, alignment)
    return _get_or_create!(table, buf)
end

# `[{cuda_tile.preview$access = <mode>}, ...]`, as an array attribute or bare.
function encode_preview_access!(buf::Vector{UInt8}, strings::StringTable,
                                access::Vector{PreviewAccess.T}; tagged::Bool)
    tagged && push!(buf, AttributeTag.Array)
    encode_varint!(buf, length(access))
    for mode in access
        push!(buf, AttributeTag.Dictionary)
        encode_varint!(buf, 1)
        encode_varint!(buf, strings[PREVIEW_ACCESS_ATTR].id)
        encode_varint!(buf, PreviewTag.Access)
        encode_varint!(buf, Int(mode))
    end
end

"""
    write_preview_module(f, num_entries) -> Vector{UInt8}

Write a module of `num_entries` SIMT tile library entries and no functions:
`f(writer, func_buf)` adds them with [`declare_extern!`](@ref) and
[`implement_extern!`](@ref). The module is preview bytecode of
v$SIMT_PREVIEW_VERSION.
"""
function write_preview_module(f, num_entries::Int)
    return write_bytecode!(num_entries; version=SIMT_PREVIEW_VERSION) do writer, func_buf
        f(writer, func_buf)
        writer.uses_preview[] = true
    end
end

"""
    declare_extern!(writer, func_buf, name, params, results, access)

Add `preview\$func extern @name(params...) -> (results...)`, whose parameters are
tile types accessed as `access` says. Results are returned in the trailing `Out`
parameters, which are their destinations.
"""
function declare_extern!(writer::BytecodeWriter, func_buf::Vector{UInt8}, name::String,
                         params::Vector{TypeId}, results::Vector{TypeId},
                         access::Vector{PreviewAccess.T})
    length(access) == length(params) ||
        throw(ArgumentError("an extern declaration needs one access mode per parameter"))
    strings = writer.string_table
    encode_varint!(func_buf, strings[name].id)
    encode_typeid!(func_buf, function_type!(writer.type_table, params, results))
    push!(func_buf, 0x01)          # without a body, an ordinary function is extern
    encode_varint!(func_buf, 0)    # no debug location
    encode_preview_access!(func_buf, strings, access; tagged=true)
    encode_varint!(func_buf, 0)    # no body
    push!(func_buf, AttributeTag.Array)
    encode_varint!(func_buf, 0)    # no constant parameters
    writer.num_functions += 1
    return
end

"""
    implement_extern!(writer, func_buf, symbol, implements, fragments, access; arch)

Add `preview\$extern_impl @symbol implements @implements(fragments...)`: the native
function `symbol` implements the extern declaration `implements`, with one
fragment type per parameter of the declaration, for the architectures `arch`
(e.g. `"sm120"`).
"""
function implement_extern!(writer::BytecodeWriter, func_buf::Vector{UInt8},
                           symbol::String, implements::String, fragments::Vector{TypeId},
                           access::Vector{PreviewAccess.T}; arch::Vector{String})
    length(access) == length(fragments) ||
        throw(ArgumentError("an extern implementation needs one access mode per fragment"))
    strings = writer.string_table
    fn = function_type!(writer.type_table, fragments, TypeId[])
    encode_varint!(func_buf, strings[symbol].id)
    encode_typeid!(func_buf, fn)
    push!(func_buf, 0x05)          # private, extern implementation
    encode_varint!(func_buf, 0)    # no debug location
    encode_varint!(func_buf, ExternImplFlags.Access | ExternImplFlags.Arch)
    encode_varint!(func_buf, strings[symbol].id)
    encode_varint!(func_buf, strings[implements].id)
    encode_typeid!(func_buf, fn)
    encode_preview_access!(func_buf, strings, access; tagged=false)
    encode_varint!(func_buf, length(arch))
    for a in arch
        push!(func_buf, AttributeTag.String)
        encode_varint!(func_buf, strings[a].id)
    end
    encode_varint!(func_buf, 1)    # one region,
    encode_varint!(func_buf, 0)    # which is empty
    encode_varint!(func_buf, 0)    # no body
    writer.num_functions += 1
    return
end
