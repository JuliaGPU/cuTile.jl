# Bytecode file writer - handles sections and overall structure

# Magic number
const MAGIC = UInt8[0x7f, 0x54, 0x69, 0x6c, 0x65, 0x49, 0x52, 0x00]  # "\x7fTileIR\x00"

# Section IDs
module Section
    const EndOfBytecode = UInt8(0x00)
    const String        = UInt8(0x01)
    const Func          = UInt8(0x02)
    const Debug         = UInt8(0x03)
    const Constant      = UInt8(0x04)
    const Type          = UInt8(0x05)
    const Global        = UInt8(0x06)
end

# Debug attribute ID
struct DebugAttrId
    id::Int
end

"""
    DebugAttrTable

Table of debug attributes (file/line info).
"""
mutable struct DebugAttrTable
    attrs::Dict{Vector{UInt8}, DebugAttrId}
    string_table::StringTable
    next_id::Int
    version::VersionNumber
end

DebugAttrTable(string_table::StringTable; version::VersionNumber) = DebugAttrTable(
    Dict{Vector{UInt8}, DebugAttrId}(),
    string_table,
    1,  # Start at 1, 0 is reserved for "no debug info"
    version
)

function Base.getindex(table::DebugAttrTable, encoded::Vector{UInt8})
    get!(table.attrs, encoded) do
        id = table.next_id
        table.next_id += 1
        DebugAttrId(id)
    end
end

Base.length(table::DebugAttrTable) = length(table.attrs)

function items(table::DebugAttrTable)
    pairs = collect(table.attrs)
    sort!(pairs, by = p -> p[2].id)
    return pairs
end

# Debug attribute tag bytes (matching NVIDIA's bytecode format)
module DebugTag
    const DICompileUnit  = 0x01
    const DIFile         = 0x02
    const DILexicalBlock = 0x03
    const DILoc          = 0x04
    const DISubprogram   = 0x05
    const CallSite       = 0x06
end

function file!(table::DebugAttrTable, name::String, directory::String)
    buf = UInt8[DebugTag.DIFile]
    encode_varint!(buf, table.string_table[name].id)
    encode_varint!(buf, table.string_table[directory].id)
    return table[buf]
end

function compile_unit!(table::DebugAttrTable, file::DebugAttrId)
    buf = UInt8[DebugTag.DICompileUnit]
    encode_varint!(buf, file.id)
    return table[buf]
end

function subprogram!(table::DebugAttrTable, file::DebugAttrId, line::Int,
                     name::String, linkage_name::String,
                     compile_unit::DebugAttrId, scope_line::Int)
    buf = UInt8[DebugTag.DISubprogram]
    encode_varint!(buf, file.id)
    encode_varint!(buf, line)
    encode_varint!(buf, table.string_table[name].id)
    encode_varint!(buf, table.string_table[linkage_name].id)
    encode_varint!(buf, compile_unit.id)
    encode_varint!(buf, scope_line)
    table.version >= v"13.5" && encode_varint!(buf, 0) # no DISubprogram flags
    return table[buf]
end

function lexical_block!(table::DebugAttrTable, parent_scope::DebugAttrId,
                        file::DebugAttrId, line::Int, column::Int)
    buf = UInt8[DebugTag.DILexicalBlock]
    encode_varint!(buf, parent_scope.id)
    encode_varint!(buf, file.id)
    encode_varint!(buf, line)
    encode_varint!(buf, column)
    return table[buf]
end

function loc!(table::DebugAttrTable, scope::DebugAttrId,
              filename::String, line::Int, column::Int)
    buf = UInt8[DebugTag.DILoc]
    encode_varint!(buf, scope.id)
    encode_varint!(buf, table.string_table[filename].id)
    encode_varint!(buf, line)
    encode_varint!(buf, column)
    return table[buf]
end

function call_site!(table::DebugAttrTable, callee::DebugAttrId, caller::DebugAttrId)
    buf = UInt8[DebugTag.CallSite]
    encode_varint!(buf, callee.id)
    encode_varint!(buf, caller.id)
    return table[buf]
end

# SSA Value wrapper
struct Value
    id::Int
end


function encode_operand!(buf::Vector{UInt8}, val::Value)
    encode_varint!(buf, val.id)
end

function encode_optional_operand!(buf::Vector{UInt8}, val::Union{Value, Nothing})
    if val !== nothing
        encode_varint!(buf, val.id)
    end
end

function encode_operands!(buf::Vector{UInt8}, vals::AbstractVector{Value})
    for v in vals
        encode_varint!(buf, v.id)
    end
end

function encode_sized_operands!(buf::Vector{UInt8}, vals::AbstractVector{Value})
    encode_varint!(buf, length(vals))
    encode_operands!(buf, vals)
end

"""
    CodeBuilder

Builds bytecode for a single function's body.
Tracks SSA value numbering and operation count.
"""
mutable struct CodeBuilder
    buf::Vector{UInt8}
    string_table::StringTable
    constant_table::ConstantTable
    type_table::TypeTable
    debug_attrs::Vector{DebugAttrId}
    next_value_id::Int
    cur_debug_attr::DebugAttrId
    num_ops::Int
    # Set when a preview operation is encoded; shared with the module's writer,
    # which marks the bytecode as preview bytecode in its header.
    uses_preview::Base.RefValue{Bool}
end

function CodeBuilder(string_table::StringTable, constant_table::ConstantTable,
                     type_table::TypeTable, uses_preview::Base.RefValue{Bool}=Ref(false))
    CodeBuilder(
        UInt8[],
        string_table,
        constant_table,
        type_table,
        DebugAttrId[],
        0,
        DebugAttrId(0),  # No debug info
        0,
        uses_preview
    )
end

bytecode_version(cb::CodeBuilder) = bytecode_version(cb.type_table)

"""
Create a new SSA value(s) for an operation result.
"""
function new_op!(cb::CodeBuilder, num_results::Int=1)
    push!(cb.debug_attrs, cb.cur_debug_attr)
    cb.num_ops += 1

    if num_results == 0
        return nothing
    elseif num_results == 1
        val = Value(cb.next_value_id)
        cb.next_value_id += 1
        return val
    else
        vals = [Value(cb.next_value_id + i) for i in 0:num_results-1]
        cb.next_value_id += num_results
        return Tuple(vals)
    end
end

"""
Create block arguments (for function parameters or nested blocks).
"""
function make_block_args!(cb::CodeBuilder, count::Int)
    vals = [Value(cb.next_value_id + i) for i in 0:count-1]
    cb.next_value_id += count
    return vals
end

"""
    with_region(f, cb, arg_type_ids) -> Vector{Value}

Execute `f(block_args)` in a new region/block context.
Handles buffer management automatically (MLIR-style callback pattern).

The callback receives block arguments and should emit operations into `cb`.
"""
function with_region(f::Function, cb::CodeBuilder, arg_type_ids::Vector{TypeId})
    # Number of blocks in region (always 1)
    push!(cb.buf, 0x01)

    # Number of block arguments
    encode_varint!(cb.buf, length(arg_type_ids))

    # Encode block argument types
    for tid in arg_type_ids
        encode_typeid!(cb.buf, tid)
    end

    # Save current state (buffer, num_ops, and next_value_id)
    parent_buf = cb.buf
    parent_num_ops = cb.num_ops
    parent_next_value_id = cb.next_value_id

    # Create block arguments (allocates value IDs in region scope)
    block_args = make_block_args!(cb, length(arg_type_ids))

    # Create fresh buffer for block body
    cb.buf = UInt8[]
    cb.num_ops = 0

    # Execute the callback to populate the block. If it throws, e.g. for a
    # kernel diagnostic, emission resumes in the parent block; the output is
    # discarded then, but the builder has to be back in the parent's state.
    try
        f(block_args)
    catch
        cb.buf = parent_buf
        cb.num_ops = parent_num_ops
        cb.next_value_id = parent_next_value_id
        rethrow()
    end

    # Capture block body
    block_body = cb.buf
    block_num_ops = cb.num_ops

    # Restore parent state (including next_value_id - region values are ephemeral)
    cb.buf = parent_buf
    cb.num_ops = parent_num_ops
    cb.next_value_id = parent_next_value_id

    # Encode: num_ops, then block body
    encode_varint!(cb.buf, block_num_ops)
    append!(cb.buf, block_body)

    return block_args
end

# Attribute encoders for operations
function encode_opattr_bool!(cb::CodeBuilder, val::Bool)
    push!(cb.buf, val ? 0x01 : 0x00)
end

function encode_opattr_int!(cb::CodeBuilder, val::Integer)
    encode_varint!(cb.buf, val)
end

function encode_opattr_str!(cb::CodeBuilder, val::String)
    sid = cb.string_table[val]
    encode_varint!(cb.buf, sid.id)
end

function encode_opattr_typeid!(cb::CodeBuilder, tid::TypeId)
    encode_typeid!(cb.buf, tid)
end

function encode_opattr_dense!(cb::CodeBuilder, data::Vector{UInt8})
    cid = dense_constant!(cb.constant_table, data)
    encode_varint!(cb.buf, cid.id)
end

"""
    encode_dense_int32_array!(cb, values)

Encode a sequence of integers as a dense int32 array attribute.
Format: varint(length) followed by each value as 4 little-endian signed bytes.
"""
function encode_dense_int32_array!(cb::CodeBuilder, values::Vector{Int})
    encode_varint!(cb.buf, length(values))
    for v in values
        # Encode as 4 bytes, little-endian, signed
        append!(cb.buf, reinterpret(UInt8, [Int32(v)]))
    end
end

function encode_dense_bool_array!(cb::CodeBuilder, values)
    encode_varint!(cb.buf, length(values))
    for value in values
        push!(cb.buf, value ? 0x01 : 0x00)
    end
end

#=============================================================================
 Tagged attributes for ReduceOp identity values
=============================================================================#

"""
    IdentityVal

Abstract type for binary operation identity attributes (reduce, scan, etc.).
"""
abstract type IdentityVal end

"""
    FloatIdentityVal(value, type_id, dtype)

Float identity value for binary operations.
"""
struct FloatIdentityVal <: IdentityVal
    value::Float64
    type_id::TypeId
    dtype::Type  # Float16, Float32, Float64, etc.
end

"""
    IntegerIdentityVal(value, type_id, dtype)

Integer identity value for binary operations.
"""
struct IntegerIdentityVal <: IdentityVal
    value::UInt128  # Store as UInt128 to handle all unsigned values up to 64 bits
    type_id::TypeId
    dtype::Type   # Int8, Int16, Int32, Int64, UInt8, etc. (signedness inferred from dtype)
end

"""
    encode_tagged_float!(cb, identity::FloatIdentityVal)

Encode a tagged float attribute for reduce identity.
Format: tag(Float=0x02) + typeid + ap_int(value_bits)
"""
function encode_tagged_float!(cb::CodeBuilder, identity::FloatIdentityVal)
    # Tag for Float attribute
    push!(cb.buf, 0x02)
    # Type ID
    encode_typeid!(cb.buf, identity.type_id)
    # Value as ap_int: zigzag-encode the bit pattern, then varint. Narrower
    # floats zigzag their unsigned bits, but a 64-bit word is read back as a
    # signed int64, so reinterpret it or the sign bit is lost on decoding.
    bits = float_to_bits(identity.value, identity.dtype)
    encode_signed_varint!(cb.buf, bits isa UInt64 ? reinterpret(Int64, bits) : bits)
end

"""
    encode_tagged_int!(cb, identity::IntegerIdentityVal)

Encode a tagged integer identity attribute.
Format: tag(Int=0x01) + typeid + ap_int(value)
"""
function encode_tagged_int!(cb::CodeBuilder, identity::IntegerIdentityVal)
    # Tag for Int attribute
    push!(cb.buf, 0x01)
    # Type ID
    encode_typeid!(cb.buf, identity.type_id)
    # Mask value to correct bit width and apply zigzag encoding for signed types
    masked_value = mask_to_width(identity.value, identity.dtype)
    encode_varint!(cb.buf, masked_value) # masked_value are already zigzag encoded
end

"""
    mask_to_width(value, dtype)

Mask a UInt128 value to the correct bit width for the given type.
Applies zigzag encoding for signed types.
"""
function mask_to_width(value::UInt128, ::Type{T}) where T <: Integer
    bits = sizeof(T) * 8
    mask = (UInt128(1) << bits) - 1
    masked = value & mask
    U = unsigned(T)
    unsigned_masked = U(masked)
    # Integer identities are stored as raw values (no zigzag encoding).
    # Widen to UInt128 so the varint encoder handles any bit width.
    UInt128(unsigned_masked)
end

"""
    float_to_bits(value, dtype)

Convert a float value to its bit representation.
"""
function float_to_bits(value::Float64, ::Type{Float16})
    reinterpret(UInt16, Float16(value))
end

function float_to_bits(value::Float64, ::Type{BFloat16})
    reinterpret(UInt16, BFloat16(value))
end

function float_to_bits(value::Float64, ::Type{Float32})
    reinterpret(UInt32, Float32(value))
end

function float_to_bits(value::Float64, ::Type{Float64})
    reinterpret(UInt64, value)
end

# Per-type methods live alongside the type definitions (e.g. TFloat32 in
# language/types.jl, since its primitive isn't visible yet here).
function float_to_bits(value::Float64, ::Type{T}) where T
    throw(ArgumentError("float_to_bits: unsupported element type $T"))
end

"""
    encode_identity_array!(cb, identities)

Encode an array of binary operation identity attributes.
Dispatches on identity type to encode correctly.
"""
function encode_identity_array!(cb::CodeBuilder, identities::Vector{<:IdentityVal})
    encode_varint!(cb.buf, length(identities))
    for identity in identities
        encode_identity!(cb, identity)
    end
end

"""
    encode_identity!(cb, identity)

Encode a single identity attribute, dispatching on type.
"""
encode_identity!(cb::CodeBuilder, identity::FloatIdentityVal) = encode_tagged_float!(cb, identity)
encode_identity!(cb::CodeBuilder, identity::IntegerIdentityVal) = encode_tagged_int!(cb, identity)

"""
    BytecodeWriter

Top-level writer for bytecode files.
"""
mutable struct BytecodeWriter
    buf::Vector{UInt8}
    string_table::StringTable
    constant_table::ConstantTable
    type_table::TypeTable
    debug_attr_table::DebugAttrTable
    debug_info::Vector{Vector{DebugAttrId}}
    num_functions::Int
    uses_preview::Base.RefValue{Bool}
end

function BytecodeWriter(; version::VersionNumber)
    string_table = StringTable()
    BytecodeWriter(
        UInt8[],
        string_table,
        ConstantTable(),
        TypeTable(; version),
        DebugAttrTable(string_table; version),
        Vector{Vector{DebugAttrId}}[],
        0,
        Ref(false)
    )
end

bytecode_version(writer::BytecodeWriter) = bytecode_version(writer.type_table)

"""
Write the bytecode header. Bit 0 of the 16-bit version tag after major and minor
marks bytecode that uses preview features, which `tileiras` only accepts with
the corresponding `--preview` flag.
"""
function write_header!(buf::Vector{UInt8}, version::VersionNumber; preview::Bool=false)
    append!(buf, MAGIC)
    push!(buf, UInt8(version.major))
    push!(buf, UInt8(version.minor))
    # 2-byte little-endian tag
    tag = version.patch | preview
    push!(buf, UInt8(tag & 0xff))
    push!(buf, UInt8((tag >> 8) & 0xff))
end

"""
Write a section with optional alignment.
"""
function write_section!(buf::Vector{UInt8}, section_id::UInt8, content::Vector{UInt8}, alignment::Int=1)
    has_alignment = alignment > 1
    push!(buf, section_id | (has_alignment ? 0x80 : 0x00))
    encode_varint!(buf, length(content))
    if has_alignment
        encode_varint!(buf, alignment)
        pad_to!(buf, alignment)
    end
    append!(buf, content)
end

"""
Write a table (string, type, or constant table).
Format: [count] [offsets...] [data...]
"""
function write_table!(buf::Vector{UInt8}, table_items, index_size::Int)
    encode_varint!(buf, length(table_items))

    # Compute offsets
    pad_to!(buf, index_size)
    offset = 0
    for (encoded, _) in table_items
        for i in 0:index_size-1
            push!(buf, UInt8((offset >> (8*i)) & 0xff))
        end
        offset += length(encoded)
    end

    # Write data
    for (encoded, _) in table_items
        append!(buf, encoded)
    end
end

"""
Write debug info section.
"""
function write_debug_section!(buf::Vector{UInt8}, debug_info::Vector{Vector{DebugAttrId}},
                              debug_attr_table::DebugAttrTable)
    section_buf = UInt8[]

    # Number of functions with debug info
    encode_varint!(section_buf, length(debug_info))

    # Function offsets into index array
    pad_to!(section_buf, 4)
    index_offset = 0
    for func_info in debug_info
        for i in 0:3
            push!(section_buf, UInt8((index_offset >> (8*i)) & 0xff))
        end
        index_offset += length(func_info)
    end

    # Total number of debug attr indices
    encode_varint!(section_buf, index_offset)

    # Debug attr IDs per operation (8-byte each)
    pad_to!(section_buf, 8)
    for func_info in debug_info
        for attr in func_info
            for i in 0:7
                push!(section_buf, UInt8((attr.id >> (8*i)) & 0xff))
            end
        end
    end

    # Write debug attribute table
    # Workaround: empty table needs at least one entry
    if length(debug_attr_table) == 0
        debug_attr_table[UInt8[0x00]]
    end
    write_table!(section_buf, items(debug_attr_table), 4)

    write_section!(buf, Section.Debug, section_buf, 8)
end

"""
Write complete bytecode to a buffer.
Returns the buffer with all sections.
"""
function write_bytecode!(f::Function, num_functions::Int;
                         version::VersionNumber)
    writer = BytecodeWriter(; version)

    # Function section content
    func_buf = UInt8[]
    encode_varint!(func_buf, num_functions)

    # Let user build functions
    f(writer, func_buf)

    if writer.num_functions != num_functions
        throw(ArgumentError("Expected $num_functions functions, got $(writer.num_functions)"))
    end

    # Build final output
    buf = UInt8[]
    write_header!(buf, version; preview=writer.uses_preview[])

    # Sections in order: Func, Global (if any), Constant, Debug, Type, String, End
    write_section!(buf, Section.Func, func_buf, 8)

    # Global section (skip if empty)

    # Constant section
    const_buf = UInt8[]
    write_table!(const_buf, items(writer.constant_table), 8)
    write_section!(buf, Section.Constant, const_buf, 8)

    # Debug section
    write_debug_section!(buf, writer.debug_info, writer.debug_attr_table)

    # Type section
    type_buf = UInt8[]
    write_table!(type_buf, items(writer.type_table), 4)
    write_section!(buf, Section.Type, type_buf, 4)

    # String section
    str_buf = UInt8[]
    write_table!(str_buf, items(writer.string_table), 4)
    write_section!(buf, Section.String, str_buf, 4)

    # End marker
    push!(buf, Section.EndOfBytecode)

    return buf
end

"""
Add a function to the bytecode.
"""
function add_function!(writer::BytecodeWriter, func_buf::Vector{UInt8},
                       name::String,
                       param_types::Vector{TypeId},
                       result_types::Vector{TypeId};
                       is_entry::Bool=false,
                       entry_hints::Union{Nothing, Vector{UInt8}}=nothing,
                       func_debug_attr::DebugAttrId=DebugAttrId(0))
    writer.num_functions += 1

    # Function name
    name_id = writer.string_table[name]
    encode_varint!(func_buf, name_id.id)

    # Function signature type
    sig_type = function_type!(writer.type_table, param_types, result_types)
    encode_typeid!(func_buf, sig_type)

    # Entry flags. From v13.5 on, entry points always carry optimization hints,
    # and the bit that used to announce them marks an extern implementation.
    # Every function also carries an array of argument attributes.
    version = bytecode_version(writer)
    flags = 0x00
    if is_entry
        flags |= 0x02
        if entry_hints !== nothing && version < v"13.5"
            flags |= 0x04
        end
    end
    push!(func_buf, UInt8(flags))

    # Debug info: initialize with function-level debug attr
    # Operations will append their attrs to this list
    push!(writer.debug_info, [func_debug_attr])
    encode_varint!(func_buf, length(writer.debug_info))

    if is_entry
        if entry_hints !== nothing
            append!(func_buf, entry_hints)
        elseif version >= v"13.5"
            push!(func_buf, AttributeTag.OptimizationHints)
            encode_varint!(func_buf, 0)
        end
    end
    if version >= v"13.5"
        # argument attributes, none of which we use
        push!(func_buf, AttributeTag.Array)
        encode_varint!(func_buf, 0)
    end

    # Create code builder for function body
    cb = CodeBuilder(writer.string_table, writer.constant_table, writer.type_table,
                     writer.uses_preview)

    return cb
end

"""
Finalize a function's code and append to func_buf.
"""
function finalize_function!(func_buf::Vector{UInt8}, cb::CodeBuilder,
                            debug_info::Vector{Vector{DebugAttrId}})
    # Append operation debug attrs to the function's debug info list
    # (which already contains the function-level debug attr)
    append!(debug_info[end], cb.debug_attrs)

    # Encode code length and append
    encode_varint!(func_buf, length(cb.buf))
    append!(func_buf, cb.buf)
end

#=============================================================================
 Optimization Hints
=============================================================================#

"""
    encode_tagged_value!(cb, value)

Encode a value with its type tag.
"""
function encode_tagged_value!(buf::Vector{UInt8}, type_table::TypeTable, value::Bool)
    push!(buf, AttributeTag.Bool)
    push!(buf, value)
end

function encode_tagged_value!(buf::Vector{UInt8}, type_table::TypeTable, value::Integer)
    push!(buf, AttributeTag.Integer)
    encode_typeid!(buf, I32(type_table))
    encode_varint!(buf, UInt32(value))
end

"""
Optimization hints for load/store operations.
- `latency`: Optional latency hint (1-10), or nothing for default
- `allow_tma`: Whether TMA (Tensor Memory Accelerator) is allowed (default: true)
"""
@kwdef struct LoadStoreHints
    latency::Union{Int, Nothing} = nothing
    allow_tma::Bool = true
end

"""
Optimization hints for load/store operations.
- `hints_by_arch`: List of (SM architecture, load/store hints) pairs
"""
struct OptimizationHints
    hints_by_arch::Vector{Tuple{String, LoadStoreHints}}
end

"""
    format_sm_arch(cap::VersionNumber) -> String

Format a compute capability VersionNumber as an SM architecture string.
E.g., `v"10.0"` → `"sm_100"`, `v"9.0-a"` → `"sm_90a"`.
"""
function format_sm_arch(cap::VersionNumber)
    cap.patch == 0 || throw(ArgumentError("unexpected patch version in sm_arch: $cap"))
    suffix = isempty(cap.prerelease) ? "" : join(cap.prerelease)
    "sm_$(cap.major)$(cap.minor)$(suffix)"
end

function make_load_store_hints(sm_arch::VersionNumber, version::VersionNumber,
                               hints::LoadStoreHints)
    # v13.3+ keys hints under "default", applying them to every architecture
    version >= v"13.3" && return OptimizationHints([("default", hints)])
    OptimizationHints([(format_sm_arch(sm_arch), hints)])
end

function encode_opattr_optimization_hints!(cb::CodeBuilder, hints::OptimizationHints)
    # Outer dictionary: arch -> hints_dict
    encode_varint!(cb.buf, length(hints.hints_by_arch))
    for (arch, load_store_hints) in hints.hints_by_arch
        arch_id = cb.string_table[arch]
        encode_varint!(cb.buf, arch_id.id)
        # Encode hints as inner dictionary (tagged)
        encode_load_store_hints_dict!(cb, load_store_hints)
    end
end

function encode_load_store_hints_dict!(cb::CodeBuilder, hints::LoadStoreHints)
    # Build list of (key, value) pairs for non-default hints
    items = Tuple{String, Any}[]
    hints.allow_tma || push!(items, ("allow_tma", false))
    isnothing(hints.latency) || push!(items, ("latency", hints.latency))

    # Encode dictionary
    push!(cb.buf, AttributeTag.Dictionary)
    encode_varint!(cb.buf, length(items))
    for (key, value) in items
        key_id = cb.string_table[key]
        encode_varint!(cb.buf, key_id.id)
        encode_tagged_value!(cb.buf, cb.type_table, value)
    end
end

"""
Kernel-level compilation hints (num_ctas, occupancy, num_worker_warps).
Encoded as a dictionary attribute in bytecode.
"""
@kwdef struct EntryHints
    num_ctas::Union{Int, Nothing} = nothing           # 1, 2, 4, 8, 16
    occupancy::Union{Int, Nothing} = nothing          # 1-32
    num_worker_warps::Union{Int, Nothing} = nothing   # 1, 2, 4, 8, 16, 32
end

function encode_entry_hints(writer::BytecodeWriter, sm_arch::VersionNumber, hints::EntryHints)
    validate_hint(:num_ctas, hints.num_ctas)
    validate_hint(:occupancy, hints.occupancy)
    validate_hint(:num_worker_warps, hints.num_worker_warps)

    # CTA clusters (num_cta_in_cga > 1) are a Blackwell feature. Older tileiras
    # versions rejected the bytecode for non-Blackwell targets; tileiras 13.3
    # silently accepts and ignores the hint, so emit our own clear error.
    if hints.num_ctas !== nothing && hints.num_ctas > 1 && sm_arch < v"10"
        throw(ArgumentError(
            "num_cta_in_cga > 1 requires Blackwell (sm_100+), but target is " *
            "$(format_sm_arch(sm_arch))"))
    end

    version = bytecode_version(writer)
    if hints.num_worker_warps !== nothing && version < v"13.3"
        throw(ArgumentError(
            "num_worker_warps requires Tile IR bytecode v13.3+, got v$version"))
    end
    # Older tileiras silently clamps other values to 4 or 8 warps.
    if hints.num_worker_warps !== nothing && hints.num_worker_warps ∉ (4, 8) && version < v"13.5"
        throw(ArgumentError(
            "num_worker_warps=$(hints.num_worker_warps) requires Tile IR bytecode v13.5+ " *
            "(only 4 and 8 are supported before), got v$version"))
    end

    # Build items list (only non-nothing values)
    items = Tuple{String, Int}[]
    isnothing(hints.num_ctas) || push!(items, ("num_cta_in_cga", hints.num_ctas))
    isnothing(hints.occupancy) || push!(items, ("occupancy", hints.occupancy))
    isnothing(hints.num_worker_warps) || push!(items, ("num_worker_warps_per_cta", hints.num_worker_warps))

    # Always emit optimization hints, even with an empty dict. Python cuTile emits
    # `optimization_hints=<sm_NNN = {}>` unconditionally so the CUBIN compiler
    # knows the target architecture. On v13.3+ the hints are keyed under
    # "default" instead, applying them to every architecture.
    arch = version >= v"13.3" ? "default" : format_sm_arch(sm_arch)

    buf = UInt8[]

    # Start with OptimizationHints tag
    push!(buf, AttributeTag.OptimizationHints)

    # Encode as architecture-specific dictionary
    # Format: num_archs, then for each arch: arch_id, dictionary
    encode_varint!(buf, 1)  # 1 architecture

    # Architecture string ID
    arch_id = writer.string_table[arch]
    encode_varint!(buf, arch_id.id)

    # Encode dictionary
    push!(buf, AttributeTag.Dictionary)
    encode_varint!(buf, length(items))
    for (key, value) in items
        key_id = writer.string_table[key]
        encode_varint!(buf, key_id.id)
        encode_tagged_value!(buf, writer.type_table, value)
    end

    return buf
end
