# Constant Analysis
#
# Tracks which SSA values have known constant scalar values. "Constant" here
# means the Tile is a splat of a single scalar — shape is recoverable from
# the SSA's type, so the analysis stores only the scalar (or ⊤).
#
# Implemented as a `ConstantAnalysis <: ForwardAnalysis{ConstantElement}` on
# the generic dataflow framework. The driver handles block walking, fixpoint
# iteration, and control-flow merges (`if`, `for`, `while` and `loop`) via
# the shared protocol.
#
# Consumed by `rewrite_patterns!` via `const_value`. Consumers go through
# the public query API (`const_value`); the dataflow framework is an
# implementation detail.

"""⊤ of the constant-analysis lattice: "known non-constant / conflicting merges"."""
struct ConstantTop end
const CONSTANT_TOP = ConstantTop()

"""
    ConstantElement

3-state lattice for constant analysis:

    nothing        — ⊥: not yet analysed (dict-absent return value)
    Number         — known splat-constant with this scalar value
    CONSTANT_TOP   — ⊤: known non-constant (or conflicting merges)
"""
const ConstantElement = Union{Nothing, Number, ConstantTop}

"""
    ConstantAnalysis

Forward analysis propagating "this Tile is a splat of a known scalar" facts
through straight-line code and structured control flow. Recognises:

- `Intrinsics.constant(shape, scalar, T)` — seeds from the scalar operand
- `Intrinsics.broadcast(x, _)`, `Intrinsics.reshape(x, _)` — pass-through
- `Intrinsics.exti`, `Intrinsics.trunci` — evaluates the integer conversion

Everything else → `CONSTANT_TOP`.
"""
struct ConstantAnalysis <: ForwardAnalysis{ConstantElement} end

bottom(::ConstantAnalysis) = nothing
top(::ConstantAnalysis) = CONSTANT_TOP

function tmerge(::ConstantAnalysis, a, b)
    a === nothing && return b
    b === nothing && return a
    a === CONSTANT_TOP && return CONSTANT_TOP
    b === CONSTANT_TOP && return CONSTANT_TOP
    # Identity, like `Const` in Julia's lattice: `==` merges `0.0` with `-0.0`,
    # and dispatches on extension scalar types in the frozen world.
    a === b ? a : CONSTANT_TOP
end

function operand_value(::ConstantAnalysis, r::DataflowResult, @nospecialize(op))
    op isa LatticeAnchor && return r[op]
    c = constant_operand(r.ir, op)
    c isa Number && return c
    CONSTANT_TOP
end

function transfer(a::ConstantAnalysis, r::DataflowResult, @nospecialize(func),
                  ops, ir::R.IR, ::Op)
    if func === Intrinsics.constant && length(ops) >= 2
        v = operand_value(a, r, ops[2])
        return v isa Number ? v : CONSTANT_TOP
    end
    if (func === Intrinsics.broadcast || func === Intrinsics.reshape) &&
       length(ops) >= 1
        return operand_value(a, r, ops[1])
    end
    # Evaluate integer conversions instead of passing the source scalar
    # through. Signedness and the destination type can both change its value.
    if func === Intrinsics.exti
        length(ops) >= 3 || return CONSTANT_TOP
        v = operand_value(a, r, ops[1])
        src_T = bitinteger_eltype(R.operand_type(ir, ops[1]))
        dst_T = bitinteger_eltype(constant_operand(ir, ops[2]))
        signedness = constant_operand(ir, ops[3])
        (v isa Integer && src_T !== nothing && dst_T !== nothing &&
         bitinteger_width(src_T) <= bitinteger_width(dst_T)) || return CONSTANT_TOP
        if signedness === Signedness.Signed
            source_signed = true
        elseif signedness === Signedness.Unsigned
            source_signed = false
        else
            return CONSTANT_TOP
        end
        value = interpret_integer(v, bitinteger_width(src_T), source_signed)
        return convert(dst_T,
                       interpret_integer(value, bitinteger_width(dst_T), dst_T <: Signed))
    end
    if func === Intrinsics.trunci
        length(ops) >= 2 || return CONSTANT_TOP
        v = operand_value(a, r, ops[1])
        src_T = bitinteger_eltype(R.operand_type(ir, ops[1]))
        dst_T = bitinteger_eltype(constant_operand(ir, ops[2]))
        (v isa Integer && src_T !== nothing && dst_T !== nothing &&
         bitinteger_width(src_T) >= bitinteger_width(dst_T)) || return CONSTANT_TOP
        value = interpret_integer(v, bitinteger_width(dst_T), dst_T <: Signed)
        return convert(dst_T, value)
    end
    # `getfield(getfield(arg::TileArray, :strides), 1)` for an array with
    # `ArraySpec` `contiguous=true` is statically `1` (Julia column-major
    # convention: the first dimension is unit-stride). Mirrors the
    # `make_tensor_view` codegen, which already inlines the literal `1` for
    # the contiguous stride. Without this, gather/scatter offset
    # computations leave a runtime `muli(idx, stride1)` that the algebra
    # rules can't fold.
    if func === Base.getfield
        ref = decode_tilearray_field(ir, ops)
        v = ref === nothing ? nothing : tilearray_field_constant(ref)
        v !== nothing && return v
    end
    CONSTANT_TOP
end

function interpret_integer(value::Integer, width::Int, signed::Bool)
    modulus = big(1) << width
    bits = mod(BigInt(value), modulus)
    signed && bits >= modulus >> 1 ? bits - modulus : bits
end

# Project fields fixed by the `ArraySpec`: singleton sizes/strides and the
# contiguous first stride are one.
function tilearray_field_constant(ref::TileArrayFieldRef)
    ref.index isa Int || return nothing
    if ref.field === :sizes && ref.spec.singleton[ref.index]
        return eltype(fieldtype(ref.T, :sizes))(1)
    elseif ref.field === :strides &&
           ((ref.index == 1 && ref.spec.contiguous) || ref.spec.singleton[ref.index])
        return eltype(fieldtype(ref.T, :strides))(1)
    end
    return nothing
end

#=============================================================================
 Public query API
=============================================================================#

"""
    ConstantInfo

Result of running constant analysis. Consumers query it via `const_value`;
the underlying lattice representation is an implementation detail.
"""
const ConstantInfo = DataflowResult{ConstantAnalysis, ConstantElement}

"""
    analyze_constants(ir) -> ConstantInfo

Run forward constant analysis on `ir`.
"""
analyze_constants(ir::R.IR) = analyze_or_give_up(ConstantAnalysis(), ir)::ConstantInfo

"""
    const_value(info, op) -> Number | nothing

Resolve an operand to its scalar constant value, or `nothing` if unknown /
non-constant. Accepts raw numeric operands, QuoteNodes, and the results of
operations (resolved through the `ConstantInfo` result). When called with
`nothing` (no analysis result supplied), returns the scalar only for raw
literal operands — values are treated as non-constant.
"""
function const_value(info::ConstantInfo, @nospecialize(op))
    op isa Number && return op
    op isa QuoteNode && op.value isa Number && return op.value
    op isa Literal && return const_value(info, op.value)
    if op isa IRValue && defining_op(info.ir, op) !== nothing
        v = info[op]
        return v isa Number ? v : nothing
    end
    nothing
end

function const_value(::Nothing, @nospecialize(op))
    op isa Literal && return const_value(nothing, op.value)
    op isa Number && return op
    op isa QuoteNode && op.value isa Number && return op.value
    nothing
end
