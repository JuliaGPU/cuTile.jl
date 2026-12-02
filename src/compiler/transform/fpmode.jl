# Resolution of `@fpmode` scopes
#
# `@fpmode` brackets code with `fpmode_begin`/`fpmode_end` markers. Passes that
# merge, move or fuse operations would have to keep track of which scope each
# operation is in, so before they run, every operation that honours a
# floating-point mode gets the mode of its scope as a trailing `FPMode`
# operand, and the markers are deleted. CSE then only merges operations with
# equal modes, LICM hoists an operation together with its mode, and the FMA
# rules only fuse operations with equal modes, as in cuTile Python, where the
# mode is an attribute of each operation.

# The operations that take a mode: their number of operands, including the
# optional ones, the settings they honour, and the defaults of the optional
# operands, which are filled in so that the mode is always the last operand.
# `reduce` and `scan` pass their mode on to the combiner, which is compiled as
# a subprogram and can use either setting.
const FPMODE_OPS = IdDict{Any, @NamedTuple{nargs::Int, rm::Bool, ftz::Bool, defaults::Tuple}}(
    Intrinsics.addf   => (nargs=2, rm=true,  ftz=true,  defaults=()),
    Intrinsics.subf   => (nargs=2, rm=true,  ftz=true,  defaults=()),
    Intrinsics.mulf   => (nargs=2, rm=true,  ftz=true,  defaults=()),
    Intrinsics.divf   => (nargs=2, rm=true,  ftz=true,  defaults=()),
    Intrinsics.fma    => (nargs=3, rm=true,  ftz=true,  defaults=()),
    Intrinsics.sqrt   => (nargs=1, rm=true,  ftz=true,  defaults=()),
    Intrinsics.tanh   => (nargs=1, rm=true,  ftz=false, defaults=()),
    Intrinsics.exp2   => (nargs=1, rm=false, ftz=true,  defaults=()),
    Intrinsics.rsqrt  => (nargs=1, rm=false, ftz=true,  defaults=()),
    Intrinsics.maxf   => (nargs=3, rm=false, ftz=true,  defaults=(false,)),
    Intrinsics.minf   => (nargs=3, rm=false, ftz=true,  defaults=(false,)),
    Intrinsics.reduce => (nargs=4, rm=true,  ftz=true,  defaults=()),
    Intrinsics.scan   => (nargs=5, rm=true,  ftz=true,  defaults=(false,)),
)

"""
    resolve_fpmodes!(sci, mode::FPMode; const_argtypes=nothing)

Append the `FPMode` of its `@fpmode` scope to every operation in `FPMODE_OPS`,
and delete the scope markers. `mode` applies outside any scope: the default
for a kernel, the mode of the `reduce` or `scan` for its combiner. Constant
kernel arguments in `const_argtypes` may be used as settings.
"""
function resolve_fpmodes!(sci::StructuredIRCode, mode::FPMode;
                          const_argtypes::Union{Vector{Any}, Nothing}=nothing)
    markers = Tuple{Block, Instruction}[]
    resolve_fpmodes!(sci, sci.entry, FPMode[mode], markers, const_argtypes)
    for (block, inst) in markers
        delete!(block, inst)
    end
    return sci
end

function resolve_fpmodes!(sci::StructuredIRCode, block::Block, stack::Vector{FPMode},
                          markers, const_argtypes)
    for inst in instructions(block)
        stmt = inst[:stmt]
        if stmt isa ControlFlowOp
            # A region gets a copy of the stack: a scope that begins in a
            # region without ending there lost its `fpmode_end` to an early
            # exit, and doesn't extend past the region.
            for region in blocks(stmt)
                resolve_fpmodes!(sci, region, copy(stack), markers, const_argtypes)
            end
            continue
        end
        call = resolve_call(block, inst)
        call === nothing && continue
        func, ops = call
        if func === Intrinsics.fpmode_begin
            parent = stack[end]
            rm = fpmode_setting(sci, ops[1], const_argtypes)
            ftz = fpmode_setting(sci, ops[2], const_argtypes)
            rm isa Union{Rounding.T, Nothing} && ftz isa Union{Bool, Nothing} ||
                throw(IRError("invalid `@fpmode` setting: rounding_mode=$rm, flush_to_zero=$ftz"))
            push!(stack, FPMode(rm === nothing ? parent.rounding_mode :
                                    convert_enum(RoundingMode, Integer(rm)),
                                something(ftz, parent.flush_to_zero)))
            push!(markers, (block, inst))
        elseif func === Intrinsics.fpmode_end
            pop!(stack)
            push!(markers, (block, inst))
        else
            spec = get(FPMODE_OPS, func, nothing)
            spec === nothing && continue
            mode = stack[end]
            nmissing = spec.nargs - length(ops)
            append!(stmt.args, spec.defaults[end-nmissing+1:end])
            push!(stmt.args, FPMode(spec.rm ? mode.rounding_mode : nothing,
                                    spec.ftz && mode.flush_to_zero))
        end
    end
end

# The value of a setting of `fpmode_begin`, which must be a compile-time
# constant. Constant kernel arguments aren't part of the IR's argument types.
function fpmode_setting(sci::StructuredIRCode, @nospecialize(op), const_argtypes)
    if op isa Argument && const_argtypes !== nothing && op.n <= length(const_argtypes)
        argtype = const_argtypes[op.n]
        argtype isa CC.Const && return argtype.val
    end
    return @something IRStructurizer.const_value(sci, op) throw(
        IRError("`@fpmode` settings must be compile-time constants"))
end
