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

# The operations that take a mode, and the settings they honour. `reduce` and
# `scan` pass their mode on to the combiner, which is compiled as a subprogram
# and can use either setting.
const FPMODE_OPS = IdDict{Any, @NamedTuple{rm::Bool, ftz::Bool}}(
    Intrinsics.addf   => (rm=true,  ftz=true),
    Intrinsics.subf   => (rm=true,  ftz=true),
    Intrinsics.mulf   => (rm=true,  ftz=true),
    Intrinsics.divf   => (rm=true,  ftz=true),
    Intrinsics.fma    => (rm=true,  ftz=true),
    Intrinsics.sqrt   => (rm=true,  ftz=true),
    Intrinsics.tanh   => (rm=true,  ftz=false),
    Intrinsics.exp2   => (rm=false, ftz=true),
    Intrinsics.rsqrt  => (rm=false, ftz=true),
    Intrinsics.maxf   => (rm=false, ftz=true),
    Intrinsics.minf   => (rm=false, ftz=true),
    Intrinsics.reduce => (rm=true,  ftz=true),
    Intrinsics.scan   => (rm=true,  ftz=true),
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
            # The code after a branch is only in the scopes that every arm
            # continuing there is still in. An arm can leave a scope without
            # reaching its end, by returning from a function the scope is in,
            # and once inlined, the other arm may hold the end instead.
            exits = Vector{FPMode}[]
            for region in blocks(stmt)
                region_stack = copy(stack)
                resolve_fpmodes!(sci, region, region_stack, markers, const_argtypes)
                stmt isa IfOp && region.terminator isa YieldOp && push!(exits, region_stack)
            end
            isempty(exits) || resize!(stack, common_prefix_length(exits))
            continue
        end
        call = resolve_call(block, inst)
        call === nothing && continue
        func, ops = call
        if func === Intrinsics.fpmode_begin
            parent = stack[end]
            rm = fpmode_setting(sci, inst, ops[1], const_argtypes)
            ftz = fpmode_setting(sci, inst, ops[2], const_argtypes)
            rm isa Union{Rounding.T, Nothing} && ftz isa Union{Bool, Nothing} ||
                fpmode_error(sci, inst, "invalid `@fpmode` setting: rounding_mode=$rm, flush_to_zero=$ftz")
            push!(stack, FPMode(rm === nothing ? parent.rounding_mode :
                                    convert_enum(RoundingMode, Integer(rm)),
                                something(ftz, parent.flush_to_zero)))
            push!(markers, (block, inst))
        elseif func === Intrinsics.fpmode_end
            # Jumping into a scope, e.g. with `@goto`, skips its beginning.
            length(stack) > 1 || fpmode_error(sci, inst, "unbalanced `@fpmode` scope")
            pop!(stack)
            push!(markers, (block, inst))
        else
            spec = get(FPMODE_OPS, func, nothing)
            spec === nothing && continue
            mode = stack[end]
            push!(stmt.args, FPMode(spec.rm ? mode.rounding_mode : nothing,
                                    spec.ftz && mode.flush_to_zero))
        end
    end
end

function common_prefix_length(stacks)
    n = minimum(length, stacks)
    while !all(s -> view(s, 1:n) == view(first(stacks), 1:n), stacks)
        n -= 1
    end
    return n
end

# The value of a setting of `fpmode_begin`, which must be a compile-time
# constant. Constant kernel arguments aren't part of the IR's argument types.
function fpmode_setting(sci::StructuredIRCode, inst::Instruction, @nospecialize(op),
                        const_argtypes)
    # A setting selected by a branch on a constant, `flag ? a : b`
    while op isa SSAValue
        d = def(sci, op)
        d !== nothing && d[:stmt] isa PiNode || break
        op = d[:stmt].val
    end
    if op isa Argument && const_argtypes !== nothing && op.n <= length(const_argtypes)
        argtype = const_argtypes[op.n]
        argtype isa CC.Const && return argtype.val
    end
    return @something IRStructurizer.const_value(sci, op) fpmode_error(
        sci, inst, "`@fpmode` settings must be compile-time constants")
end

fpmode_error(sci::StructuredIRCode, inst::Instruction, msg::String) =
    throw(CodegenErrors([CodegenError(msg, source_location(sci, inst.ssa_idx))]))
