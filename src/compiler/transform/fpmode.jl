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
    Intrinsics.exp    => (rm=true,  ftz=false),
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
    resolve_fpmodes!(sci, sci.entry, [0 => mode], markers, const_argtypes)
    for (block, inst) in markers
        delete!(block, inst)
    end
    return sci
end

# `scopes` holds the active scopes, innermost last, each as the SSA index of its
# `fpmode_begin` and its mode.
function resolve_fpmodes!(sci::StructuredIRCode, block::Block,
                          scopes::Vector{Pair{Int, FPMode}}, markers, const_argtypes)
    for inst in instructions(block)
        stmt = inst[:stmt]
        if stmt isa ControlFlowOp
            # The code after a branch is only in those of the scopes active
            # before it that every arm continuing there is still in. An arm can
            # leave a scope without reaching its end, by returning from a
            # function the scope is in, and once inlined, another arm may hold
            # the end instead.
            kept = length(scopes)
            for region in blocks(stmt)
                region_scopes = copy(scopes)
                resolve_fpmodes!(sci, region, region_scopes, markers, const_argtypes)
                if stmt isa IfOp && region.terminator isa YieldOp
                    n = 0
                    while n < min(kept, length(region_scopes)) && region_scopes[n+1] === scopes[n+1]
                        n += 1
                    end
                    kept = n
                end
            end
            resize!(scopes, kept)
            continue
        end
        call = resolve_call(block, inst)
        call === nothing && continue
        func, ops = call
        if func === Intrinsics.fpmode_begin
            parent = last(scopes[end])
            rm = fpmode_setting(sci, inst, ops[1], const_argtypes)
            ftz = fpmode_setting(sci, inst, ops[2], const_argtypes)
            rm isa Union{Rounding.T, Nothing} && ftz isa Union{Bool, Nothing} ||
                fpmode_error(sci, inst, "invalid `@fpmode` setting: rounding_mode=$rm, flush_to_zero=$ftz")
            mode = FPMode(rm === nothing ? parent.rounding_mode :
                              convert_enum(RoundingMode, Integer(rm)),
                          something(ftz, parent.flush_to_zero))
            push!(scopes, inst.ssa_idx => mode)
            push!(markers, (block, inst))
        elseif func === Intrinsics.fpmode_end
            # Jumping into a scope, e.g. with `@goto`, skips its beginning.
            length(scopes) > 1 || fpmode_error(sci, inst, "unbalanced `@fpmode` scope")
            pop!(scopes)
            push!(markers, (block, inst))
        else
            spec = get(FPMODE_OPS, func, nothing)
            spec === nothing && continue
            mode = last(scopes[end])
            push!(stmt.args, FPMode(spec.rm ? mode.rounding_mode : nothing,
                                    spec.ftz && mode.flush_to_zero))
        end
    end
end

# The value of a setting of `fpmode_begin`, which must be a compile-time
# constant. Constant kernel arguments aren't part of the IR's argument types.
function fpmode_setting(sci::StructuredIRCode, inst::Instruction, @nospecialize(op),
                        const_argtypes)
    while true
        if op isa Argument && const_argtypes !== nothing && op.n <= length(const_argtypes)
            argtype = const_argtypes[op.n]
            argtype isa CC.Const && return argtype.val
        end
        val = IRStructurizer.const_value(sci, op)
        val === nothing || return something(val)
        # A setting selected by a branch on a constant, `flag ? a : b`, is
        # narrowed by a `PiNode` whose type doesn't carry the value.
        d = op isa SSAValue ? def(sci, op) : nothing
        d !== nothing && d[:stmt] isa PiNode ||
            fpmode_error(sci, inst, "`@fpmode` settings must be compile-time constants")
        op = d[:stmt].val
    end
end

fpmode_error(sci::StructuredIRCode, inst::Instruction, msg::String) =
    throw(CodegenErrors([CodegenError(msg, source_location(sci, inst.ssa_idx))]))
