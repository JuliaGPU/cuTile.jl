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
    resolve_fpmodes!(ir, mode::FPMode; const_argtypes=nothing)

Append the `FPMode` of its `@fpmode` scope to every operation in `FPMODE_OPS`,
and delete the scope markers. `mode` applies outside any scope: the default
for a kernel, the mode of the `reduce` or `scan` for its combiner. Constant
kernel arguments in `const_argtypes` may be used as settings.
"""
function resolve_fpmodes!(ir::R.IR, mode::FPMode;
                          const_argtypes::Union{Vector{Any}, Nothing}=nothing)
    markers = Op[]
    resolve_fpmodes!(ir, ROOT, Pair{Op, FPMode}[Op(0) => mode], markers, const_argtypes)
    foreach(op -> R.erase!(ir, op), markers)
    return ir
end

# `scopes` holds the active scopes, innermost last, each as its `fpmode_begin` and its
# mode.
function resolve_fpmodes!(ir::R.IR, r::Region, scopes::Vector{Pair{Op, FPMode}},
                          markers, const_argtypes)
    for op in collect(R.ops(ir, r))
        k = R.kind(ir, op)
        if R.ownsregions(k)
            # The code after a branch is only in those of the scopes active
            # before it that every arm continuing there is still in. An arm can
            # leave a scope without reaching its end, by returning from a
            # function the scope is in, and once inlined, another arm may hold
            # the end instead.
            kept = length(scopes)
            for region in R.regions(ir, op)
                region_scopes = copy(scopes)
                resolve_fpmodes!(ir, region, region_scopes, markers, const_argtypes)
                if k == k"core.if" && plain_yield(ir, region)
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
        func = callee(ir, op)
        func === nothing && continue
        ops = R.operands(ir, op, :args)
        if func === Intrinsics.fpmode_begin
            parent = last(scopes[end])
            rm = fpmode_setting(ir, op, ops[1], const_argtypes)
            ftz = fpmode_setting(ir, op, ops[2], const_argtypes)
            rm isa Union{Rounding.T, Nothing} && ftz isa Union{Bool, Nothing} ||
                fpmode_error(ir, op, "invalid `@fpmode` setting: rounding_mode=$rm, flush_to_zero=$ftz")
            mode = FPMode(rm === nothing ? parent.rounding_mode :
                              convert_enum(RoundingMode, Integer(rm)),
                          something(ftz, parent.flush_to_zero))
            push!(scopes, op => mode)
            push!(markers, op)
        elseif func === Intrinsics.fpmode_end
            # Jumping into a scope, e.g. with `@goto`, skips its beginning.
            length(scopes) > 1 || fpmode_error(ir, op, "unbalanced `@fpmode` scope")
            pop!(scopes)
            push!(markers, op)
        else
            spec = get(FPMODE_OPS, func, nothing)
            spec === nothing && continue
            mode = last(scopes[end])
            append_operand!(ir, op, Literal(FPMode(spec.rm ? mode.rounding_mode : nothing,
                                                   spec.ftz && mode.flush_to_zero)))
        end
    end
end

# `op`, a call, with `x` as a further operand; it keeps its result.
function append_operand!(ir::R.IR, op::Op, @nospecialize(x))
    return R.replace!(ir, op, R.kind(ir, op), R.operands(ir, op)..., x;
                      attributes = R.attributes(ir, op), flags = R.flags(ir, op))
end

# The value of a setting of `fpmode_begin`, which must be a compile-time
# constant. Constant kernel arguments aren't part of the IR's argument types.
function fpmode_setting(ir::R.IR, op::Op, @nospecialize(x), const_argtypes)
    while true
        if x isa IRValue && const_argtypes !== nothing
            n = findfirst(==(x), kernel_args(ir))
            if n !== nothing && n <= length(const_argtypes)
                argtype = const_argtypes[n]
                argtype isa CC.Const && return argtype.val
            end
        end
        val = R.known_constant(ir, x)
        val === nothing || return something(val)
        # A setting selected by a branch on a constant, `flag ? a : b`, is
        # narrowed by a pi whose type doesn't carry the value.
        d = defining_op(ir, x)
        d !== nothing && R.kind(ir, d) == k"julia.pi" ||
            fpmode_error(ir, op, "`@fpmode` settings must be compile-time constants")
        x = R.operand(ir, d, :value)
    end
end

fpmode_error(ir::R.IR, op::Op, msg::String) =
    throw(CodegenErrors([CodegenError(msg, R.source_location(ir, op))]))
