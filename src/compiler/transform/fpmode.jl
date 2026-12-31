# Resolution of `@fpmode` scopes
#
# `@fpmode` runs its block in a scope of Julia's IR: an `EnterNode` whose scope
# is an `fpmode_scope` call, and an `Expr(:leave)` wherever control leaves the
# block. Structurization and the passes that merge, move or fuse operations
# would have to keep track of which scope each operation is in, so before they
# run, every operation that honours a floating-point mode gets the mode of its
# scope as a trailing `FPMode` operand, and the scopes are removed. CSE then
# only merges operations with equal modes, LICM hoists an operation together
# with its mode, and the FMA rules only fuse operations with equal modes, as in
# cuTile Python, where the mode is an attribute of each operation.

# The operations that take a mode, and the settings they honour. Those of
# `Core.Intrinsics` pass their mode on to the Tile IR intrinsic they are lowered
# to. `reduce` and `scan` pass it on to the combiner, which is compiled as a
# subprogram and can use either setting.
const FPMODE_OPS = IdDict{Any, @NamedTuple{rm::Bool, ftz::Bool}}(
    Core.Intrinsics.add_float    => (rm=true,  ftz=true),
    Core.Intrinsics.sub_float    => (rm=true,  ftz=true),
    Core.Intrinsics.mul_float    => (rm=true,  ftz=true),
    Core.Intrinsics.div_float    => (rm=true,  ftz=true),
    Core.Intrinsics.muladd_float => (rm=true,  ftz=true),
    Core.Intrinsics.sqrt_llvm    => (rm=true,  ftz=true),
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
    resolve_fpmodes!(ir::IRCode, mode::FPMode; const_argtypes=nothing) -> ir

Append the `FPMode` of its `@fpmode` scope to every operation in `FPMODE_OPS`,
and remove the scopes. `mode` applies outside any scope: the default for a
kernel, the mode of the `reduce` or `scan` for its combiner. Constant kernel
arguments in `const_argtypes` may be used as settings.
"""
function resolve_fpmodes!(ir::CC.IRCode, mode::FPMode;
                          const_argtypes::Union{Vector{Any}, Nothing}=nothing)
    # The scopes active at the start of each block, innermost last, each as the
    # index of its `EnterNode` and its mode. Every path to a block has entered
    # and left the same scopes, and only the last statement of a block does so.
    entry_scopes = Vector{Union{Nothing, Vector{Pair{Int, FPMode}}}}(nothing, length(ir.cfg.blocks))
    entry_scopes[1] = [0 => mode]
    worklist = [1]
    while !isempty(worklist)
        b = pop!(worklist)
        bb = ir.cfg.blocks[b]
        scopes = entry_scopes[b]
        for idx in bb.stmts
            apply_fpmode!(ir, idx, last(scopes[end]))
        end

        idx = last(bb.stmts)
        term = ir[SSAValue(idx)][:stmt]
        if is_fpmode_enter(ir, term)
            inner = refine_fpmode(ir, idx, last(scopes[end]), const_argtypes)
            scopes = [scopes; idx => inner]
            # The `fpmode_scope` call stays, as Julia forwards it to any
            # `current_scope()` in the block. DCE removes it if unused.
            remove_stmt!(ir, SSAValue(idx))
            # If the block may throw, the scope has a handler that only rethrows.
            term.catch_dest == 0 || CC.kill_edge!(ir, b, term.catch_dest)
        elseif Meta.isexpr(term, :leave)
            # It may also leave a `try` of the kernel's own. Structurization
            # rejects those at their `EnterNode`.
            scopes = filter(scope -> !(SSAValue(first(scope)) in term.args), scopes)
            remove_stmt!(ir, SSAValue(idx))
        end
        for succ in bb.succs
            entry_scopes[succ] === nothing || continue
            entry_scopes[succ] = scopes
            push!(worklist, succ)
        end
    end
    return ir
end

# The flags go too, or passes would keep the `nothing` for its side effects.
function remove_stmt!(ir::CC.IRCode, ssa::SSAValue)
    inst = ir[ssa]
    CC.setindex!(inst, nothing, :stmt)
    CC.setindex!(inst, Nothing, :type)
    CC.setindex!(inst, TOTAL_FLAGS, :flag)
    return
end

function apply_fpmode!(ir::CC.IRCode, idx::Int, mode::FPMode)
    stmt = ir[SSAValue(idx)][:stmt]
    Meta.isexpr(stmt, :call) || return
    spec = get(FPMODE_OPS, CC.singleton_type(CC.argextype(stmt.args[1], ir)), nothing)
    spec === nothing && return
    operand = FPMode(spec.rm ? mode.rounding_mode : nothing, spec.ftz && mode.flush_to_zero)
    CC.setindex!(ir[SSAValue(idx)], Expr(:call, stmt.args..., operand), :stmt)
    return
end

function is_fpmode_enter(ir::CC.IRCode, @nospecialize(stmt))
    stmt isa EnterNode && isdefined(stmt, :scope) && stmt.scope isa SSAValue || return false
    call = ir[stmt.scope][:stmt]
    return Meta.isexpr(call, :call) &&
           CC.singleton_type(CC.argextype(call.args[1], ir)) === Intrinsics.fpmode_scope
end

# The mode of the scope entered at `idx`, inside one with mode `parent`.
function refine_fpmode(ir::CC.IRCode, idx::Int, parent::FPMode, const_argtypes)
    settings = ir[ir[SSAValue(idx)][:stmt].scope][:stmt].args[2:3]
    rm, ftz = (fpmode_setting(ir, idx, op, const_argtypes) for op in settings)
    rm isa Union{Rounding.T, Nothing} && ftz isa Union{Bool, Nothing} ||
        fpmode_error(ir, idx, "invalid `@fpmode` setting: rounding_mode=$rm, flush_to_zero=$ftz")
    return FPMode(rm === nothing ? parent.rounding_mode : convert_enum(RoundingMode, Integer(rm)),
                  something(ftz, parent.flush_to_zero))
end

# The value of a setting of `fpmode_scope`, which must be a compile-time
# constant. Constant kernel arguments aren't part of the IR's argument types.
function fpmode_setting(ir::CC.IRCode, idx::Int, @nospecialize(op), const_argtypes)
    while true
        argtype = op isa Argument && const_argtypes !== nothing && op.n <= length(const_argtypes) ?
                  const_argtypes[op.n] : CC.argextype(op, ir)
        argtype isa CC.Const && return argtype.val
        argtype === Nothing && return nothing
        # A setting selected by a branch on a constant, `flag ? a : b`, is
        # narrowed by a `PiNode` whose type doesn't carry the value.
        stmt = op isa SSAValue ? ir[op][:stmt] : nothing
        stmt isa PiNode ||
            fpmode_error(ir, idx, "`@fpmode` settings must be compile-time constants")
        op = stmt.val
    end
end

function fpmode_error(ir::CC.IRCode, idx::Int, msg::String)
    # Without structurizing, statements keep their index.
    sci = StructuredIRCode(ir; structurize=false, validate=false)
    throw(CodegenErrors([CodegenError(msg, source_location(sci, idx))]))
end
