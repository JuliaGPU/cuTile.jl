# Julia throw lowering

"""Return `Some(x)` when `x` can be reconstructed without runtime values."""
function throw_constant(ir::R.IR, @nospecialize(x))
    if x isa IRValue
        op = defining_op(ir, x)
        op === nothing && return nothing
        func = callee(ir, op)
        func === nothing && return nothing
        args = R.operands(ir, op, :args)
        if func === Core.tuple
            vals = Any[]
            for arg in args
                val = throw_constant(ir, arg)
                val === nothing && return nothing
                push!(vals, something(val))
            end
            return Some(Tuple(vals))
        elseif func === Intrinsics.format_string
            vals = Any[]
            for arg in args
                val = throw_constant(ir, arg)
                val === nothing && return nothing
                push!(vals, something(val))
            end
            return Some(string(vals...))
        end
        return nothing
    else
        return R.known_constant(ir, x)
    end
end

function thrown_type(ir::R.IR, @nospecialize(exception))
    exception isa IRValue && return CC.widenconst(R.type(ir, exception))
    T = R.operand_type(ir, exception)
    return T === Any ? Exception : T
end

"""
Best-effort reconstruction of an exception from its optimized constructor.
Only constructors Julia marked removable are evaluated at compile time.
"""
function thrown_exception(ir::R.IR, @nospecialize(exception))
    direct = throw_constant(ir, exception)
    direct !== nothing && something(direct) isa Exception && return something(direct)
    exception isa IRValue || return nothing

    op = defining_op(ir, exception)
    op === nothing && return nothing
    (R.flags(ir, op) & CC.IR_FLAGS_REMOVABLE) == CC.IR_FLAGS_REMOVABLE || return nothing

    T = thrown_type(ir, exception)
    T isa Type && T <: Exception || return nothing

    args = if R.kind(ir, op) == k"julia.new"
        R.operands(ir, op, :args)
    else
        func = callee(ir, op)
        func === nothing && return nothing
        call_args = R.operands(ir, op, :args)
        func === T || return nothing
        call_args
    end

    vals = Any[]
    for arg in args
        val = throw_constant(ir, arg)
        val === nothing && return nothing
        push!(vals, something(val))
    end
    try
        return T(vals...)
    catch
        return nothing
    end
end

function exception_message(ir::R.IR, @nospecialize(exception))
    if thrown_type(ir, exception) === MethodError && exception isa IRValue
        op = defining_op(ir, exception)
        if op !== nothing
            args = if R.kind(ir, op) == k"julia.new"
                R.operands(ir, op, :args)
            else
                callee(ir, op) === nothing ? Any[] : R.operands(ir, op, :args)
            end
            if length(args) >= 2 && args[2] isa IRValue
                tuple_op = defining_op(ir, args[2])
                if callee(ir, tuple_op) === Core.tuple
                    margs = Any[args[1]]
                    append!(margs, R.operands(ir, tuple_op, :args))
                    return method_error_message(ir, margs)
                end
            end
        end
    end

    ex = thrown_exception(ir, exception)
    if ex !== nothing
        # `invokelatest`: the compiler runs in the world frozen at `__init__`,
        # older than the `showerror` of an exception type defined later.
        return Base.invokelatest(sprint, showerror, ex)
    end

    T = thrown_type(ir, exception)
    return T isa Type && T <: Exception ? "$(T) was thrown" : "exception was thrown"
end

function method_error_message(ir::R.IR, args)
    isempty(args) && return "Unsupported function call during Tile IR compilation"
    func = throw_constant(ir, args[1])
    funcstr = func === nothing ? string(args[1]) : string(something(func))
    argtypes = Any[R.operand_type(ir, arg) for arg in args[2:end]]
    typestr = isempty(argtypes) ? "" : " with argument types ($(join(argtypes, ", ")))"
    return "Unsupported function call during Tile IR compilation: $funcstr$typestr has no Tile IR equivalent"
end

# Builtins that call no other function always return or throw, so one inferred
# `Union{}` throws: `getfield` on a tuple with a constant index out of bounds, or
# a failing `typeassert`. Julia can't be asked: before 1.13 it claims that
# builtins like `invoke` terminate too.
const FIRST_ORDER_BUILTINS = (getfield, typeassert)
is_first_order(@nospecialize(func)) = any(f -> f === func, FIRST_ORDER_BUILTINS)

"""
Message for a call inferred as `Union{}` that provably throws: Julia evaluated
it at compile time on constant arguments and saw it throw. The evaluation is
repeated to recover the exception, under the conditions Julia applies to it:
constant arguments, foldable effects and the world inference ran in. Returns
`nothing` without that evidence.
"""
function bottom_call_message(ir::R.IR, op::Op, func, args,
                             world::Union{UInt, Nothing},
                             const_argtypes::Union{Vector{Any}, Nothing})
    world === nothing && return nothing
    # Julia can't tell the effects of the function a higher-order builtin calls.
    func isa Core.Builtin && !is_first_order(func) && return nothing
    vals = Any[]
    for arg in args
        # Constant kernel arguments aren't part of the IR's argument types.
        n = arg isa IRValue && const_argtypes !== nothing ?
            findfirst(==(arg), kernel_args(ir)) : nothing
        val = if n !== nothing && n <= length(const_argtypes) && const_argtypes[n] isa CC.Const
            Some(const_argtypes[n].val)
        else
            R.known_constant(ir, arg)
        end
        val === nothing && return nothing
        push!(vals, something(val))
    end
    T = Tuple{map(Core.Typeof, vals)...}
    # Julia evaluates the native method that the resolved one's signature
    # dispatches to (for an overlay, the method it overlays). Dispatch on the
    # values must pick that one too, which it does not for e.g.
    # `invoke(f, Tuple{Signed}, x)`.
    if R.kind(ir, op) == k"julia.invoke"
        mi = R.attributes(ir, op).target
        mi isa Core.CodeInstance && (mi = mi.def)
        mi isa Core.MethodInstance && mi.def isa Method || return nothing
        target = Base._which(mi.def.sig; world, raise=false)
        match = Base._which(Tuple{Core.Typeof(func), T.parameters...}; world, raise=false)
        target !== nothing && match !== nothing && target.method === match.method ||
            return nothing
    end
    CC.is_foldable(Base.infer_effects(func, T; world), true) || return nothing
    err = try
        Base.invoke_in_world(world, func, vals...)
        return nothing
    catch err
        err
    end
    try
        return Base.invokelatest(sprint, showerror, err)
    catch
        return "$(typeof(err)) was thrown"
    end
end

function builtin_throw_message(ir::R.IR, func, args)
    is_first_order(func) || return nothing
    argtypes = join(("::$(R.operand_type(ir, arg))" for arg in args), ", ")
    return "$func($argtypes) throws"
end

"""
    lower_throws!(ir; world=nothing, const_argtypes=nothing)

Lower Julia throws to `tile.throw` before optimization. A throw in the root
region is unavoidable after Julia simplifies the CFG, so report it at compile
time. Throws in nested regions fail at runtime.

Julia can leave a call inferred as `Union{}` followed by `unreachable`.
Lower the call if it throws on its constant arguments in `world`, or if it
is a `getfield` or `typeassert`. Do this before other passes rely on effects
from an overlay that might return normally where Base throws. RegionIR's
dead-code elimination keeps any remaining `Union{}` calls for codegen to
reject.
"""
function lower_throws!(ir::R.IR; world::Union{UInt, Nothing}=nothing,
                       const_argtypes::Union{Vector{Any}, Nothing}=nothing)
    R.walk(ir) do op
        func = callee(ir, op)
        func === nothing && return
        args = R.operands(ir, op, :args)
        message = if func === throw
            length(args) == 1 || return
            exception_message(ir, args[1])
        elseif @static isdefined(Core, :throw_methoderror) && func === Core.throw_methoderror
            method_error_message(ir, args)
        elseif length(R.results(ir, op)) == 1 && R.type(ir, result(ir, op)) === Union{}
            replayed = bottom_call_message(ir, op, func, args, world, const_argtypes)
            replayed === nothing ? builtin_throw_message(ir, func, args) : replayed
        else
            return
        end
        message === nothing && return
        runtime = parent(ir, op) != ROOT
        R.replace!(ir, op, K_THROW; attributes = (; message, runtime), types = ())
    end
    return ir
end
