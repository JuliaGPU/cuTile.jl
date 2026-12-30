# Julia throw lowering

"""Return `Some(x)` when `x` can be reconstructed without runtime values."""
function throw_constant(sci::StructuredIRCode, def_index, @nospecialize(x))
    if x isa QuoteNode
        return Some(x.value)
    elseif x isa GlobalRef
        return IRStructurizer.const_value(sci, x)
    elseif x isa SSAValue
        inst = def(def_index, x)
        inst === nothing && return nothing
        stmt = inst[:stmt]
        # Julia 1.11 can keep a reference to a global as a separate statement.
        stmt isa GlobalRef && return throw_constant(sci, def_index, stmt)
        call = resolve_call(inst.block, stmt)
        call === nothing && return nothing
        func, args = call
        if func === Core.tuple
            vals = Any[]
            for arg in args
                val = throw_constant(sci, def_index, arg)
                val === nothing && return nothing
                push!(vals, something(val))
            end
            return Some(Tuple(vals))
        elseif func === Intrinsics.format_string || func === string
            vals = Any[]
            for arg in args
                val = throw_constant(sci, def_index, arg)
                val === nothing && return nothing
                push!(vals, something(val))
            end
            # `invokelatest`: the compiler runs in the world frozen at `__init__`,
            # older than the `show` of a type defined later.
            return Some(Base.invokelatest(string, vals...))
        end
        return nothing
    elseif x isa Union{Argument, BlockArgument, Expr}
        return nothing
    else
        return Some(x)
    end
end

function thrown_type(block::Block, @nospecialize(exception))
    if exception isa QuoteNode
        return typeof(exception.value)
    elseif !(exception isa Union{SSAValue, Argument, BlockArgument, Expr, GlobalRef})
        return typeof(exception)
    end
    T = value_type(block, exception)
    T === nothing && return Exception
    return CC.widenconst(T)
end

"""
Best-effort reconstruction of an exception from its optimized constructor.
Only constructors Julia marked removable are evaluated at compile time.
"""
function thrown_exception(sci::StructuredIRCode, def_index, block::Block,
                          @nospecialize(exception))
    direct = throw_constant(sci, def_index, exception)
    direct !== nothing && something(direct) isa Exception && return something(direct)
    exception isa SSAValue || return nothing

    inst = def(def_index, exception)
    inst === nothing && return nothing
    flag = inst[:flag]
    (flag & CC.IR_FLAGS_REMOVABLE) == CC.IR_FLAGS_REMOVABLE || return nothing

    stmt = inst[:stmt]
    T = thrown_type(block, exception)
    T isa Type && T <: Exception || return nothing

    args = if stmt isa Expr && stmt.head === :new
        stmt.args[2:end]
    else
        call = resolve_call(inst.block, stmt)
        call === nothing && return nothing
        func, call_args = call
        func === T || return nothing
        call_args
    end

    vals = Any[]
    for arg in args
        val = throw_constant(sci, def_index, arg)
        val === nothing && return nothing
        push!(vals, something(val))
    end
    try
        return T(vals...)
    catch
        return nothing
    end
end

function exception_message(sci::StructuredIRCode, def_index, block::Block,
                           @nospecialize(exception))
    if thrown_type(block, exception) === MethodError && exception isa SSAValue
        inst = def(def_index, exception)
        if inst !== nothing
            stmt = inst[:stmt]
            args = if stmt isa Expr && stmt.head === :new
                stmt.args[2:end]
            else
                call = resolve_call(inst.block, stmt)
                call === nothing ? Any[] : last(call)
            end
            if length(args) >= 2 && args[2] isa SSAValue
                tuple_inst = def(def_index, args[2])
                tuple_call = tuple_inst === nothing ? nothing :
                             resolve_call(tuple_inst.block, tuple_inst[:stmt])
                if tuple_call !== nothing && first(tuple_call) === Core.tuple
                    call_args = Any[args[1]]
                    append!(call_args, last(tuple_call))
                    return method_error_message(sci, def_index, block, call_args)
                end
            end
        end
    end

    ex = thrown_exception(sci, def_index, block, exception)
    if ex !== nothing
        # `invokelatest`: the compiler runs in the world frozen at `__init__`,
        # older than the `showerror` of an exception type defined later.
        return Base.invokelatest(sprint, showerror, ex)
    end

    T = thrown_type(block, exception)
    return T isa Type && T <: Exception ? "$(T) was thrown" : "exception was thrown"
end

function method_error_message(sci::StructuredIRCode, def_index, block::Block, args)
    isempty(args) && return "Unsupported function call during Tile IR compilation"
    func = throw_constant(sci, def_index, args[1])
    funcstr = func === nothing ? string(args[1]) : string(something(func))
    argtypes = Any[value_type(block, arg) for arg in args[2:end]]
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
function bottom_call_message(sci::StructuredIRCode, stmt::Expr, func, args,
                             world::Union{UInt, Nothing},
                             const_argtypes::Union{Vector{Any}, Nothing})
    world === nothing && return nothing
    # Julia can't tell the effects of the function a higher-order builtin calls.
    func isa Core.Builtin && !is_first_order(func) && return nothing
    vals = Any[]
    for arg in args
        # Constant kernel arguments aren't part of the IR's argument types.
        val = if arg isa Argument && const_argtypes !== nothing &&
                 arg.n <= length(const_argtypes) && const_argtypes[arg.n] isa CC.Const
            Some(const_argtypes[arg.n].val)
        else
            IRStructurizer.const_value(sci, arg)
        end
        val === nothing && return nothing
        push!(vals, something(val))
    end
    T = Tuple{map(Core.Typeof, vals)...}
    # Julia evaluates the native method that the resolved one's signature
    # dispatches to (for an overlay, the method it overlays). Dispatch on the
    # values must pick that one too, which it does not for e.g.
    # `invoke(f, Tuple{Signed}, x)`.
    if stmt.head === :invoke
        mi = stmt.args[1]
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

function builtin_throw_message(block::Block, func, args)
    is_first_order(func) || return nothing
    argtypes = join(("::$(value_type(block, arg))" for arg in args), ", ")
    return "$func($argtypes) throws"
end

"""
    lower_throws!(sci; world=nothing, const_argtypes=nothing)

Canonicalize Julia throws before normal optimization and codegen. Throws nested
in structured control flow remain runtime failures. A throw in the entry block
is unavoidable after Julia's CFG simplification and becomes a collected
compile-time diagnostic.

Julia leaves a call that it evaluated on constant arguments (in `world`) and
saw throw as a call inferred `Union{}`, followed by `unreachable`. That call,
or a `getfield`, `typeassert` or intrinsic call inferred `Union{}`, is lowered
like a `throw` too. Left in place, it could be removed, silently skipping the
rest of its path: its effects may come from an overlay that does not throw where
Base's method does. Any other `Union{}` call that cannot be shown to throw is
kept for codegen to reject.
"""
function lower_throws!(sci::StructuredIRCode; world::Union{UInt, Nothing}=nothing,
                       const_argtypes::Union{Vector{Any}, Nothing}=nothing)
    def_index = defs(sci)
    for block in eachblock(sci)
        runtime = block !== sci.entry
        for inst in instructions(block)
            stmt = inst[:stmt]
            call = resolve_call(block, stmt)
            call === nothing && continue
            func, args = call
            message = if func === throw
                length(args) == 1 || continue
                exception_message(sci, def_index, block, args[1])
            elseif @static isdefined(Core, :throw_methoderror) && func === Core.throw_methoderror
                method_error_message(sci, def_index, block, args)
            elseif is_unmatched_intrinsic(func, inst[:type])
                # Before 1.12, Julia keeps the call instead of inserting `throw_methoderror`.
                method_error_message(sci, def_index, block, Any[func; args])
            elseif inst[:type] === Union{}
                replayed = bottom_call_message(sci, stmt, func, args, world, const_argtypes)
                replayed === nothing ? builtin_throw_message(block, func, args) : replayed
            else
                continue
            end
            if message === nothing
                # It doesn't return normally, whatever the effects claim.
                inst[:flag] &= ~CC.IR_FLAG_NOTHROW
                continue
            end
            inst[:stmt] = ThrowNode(message, runtime)
            inst[:flag] = CC.flags_for_effects(CC.EFFECTS_THROWS)
        end
    end
    return sci
end
