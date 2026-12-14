# expression emission

"""
    emit_new!(ctx, op, result_type) -> Union{CGVal, Nothing}

Emit bytecode for a `julia.new` (struct construction).

In Tile IR codegen, ghost types and zero-volume tiles have no runtime
representation. Other struct construction is unsupported.
"""
function emit_new!(ctx::CGCtx, op::Op, @nospecialize(result_type))
    T = CC.widenconst(result_type)
    is_ghost_type(T) && return ghost_value(T)
    is_empty_tile_type(T) && return ghost_value(T)
    # On older Julia versions, method errors are emitted as
    # %new(MethodError, func, args_tuple, world) instead of Core.throw_methoderror
    if T === MethodError
        # The final field of MethodError is the world.
        args = R.operands(ctx.ir, op, :args)
        _throw_method_error(ctx, args[1:end-1])
    end
    throw(IRError("Struct construction not supported in Tile IR: $T"))
end

#=============================================================================
 Call Emission
=============================================================================#

"""
    emit_call!(ctx, func, call_args, result_type) -> Union{CGVal, Nothing}

Emit bytecode for a call of `func`: an operation of a `tile` kind, or a Julia call.
"""
function emit_call!(ctx::CGCtx, @nospecialize(func), call_args, @nospecialize(result_type))
    @static if isdefined(Core, :throw_methoderror)
        if func === Core.throw_methoderror
            _throw_method_error(ctx, call_args)
        end
    end
    if func === Core.kwcall
        throw(IRError("Keyword argument call (Core.kwcall) was not inlined during compilation. " *
                      "Ensure all argument types are fully concrete."))
    elseif func === Core.getfield
        tv = emit_getfield!(ctx, call_args, result_type)
        tv !== nothing && return tv
    elseif func === Base.getindex
        tv = emit_getindex!(ctx, call_args, result_type)
        tv !== nothing && return tv
    elseif func === Core.apply_type
        # Type construction is compile-time only - result_type tells us the constructed type
        return ghost_value(result_type, result_type)
    elseif func === Core.getglobal
        return emit_getglobal!(ctx, call_args)
    end

    result = emit_intrinsic!(ctx, func, call_args)
    # a tuple with no Tile IR value of its own: its components
    result === nothing && func === Core.tuple && return emit_tuple!(ctx, call_args)
    result === missing && _throw_method_error(ctx, [func; call_args])
    validate_result_type(result, result_type, func)
    return result
end

"""
    emit_invoke!(ctx, op, result_type) -> Union{CGVal, Nothing}

Emit bytecode for a method invocation (its target is an attribute).
"""
function emit_invoke!(ctx::CGCtx, op::Op, @nospecialize(result_type))
    func = callee(ctx.ir, op)
    func === nothing && throw(IRError("Cannot resolve invoked function"))
    call_args = collect(Any, R.operands(ctx.ir, op, :args))

    @static if isdefined(Core, :throw_methoderror)
        if func === Core.throw_methoderror
            _throw_method_error(ctx, call_args)
        end
    end
    if func === Core.getglobal
        return emit_getglobal!(ctx, call_args)
    end

    result = emit_intrinsic!(ctx, func, call_args)
    result === missing && _throw_method_error(ctx, [func; call_args])
    validate_result_type(result, result_type, func)
    return result
end

# Resolve `Core.getglobal(mod::Module, name::Symbol)` at compile time. Both
# arguments must be constants — the result is the value bound in `mod`.
function emit_getglobal!(ctx::CGCtx, call_args)
    length(call_args) >= 2 || throw(IRError("getglobal: expected (Module, Symbol) arguments"))
    mod = @something get_constant(ctx, call_args[1]) throw(IRError("getglobal: module argument must be a compile-time constant"))
    name = @something get_constant(ctx, call_args[2]) throw(IRError("getglobal: name argument must be a compile-time constant"))
    mod isa Module || throw(IRError("getglobal: expected a Module, got $(typeof(mod))"))
    name isa Symbol || throw(IRError("getglobal: expected a Symbol, got $(typeof(name))"))
    return emit_value!(ctx, getglobal(mod, name))
end

"""
    validate_result_type(result, expected_type, func)

Assert that the intrinsic returned a type compatible with what the IR expects.
"""
function validate_result_type(@nospecialize(result), @nospecialize(expected_type), @nospecialize(func))
    result === nothing && return  # void return
    result isa CGVal || return
    actual = CC.widenconst(result.jltype)
    expected = CC.widenconst(expected_type)

    # Check subtype relationship (actual should be at least as specific as expected)
    actual <: expected && return

    throw(IRError("Type mismatch in $func: expected $expected, got $actual"))
end

"""
    _throw_method_error(ctx, call_args)

Provide a clear error message when an unsupported function is encountered during
Tile IR compilation, either from an explicit `throw_methoderror` / `MethodError`
construction, or from a function call with no Tile IR intrinsic mapping.

`call_args` contains `(function, arg1, arg2, ...)`.
"""
function _throw_method_error(ctx::CGCtx, call_args)
    if isempty(call_args)
        throw(IRError("Unsupported function call during Tile IR compilation"))
    end

    func_val = try
        @something get_constant(ctx, call_args[1]) call_args[1]
    catch
        call_args[1]
    end

    argtypes = argextype.(Ref(ctx), call_args[2:end])
    typestr = isempty(argtypes) ? "" : " with argument types ($(join(argtypes, ", ")))"
    throw(IRError("Unsupported function call during Tile IR compilation: $func_val$typestr has no Tile IR equivalent"))
end

"""
    argextype(ctx, x) -> Type

Get the Julia type of an IR value.
"""
function argextype(ctx::CGCtx, @nospecialize(x))
    tv = emit_value!(ctx, x)
    tv === nothing ? Any : CC.widenconst(tv.jltype)
end

function record_coverage!(ctx::CGCtx)
    Base.JLOptions().code_coverage == 0 && return nothing
    stack = source_location(ctx, ctx.current_op)
    isempty(stack) && return nothing
    loc = stack[end]                      # innermost (post-inlining) source line
    line = Int(loc.line)
    line > 0 || return nothing
    file = string(loc.file)
    isempty(file) && return nothing
    ccall(:jl_coverage_visit_line, Cvoid, (Cstring, Csize_t, Cint),
          file, ncodeunits(file), line)
    ctx.recorded_coverage = true
    return nothing
end

# The per-statement `:code_coverage_effect`s only cover body lines. Julia's codegen
# visits the function-definition (signature) line separately at the prologue
# (`toplineno`); mirror that here, or the signature is reported as missed while the
# body is hit. Only for tracked kernels (body carried coverage effects), to avoid
# reporting signatures of untracked code.
function record_definition_coverage!(ctx::CGCtx)
    Base.JLOptions().code_coverage == 0 && return nothing
    ctx.recorded_coverage || return nothing
    op = first_located_op(ctx.ir)
    op === nothing && return nothing
    stack = source_location(ctx, op)
    isempty(stack) && return nothing
    outer = stack[1]                       # outermost frame = the kernel itself
    m = outer.method
    m isa MethodInstance && (m = m.def)
    file = string(m isa Method ? m.file : outer.file)
    line = Int(m isa Method ? m.line : outer.line)
    (isempty(file) || line <= 0) && return nothing
    ccall(:jl_coverage_visit_line, Cvoid, (Cstring, Csize_t, Cint),
          file, ncodeunits(file), line)
    return nothing
end

# Where `op` comes from, outermost frame first; nowhere for `Op(0)`, before the first
# operation is emitted.
source_location(ctx::CGCtx, op::Op) =
    R.isalive(ctx.ir, op) ? R.source_location(ctx.ir, op) : SourceLocation[]
