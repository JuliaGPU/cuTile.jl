# Integration with Julia's abstract interpreter


Base.Experimental.@MethodTable cuTileMethodTable

function get_method_table_view(world::UInt)
    CC.CachedMethodTable(CC.OverlayMethodTable(world, cuTileMethodTable))
end

"""
Custom interpreter that supports overlay method tables for cuTile compilation.
This is necessary because NativeInterpreter has a fixed method_table type parameter.
"""
struct cuTileInterpreter <: CC.AbstractInterpreter
    cache::CacheView
    method_table::CC.CachedMethodTable{CC.OverlayMethodTable}
    inf_cache::@static isdefined(CC, :InferenceCache) ? CC.InferenceCache : Vector{CC.InferenceResult}
    inf_params::CC.InferenceParams
    opt_params::CC.OptimizationParams
end

function cuTileInterpreter(cache::CacheView; always_inline::Bool=true)
    method_table = get_method_table_view(cache.world)
    @static if isdefined(CC, :InferenceCache)
        inf_cache = CC.InferenceCache()
    else
        inf_cache = Vector{CC.InferenceResult}()
    end
    # Before 1.12, calls in a block that ends in `throw` are left uninferred and
    # uninlined by default. Kernels need them inferred: an exception
    # constructor typed `Any` cannot be removed, and its message is lost.
    inf_params = @static if VERSION >= v"1.12.0-DEV.1017"
        CC.InferenceParams()
    else
        CC.InferenceParams(; unoptimize_throw_blocks=false)
    end
    opt_params = if always_inline
        CC.OptimizationParams(; inline_cost_threshold=typemax(Int))
    else
        CC.OptimizationParams()
    end
    return cuTileInterpreter(cache, method_table, inf_cache, inf_params, opt_params)
end

# Required AbstractInterpreter interface methods
CC.InferenceParams(interp::cuTileInterpreter) = interp.inf_params
CC.OptimizationParams(interp::cuTileInterpreter) = interp.opt_params
CC.get_inference_cache(interp::cuTileInterpreter) = interp.inf_cache

# World age
@static if isdefined(CC, :get_inference_world)
    CC.get_inference_world(interp::cuTileInterpreter) = interp.cache.world
else
    CC.get_world_counter(interp::cuTileInterpreter) = interp.cache.world
end

# Method table - this enables the overlays
CC.method_table(interp::cuTileInterpreter) = interp.method_table

# Locking - not needed for non-cached compilation
CC.lock_mi_inference(::cuTileInterpreter, ::MethodInstance) = nothing
CC.unlock_mi_inference(::cuTileInterpreter, ::MethodInstance) = nothing

# Cache partition
CC.cache_owner(interp::cuTileInterpreter) = interp.cache.owner

# Optimization flags
CC.may_optimize(::cuTileInterpreter) = true
CC.may_compress(::cuTileInterpreter) = true
CC.may_discard_trees(::cuTileInterpreter) = false


#=============================================================================
 Custom inference for intrinsics
=============================================================================#

# Per-intrinsic return type overrides.
# Returns nothing when no override applies (fallback).
tfunc(𝕃, @nospecialize(f), @nospecialize args...) = nothing

# Keep invalid zero-volume intrinsic calls visible to codegen. A concrete
# override lets inference fold or discard the call before its emitter can
# diagnose the invalid shape.
function checked_tfunc(𝕃, @nospecialize(f), @nospecialize args...)
    rt = tfunc(𝕃, f, args...)
    contains_empty_tile(rt) ? nothing : rt
end

function contains_empty_tile(@nospecialize(T))
    T isa DataType || return false
    is_empty_tile_type(T) && return true
    T <: Tuple && return any(contains_empty_tile, T.parameters)
    false
end

# Per-intrinsic effect overrides.
# Returns nothing when no override applies (fallback).
efunc(@nospecialize(f), effects::CC.Effects) = nothing

# The exception type of an intrinsic call. An intrinsic's placeholder body cannot
# throw, so inference finds `Union{}`; one whose `efunc` declares that it may
# throw needs a wider type, or inference treats its callers as `nothrow` again
# and drops a call whose result is unused.
intrinsic_exct(@nospecialize(exct), effects::CC.Effects) =
    effects.nothrow || exct !== Union{} ? exct : Any

# Predicate for functions defined in the Intrinsics module.
# These get NoCallInfo() so they stay as Expr(:call) rather than Expr(:invoke).
isintrinsic(@nospecialize(f)) = isa(f, Function) && parentmodule(f) === Intrinsics

# Whether a call to an intrinsic throws a `MethodError`, given the return type Julia
# inferred: the placeholder bodies return `Any`, so a call that matches a method is
# never inferred as `Union{}`. A call that does throw keeps its inferred result, like
# that of any other function: the overrides describe valid calls, and would hide the
# error.
is_unmatched_intrinsic(@nospecialize(f), @nospecialize(rt)) = isintrinsic(f) && rt === Union{}


#=============================================================================
 Subprogram inference
=============================================================================#

# Intrinsics.reduce and Intrinsics.scan accept a subprogram function `f` that
# is never called in their bodies — inference treats it as dead. We intercept
# abstract_call_known to trigger a synthetic inference of `f(T, T)`,
# front-loading subprogram inference and establishing proper invalidation edges.

# On 1.12+, compute_edges! walks stmt_info and calls add_edges_impl.
# We need a custom CallInfo that propagates both the reduce/scan call's edges
# and the subprogram's edges.
# TODO: switch to IndirectCallInfo when JuliaLang/julia#59221 lands
@static if isdefined(CC, :add_edges_impl)  # 1.12+
    struct SubprogramCallInfo <: CC.CallInfo
        call::CC.CallInfo
        subprogram::CC.CallInfo
    end
    CC.add_edges_impl(edges::Vector{Any}, info::SubprogramCallInfo) =
        (CC.add_edges!(edges, info.call); CC.add_edges!(edges, info.subprogram))
    CC.nsplit_impl(info::SubprogramCallInfo) = CC.nsplit_impl(info.call)
    CC.getsplit_impl(info::SubprogramCallInfo, idx::Int) = CC.getsplit_impl(info.call, idx)
    CC.getresult_impl(info::SubprogramCallInfo, idx::Int) = CC.getresult_impl(info.call, idx)
end

# Version-portable StmtInfo constructor for subprogram inference
@static if hasfield(CC.StmtInfo, :saw_latestworld)  # 1.12+
    _subprogram_si(si) = CC.StmtInfo(true, si.saw_latestworld)
else  # 1.11
    _subprogram_si(si) = CC.StmtInfo(true)
end

# Detect vtypes parameter (1.14+)
const _HAS_VTYPES = hasmethod(CC.abstract_call,
    Tuple{CC.AbstractInterpreter, CC.ArgInfo, CC.StmtInfo,
          Union{Vector{CC.VarState},Nothing}, CC.AbsIntState, Int})

"""
Trigger a synthetic `abstract_call` for the subprogram function `f(T, T)`
so that inference discovers the subprogram callee and establishes invalidation edges.
Returns the result of `abstract_call` (Future{CallMeta} on 1.12+, CallMeta on 1.11),
or `nothing` if inapplicable.
"""
function _infer_subprogram(interp::cuTileInterpreter, @nospecialize(f),
                           arginfo::CC.ArgInfo, si, vtypes, sv)
    (f === Intrinsics.reduce || f === Intrinsics.scan) || return nothing
    argtypes = arginfo.argtypes
    length(argtypes) >= 4 || return nothing

    tile_type = CC.widenconst(argtypes[2])
    f_type = argtypes[4]

    # Build body arg types: [f_type, T₁, T₁, T₂, T₂, ...] for each operand
    body_argtypes = Any[f_type]
    if tile_type isa DataType && tile_type <: Tuple &&
            all(p -> p isa DataType && p <: Tile, tile_type.parameters)
        # always-tuple interface — Tuple{Tile{T1,S1}, ...}
        for p in tile_type.parameters
            T = p.parameters[1]
            push!(body_argtypes, T, T)
        end
    else
        return nothing
    end

    csi = _subprogram_si(si)
    cargs = CC.ArgInfo(nothing, body_argtypes)

    @static if _HAS_VTYPES
        CC.abstract_call(interp, cargs, csi, vtypes, sv, 1)
    else
        CC.abstract_call(interp, cargs, csi, sv, 1)
    end
end

# The task that finishes a known call once its result (and subprogram) is
# ready. A struct rather than a closure: a closure's type follows the types of
# what it captures, so each intrinsic would compile it again.
@static if isdefined(CC, :Future)
    struct KnownCallTask
        f::Any
        argtypes::Vector{Any}
        result::CC.Future{CC.CallMeta}
        subprog::Any
        wrapped::CC.Future{CC.CallMeta}
    end
    function (t::KnownCallTask)(interp′, sv′)
        isready(t.result) || return false
        t.subprog !== nothing && !isready(t.subprog) && return false
        cm = t.result[]
        if is_unmatched_intrinsic(t.f, cm.rt)
            t.wrapped[] = cm
            return true
        end
        sp = t.subprog !== nothing ? t.subprog[] : nothing
        rt_override = checked_tfunc(CC.typeinf_lattice(interp′), t.f, t.argtypes[2:end]...)
        rt = rt_override !== nothing ? rt_override : cm.rt
        efunc_override = efunc(t.f, cm.effects)
        effects = efunc_override !== nothing ? efunc_override : cm.effects
        exct = intrinsic_exct(cm.exct, effects)
        info = CC.NoCallInfo()
        info = sp !== nothing ? SubprogramCallInfo(info, sp.info) : info
        t.wrapped[] = CC.CallMeta(rt, exct, effects, info, cm.refinements)
        return true
    end
end

# Override abstract_call_known for custom return-type inference (tfuncs) and
# subprogram inference for reduce/scan.
#
# On 1.12+, abstract_call_known returns Future{CallMeta}. The caller uses the
# CallMeta.info to populate stmt_info[pc], which compute_edges! later walks.
# We return a new Future that wraps the original result's info with
# SubprogramCallInfo, so the subprogram's edges end up in stmt_info and thus
# in the CodeInstance's edge list.
@static if _HAS_VTYPES   # 1.14+
    function CC.abstract_call_known(interp::cuTileInterpreter, @nospecialize(f),
            arginfo::CC.ArgInfo, si::CC.StmtInfo, vtypes::Union{CC.VarTable,Nothing},
            sv::CC.InferenceState, max_methods::Int = CC.get_max_methods(interp, f, sv))
        result = @invoke CC.abstract_call_known(interp::CC.AbstractInterpreter, f::Any,
            arginfo::CC.ArgInfo, si::CC.StmtInfo, vtypes::Union{CC.VarTable,Nothing},
            sv::CC.InferenceState, max_methods::Int)
        isintrinsic(f) || return result
        isready(result) && is_unmatched_intrinsic(f, result[].rt) && return result
        subprog = _infer_subprogram(interp, f, arginfo, si, vtypes, sv)
        wrapped = CC.Future{CC.CallMeta}()
        push!(sv.tasks, KnownCallTask(f, arginfo.argtypes, result, subprog, wrapped))
        return wrapped
    end
elseif isdefined(CC, :Future)   # 1.12–1.13
    function CC.abstract_call_known(interp::cuTileInterpreter, @nospecialize(f),
            arginfo::CC.ArgInfo, si::CC.StmtInfo,
            sv::CC.InferenceState, max_methods::Int = CC.get_max_methods(interp, f, sv))
        result = @invoke CC.abstract_call_known(interp::CC.AbstractInterpreter, f::Any,
            arginfo::CC.ArgInfo, si::CC.StmtInfo,
            sv::CC.InferenceState, max_methods::Int)
        isintrinsic(f) || return result
        isready(result) && is_unmatched_intrinsic(f, result[].rt) && return result
        subprog = _infer_subprogram(interp, f, arginfo, si, nothing, sv)
        wrapped = CC.Future{CC.CallMeta}()
        push!(sv.tasks, KnownCallTask(f, arginfo.argtypes, result, subprog, wrapped))
        return wrapped
    end
else   # 1.11: synchronous, edges auto-tracked via stmt_edges
    function CC.abstract_call_known(interp::cuTileInterpreter, @nospecialize(f),
            arginfo::CC.ArgInfo, si::CC.StmtInfo,
            sv::CC.AbsIntState, max_methods::Int = CC.get_max_methods(interp, f, sv))
        result = @invoke CC.abstract_call_known(interp::CC.AbstractInterpreter, f::Any,
            arginfo::CC.ArgInfo, si::CC.StmtInfo,
            sv::CC.AbsIntState, max_methods::Int)
        isintrinsic(f) || return result
        is_unmatched_intrinsic(f, result.rt) && return result
        _infer_subprogram(interp, f, arginfo, si, nothing, sv)  # side-effect only
        𝕃 = CC.typeinf_lattice(interp)
        rt_override = checked_tfunc(𝕃, f, arginfo.argtypes[2:end]...)
        rt = rt_override !== nothing ? rt_override : result.rt
        efunc_override = efunc(f, result.effects)
        effects = efunc_override !== nothing ? efunc_override : result.effects
        exct = intrinsic_exct(result.exct, effects)
        return CC.CallMeta(rt, exct, effects, CC.NoCallInfo())
    end
end

# Julia 1.13 infers a call to `broadcasted` only when every method it matches has a
# concrete signature (JuliaLang/julia#61504); apply the same rule on older versions.
# A helper is inferred with a plain `Int` for its tile shape before the constant is
# propagated, and there `broadcasted` sees an untyped tile. Inferring that call, with
# everything inlined, walks into the matching broadcast methods of other packages:
# with Microfloats loaded, compilation then never finishes (#360).
@static if !hasfield(Core.TypeName, :concrete_only)
    function CC.abstract_call_gf_by_type(interp::cuTileInterpreter, @nospecialize(f),
            arginfo::CC.ArgInfo, si::CC.StmtInfo, @nospecialize(atype),
            sv::CC.AbsIntState, max_methods::Int)
        if f === Base.Broadcast.broadcasted &&
           has_abstract_match(interp, arginfo, atype, max_methods)
            meta = CC.CallMeta(Any, Any, CC.Effects(), CC.NoCallInfo())
            return @static isdefined(CC, :Future) ? CC.Future(meta) : meta
        end
        return @invoke CC.abstract_call_gf_by_type(interp::CC.AbstractInterpreter, f::Any,
            arginfo::CC.ArgInfo, si::CC.StmtInfo, atype::Any, sv::CC.AbsIntState,
            max_methods::Int)
    end

    function has_abstract_match(interp::cuTileInterpreter, arginfo::CC.ArgInfo,
                                @nospecialize(atype), max_methods::Int)
        @static if isdefined(CC, :find_method_matches)   # 1.12
            matches = CC.find_method_matches(interp, arginfo.argtypes, atype; max_methods)
            matches isa CC.FailedMethodMatch && return false
            return any(m -> !CC.isdispatchtuple(m.match.spec_types), matches.applicable)
        else   # 1.11
            matches = CC.find_matching_methods(CC.typeinf_lattice(interp),
                arginfo.argtypes, atype, CC.method_table(interp),
                CC.InferenceParams(interp).max_union_splitting, max_methods)
            matches isa CC.FailedMethodMatch && return false
            return any(m -> !CC.isdispatchtuple(m.spec_types), matches.applicable)
        end
    end
end

# Force inlining of all functions with source code.
#
# Julia's inliner stores per-function inlining cost in a fixed-width integer
# field on CodeInfo, then sets `is_inlineable(src) := inlining_cost != MAX_INLINE_COST`.
# When the body cost exceeds the storage's representable range it saturates to
# MAX_INLINE_COST and the function becomes permanently non-inlineable, regardless
# of the caller's `inline_cost_threshold`. The storage is UInt16 on 1.11/1.12
# (cap ≈65535) and was narrowed to UInt8 on 1.13+ (cap ≈5000 via
# jl_encode_inlining_cost). Every cuTile intrinsic call is a `:call` penalized
# at `inline_nonleaf_penalty` (1000), so functions like `philox2x_rounds`
# (≈170 such calls after inner expansion) blow past every cap.
#
# This override bypasses the `is_inlineable` check and tells the inliner to
# always inline functions with available source, matching what our
# `inline_cost_threshold = typemax(Int)` setting intends. Julia 1.12+ split the
# legacy `inlining_policy` (returns src or nothing) into `src_inlining_policy`
# (returns Bool); we override the version-appropriate hook.
@static if isdefined(CC, :src_inlining_policy)
    function CC.src_inlining_policy(interp::cuTileInterpreter,
            @nospecialize(src), @nospecialize(info::CC.CallInfo), stmt_flag::UInt32)
        @static if isdefined(CC, :OptimizationState)
            isa(src, CC.OptimizationState) && (src = src.src)
        end
        isa(src, CC.MaybeCompressed) && return true
        isa(src, CC.IRCode) && return true
        return false
    end
else
    function CC.inlining_policy(interp::cuTileInterpreter,
            @nospecialize(src), @nospecialize(info::CC.CallInfo), stmt_flag::UInt32)
        if isa(src, CC.MaybeCompressed)
            CC.is_source_inferred(src) || return nothing
            return src
        elseif isa(src, CC.IRCode)
            return src
        elseif isa(src, CC.SemiConcreteResult)
            return src
        end
        return nothing
    end
end

# Disable semi-concrete interpretation (broken with overlays per JuliaLang/julia#47349)
function CC.concrete_eval_eligible(interp::cuTileInterpreter,
    @nospecialize(f), result::CC.MethodCallResult, arginfo::CC.ArgInfo, sv::CC.InferenceState)
    ret = @invoke CC.concrete_eval_eligible(interp::CC.AbstractInterpreter,
        f::Any, result::CC.MethodCallResult, arginfo::CC.ArgInfo, sv::CC.InferenceState)
    if ret === :semi_concrete_eval
        return :none
    end
    return ret
end
