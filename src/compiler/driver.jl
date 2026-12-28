#=============================================================================
 Compiler jobs

 TileJob identifies the source and configuration used by compilation,
 caching, and reflection.
=============================================================================#

public TileJob, tile_job

struct TileCompilerTarget
    sm_arch::VersionNumber
    bytecode_version::VersionNumber
end

# Compilation hints; `nothing` defers to the kernel's `@compiler_options`.
struct TileCompilerParams
    opt_level::Union{Int, Nothing}
    num_ctas::Union{Int, Nothing}
    occupancy::Union{Int, Nothing}
    num_worker_warps::Union{Int, Nothing}
end

# Compilation results are keyed by config within each inference result.
# Kernel arrays that may share memory, found by the launch-time overlap check.
# Each group lists `(argument index, field path)` leaves, with argument index 2
# the first kernel argument (index 1 is the function), as `Argument(i)` numbers
# them. The empty tuple, the common case, lets every array get its own class.
# Its concrete type differs with every grouping, so the functions it passes
# through don't specialize on it (`@nospecialize` with `@nospecializeinfer`):
# each grouping would otherwise compile the code generator again.
const AliasGroups = Tuple{Vararg{Tuple{Vararg{Tuple{Int, Tuple{Vararg{Int}}}}}}}

struct TileConfig
    target::TileCompilerTarget
    params::TileCompilerParams
    name::String
    alias_groups::AliasGroups
end

"""
    TileJob

A compilation request containing a `MethodInstance`, its world age and any
constant arguments, plus the target architecture, bytecode version, compilation
hints, and kernel name. Construct jobs with [`tile_job`](@ref) and pass them to
the reflection functions to inspect that configuration.

Jobs are immutable and compare structurally, so equal jobs are `===`.
"""
struct TileJob
    source::MethodInstance
    # `(f, arg2, …)` seeding const-propagating inference (see `function_argtype`
    # for `f`), or `nothing` for the generic inferred source. A Tuple rather than
    # CompilerCaching's Vector so that jobs compare structurally.
    const_argtypes::Union{Tuple, Nothing}
    world::UInt
    config::TileConfig
end

"""
    tile_job(f, argtypes; world=Base.get_world_counter(), kwargs...) -> TileJob
    tile_job(mi::MethodInstance, world; const_argtypes=nothing, kwargs...) -> TileJob

Create a [`TileJob`](@ref) for `f` and `argtypes` (which may contain
`Constant{T,V}` types), or for a method instance with the given const-seeded
argument types. Keyword arguments configure the compilation:

- `bytecode_version`: the Tile IR bytecode version to emit; defaults to
  [`bytecode_version`](@ref)`()`, i.e. the `bytecode_version` preference or
  the newest version the selected `tileiras` accepts.
- `sm_arch`: the target architecture; defaults to the current CUDA device's.
  Combinations the bytecode does not support are rejected.
- `opt_level`, `num_ctas`, `occupancy`, `num_worker_warps`: compilation hints
  overriding the kernel's `@compiler_options`.
- `name`: the kernel's name in the bytecode; defaults to the method's.
- `alias_groups`: groups of kernel arrays that may overlap in memory, as
  `(argument index, field path)` leaves; see `alias_groups`. Launches
  compute this; arrays outside every group are assumed not to overlap.
"""
Base.@nospecializeinfer function tile_job(mi::MethodInstance, world::UInt;
                                          @nospecialize(const_argtypes::Union{Tuple, Nothing}=nothing),
                                          sm_arch::Union{VersionNumber, Nothing}=nothing,
                                          bytecode_version::Union{VersionNumber, Nothing}=nothing,
                                          opt_level::Union{Int, Nothing}=nothing,
                                          num_ctas::Union{Int, Nothing}=nothing,
                                          occupancy::Union{Int, Nothing}=nothing,
                                          num_worker_warps::Union{Int, Nothing}=nothing,
                                          name::Union{String, Nothing}=nothing,
                                          @nospecialize(alias_groups::AliasGroups=()))
    if sm_arch === nothing
        CUDACore.functional() || throw(ArgumentError(
            "No CUDA device to target; pass `sm_arch`"))
        sm_arch = device_sm_arch()
    end
    bytecode_version = @something bytecode_version cuTile.bytecode_version()
    validate_tile_ir_target(sm_arch, bytecode_version)
    target = TileCompilerTarget(sm_arch, bytecode_version)
    params = TileCompilerParams(opt_level, num_ctas, occupancy, num_worker_warps)
    config = TileConfig(target, params, @something(name, sanitize_name(string(mi.def.name))),
                        alias_groups)
    return TileJob(mi, const_argtypes, world, config)
end

# The job's const-seeded argument types in CompilerCaching's `Vector{Any}` form.
const_argtypes_vector(job::TileJob) =
    job.const_argtypes === nothing ? nothing : collect(Any, job.const_argtypes)

# `(f, tt)` with `Constant` argument types restored.
function job_signature(job::TileJob)
    mi = job.source
    ftype = mi.specTypes.parameters[1]
    f = isdefined(ftype, :instance) ? ftype.instance : ftype
    arg_types = collect(Any, mi.specTypes.parameters[2:end])
    if job.const_argtypes !== nothing
        # const_argtypes is (f, arg2, ...); arg_types omits f.
        for i in eachindex(arg_types)
            cat = job.const_argtypes[i+1]
            cat isa CC.Const && (arg_types[i] = typeof(Constant(cat.val)))
        end
    end
    return f, Tuple{arg_types...}
end

function Base.show(io::IO, job::TileJob)
    f, tt = job_signature(job)
    (; target, params, name) = job.config
    print(io, "TileJob(", f, "(", join(tt.parameters, ", "), ")")
    print(io, "; sm_arch=", target.sm_arch,
              ", bytecode_version=v\"", target.bytecode_version, "\"")
    for field in fieldnames(TileCompilerParams)
        hint = getfield(params, field)
        hint === nothing || print(io, ", ", field, "=", hint)
    end
    name == sanitize_name(string(job.source.def.name)) || print(io, ", name=", repr(name))
    isempty(job.config.alias_groups) || print(io, ", alias_groups=", job.config.alias_groups)
    print(io, ")")
end


#=============================================================================
 Inference

 Inference is shared across targets and hints. Constant arguments seed an
 inference of their own, cached as a CodeInstance in CompilerCaching's
 `seeded` view of the cache. JobResults are attached to the CodeInstance.
=============================================================================#

const TILE_CACHE_OWNER = :cuTile

inference_cache(world::UInt) = CacheView{JobResults}(TILE_CACHE_OWNER, world)
inference_cache(job::TileJob) = inference_cache(job.world)

"""
    infer(cache, mi) -> CodeInstance
    infer(cache, mi, argtypes::Tuple) -> CodeInstance
    infer(job::TileJob) -> CodeInstance

The CodeInstance of a method instance in `cache`, inferred generically or with
the const-seeded `argtypes`, or that of a job. Runs inference on a miss.
"""
function infer(cache::CacheView, mi::MethodInstance)
    ci = get(cache, mi, nothing)
    ci === nothing || return ci
    ci = typeinf!(cuTileInterpreter(cache), mi)
    ci === nothing && error("Inference failed for $mi")
    return ci
end

# The seeds stay a tuple on the hit path, which every launch takes.
function infer(cache::CacheView, mi::MethodInstance, argtypes::Tuple)
    ci = get(seeded(cache, argtypes), mi, nothing)
    ci === nothing || return ci
    ci = typeinf!(cuTileInterpreter(cache), mi, collect(Any, argtypes))
    ci === nothing && error("Inference failed for $mi on $argtypes")
    return ci
end

function infer(job::TileJob)
    cache = inference_cache(job)
    job.const_argtypes === nothing && return infer(cache, job.source)
    return infer(cache, job.source, job.const_argtypes)
end

inferred_rettype(ci::Core.CodeInstance) = CC.widenconst(ci.rettype)


#=============================================================================
 Stages

 emit_tile(job) runs inference, structurization, and bytecode generation.
 compile(job) assembles the result with tileiras. Only inference is cached
 within these stages; launch.jl caches the resulting CUBIN.
=============================================================================#

"""
    emit_julia(job::TileJob, [ci]) -> (IRCode, rettype)
    emit_julia(cache, mi::MethodInstance) -> (IRCode, rettype)

Julia phase: the inferred, optimized IR of a job (or of its CodeInstance `ci`),
or of a callee (subprogram) method instance in `cache`.
"""
function emit_julia(mi::MethodInstance, inferred)
    src = @something get_source(inferred) error("No inferred source for $mi")
    return CC.inflate_ir(src, mi), inferred_rettype(inferred)
end
emit_julia(job::TileJob, ci::Core.CodeInstance=infer(job)) = emit_julia(job.source, ci)
emit_julia(cache::CacheView, mi::MethodInstance) = emit_julia(mi, infer(cache, mi))

"""
    emit_structured(ir::IRCode, rettype; fpmode=FPMode(), const_argtypes=nothing) -> (StructuredIRCode, rettype, kernel_meta)

Structurize IRCode into StructuredIRCode, after splitting tuple-valued phis,
which Tile IR control flow cannot carry, and resolving `@fpmode` scopes. `fpmode`
is the mode a subprogram inherits from the operation it is compiled for, and
`const_argtypes` holds the kernel's constant arguments.
"""
function emit_structured(ir::CC.IRCode, rettype; fpmode=FPMode(),
                         const_argtypes::Union{Vector{Any}, Nothing}=nothing)
    process_meta!(ir)
    kernel_meta = extract_meta(ir)
    ir = split_tuple_phis!(ir)
    # Last, as Julia's passes don't know about the `FPMode` operands it adds.
    resolve_fpmodes!(ir, fpmode; const_argtypes)
    sci = StructuredIRCode(ir)
    return (sci, rettype, kernel_meta)
end

"""
    emit_tile(job::TileJob, sci, rettype, kernel_meta; debuginfo=true) -> (; bytecode, opt_level, tilelibs)
    emit_tile(job::TileJob, [ci]; debuginfo=true) -> (; bytecode, opt_level, tilelibs)

Tile IR phase: generate bytecode from StructuredIRCode, resolving the job's
hints against the kernel's `@compiler_options`. Also returns what the assembler
needs besides the bytecode: the resolved `tileiras` optimization level, and the
tile libraries that the emitted foreign calls link, sorted by path. The
one-argument form runs the preceding stages first. With `debuginfo=false`, the
bytecode carries no source locations.
"""
function emit_tile(job::TileJob, sci::StructuredIRCode, rettype, kernel_meta::Dict{Symbol,Any};
                   debuginfo::Bool=true)
    (; target, params, name) = job.config
    hint(key, explicit) = resolve_hint(explicit, kernel_meta, key, target.sm_arch)
    # One struct rather than three hints that are each `nothing` or an `Int`:
    # the closure below captures them, so its type, and the code it calls,
    # would otherwise differ with every combination.
    hints = EntryHints(hint(:num_ctas, params.num_ctas),
                       hint(:occupancy, params.occupancy),
                       hint(:num_worker_warps, params.num_worker_warps))
    opt_level = something(hint(:opt_level, params.opt_level), 3)

    tilelibs = Tilelib[]
    bytecode = write_bytecode!(1; version=target.bytecode_version) do writer, func_buf
        emit_kernel!(writer, func_buf, sci, rettype;
                     name, sm_arch=target.sm_arch, hints,
                     cache=inference_cache(job),
                     const_argtypes=const_argtypes_vector(job),
                     alias_groups=job.config.alias_groups, debuginfo, tilelibs)
    end
    sort!(tilelibs; by=lib -> lib.path)
    return (; bytecode, opt_level, tilelibs)
end

function emit_tile(job::TileJob, ci::Core.CodeInstance=infer(job); debuginfo::Bool=true)
    ir, rettype = emit_julia(job, ci)
    sci, rettype, kernel_meta = emit_structured(ir, rettype;
                                                const_argtypes=const_argtypes_vector(job))
    return emit_tile(job, sci, rettype, kernel_meta; debuginfo)
end

"""
    compile(job::TileJob, [ci]) -> Vector{UInt8}

Compile a job (or its CodeInstance `ci`) to a CUBIN: Tile IR bytecode, assembled with `tileiras` (through
the object cache). Reports the job to the `@device_code_*` hook. Uncached;
`compile_or_lookup` caches for launches.
"""
function compile(job::TileJob, ci::Core.CodeInstance=infer(job))
    GPUCompiler.run_compile_hook(job)
    return compile_unhooked(job, ci)
end

# `compile` without reporting the job to the hook.
function compile_unhooked(job::TileJob, ci::Core.CodeInstance)
    (; sm_arch, bytecode_version) = job.config.target
    validate_tileiras_target(bytecode_version)
    (; bytecode, opt_level, tilelibs) = emit_tile(job, ci)
    dump_bytecode(job.source, bytecode)
    return assemble(bytecode, sm_arch, opt_level, tilelibs)
end


#=============================================================================
 Meta nodes and compilation hints
=============================================================================#

"""
    process_meta!(ir::CC.IRCode) -> ir

Move `:meta` expression nodes from `ir.stmts` into `ir.meta`, mirroring
Julia's `process_meta!` in `Compiler/src/optimize.jl`. This normalizes IR
from `inflate_ir` (which leaves meta as stmts) to match the `typeinf_ircode`
path (which already extracts meta via `convert_to_ircode`).
"""
function process_meta!(ir::CC.IRCode)
    for i in 1:length(ir.stmts)
        stmt = ir.stmts[i][:stmt]
        if stmt isa Expr && stmt.head === :meta
            push!(ir.meta, stmt)
            @static if VERSION >= v"1.12-"
                ir.stmts[i][:stmt] = nothing
            else
                CC.setindex!(ir.stmts[i], nothing, :stmt)
            end
        end
    end
    return ir
end

"""
    extract_meta(ir::CC.IRCode) -> Dict{Symbol, Any}

Extract cuTile meta nodes from IRCode. Meta nodes are inserted by `@compiler_options`
and survive through lowering/optimization. After `process_meta!` normalization,
all meta nodes reside in `ir.meta`.
"""
function extract_meta(ir::CC.IRCode)
    meta = Dict{Symbol, Any}()
    for expr in ir.meta
        if expr isa Expr && expr.head === :meta && length(expr.args) >= 3 && expr.args[1] === :cuTile
            meta[expr.args[2]::Symbol] = expr.args[3]
        end
    end
    return meta
end

"""
    resolve_hint(explicit, kernel_meta, key, sm_arch)

Resolve a hint value with precedence: explicit kwarg > @compiler_options meta > nothing.
Meta hints can depend on the architecture, so they are resolved against `sm_arch`.
"""
function resolve_hint(explicit, kernel_meta::Dict{Symbol, Any}, key::Symbol,
                      sm_arch::VersionNumber)
    val = if explicit !== nothing
        explicit
    elseif haskey(kernel_meta, key)
        resolve(kernel_meta[key], sm_arch)
    else
        nothing
    end
    validate_hint(key, val)
    return val
end

# Dump bytecode to `$JULIA_CUTILE_DUMP_BYTECODE/<file>.ln<line>[.n].cutile`, if set.
const bytecode_dump_lock = ReentrantLock()

function dump_bytecode(mi::MethodInstance, bytecode::Vector{UInt8})
    dump_dir = get(ENV, "JULIA_CUTILE_DUMP_BYTECODE", nothing)
    dump_dir === nothing && return
    Base.@lock bytecode_dump_lock begin
        mkpath(dump_dir)
        base_filename = first(splitext(basename(string(mi.def.file))))
        dump_path = joinpath(dump_dir, "$(base_filename).ln$(mi.def.line).cutile")
        counter = 1
        while isfile(dump_path)
            counter += 1
            dump_path = joinpath(dump_dir, "$(base_filename).ln$(mi.def.line).$(counter).cutile")
        end
        println(stderr, "Dumping TILEIR bytecode to file: $dump_path")
        write(dump_path, bytecode)
    end
    return
end
