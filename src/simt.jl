#=============================================================================
 SIMT functions: tile libraries generated from Julia code

 A call of a `SIMTFunction` in tile code lowers to `cuda_tile.preview.call` of a
 tile library that codegen generates on demand, for the call's element types and
 shape and the job's world and target:

 1. CUDA.jl compiles a wrapper around the callable to LTO-IR. The wrapper is a
    device function taking a pointer to one element of every operand (the
    captured values, the arguments and the results' destinations), which
    `tileiras` passes as register buffers.
 2. Two bytecode modules describe it: an extern declaration that the kernel calls,
    and an implementation binding that to the wrapper, invoked once per element.
 3. `tileiras --preview-create-tile-lib` packs these into a tile library, which is
    content-addressed in a scratch space and linked like any other one.

 The kernel's CUBIN depends on the code CUDA.jl compiles for the callable, which
 the kernel's inference does not see. Its compilation results therefore record
 the wrappers they link (`SIMTDependency`), which a lookup in a later world checks
 against what CUDA.jl compiles there (see `cached_results`).
=============================================================================#

using Core: LLVMPtr

# Bump when the generated wrapper, modules or naming change.
const SIMT_SCHEMA = 1

"""
    SIMTCall

One SIMT call as codegen emits it: the callable's type `F` and the result type
`R`, and for every operand (its captured values, then the arguments) the element
type and whether it is mapped over (or shared by every invocation), with the
shape (in Julia's order) of the mapped tiles, for the architecture `sm_arch`.
"""
struct SIMTCall
    F::Type
    R::Type
    eltypes::Tuple{Vararg{Type}}
    mapped::Tuple{Vararg{Bool}}
    shape::Tuple{Vararg{Int}}
    sm_arch::VersionNumber
end

"""
    SIMTDependency

A wrapper that CUDA.jl compiled for a kernel: how to compile it again (the
wrapper type and its argument types, the architecture and the symbol name),
and the digest of the LTO-IR that the kernel linked.
"""
struct SIMTDependency
    wrapper::Type
    argtypes::Type
    sm_arch::VersionNumber
    name::String
    digest::Vector{UInt8}
end

# The tile library generated for a call, and the declaration the call names.
struct SIMTLibrary
    declaration::String
    tilelib::Tilelib
    dependency::SIMTDependency
end

"""
    SIMTEmission(world)

The SIMT functions of one emission of a kernel in `world`, shared by its code
generation contexts: the generated libraries, one per distinct call.
"""
struct SIMTEmission
    world::UInt
    libraries::Vector{Pair{SIMTCall, SIMTLibrary}}
    SIMTEmission(world::UInt) = new(world, Pair{SIMTCall, SIMTLibrary}[])
end

# What the kernel's CUBIN depends on, in the order of the calls.
simt_dependencies(simt::SIMTEmission) = SIMTDependency[lib.dependency for (_, lib) in simt.libraries]

"""
    SIMTWrapper{F, R, NC}

The device function that a tile library implements a SIMT call with. It takes a
pointer to one element of each operand: the `NC` values captured by a callable of
type `F`, the arguments, and the destinations of the results, of type `R` or of
the types of tuple `R`. It rebuilds the callable, calls it on the arguments and
stores its results.
"""
struct SIMTWrapper{F, R, NC} end

# Load an element of a register buffer, which `tileiras` aligns to its element size.
@inline simt_load(p::LLVMPtr{T}) where {T} = unsafe_load(p, 1, Val(sizeof(T)))
@inline simt_store!(p::LLVMPtr{T}, x::T) where {T} = unsafe_store!(p, x, 1, Val(sizeof(T)))

# An expression constructing a value of type `T` from the captured values `leaves`,
# consuming them in the order of `simt_captures`; no constructor runs.
function simt_rebuild(@nospecialize(T), leaves::Vector{Any}, next::Base.RefValue{Int})
    if sizeof(T) == 0 && isdefined(T, :instance)
        return QuoteNode(T.instance)
    elseif isprimitivetype(T)
        next[] += 1
        return leaves[next[]]
    end
    fields = Any[simt_rebuild(fieldtype(T, i), leaves, next) for i in 1:fieldcount(T)]
    T <: Tuple && return Expr(:call, Core.tuple, fields...)
    return Expr(:new, T, fields...)
end

# The body of the wrapper, on the tuple `ptrs` of its arguments.
@generated function simt_invoke(::SIMTWrapper{F, R, NC}, ptrs::Tuple) where {F, R, NC}
    N = fieldcount(ptrs)
    nresults = R <: Tuple ? fieldcount(R) : 1
    nargs = N - NC - nresults
    leaves = Any[:(simt_load(ptrs[$i])) for i in 1:NC]
    f = simt_rebuild(F, leaves, Ref(0))
    args = [:(simt_load(ptrs[$(NC + i)])) for i in 1:nargs]
    outs = [:(ptrs[$(NC + nargs + i)]) for i in 1:nresults]
    stores = R <: Tuple ? [:(simt_store!($p, getfield(r, $i))) for (i, p) in enumerate(outs)] :
                          [:(simt_store!($(only(outs)), r))]
    return quote
        f = $f
        r = f($(args...))
        $(stores...)
        return
    end
end

# Device functions are compiled for a concrete C ABI, so the wrapper has a method
# for every number of operands rather than a vararg one.
const SIMT_MAX_OPERANDS = 32
for N in 1:SIMT_MAX_OPERANDS
    ptrs = [Symbol(:p, i) for i in 1:N]
    @eval (w::SIMTWrapper)($((:($p::LLVMPtr) for p in ptrs)...)) =
        simt_invoke(w, ($(ptrs...),))
end

# Calls the callable as the wrapper does, to infer what it returns.
simt_apply(f, args...) = f(args...)

# The results of compiling a wrapper, attached by GPUCompiler to the wrapper's
# CodeInstance, so that they are found again as long as that remains valid.
mutable struct SIMTArtifact
    lto::Union{Nothing, Vector{UInt8}}
    digest::Union{Nothing, Vector{UInt8}}
    SIMTArtifact() = new(nothing, nothing)
end

# Taken around the check-and-compile sequence, which GPUCompiler doesn't serialize.
const simt_compile_lock = ReentrantLock()

function simt_job(@nospecialize(W::Type), @nospecialize(argtypes::Type),
                  sm_arch::VersionNumber, name::String, world::UInt)
    # Only libNVVM emits LTO-IR. `tileiras` generates code for the base
    # architecture (`--gpu-name sm_120`), so does the wrapper.
    config = CUDACore.compiler_config(nothing; kernel=false, name, codegen=:nvvm,
                                      arch=VersionNumber(sm_arch.major, sm_arch.minor))
    config = GPUCompiler.CompilerConfig(config; strip=true)
    source = GPUCompiler.methodinstance(W, argtypes, world)
    return GPUCompiler.CompilerJob(source, config, world)
end

"""
    simt_artifact(W, argtypes, sm_arch, name, world) -> SIMTArtifact

The LTO-IR of the wrapper `W` for `argtypes`, compiled by CUDA.jl in `world`, or
that compiled before in a world where the same code is valid. Throws an
`IRError` if the callable cannot be compiled, or returns something else than the
declared type.
"""
function simt_artifact(@nospecialize(W::Type), @nospecialize(argtypes::Type),
                       sm_arch::VersionNumber, name::String, world::UInt)
    job = simt_job(W, argtypes, sm_arch, name, world)
    Base.@lock simt_compile_lock begin
        res = GPUCompiler.cached_results(SIMTArtifact, job)
        res === nothing || res.lto === nothing || return res
        lto = compile_simt_wrapper(job)
        res = GPUCompiler.cached_results(SIMTArtifact, job)::SIMTArtifact
        # the LTO-IR marks the artifact complete
        res.digest = ObjCache.keyhash(SIMT_SCHEMA, lto)
        res.lto = lto
        return res
    end
end

function compile_simt_wrapper(job::GPUCompiler.CompilerJob)
    W = job.source.specTypes.parameters[1]
    F, R, NC = W.parameters
    argtypes = job.source.specTypes.parameters[2:end]
    nresults = R <: Tuple ? length(R.parameters) : 1
    eltypes = map(eltype, argtypes[NC+1:end-nresults])
    signature = "$F($(join(eltypes, ", ")))"

    # Check the declared result type first: the wrapper would convert a result
    # of another type when storing it.
    mi = GPUCompiler.methodinstance(typeof(simt_apply), Tuple{F, eltypes...}, job.world)
    rt = CC.typeinf_type(GPUCompiler.get_interpreter(job), mi)
    rt === Union{} && throw(IRError("simt: $signature does not return, " *
                                    "or cannot be inferred by CUDA.jl"))
    rt === R || throw(IRError("simt: $signature returns $rt with CUDA.jl, " *
                              "but was declared to return $R"))

    try
        GPUCompiler.compile(:obj, job) do code, meta
            # kernels have references to host objects patched when CUDA.jl loads
            # them, but `tileiras` links this code itself
            isempty(meta.relocations) || throw(IRError(
                "simt: $signature refers to Julia objects on the host, which SIMT " *
                "functions cannot"))
            Vector{UInt8}(code)
        end
    catch err
        err isa GPUCompiler.InvalidIRError || rethrow()
        msg = sprint(showerror, err)
        # device functions lack the kernel state that CUDA.jl reports exceptions with
        hint = occursin("julia.gpu.state_getter", msg) ?
            "\n$signature may throw an exception, which SIMT functions cannot." : ""
        throw(IRError("simt: CUDA.jl cannot compile $signature as a SIMT function:\n" *
                      msg * hint))
    end
end

# The name of the symbols generated for a call, derived from what it compiles.
function simt_symbol(call::SIMTCall)
    digest = ObjCache.keyhash(SIMT_SCHEMA, string(call.F), string(call.R),
                              map(string, call.eltypes)..., string(call.mapped),
                              string(call.shape), call.sm_arch)
    return "julia_simt_" * bytes2hex(digest)[1:16]
end

"""
    simt_library!(simt::SIMTEmission, call::SIMTCall) -> SIMTLibrary

The tile library implementing `call`, generated for the emission's world on
first use.
"""
function simt_library!(simt::SIMTEmission, call::SIMTCall)
    for (known, lib) in simt.libraries
        known == call && return lib
    end
    check_simt_toolchain()
    name = simt_symbol(call)
    # Distinct callables can print alike, and their symbols must differ.
    taken = count(((_, lib),) -> startswith(lib.declaration, name), simt.libraries)
    taken == 0 || (name *= "_$(taken + 1)")
    symbol = name * "_impl"
    W, argtypes = simt_wrapper_signature(call)
    artifact = simt_artifact(W, argtypes, call.sm_arch, symbol, simt.world)
    interface, implementation = simt_modules(call, name)
    path, digest = try
        simt_pack(interface, implementation, artifact.lto::Vector{UInt8})
    catch err
        err isa ErrorException || rethrow()
        throw(IRError("simt: " * err.msg))
    end
    tilelib = Tilelib(path; version=bytes2hex(digest))
    dependency = SIMTDependency(W, argtypes, call.sm_arch, symbol, artifact.digest::Vector{UInt8})
    lib = SIMTLibrary(name, tilelib, dependency)
    push!(simt.libraries, call => lib)
    return lib
end

function simt_wrapper_signature(call::SIMTCall)
    ncaptures = length(simt_captures(call.F))
    W = SIMTWrapper{call.F, call.R, ncaptures}
    ptrs = Any[LLVMPtr{T, 0} for T in call.eltypes]
    append!(ptrs, (LLVMPtr{T, 0} for T in simt_result_types(call.R)))
    return W, Tuple{ptrs...}
end

"""
    simt_modules(call, name) -> (interface, implementation)

The bytecode modules describing a SIMT call: the extern declaration `name`, with
a 0-dimensional tile for every shared operand and a tile of the call's shape for
every mapped operand and result, and its implementation by the symbol
`name_impl`, which is invoked once per element.
"""
function simt_modules(call::SIMTCall, name::String)
    shape = TileShape(RowMajorShape(ColMajorShape(call.shape)))
    results = simt_result_types(call.R)
    eltypes = [collect(Type, call.eltypes); results]
    mapped = [collect(call.mapped); fill(true, length(results))]
    access = [fill(PreviewAccess.In, length(call.eltypes));
              fill(PreviewAccess.Out, length(results))]
    interface = write_preview_module(1) do writer, func_buf
        tt = writer.type_table
        tiles = [tile_type!(tt, lookup_dtype!(tt, simt_abi_type(T)), m ? shape : TileShape(Int[]))
                 for (T, m) in zip(eltypes, mapped)]
        declare_extern!(writer, func_buf, name, tiles, tiles[end-length(results)+1:end], access)
    end
    # Invocation `i` sees element `i` of every mapped tile, in Tile IR's row-major
    # order, and the only element of every shared one.
    invocations = prod(call.shape; init=1)
    implementation = write_preview_module(1) do writer, func_buf
        tt = writer.type_table
        fragments = [fragment_type!(tt, lookup_dtype!(tt, simt_abi_type(T)), [1];
                                    mem_layout=PreviewLayout([1], [1]),
                                    fragmap=PreviewLayout([invocations, 1, 1], [m ? 1 : 0, 0, 1]))
                     for (T, m) in zip(eltypes, mapped)]
        arch = "sm$(call.sm_arch.major)$(call.sm_arch.minor)"
        implement_extern!(writer, func_buf, name * "_impl", name, fragments, access; arch=[arch])
    end
    return interface, implementation
end

# `tileiras` links LTO-IR with its own nvJitLink, which only accepts that of a libNVVM
# that is not newer. Only matching versions have been tested.
function check_simt_toolchain()
    tileiras = tileiras_version()
    is_simt_preview_version(tileiras) || throw(IRError(
        "simt: SIMT functions require tileiras $(SIMT_PREVIEW_VERSION.major)." *
        "$(SIMT_PREVIEW_VERSION.minor), but the selected tileiras is v$tileiras"))
    nvvm = CUDACore.compiler_version()
    (nvvm.major, nvvm.minor) == (tileiras.major, tileiras.minor) || throw(IRError(
        "simt: SIMT functions require CUDA.jl to compile with the same CUDA version as " *
        "tileiras (v$(tileiras.major).$(tileiras.minor)), but its compiler is v$nvvm"))
    return
end

# Generated tile libraries, content-addressed by `simt_pack`.
simt_library_dir() = Scratch.get_scratch!(@__MODULE__, "simt")

"""
    simt_pack(interface, implementation, lto) -> (path, digest)

A tile library made of the bytecode modules `interface` and `implementation` and
the LTO-IR `lto`, packed by `tileiras` into the scratch space unless it already
holds it. Its path and the digest identifying it.
"""
function simt_pack(interface::Vector{UInt8}, implementation::Vector{UInt8}, lto::Vector{UInt8})
    check_simt_preview_tileiras()
    digest = ObjCache.keyhash(SIMT_SCHEMA, tileir_toolchain().compiler_identity,
                              interface, implementation, lto)
    dir = simt_library_dir()
    path = joinpath(dir, bytes2hex(digest) * ".tilelib")
    isfile(path) && return path, digest
    # Unique intermediate files, renamed into place, so that concurrent packers
    # never see each other's partial output.
    staging = mktempdir(dir; prefix="pack-")
    try
        files = map(("interface.tilebc" => interface, "implementation.tilebc" => implementation,
                     "code.ltoir" => lto)) do (file, data)
            write(joinpath(staging, file), data)
            joinpath(staging, file)
        end
        output = joinpath(staging, "library.tilelib")
        proc, log = run_and_collect(tileiras_cmd(
            "--preview-create-tile-lib", "--preview-interface=$(files[1])",
            "--preview-implementation=$(files[2])", "--preview-implementation=$(files[3])",
            "-o", output))
        success(proc) && isfile(output) || error(
            "tileiras failed to pack a SIMT function's tile library " *
            "(exit code $(proc.exitcode))" * (isempty(log) ? "" : ":\n$log"))
        # atomically replaces a library another process published meanwhile, which
        # is the same, unlike `mv(; force=true)`, which removes it first
        try
            Base.Filesystem.rename(output, path)
        catch
            isfile(path) || rethrow()
        end
    finally
        rm(staging; recursive=true, force=true)
    end
    return path, digest
end

"""
    simt_dependency_valid(dep, world) -> Bool

Whether CUDA.jl compiles the same code for the wrapper of `dep` in `world` as it
did for the kernel recording `dep`. Compiles the wrapper if it has to.
"""
function simt_dependency_valid(dep::SIMTDependency, world::UInt)
    artifact = try
        simt_artifact(dep.wrapper, dep.argtypes, dep.sm_arch, dep.name, world)
    catch err
        # the callable no longer compiles, which compiling the kernel will report
        err isa IRError || rethrow()
        return false
    end
    return artifact.digest == dep.digest
end
