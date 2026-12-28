#=============================================================================
 Reflection utilities
=============================================================================#

export code_tiled
public code_typed, code_ircode, code_structured
public code_ptx, code_sass

function disassemble_tileir(bytecode::Vector{UInt8}, version::VersionNumber;
                            debuginfo::Bool=false, preview::Bool=false)::String
    validate_bytecode_version(version)
    disassembler_version = tileir_disassembler_version()
    version <= disassembler_version || throw(ArgumentError(
        "Tile IR bytecode v$version cannot be decoded by the selected v$disassembler_version " *
        "disassembler"))
    disasm = tileir_disassembler(; debuginfo)
    mktempdir() do dir
        input_path = joinpath(dir, "kernel.tile")
        write(input_path, bytecode)
        flags = preview ? `--preview=simt` : ``
        read(`$disasm $flags $input_path`, String)
    end
end

"""
    code_ircode(mi::MethodInstance; world, always_inline=true) -> (IRCode, rettype)

Get optimized IRCode for a MethodInstance using cuTile's overlay method table.
If always_inline=true (default), forces all functions to be inlined.
"""
function code_ircode(mi::MethodInstance; world::UInt=Base.get_world_counter(),
                     always_inline::Bool=true)
    result = invoke_frozen(infer_ircode, mi, world, always_inline)

    if result === nothing
        throw(ErrorException("Type inference failed for $mi"))
    end

    ir, rettype = result
    return ir, rettype
end

infer_ircode(mi::MethodInstance, world::UInt, always_inline::Bool) =
    CC.typeinf_ircode(cuTileInterpreter(inference_cache(world); always_inline), mi, nothing)

# The entry of the kernel function `f` in `const_argtypes`. Only a singleton is
# seeded as a constant: the values a closure captures are kernel parameters.
function_argtype(@nospecialize(f)) =
    Base.issingletontype(Core.Typeof(f)) ? CC.Const(f) : Core.Typeof(f)

constant_eltype(::Type{Constant{T,V}}) where {T,V} = T
constant_value(::Type{Constant{T,V}}) where {T,V} = V

"""
    unwrap_argtypes(f, tt) -> (argtypes::Type{<:Tuple}, const_argtypes::Union{Tuple,Nothing})

Split the argument types of a kernel signature into:
- `argtypes`: the dispatch tuple to look the method up with, with `Constant{T,V}`
  slots unwrapped to `T`;
- `const_argtypes`: `(f, args...)` with `Constant{T,V}` and `Type{X}` slots
  replaced by `CC.Const(V)` and `CC.Const(X)`, seeding const-prop inference (see
  `TileJob`), or `nothing` when there is nothing to seed.

Launches and reflection both go through this and `kernel_method_instance`,
so that reflecting on a signature yields the job a launch compiles. `@generated`
so that launches pay nothing for it: only the entry for the function value
(`function_argtype`) is built at runtime.
"""
@generated function unwrap_argtypes(@nospecialize(f), ::Type{TT}) where TT <: Tuple
    params = TT.parameters
    argtypes = Tuple{map(t -> t <: Constant ? constant_eltype(t) : t, params)...}
    Base.isdispatchtuple(argtypes) ||
        return :(throw(ArgumentError("requires a dispatch tuple, got non-concrete signature $TT")))
    any(t -> t <: Constant || CC.isconstType(t), params) || return :(($argtypes, nothing))

    const_argtypes = Any[:(function_argtype(f))]
    for t in params
        push!(const_argtypes, t <: Constant ? CC.Const(constant_value(t)) :
                              CC.isconstType(t) ? CC.Const(t.parameters[1]) : t)
    end
    return :(($argtypes, ($(const_argtypes...),)))
end

# The MethodInstance a kernel compiles: the one for exactly `argtypes`, even
# where Julia's own specialization heuristics would widen the signature.
function kernel_method_instance(@nospecialize(f), @nospecialize(argtypes), world::UInt)
    mi = method_instance(f, argtypes; world)
    mi === nothing && throw(MethodError(f, argtypes))
    if !Base.isdispatchtuple(mi.specTypes)
        sig = Base.signature_type(f, argtypes)
        mi = CC.specialize_method(mi.def, sig, mi.sparam_vals)::Core.MethodInstance
    end
    return mi
end

Base.@nospecializeinfer function tile_job(@nospecialize(f), @nospecialize(argtypes);
                                          world::UInt=Base.get_world_counter(), kwargs...)
    argtypes, const_argtypes = unwrap_argtypes(f, Base.to_tuple_type(argtypes))
    mi = kernel_method_instance(f, argtypes, world)
    tile_job(mi, world; const_argtypes, kwargs...)
end

# The Julia-level stages need only inference: without target keywords, they
# skip the job (and the toolchain probe behind its default bytecode version).
# Takes the signature as `unwrap_argtypes` splits it.
function emit_julia(@nospecialize(f), @nospecialize(argtypes),
                    @nospecialize(const_argtypes::Union{Tuple, Nothing}), world::UInt)
    mi = kernel_method_instance(f, argtypes, world)
    cache = inference_cache(world)
    inferred = const_argtypes === nothing ? infer(cache, mi) :
                                            infer(cache, mi, const_argtypes)
    return emit_julia(mi, inferred)
end


#=============================================================================
 Stages

 Reflection runs the compiler through `invoke_frozen`, as a launch does, so
 that packages loaded after cuTile don't make it recompile, and so that it
 shows what a launch compiles. The kernel is still looked up and inferred in
 `world`, by default the latest. The results are printed outside, where
 methods defined after cuTile loaded are visible; inside, the compiler calls
 such methods (e.g. an exception's `showerror`) with `invokelatest`.
=============================================================================#

"""
    code_typed(job::TileJob) -> Vector{Pair{IRCode, DataType}}
    code_typed(f, argtypes; kwargs...) -> Vector{Pair{IRCode, DataType}}

Return typed code for a cuTile function. Analogous to `Base.code_typed`.
Keyword arguments are those of [`tile_job`](@ref); without any, no toolchain
or device is needed.
"""
function code_typed(job::TileJob)
    ir, rettype = invoke_frozen(emit_julia, job)
    [ir => rettype]
end
function code_typed(@nospecialize(f), @nospecialize(argtypes);
                    world::UInt=Base.get_world_counter(), kwargs...)
    isempty(kwargs) || return code_typed(tile_job(f, argtypes; world, kwargs...))
    argtypes, const_argtypes = unwrap_argtypes(f, Base.to_tuple_type(argtypes))
    ir, rettype = invoke_frozen(emit_julia, f, argtypes, const_argtypes, world)
    [ir => rettype]
end

GPUCompiler.code_typed(job::TileJob) = code_typed(job)
function GPUCompiler.code_warntype(io::IO, job::TileJob; debuginfo::Symbol=:default)
    inferred = invoke_frozen(infer, job)
    src = @something get_source(inferred) error("No inferred source for $(job.source)")
    GPUCompiler.code_warntype(io, src, inferred_rettype(inferred); debuginfo)
end


"""
    code_structured(job::TileJob; optimize=true) -> Vector{Pair{StructuredIRCode, DataType}}
    code_structured(f, argtypes; optimize=true, kwargs...)

Return the structured IR for a cuTile function, after the optimization passes
unless `optimize=false`. Keyword arguments are those of [`tile_job`](@ref);
without any, no toolchain or device is needed.
"""
function code_structured(job::TileJob; optimize::Bool=true)
    ir, rettype = invoke_frozen(emit_julia, job)
    code_structured(ir, rettype; optimize, job.config.alias_groups,
                    const_argtypes=const_argtypes_vector(job), job.world)
end
function code_structured(@nospecialize(f), @nospecialize(argtypes);
                         world::UInt=Base.get_world_counter(), optimize::Bool=true, kwargs...)
    isempty(kwargs) || return code_structured(tile_job(f, argtypes; world, kwargs...); optimize)
    argtypes, const_argtypes = unwrap_argtypes(f, Base.to_tuple_type(argtypes))
    ir, rettype = invoke_frozen(emit_julia, f, argtypes, const_argtypes, world)
    code_structured(ir, rettype; optimize,
                    const_argtypes=const_argtypes === nothing ? nothing : collect(Any, const_argtypes),
                    world)
end
function code_structured(ir::CC.IRCode, rettype; optimize::Bool=true,
                         alias_groups::AliasGroups=(),
                         const_argtypes::Union{Vector{Any}, Nothing}=nothing,
                         world::Union{UInt, Nothing}=nothing)
    sci = invoke_frozen(structurize, ir, rettype, optimize, alias_groups, const_argtypes, world)
    [sci => rettype]
end

function structurize(ir::CC.IRCode, @nospecialize(rettype), optimize::Bool,
                     @nospecialize(alias_groups::AliasGroups),
                     const_argtypes::Union{Vector{Any}, Nothing},
                     world::Union{UInt, Nothing})
    # A copy, because the caller may have passed its own `ir`.
    sci, _, _ = emit_structured(CC.copy(ir), rettype; const_argtypes)
    if optimize
        sci = copy(sci)
        run_passes!(sci; alias_groups, const_argtypes, world)
    end
    return sci
end

"""
    code_tiled([io::IO], job::TileJob; debuginfo=false, remarks=false)
    code_tiled([io::IO], f, argtypes; debuginfo=false, remarks=false, kwargs...)

Print the CUDA Tile IR for a Julia function as a textual MLIR representation.
Analogous to `code_llvm`. Keyword arguments are those of [`tile_job`](@ref):
by default the code targets the current CUDA device, as a launch would. To
inspect the job of an actual launch, use [`@device_code_tiled`](@ref).

The bytecode is disassembled with `tileirdisasm`, which ships with CUDA 13.4 and
newer.

Set `remarks=true` to also run `tileiras` and print its optimization remarks.
This requires `tileiras` 13.4 or newer.
"""
function code_tiled(io::IO, job::TileJob; debuginfo::Bool=false, remarks::Bool=false)
    (; bytecode, opt_level, tilelibs) = invoke_frozen(emit_tile, job)
    bytecode_version = job.config.target.bytecode_version
    print(io, disassemble_tileir(bytecode, bytecode_version; debuginfo,
                                 preview=!isempty(tilelibs)))
    if remarks
        tileiras_version() >= v"13.4" || throw(ArgumentError(
            "tileiras optimization remarks require tileiras 13.4 or newer"))
        validate_tileiras_target(bytecode_version)
        _, text = run_tileiras(bytecode, job.config.target.sm_arch, opt_level, tilelibs;
                               remarks=true)
        if !isempty(text)
            println(io)
            println(io, "// tileiras optimization remarks")
            for line in eachline(IOBuffer(text); keep=true)
                print(io, "// ", line)
            end
        end
    end
end
code_tiled(io::IO, @nospecialize(f), @nospecialize(argtypes);
           debuginfo::Bool=false, remarks::Bool=false, kwargs...) =
    code_tiled(io, tile_job(f, argtypes; kwargs...); debuginfo, remarks)
code_tiled(job::TileJob; kwargs...) = code_tiled(stdout, job; kwargs...)
code_tiled(@nospecialize(f), @nospecialize(argtypes); kwargs...) =
    code_tiled(stdout, f, argtypes; kwargs...)

"""
    code_ptx([io::IO], job::TileJob)
    code_ptx([io::IO], f, argtypes; kwargs...)

Print the PTX that `tileiras` generates for a Julia function. This shows the
thread-level SIMT program the tile-level kernel is lowered to, with every
compiler decision (thread mapping, CTA size, pipelining, synchronization)
already made. Keyword arguments are those of [`tile_job`](@ref); to inspect
the job of an actual launch, use [`@device_code_ptx`](@ref).

!!! warning "Unstable"
    The PTX is recorded by `tileiras` in an undocumented CUBIN section and may
    go away.
"""
code_ptx(io::IO, job::TileJob) = print(io, extract_ptx(invoke_frozen(compile, job)))
code_ptx(io::IO, @nospecialize(f), @nospecialize(argtypes); kwargs...) =
    code_ptx(io, tile_job(f, argtypes; kwargs...))
code_ptx(job::TileJob) = code_ptx(stdout, job)
GPUCompiler.code_native(io::IO, job::TileJob) = code_ptx(io, job)
code_ptx(@nospecialize(f), @nospecialize(argtypes); kwargs...) =
    code_ptx(stdout, f, argtypes; kwargs...)

"""
    code_sass([io::IO], job::TileJob)
    code_sass([io::IO], f, argtypes; kwargs...)

Print the SASS machine code that a Julia function compiles to, by assembling
the Tile IR with `tileiras` and disassembling the resulting CUBIN with
`nvdisasm`. Keyword arguments are those of [`tile_job`](@ref). For the binary
a launch actually loaded, use `CUDA.@device_code_sass`.
"""
code_sass(io::IO, job::TileJob) = print(io, disassemble_cubin(invoke_frozen(compile, job)))
code_sass(io::IO, @nospecialize(f), @nospecialize(argtypes); kwargs...) =
    code_sass(io, tile_job(f, argtypes; kwargs...))
code_sass(job::TileJob) = code_sass(stdout, job)
code_sass(@nospecialize(f), @nospecialize(argtypes); kwargs...) =
    code_sass(stdout, f, argtypes; kwargs...)


#=============================================================================
 Device code reflection macros
=============================================================================#

export @device_code_tiled
public @device_code, @device_code_structured, @device_code_ptx

# The Julia-level stages are inspected with GPUCompiler's macros, which cover
# every backend through the shared hook; cuTile only adds its own stages.
using GPUCompiler: @device_code_typed, @device_code_warntype
public @device_code_typed, @device_code_warntype

# Tile-specific stages ignore other back-ends sharing the compile hook.
emit_hooked_compilation(hook, ex...) =
    GPUCompiler.emit_hooked_compilation(hook, ex...; job_filter=job -> job isa TileJob)

# A hook printing a signature header around `inner(io, job; kwargs...)`.
function tile_hook(inner)
    function (job::TileJob; io::IO=stdout, kwargs...)
        f, tt = job_signature(job)
        println(io, "// $f($(join(tt.parameters, ", ")))")
        println(io)
        inner(io, job; kwargs...)
        println(io)
    end
end

"""
    @device_code_tiled [io=stdout] [remarks=false] expression

Print the Tile IR (MLIR) for all kernels compiled while evaluating the expression.
With `remarks=true`, also print `tileiras` optimization remarks for each kernel.

# Example
```julia
@device_code_tiled @cuda backend=cuTile blocks=grid vadd(a, b, c)
```
"""
macro device_code_tiled(ex...)
    hook = tile_hook((io, job; kwargs...) -> code_tiled(io, job; kwargs...))
    emit_hooked_compilation(hook, ex...)
end

"""
    @device_code_structured [io=stdout] [optimize=true] expression

Print the StructuredIRCode for all kernels compiled while evaluating the expression.

# Example
```julia
@device_code_structured @cuda backend=cuTile blocks=grid vadd(a, b, c)
```
"""
macro device_code_structured(ex...)
    hook = tile_hook((io, job; kwargs...) -> println(io, first(only(code_structured(job; kwargs...)))))
    emit_hooked_compilation(hook, ex...)
end

"""
    @device_code_ptx [io=stdout] expression

Print the PTX generated by `tileiras` for all kernels compiled while
evaluating the expression. Unstable, like [`code_ptx`](@ref).

# Example
```julia
@device_code_ptx @cuda backend=cuTile blocks=grid vadd(a, b, c)
```
"""
macro device_code_ptx(ex...)
    hook = tile_hook((io, job) -> code_ptx(io, job))
    emit_hooked_compilation(hook, ex...)
end

"""
    @device_code dir=... [debuginfo=true] expression

Write every compilation stage of each kernel compiled while evaluating the
expression to files in the directory `dir`, for kernels that came from a cache
too. Analogous to GPUCompiler's `@device_code`, which covers the LLVM back-ends.
Each kernel yields:

| File | Contents |
|:-----|:---------|
| `<name>.typed.jl` | typed Julia IR, as [`code_typed`](@ref) |
| `<name>.structured.jl` | structured IR, as [`code_structured`](@ref) |
| `<name>.tile` | Tile IR bytecode, the input to `tileiras` |
| `<name>.txt` | the kernel's signature, the `tileiras` command that assembles `<name>.tile` as cuTile does, the versions of the tile libraries it links, and the `tileiras` version |
| `<name>.mlir` | Tile IR, disassembled from `<name>.tile` with `tileirdisasm` (CUDA 13.4 and newer) |
| `<name>.cubin` | the assembled kernel |
| `<name>.ptx`, `<name>.sass` | as [`code_ptx`](@ref) and [`code_sass`](@ref) |
| `<name>.err` | the errors of stages that failed, if any |

A stage that fails, such as `tileiras` crashing, is recorded in `<name>.err`
and does not stop the others, so the bytecode is available to report the
problem with. Kernels that share a name are numbered: `<name>.2.tile`, and so
on.

The stages are generated again from the job of the launch, with its target,
constant arguments and compilation hints. By default the bytecode records the
Julia source location of every operation, including absolute file paths; set
`debuginfo=false` to omit them from `<name>.tile` and `<name>.mlir`, e.g. before
sharing those files. Check that the problem still reproduces without them, as
`tileiras` then assembles a different input, and before CUDA 13.5 it does not
record the PTX, so `<name>.ptx` is missing. The typed IR always records source
locations.

See [Dumping device code](@ref) for how a compiled kernel takes its arguments.

# Example
```julia
ct.@device_code dir="repro" debuginfo=false @cuda backend=cuTile blocks=grid vadd(a, b, c)
```
"""
macro device_code(ex...)
    emit_hooked_compilation(dump_tile_job, ex...)
end

const DUMP_EXTENSIONS = (".typed.jl", ".structured.jl", ".tile", ".txt", ".mlir",
                         ".cubin", ".ptx", ".sass", ".err")

function dump_tile_job(job::TileJob; dir::AbstractString, debuginfo::Bool=true)
    (; sm_arch, bytecode_version) = job.config.target
    mkpath(dir)
    # An explicit kernel name may hold any character.
    name = sanitize_name(job.config.name)
    base, n = name, 1
    while any(ext -> ispath(joinpath(dir, base * ext)), DUMP_EXTENSIONS)
        n += 1
        base = "$name.$n"
    end
    path(ext) = joinpath(dir, base * ext)

    errors = IOBuffer()
    function stage(f, what)
        try
            f()
        catch err
            err isa InterruptException && rethrow()
            println(errors, "# ", what)
            showerror(errors, err)
            println(errors, "\n")
            nothing
        end
    end

    stage("typed IR") do
        write(path(".typed.jl"), sprint(println, only(code_typed(job))))
    end
    stage("structured IR") do
        write(path(".structured.jl"), sprint(println, first(only(code_structured(job)))))
    end
    tile = stage("Tile IR bytecode") do
        emitted = invoke_frozen(emit_tile, job; debuginfo)
        write(path(".tile"), emitted.bytecode)
        emitted
    end
    if tile !== nothing
        stage("tileiras command") do
            f, tt = job_signature(job)
            args = tileiras_args("$base.tile", "$base.cubin", sm_arch, tile.opt_level,
                                 tile.tilelibs)
            open(path(".txt"), "w") do io
                println(io, f, "(", join(tt.parameters, ", "), ")\n")
                println(io, Base.shell_escape("tileiras", args...), "\n")
                for lib in tile.tilelibs
                    println(io, "# ", lib.path, ": version ", lib.version)
                end
                isempty(tile.tilelibs) || println(io)
                println(io, rstrip(tileir_toolchain().compiler_identity))
            end
        end
        # Debug printing on, so that the file shows what `<name>.tile` holds.
        stage("Tile IR disassembly") do
            write(path(".mlir"), disassemble_tileir(tile.bytecode, bytecode_version;
                                                    debuginfo=true,
                                                    preview=!isempty(tile.tilelibs)))
        end
        cubin = stage("tileiras") do
            validate_tileiras_target(bytecode_version)
            assembled, _ = run_tileiras(tile.bytecode, sm_arch, tile.opt_level, tile.tilelibs)
            write(path(".cubin"), assembled)
            assembled
        end
        if cubin !== nothing
            stage("PTX") do
                write(path(".ptx"), extract_ptx(cubin))
            end
            stage("SASS") do
                write(path(".sass"), disassemble_cubin(cubin))
            end
        end
    end

    if position(errors) > 0
        write(path(".err"), take!(errors))
        @warn "Some compilation stages of $name failed; see $(path(".err"))"
    end
    return
end
