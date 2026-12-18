# Host-side kernel launch.
#
# Compiles a Julia function with `TileArray` arguments to Tile IR bytecode,
# runs `tileiras` to lower bytecode → CUBIN, loads the cubin into the active
# CUDA context, and launches it via `cudacall`. Compilation results are cached
# per job configuration on the kernel's inference result.

using ObjectFile: ObjectFile, readmeta, Sections
using CUDACore: CUDACore, CuArray, CuPtr, Managed, CuModule, CuFunction, CuContext, context, cudacall,
                device, capability, AbstractBackend, AbstractKernel, kernel_convert,
                kernel_compile
using CUDA_Compiler_jll
using GPUToolbox: LazyInitialized
using Preferences: @load_preference
using CompilerCaching: ObjCache

using Adapt: Adapt, adapt

"""
    KernelAdaptor

`Adapt.jl` adaptor used to convert host-side launch arguments into their
kernel-side counterparts. `AbstractArray`s become `TileArray`s; `Type`
values become `Constant`s. User-defined structs containing arrays compose
naturally via `Adapt.adapt_structure`. A rule that converts an array itself
should do so with `Adapt.adapt(to, array)`, so that a launch knows which
memory the kernel uses.

This is the cuTile analogue of `CUDACore.KernelAdaptor`.
"""
struct KernelAdaptor
    # The memory of the converted arrays, for a launch to acquire on its stream
    # (see `CUDACore.with_managed`); without it, conversion takes the pointers
    # for use on the task's stream.
    managed::Union{Nothing, Vector{Managed}}
end
KernelAdaptor() = KernelAdaptor(nothing)

Adapt.adapt_storage(to::KernelAdaptor, arr::AbstractArray) = kernel_tilearray(arr, arr, to.managed)
Adapt.adapt_storage(::KernelAdaptor, t::Type) = Constant(t)

# Adapt's defaults for `PermutedDimsArray` and `SubArray` recurse by
# rebuilding the wrapper around `adapt(parent)`. We can't follow that
# pattern because `TileArray` isn't `<:AbstractArray` — strided-wrapper
# state is absorbed into its `sizes`/`strides` fields directly. Short-circuit
# the recursion so the whole wrapper becomes a single TileArray.
Adapt.adapt_structure(to::KernelAdaptor, arr::PermutedDimsArray) =
    kernel_tilearray(arr, parent(arr), to.managed)
Adapt.adapt_structure(to::KernelAdaptor, arr::SubArray) = kernel_tilearray(arr, arr, to.managed)

# `arr`, whose memory starts at that of `base`.
kernel_tilearray(arr, base, ::Nothing) = tilearray(arr, device_pointer(base), nothing)
kernel_tilearray(arr, base, managed::Vector{Managed}) =
    tilearray(arr, managed_pointer(base, managed), nothing)

# The device address of `arr`, whose memory is recorded in `managed` rather than
# taken for use on the task's stream: like CUDACore's conversion of a `CuArray`
# for its own kernels, so that the launch orders the kernel after earlier uses
# of the memory on other streams. Other arrays take their pointer as usual.
function managed_pointer(arr::CuArray{T}, managed::Vector{Managed}) where {T}
    memory = CUDACore.check_capture(arr.data)[]
    push!(managed, memory)
    return reinterpret(Ptr{T}, convert(CuPtr{T}, memory.mem) + arr.offset)
end
# (as `Base.unsafe_convert(::Type{CuPtr{T}}, ::SubArray)` does for these views)
managed_pointer(V::SubArray{T, N, <:CuArray, <:Tuple{Vararg{Base.RangeIndex}}},
                managed::Vector{Managed}) where {T, N} =
    managed_pointer(parent(V), managed) + Base._memory_offset(V.parent, map(first, V.indices)...)
managed_pointer(V::SubArray{T, N, <:CuArray,
                            <:Tuple{Vararg{Union{Base.RangeIndex, Base.ReshapedUnitRange}}}},
                managed::Vector{Managed}) where {T, N} =
    managed_pointer(parent(V), managed) + (Base.first_index(V) - 1) * CUDACore.aligned_sizeof(T)
managed_pointer(arr::AbstractArray, ::Vector{Managed}) = device_pointer(arr)

"""
    cuTileconvert(x)

Convert a launch argument to its kernel-side form via `Adapt.adapt` with
`KernelAdaptor()`. Mirrors `CUDACore.cudaconvert`.
"""
cuTileconvert(x) = adapt(KernelAdaptor(), x)


#=============================================================================
 Backend registration — plugs cuTile into CUDACore's `@cuda` dispatch protocol.
=============================================================================#

"""
    TileBackend()

cuTile backend for `@cuda backend=...`. Routes the call through
[`cuTile.cufunction`](@ref) (Tile IR bytecode → tileiras → CUBIN) and
returns a [`TileKernel`](@ref) for launch.

```julia
@cuda backend=cuTile blocks=N my_kernel(a, b, c)        # via DefaultBackend()
@cuda backend=cuTile.TileBackend() blocks=N my_kernel(a, b, c)
```
"""
struct TileBackend <: AbstractBackend end

"""
    DefaultBackend() -> TileBackend

The default cuTile backend, looked up by `@cuda backend=cuTile`. Returns a
[`TileBackend`](@ref). Provided as the module-level resolution hook for
`CUDACore`'s `@cuda` dispatch.
"""
DefaultBackend() = TileBackend()

CUDACore.kernel_convert(::TileBackend, x) = cuTileconvert(x)
CUDACore.kernel_convert(::TileBackend, x, managed::Vector{Managed}) =
    adapt(KernelAdaptor(managed), x)

CUDACore.kernel_compile(::TileBackend, f::F, tt::TT=Tuple{}; kwargs...) where {F,TT} =
    cufunction(f, tt; kwargs...)


#=============================================================================
 Toolchain and target validation.
=============================================================================#

# User overrides from `LocalPreferences.toml`.
const tileiras_override = @load_preference("tileiras", nothing)
const bytecode_version_override = let s = @load_preference("bytecode_version", nothing)
    s === nothing ? nothing : VersionNumber(s)
end

function parse_compiler_timeout(value)
    value === nothing && return nothing
    value isa Real && !(value isa Bool) ||
        throw(ArgumentError("compiler_timeout_seconds must be a positive number"))
    timeout = Float64(value)
    isfinite(timeout) && timeout > 0 ||
        throw(ArgumentError("compiler_timeout_seconds must be a positive number"))
    return timeout
end

const compiler_timeout =
    parse_compiler_timeout(@load_preference("compiler_timeout_seconds", nothing))

# Cross-session CUBIN cache (see `assemble`). The `disk_cache` preference gates it;
# location and capacity follow Julia's object cache (`JULIA_OBJCACHE_PATH`,
# `JULIA_OBJCACHE_CAPACITY`, `JULIA_OBJCACHE=0`).
const disk_cache_enabled = let setting = @load_preference("disk_cache", true)
    setting isa Bool || throw(ArgumentError("disk_cache must be a boolean"))
    setting
end
# Preferences of the former private disk cache; no longer honoured (warned about in `__init__`).
const stale_cache_preferences = filter(!isnothing, [
    @load_preference("cache_dir", nothing) === nothing ? nothing : "cache_dir",
    @load_preference("cache_size_bytes", nothing) === nothing ? nothing : "cache_size_bytes"])

"Namespace of cuTile's CUBIN entries in the object cache."
const CUBIN_CACHE_NS = "cuTile/cubin"

"""
    CUBIN_CACHE_SCHEMA

Schema of the CUBIN cache key. Bump when the key framing or the meaning of the value
changes incompatibly; no existing entry matches afterwards.
"""
const CUBIN_CACHE_SCHEMA = 4

"""
    cubin_cache_fields(bytecode, sm_arch, opt_level, tilelibs=Tilelib[])

Key fields of the CUBIN cache entry for compiling `bytecode` with `tileiras` for
`sm_arch` at `opt_level`, linking `tilelibs`: the full `tileiras --version`
output, the target, the optimization level, the bytecode and the libraries'
identities. Hash with `ObjCache.keyhash(CUBIN_CACHE_SCHEMA, cubin_cache_fields(...)...)`.
"""
cubin_cache_fields(bytecode::Vector{UInt8}, sm_arch::VersionNumber, opt_level::Integer,
                   tilelibs::Vector{Tilelib}=Tilelib[]) =
    (tileir_toolchain().compiler_identity, sm_arch, opt_level, bytecode,
     tilelib_fields(tilelibs)...)

# Key fields identifying the tile libraries a kernel links, none for a kernel that
# links none, so that the keys of other kernels stay the same.
tilelib_fields(tilelibs::Vector{Tilelib}) =
    isempty(tilelibs) ? () :
    ("tilelibs", Iterators.flatten((lib.path, lib.version) for lib in tilelibs)...)

"""
    TileCompilerTimeoutError

The external Tile IR compiler exceeded the configured timeout.
"""
struct TileCompilerTimeoutError <: Exception
    seconds::Float64
end

function Base.showerror(io::IO, err::TileCompilerTimeoutError)
    print(io, "tileiras exceeded the ", err.seconds, " second compiler timeout; ",
          "reducing the tile size may reduce compilation time")
end

public TileCompilerTimeoutError

"""
    tileiras_available() -> Bool

Whether a `tileiras` binary is available, either through the `tileiras`
preference or through `CUDA_Compiler_jll`. The JLL lacks `tileiras` when its
selected CUDA version predates the compiler (CUDA 13.2) or when no artifact is
available for the platform.
"""
tileiras_available() =
    tileiras_override !== nothing ||
    (CUDA_Compiler_jll.is_available() && isdefined(CUDA_Compiler_jll, :tileiras))

function check_tileiras_available()
    tileiras_available() && return
    error("The selected CUDA_Compiler_jll (CUDA $(CUDA_Compiler_jll.cuda_version)) " *
          "does not provide `tileiras`; select CUDA 13.2 or newer, or set the " *
          "`tileiras` preference to a local binary.")
end

"""
    tileiras_path() -> String

Path to the `tileiras` binary. Honors the `tileiras` preference when set,
otherwise falls back to `CUDA_Compiler_jll.tileiras_path`.
"""
function tileiras_path()
    tileiras_override === nothing || return tileiras_override
    check_tileiras_available()
    return CUDA_Compiler_jll.tileiras_path
end

"""
    tileiras_root() -> String

CUDA toolkit root passed to `tileiras` as `CUDA_ROOT`. With the `tileiras`
preference set, derived as the parent of the override binary's `bin/`
directory; otherwise the JLL's `artifact_dir`.
"""
tileiras_root() =
    tileiras_override === nothing ? CUDA_Compiler_jll.artifact_dir :
                                    dirname(dirname(tileiras_override))

"""
    tileiras_cmd(args...) -> Cmd

Construct a Cmd to invoke `tileiras` with `args`, with `CUDA_ROOT` set
to [`tileiras_root`](@ref).
"""
function tileiras_cmd(args...)
    check_tileiras_available()
    cmd = tileiras_override === nothing ?
        `$(CUDA_Compiler_jll.tileiras()) $args` :
        Cmd([tileiras_override, args...])
    return addenv(cmd, "CUDA_ROOT" => tileiras_root())
end

"""
    tileir_disassembler_available() -> Bool

Whether a Tile IR disassembler is available. `tileirdisasm` ships with CUDA 13.4
and newer, next to `tileiras`: in `CUDA_Compiler_jll`, or in the toolkit of the
`tileiras` preference.
"""
tileir_disassembler_available() =
    tileiras_override !== nothing ?
        isfile(joinpath(dirname(tileiras_override), "tileirdisasm")) :
        CUDA_Compiler_jll.is_available() && isdefined(CUDA_Compiler_jll, :tileirdisasm)

"""
    tileir_disassembler(; debuginfo=false) -> Cmd

Return the lazily-resolved Tile IR disassembler, `tileirdisasm` from the same
toolkit as `tileiras`.
"""
function tileir_disassembler(; debuginfo::Bool=false)
    cmd = get!(discover_tileir_disassembler, tileir_disassembler_cache).command
    return debuginfo ? `$cmd --print-debug-info` : cmd
end

tileir_disassembler_version() =
    get!(discover_tileir_disassembler, tileir_disassembler_cache).version

struct TileIRDisassembler
    command::Cmd
    version::VersionNumber
end

const tileir_disassembler_cache = LazyInitialized{TileIRDisassembler}()

function discover_tileir_disassembler()
    if !tileir_disassembler_available()
        tileiras_override === nothing || error(
            "no `tileirdisasm` next to $(tileiras_override); Tile IR disassembly " *
            "requires CUDA 13.4 or newer")
        CUDA_Compiler_jll.is_available() || error(
            "No CUDA compiler is available to disassemble Tile IR; select CUDA 13.4 " *
            "or newer with the CUDA_Compiler_jll `version` preference")
        error("The selected CUDA_Compiler_jll (CUDA $(CUDA_Compiler_jll.cuda_version)) " *
              "does not provide `tileirdisasm`; Tile IR disassembly requires CUDA 13.4 " *
              "or newer")
    end
    disasm = tileiras_override === nothing ? CUDA_Compiler_jll.tileirdisasm() :
                                             `$(joinpath(dirname(tileiras_override), "tileirdisasm"))`
    proc, log = run_and_collect(`$disasm --version`)
    success(proc) || error("tileirdisasm --version failed with exit code " *
                           "$(proc.exitcode):\n$log")
    return TileIRDisassembler(disasm, parse_tileiras_version(log))
end

# `tileiras` runs `ptxas`, which a `tileiras` killed alone leaves running. Outside of
# Windows the compiler therefore runs in a session of its own, whose process group
# is killed whole. On Windows, `detach` would instead take the compiler out of the
# job object that kills it when Julia exits, so only the compiler is killed there.
function kill_group(proc)
    Sys.iswindows() && return kill(proc, Base.SIGKILL)
    # Like `kill(::Process)`, hold the lock so that the process isn't reaped (and
    # its pid reused) between the check and the signal.
    Base.iolock_begin()
    try
        process_running(proc) &&
            ccall(:kill, Cint, (Cint, Cint), -getpid(proc), Base.SIGKILL)
    finally
        Base.iolock_end()
    end
    return
end

function run_and_collect(cmd; timeout=compiler_timeout)
    stdout = Pipe()
    cmd = Sys.iswindows() ? ignorestatus(cmd) : detach(ignorestatus(cmd))
    proc = run(pipeline(cmd; stdout, stderr=stdout), wait=false)
    close(stdout.in)
    reader = Threads.@spawn String(read(stdout))
    timed_out = Ref(false)
    timer = if timeout === nothing
        nothing
    else
        Timer(timeout) do _
            if process_running(proc)
                timed_out[] = true
                kill_group(proc)
            end
        end
    end
    try
        Base.wait(proc)
    finally
        timer === nothing || close(timer)
        # In its own session, the compiler doesn't see a Ctrl-C, so an interrupted
        # wait must not leave it behind.
        kill_group(proc)
    end
    log = strip(fetch(reader))
    timed_out[] && throw(TileCompilerTimeoutError(timeout))
    return proc, log
end

function cleanup_tileiras_remarks(remarks::AbstractString)
    starts = findall(r"(?m)^---(?:[ \t].*)?\r?$", remarks)
    if length(starts) >= 2
        prefix = remarks[firstindex(remarks):prevind(remarks, first(starts).start)]
        documents = String[]
        seen = Set{String}()
        for (i, start) in enumerate(starts)
            stop = i == length(starts) ? lastindex(remarks) :
                   prevind(remarks, starts[i + 1].start)
            document = String(SubString(remarks, start.start, stop))
            if document ∉ seen
                push!(seen, document)
                push!(documents, document)
            end
        end
        remarks = prefix * join(documents)
    end

    lines = readlines(IOBuffer(remarks); keep=true)
    folded = String[]
    i = 1
    while i <= length(lines)
        line = lines[i]
        push!(folded, line)
        if startswith(line, "  - Reason:")
            i += 1
            while i <= length(lines) && lines[i] == line
                i += 1
            end
        else
            i += 1
        end
    end
    return join(folded)
end

# The `tileiras` arguments assembling `input` to `output`, linking `tilelibs`.
function tileiras_args(input::AbstractString, output::AbstractString, sm_arch::VersionNumber,
                       opt_level::Int, tilelibs::Vector{Tilelib}=Tilelib[])
    args = String[input, "-o", output, "--gpu-name", format_sm_arch(sm_arch),
                  "-O$(opt_level)", "--lineinfo"]
    if !isempty(tilelibs)
        push!(args, "--preview=simt")
        for lib in tilelibs
            push!(args, "-l", lib.path)
        end
    end
    return args
end

# Foreign calls are emitted as SIMT preview bytecode, which only a `tileiras` of the
# same major and minor version accepts.
function check_simt_preview_tileiras()
    version = tileiras_version()
    is_simt_preview_version(version) || throw(ArgumentError(
        "foreign calls require tileiras $(SIMT_PREVIEW_VERSION.major)." *
        "$(SIMT_PREVIEW_VERSION.minor), but the selected tileiras is v$version"))
    return nothing
end

function run_tileiras(bytecode::Vector{UInt8}, sm_arch::VersionNumber,
                      opt_level::Int, tilelibs::Vector{Tilelib}=Tilelib[];
                      remarks::Bool=false)
    isempty(tilelibs) || check_simt_preview_tileiras()
    input_path = tempname() * ".tile"
    output_path = tempname() * ".cubin"
    remarks_path = tempname() * ".remarks.yaml"
    compiled = false
    try
        write(input_path, bytecode)
        args = tileiras_args(input_path, output_path, sm_arch, opt_level, tilelibs)
        if remarks
            append!(args, ["--remark-format=yaml", "--remarks=all",
                           "--remarks-output-file=$(remarks_path)"])
        end
        proc, log = run_and_collect(tileiras_cmd(args...))
        if !success(proc)
            reason = proc.termsignal > 0 ? "tileiras received signal $(proc.termsignal)" :
                                           "tileiras exited with code $(proc.exitcode)"
            msg = "Failed to compile Tile IR ($reason)"
            isempty(log) || (msg *= "\n" * log)
            msg *= "\nIf you think this is a bug, please file an issue and attach $(input_path)"
            if parse(Bool, get(ENV, "BUILDKITE", "false"))
                run(`buildkite-agent artifact upload $(input_path)`)
            end
            error(msg)
        end
        compiled = true
        cubin = read(output_path)
        remark_text = remarks && isfile(remarks_path) ?
                      cleanup_tileiras_remarks(read(remarks_path, String)) : ""
        return cubin, remark_text
    finally
        compiled && rm(input_path, force=true)
        rm(output_path, force=true)
        rm(remarks_path, force=true)
    end
end

"""
    extract_ptx(io::IO) -> String
    extract_ptx(cubin::AbstractVector{UInt8}) -> String

The PTX recorded in a CUBIN. [`run_tileiras`](@ref) compiles with
`--lineinfo`, which makes the assembler embed the PTX it consumed in a
`.nv_debug_ptx_txt` section (one NUL-terminated entry per line, used by
`cuda-gdb` for PTX-level source display). Before CUDA 13.5, `tileiras` only
does so for bytecode with debug info.
"""
function extract_ptx(io::IO)
    # CUBINs are ELF64 files with a machine type binutils does not know;
    # ObjectFile.jl only needs the section headers.
    handle = only(readmeta(io))
    section = findfirst(Sections(handle), ".nv_debug_ptx_txt")
    section === nothing && error(
        "CUBIN does not embed PTX (no .nv_debug_ptx_txt section); it was compiled " *
        "without line info, or from bytecode without debug info by tileiras < 13.5")
    lines = split(String(read(section)), '\0'; keepempty=false)
    return join(lines, '\n') * "\n"
end
extract_ptx(cubin::AbstractVector{UInt8}) = extract_ptx(IOBuffer(cubin))

"""
    nvdisasm_cmd(args...) -> Cmd

Construct a Cmd to invoke `nvdisasm` with `args`. With the `tileiras`
preference set, requires `nvdisasm` from the same toolkit; otherwise uses
`CUDA_Compiler_jll`.
"""
function nvdisasm_cmd(args...)
    if tileiras_override !== nothing
        disasm = joinpath(dirname(tileiras_override), "nvdisasm")
        isfile(disasm) || error("no `nvdisasm` next to $(tileiras_path())")
        return `$disasm $args`
    end
    CUDA_Compiler_jll.is_available() && isdefined(CUDA_Compiler_jll, :nvdisasm) ||
        error("CUDA_Compiler_jll does not provide `nvdisasm`")
    return `$(CUDA_Compiler_jll.nvdisasm()) $args`
end

"""
    disassemble_cubin(cubin::Vector{UInt8}) -> String

Disassemble a CUBIN to SASS using `nvdisasm`.
"""
function disassemble_cubin(cubin::Vector{UInt8})
    mktempdir() do dir
        path = joinpath(dir, "kernel.cubin")
        write(path, cubin)
        read(nvdisasm_cmd(path), String)
    end
end

const TILEIRAS_VERSION_REGEX = r"V(\d+\.\d+\.\d+)"

function parse_tileiras_version(log::AbstractString)
    m = match(TILEIRAS_VERSION_REGEX, log)
    m === nothing && throw(ArgumentError(
        "version output does not contain a V<major>.<minor>.<patch> token:\n$log"))
    return VersionNumber(m.captures[1])
end

function select_bytecode_version(max_version::VersionNumber,
                                 requested::Union{VersionNumber, Nothing})
    validate_bytecode_version(max_version)
    requested === nothing && return max_version
    validate_bytecode_version(requested)
    requested <= max_version || throw(ArgumentError(
        "bytecode_version=v$requested was requested, but the selected tileiras only " *
        "accepts through v$max_version"))
    return requested
end

function probe_max_bytecode_version()
    last_log = ""
    for version in reverse(SUPPORTED_BYTECODE_VERSIONS)
        # Empty bytecode (no functions) — just a header + section terminator.
        probe = write_bytecode!(0; version) do writer, func_buf
        end
        input_path = tempname() * ".tile"
        output_path = tempname() * ".cubin"
        try
            write(input_path, probe)
            proc, log = run_and_collect(tileiras_cmd(input_path, "-o", output_path,
                                                     "--gpu-name", "sm_100"))
            success(proc) && return version
            last_log = log
        finally
            rm(input_path, force=true)
            rm(output_path, force=true)
        end
    end
    error("tileiras rejected every supported bytecode version " *
          "($(join(reverse(SUPPORTED_BYTECODE_VERSIONS), ", "))); last log:\n$last_log")
end

struct TileIRToolchain
    tileiras_version::VersionNumber
    compiler_identity::String
    max_bytecode_version::VersionNumber
    bytecode_version::VersionNumber
end

const tileir_toolchain_cache = LazyInitialized{TileIRToolchain}()

function discover_tileir_toolchain()
    bytecode_version_override === nothing ||
        validate_bytecode_version(bytecode_version_override)
    check_tileiras_available()

    proc, identity = run_and_collect(tileiras_cmd("--version"))
    success(proc) || error("tileiras --version failed with exit code " *
                           "$(proc.exitcode):\n$identity")
    version = parse_tileiras_version(identity)
    max_version = probe_max_bytecode_version()
    selected_version = select_bytecode_version(max_version, bytecode_version_override)
    return TileIRToolchain(version, identity, max_version, selected_version)
end

tileir_toolchain() = get!(discover_tileir_toolchain, tileir_toolchain_cache)

"""
    tileiras_version() -> VersionNumber

Version of the selected `tileiras` executable. The executable is resolved and
queried lazily, once per process.
"""
tileiras_version() = tileir_toolchain().tileiras_version

"""
    bytecode_version() -> VersionNumber

The validated Tile IR bytecode version emitted by default. This is either the
highest version accepted by the selected `tileiras`, or the `bytecode_version`
preference after checking that both cuTile and `tileiras` support it.
"""
bytecode_version() = tileir_toolchain().bytecode_version

function validate_tileiras_target(version::VersionNumber)
    validate_bytecode_version(version)
    max_version = tileir_toolchain().max_bytecode_version
    version <= max_version || throw(ArgumentError(
        "Tile IR bytecode v$version cannot be compiled by the selected tileiras, which " *
        "accepts through v$max_version"))
    return nothing
end

"""
    tile_ir_requirement(cap::VersionNumber) -> Union{Tuple{String,VersionNumber}, Nothing}

The architecture-family name and the minimum bytecode version Tile IR requires
on a device of compute capability `cap`, or `nothing` if Tile IR is not
supported on that capability at all. Pure (no device access) so the gate logic
in [`validate_tile_ir_target`](@ref) can be unit-tested without a GPU.
"""
function tile_ir_requirement(cap::VersionNumber)
    if cap >= v"10.0"       # Blackwell
        return ("Blackwell", v"13.1")
    elseif cap >= v"9.0"    # Hopper
        return ("Hopper", v"13.3")
    elseif cap >= v"8.0"    # Ampere / Ada
        return ("Ampere/Ada", v"13.2")
    else
        return nothing
    end
end

"""
    validate_tile_ir_target(sm_arch, version)

Validate that bytecode `version` supports Tile IR on `sm_arch`: Blackwell needs
v13.1+, Hopper v13.3+, Ampere/Ada v13.2+.
"""
function validate_tile_ir_target(sm_arch::VersionNumber, version::VersionNumber)
    validate_bytecode_version(version)
    requirement = tile_ir_requirement(sm_arch)
    requirement === nothing && throw(ArgumentError(
        "Tile IR is not supported on compute capability $sm_arch ($(format_sm_arch(sm_arch)))"))
    arch, min_version = requirement
    version >= min_version || throw(ArgumentError(
        "Tile IR on $arch ($(format_sm_arch(sm_arch))) requires bytecode v$min_version+, " *
        "got v$version"))
    return nothing
end

#=============================================================================
 Compilation: bytecode → CUBIN → CuFunction.
=============================================================================#

"""
    assemble(bytecode, sm_arch, opt_level, tilelibs=Tilelib[]) -> Vector{UInt8}

Assemble Tile IR bytecode to a CUBIN with `tileiras`, linking the tile libraries
`tilelibs`, through the disk cache.
"""
function assemble(bytecode::Vector{UInt8}, sm_arch::VersionNumber, opt_level::Int,
                  tilelibs::Vector{Tilelib}=Tilelib[])
    isempty(tilelibs) || check_simt_preview_tileiras()
    # Cross-session cache of the tileiras output. The key covers every input
    # that changes the CUBIN: bytecode, sm_arch, opt_level, the tileiras
    # identity and the tile libraries, so different compiler builds never
    # collide. `bytecode_version` is encoded in the bytecode itself, so it's
    # covered transitively. A tile library is identified by its path and
    # version (see `Tilelib`), not its contents. CUBIN is address-free, so it is
    # always persistable.
    run() = first(run_tileiras(bytecode, sm_arch, opt_level, tilelibs))
    disk_cache_enabled || return run()
    return ObjCache.get!(run, CUBIN_CACHE_NS,
                         cubin_cache_fields(bytecode, sm_arch, opt_level, tilelibs)...;
                         schema=CUBIN_CACHE_SCHEMA, persistable=true)
end

# The compiled form of one configuration of a kernel: its CUBIN and, once asked
# for, its digest (see `kernel_digest`), shared by every CUDA context and persisted
# with the inference result, and the session-local kernels linked from it.
mutable struct TileCompilerResults
    cubin::Union{Nothing, Vector{UInt8}}
    digest::Union{Nothing, Vector{UInt8}}
    # The code CUDA.jl compiled for the SIMT functions linked into `cubin`, which
    # the inference result doesn't depend on; `nothing` until compiled.
    simt::Union{Nothing, Vector{SIMTDependency}}
    # linear-scanned by context; usually holds a single entry
    kernels::Vector{Tuple{CuContext, CuFunction}}
    TileCompilerResults() = new(nothing, nothing, nothing, Tuple{CuContext, CuFunction}[])
end

# Whether the results, compiled or not, are valid in `world`: whether every SIMT
# function they link compiles to the same code there. Compiles those that don't
# have code for `world` yet, so the caller must not hold `job_results_lock`.
function simt_valid(res::TileCompilerResults, world::UInt)
    deps = Base.@lock job_results_lock res.simt
    deps === nothing && return true
    return all(dep -> simt_dependency_valid(dep, world), deps)
end

# The results of every job of a kernel, attached by CompilerCaching to the
# kernel's inference result (and persisted with it into package images). One
# inferred source serves every target and hint configuration, so entries are
# keyed by config; the inference result itself outlives any one world. A kernel
# calling SIMT functions can have several entries for one config, one for every
# version of those functions it was compiled with.
mutable struct JobResults
    entries::Vector{Pair{TileConfig, TileCompilerResults}}
    JobResults() = new(Pair{TileConfig, TileCompilerResults}[])
end

# Guards result lookup and publication, including CUBINs and linked kernels.
# Compilation and module loading run outside the lock.
const job_results_lock = ReentrantLock()

# Results whose CUBIN is being compiled, see `ensure_cubin!`. Kept out of
# `TileCompilerResults`, which is serialized into package images.
const compiling = IdDict{TileCompilerResults,Threads.Condition}()

"""
    cached_results(job::TileJob, [ci]) -> TileCompilerResults

The results slot of a job on its CodeInstance `ci`, created empty on first
access. Runs inference if the job's source has not been inferred yet.

Results that link SIMT functions are only returned if those functions compile
to the same code in the job's world (see `simt_valid`); otherwise a new slot
is created. Results that are still being compiled are returned regardless, and
checked by `compile_or_lookup` once compiled.
"""
function cached_results(job::TileJob, ci::Core.CodeInstance=infer(job))
    table = results(inference_cache(job), ci)
    # results of this config that link SIMT functions compiling to other code now
    invalid = nothing
    while true
        unchecked = nothing
        Base.@lock job_results_lock begin
            for (config, res) in table.entries
                # configs are immutable, so `===` compares them structurally
                config === job.config || continue
                invalid !== nothing && any(r -> r === res, invalid) && continue
                deps = res.simt
                (deps === nothing || isempty(deps)) && return res
                unchecked = push!(something(unchecked, TileCompilerResults[]), res)
            end
            if unchecked === nothing
                res = TileCompilerResults()
                push!(table.entries, job.config => res)
                return res
            end
        end
        # checking may compile SIMT functions, so not under the lock
        for res in unchecked
            simt_valid(res, job.world) && return res
            invalid = push!(something(invalid, TileCompilerResults[]), res)
        end
    end
end

"""
    compile_or_lookup(job::TileJob) -> TileCompilerResults

The compilation results of `job`, compiling on a miss. Distinct jobs compile
concurrently, while concurrent misses for the same job wait for the task that
compiles it. The `@device_code_*` hook observes hits as well as misses. No CUDA
context required.
"""
function compile_or_lookup(job::TileJob)
    # Compile the source of the CodeInstance holding the results: a later lookup
    # may find another one (e.g. once a package image dropped this one's source).
    ci = infer(job)
    res = cached_results(job, ci)
    # Report before claiming the compilation, which other lookups of this job wait
    # for: the hook may look up the job itself.
    GPUCompiler.run_compile_hook(job)
    ensure_cubin!(res) do
        cubin, simt = compile_with_dependencies(job, ci)
        # The digest of a kernel calling SIMT functions covers the code CUDA.jl
        # compiled for them in this world, so it is emitted with the CUBIN. Both are
        # recorded before the CUBIN is published, which tells waiters to check them.
        digest = isempty(simt) ? nothing : kernel_digest(job, ci)
        Base.@lock job_results_lock begin
            res.simt = simt
            digest === nothing || (res.digest = digest)
        end
        cubin
    end
    # Results compiled by a lookup in another world may link SIMT functions that
    # compile to other code in this one.
    simt_valid(res, job.world) || return compile_or_lookup(job)
    # Package images carry the digest, so that a tuned launch of one of their
    # kernels that finds these results does not have to emit it again.
    ccall(:jl_generating_output, Cint, ()) == 1 && ensure_digest!(res, job, ci)
    return res
end

"""
    kernel_digest(job::TileJob, [ci]) -> Vector{UInt8}

A hash of what `job` compiles to, which tuning records are keyed by: the Tile IR
bytecode, emitted without debug information, the optimization level and the tile
libraries it links. The debug information holds source paths and line numbers,
which differ between installations and change when unrelated lines are edited.
"""
function kernel_digest(job::TileJob, ci::Core.CodeInstance=infer(job))
    (; bytecode, opt_level, tilelibs) = emit_tile(job, ci; debuginfo=false)
    return ObjCache.keyhash(KERNEL_DIGEST_SCHEMA, bytecode, opt_level,
                            tilelib_fields(tilelibs)...)
end

# Bump when the digest stops identifying the same code, e.g. when it covers more
# inputs; tuning records keyed by an earlier digest no longer match afterwards.
const KERNEL_DIGEST_SCHEMA = 1

# The digest of `job`, whose results are `res`, computed on first request: it means
# emitting the code a second time, which only tuning needs.
function ensure_digest!(res::TileCompilerResults, job::TileJob, ci::Core.CodeInstance)
    digest = Base.@lock job_results_lock res.digest
    digest === nothing || return digest
    digest = kernel_digest(job, ci)
    Base.@lock job_results_lock begin
        # another task may have computed it meanwhile, to the same value
        res.digest === nothing && (res.digest = digest)
        return res.digest::Vector{UInt8}
    end
end

# The results `res`, with the CUBIN `compile()` returns unless one is published
# already. Concurrent calls for the same results wait for the one compiling it,
# and compile it themselves if that fails.
function ensure_cubin!(compile, res::TileCompilerResults)
    Base.@lock job_results_lock begin
        while res.cubin === nothing
            compiled = get(compiling, res, nothing)
            compiled === nothing && return compile_and_publish!(compile, res)
            wait(compiled)
        end
    end
    return res
end

# Called with `job_results_lock` held, which is released while compiling.
@noinline function compile_and_publish!(compile, res::TileCompilerResults)
    compiled = Threads.Condition(job_results_lock)
    compiling[res] = compiled
    try
        unlock(job_results_lock)
        cubin = try
            compile()
        finally
            # an interrupt here would leave us without the lock, unable to wake waiters
            Base.disable_sigint(() -> lock(job_results_lock))
        end
        res.cubin = cubin
        return res
    finally
        delete!(compiling, res)
        notify(compiled)
    end
end

# Caller holds job_results_lock.
function find_kernel(res::TileCompilerResults, ctx::CuContext)
    for (cached_ctx, fun) in res.kernels
        cached_ctx === ctx && return fun
    end
    return nothing
end

"""
    link(job::TileJob, res::TileCompilerResults) -> CuFunction

Load the job's CUBIN onto the active CUDA context.
"""
function link(job::TileJob, res::TileCompilerResults)
    cumod = CuModule(res.cubin::Vector{UInt8})
    return CuFunction(cumod, job.config.name)
end


#=============================================================================
 TileKernel + cufunction: hoisted compilation step.

 Mirrors the `cufunction(f, tt) -> HostKernel` pattern in CUDACore. Once
 obtained, calling `(::TileKernel)(args...; blocks=…)` skips the MI lookup
 and cache dispatch — only argument flatten + `cudacall` runs.
=============================================================================#

"""
    TileKernel{F, TT}

A compiled cuTile kernel. Returned by [`cuTile.cufunction`](@ref) and the
target of `(::TileKernel)(args...; blocks, …)` calls. Concrete subtype of
`CUDACore.AbstractKernel`.
"""
struct TileKernel{F, TT} <: AbstractKernel{F, TT}
    f::F
    fun::CuFunction
    # The options given to `cufunction`, from which variants for other argument
    # types or overlap patterns are compiled (an omitted `sm_arch` then means the
    # active device's), and the overlap labels (see `overlap_labels`) of their
    # alias groups.
    opts::NamedTuple
    labels::Vector{Int}
end

# The resource queries CUDACore provides for its own kernels, so that
# `CUDA.registers(k)` and `CUDA.memory(k)` work on a `TileKernel` too.
function CUDACore.memory(k::TileKernel)
    attr = CUDACore.attributes(k.fun)
    return (:local=>attr[CUDACore.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES],
            shared=attr[CUDACore.FUNC_ATTRIBUTE_SHARED_SIZE_BYTES],
            constant=attr[CUDACore.FUNC_ATTRIBUTE_CONST_SIZE_BYTES])
end
CUDACore.registers(k::TileKernel) =
    CUDACore.attributes(k.fun)[CUDACore.FUNC_ATTRIBUTE_NUM_REGS]

"""
    cuTile.cufunction(f, tt=Tuple{}; sm_arch=nothing, opt_level=nothing,
                      num_ctas=nothing, occupancy=nothing, num_worker_warps=nothing,
                      name=nothing, alias_groups=()) -> TileKernel

Compile `f` for the cuTile backend. `tt` is the tuple of *converted*
argument types (i.e. after `cuTileconvert`/`Adapt.adapt(KernelAdaptor(), …)`).
Compilation is cached; calling `cufunction` repeatedly with the same
`(f, tt, opts)` is O(1) after the first compile.

Mirrors `CUDACore.cufunction` but produces a [`TileKernel`](@ref). Results are
stored on the kernel's Julia `CodeInstance`, so invalidation rides on Julia's
normal CI lifecycle.
"""
function cufunction(f::F, tt::Type{TT}=Tuple{};
                    sm_arch::Union{VersionNumber, Nothing}=nothing,
                    opt_level::Union{Int, Nothing}=nothing,
                    num_ctas::Union{Int, Nothing}=nothing,
                    occupancy::Union{Int, Nothing}=nothing,
                    num_worker_warps::Union{Int, Nothing}=nothing,
                    name::Union{String, Nothing}=nothing,
                    alias_groups::AliasGroups=()) where {F, TT<:Tuple}
    opts = (; sm_arch, opt_level, num_ctas, occupancy, num_worker_warps, name, alias_groups)
    return lookup_kernel(f, tt, opts)
end

# The options of `cufunction`, as it passes them to `lookup_kernel`.
kernel_options(; sm_arch::Union{VersionNumber, Nothing}=nothing,
               opt_level::Union{Int, Nothing}=nothing, num_ctas::Union{Int, Nothing}=nothing,
               occupancy::Union{Int, Nothing}=nothing,
               num_worker_warps::Union{Int, Nothing}=nothing,
               name::Union{String, Nothing}=nothing, alias_groups::AliasGroups=()) =
    (; sm_arch, opt_level, num_ctas, occupancy, num_worker_warps, name, alias_groups)

# Inlined, so that a launch compiles no method for this per signature.
@inline function lookup_kernel(f::F, ::Type{TT}, opts::NamedTuple) where {F, TT<:Tuple}
    # Kernels are looked up in the latest world rather than the caller's, so that a
    # redefinition shows on the next launch even from code that is already running.
    world = Base.get_world_counter()
    fun, labels = GPUCompiler.cached_lookup(KernelLookup(f, TT, opts, world),
                                            Tuple{CuFunction, Vector{Int}}, F, TT,
                                            (context(), world, opts))
    return TileKernel{F, TT}(f, fun, opts, labels)
end

# What `cufunction` runs when the kernel isn't cached: a callable struct rather
# than a closure, whose type would differ for every kernel.
struct KernelLookup
    f::Any
    tt::Type
    opts::NamedTuple
    world::UInt
end

function (l::KernelLookup)()
    (; f, tt, opts, world) = l
    # `tileiras` generates architecture-specific code (`sm_100a`), so a kernel
    # only runs on the exact architecture it was compiled for. Reflection may
    # target other architectures; execution cannot.
    device_arch = device_sm_arch()
    if opts.sm_arch === nothing
        opts = merge(opts, (; sm_arch=device_arch))
    elseif opts.sm_arch != device_arch
        throw(ArgumentError(
            "Cannot execute code compiled for $(format_sm_arch(opts.sm_arch)) on $(device()) " *
            "(compute capability $device_arch); omit `sm_arch` or pass the device's"))
    end

    # Unwrap Constant arguments for method lookup and seed their values into inference.
    argtypes, const_argtypes = unwrap_argtypes(f, tt)

    # The compilation pipeline (typeinf!, codegen, bytecode emission) gets
    # invalidated by any package that defines methods on Base.Compiler hooks
    # like `OptimizationParams(::AbstractInterpreter)`. To reuse precompiled
    # native code, run the pipeline in the world captured at __init__.
    fun = invoke_frozen(cufunction_compile, f, argtypes, const_argtypes, opts, world)::CuFunction
    labels = groups_to_labels(opts.alias_groups, array_leaves(tt.parameters))
    return fun, labels
end

# Inner compilation routine; called via `invoke_frozen` so its method dispatches
# happen in the world captured at __init__, reusing precompiled native code
# even when later-loaded packages would otherwise have invalidated it. It isn't
# specialized on the constant arguments or the options, whose types differ
# with the constants given, which options are set, and the alias grouping.
Base.@nospecializeinfer function cufunction_compile(@nospecialize(f), @nospecialize(argtypes),
                                                    @nospecialize(const_argtypes::Union{Tuple, Nothing}),
                                                    @nospecialize(opts::NamedTuple), world::UInt)
    job = tile_job(kernel_method_instance(f, argtypes, world), world; const_argtypes, opts...)
    res = compile_or_lookup(job)

    # Resolve the function for the active context. `CuFunction`s are session-local
    # handles, so they live in the results struct's linear cache rather than being
    # persisted; the scan is almost always over a single entry.
    ctx = context()
    fun = Base.@lock job_results_lock find_kernel(res, ctx)
    fun === nothing || return fun
    fun = link(job, res)
    # don't cache session-local handles while generating output: the results struct
    # is serialized into the package image along with its inference result.
    if ccall(:jl_generating_output, Cint, ()) != 1
        Base.@lock job_results_lock begin
            cached = find_kernel(res, ctx)
            cached === nothing || return cached
            push!(res.kernels, (ctx, fun))
        end
    end
    return fun
end

# The digest of the code `k` launches, kept with its compilation results. Not kept
# on the kernel: a field more made every launch allocate more.
function kernel_digest(k::TileKernel{F, TT}) where {F, TT}
    # as `KernelLookup` compiles it: an omitted `sm_arch` means the device's
    opts = k.opts
    opts.sm_arch === nothing && (opts = merge(opts, (; sm_arch=device_sm_arch())))
    argtypes, const_argtypes = unwrap_argtypes(k.f, TT)
    world = Base.get_world_counter()
    job = tile_job(kernel_method_instance(k.f, argtypes, world), world; const_argtypes, opts...)
    # not through `compile_or_lookup`, which would report the kernel to the
    # `@device_code_*` hook as if it were compiled again
    ci = infer(job)
    # The results `k` was linked from, rather than those valid in this world: a
    # SIMT function it calls may have been redefined since.
    res = @something linked_results(job, ci, k.fun) cached_results(job, ci)
    return ensure_digest!(res, job, ci)
end

# The results of the config of `job` that `fun` was linked from, if any.
function linked_results(job::TileJob, ci::Core.CodeInstance, fun::CuFunction)
    table = results(inference_cache(job), ci)
    Base.@lock job_results_lock begin
        for (config, res) in table.entries
            config === job.config || continue
            any(((_, linked),) -> linked === fun, res.kernels) && return res
        end
    end
    return nothing
end

# Tile IR has a 24-bit grid limit per dimension.
const MAX_GRID_DIM = (1 << 24) - 1

# Append the kernel parameters that `val_expr`, a value of type `T`, flattens to
# (expressions and their types), in the order of codegen's
# `flatten_struct_params!`: an array's pointer, sizes and strides, nothing for a
# ghost, a primitive as is, and any other struct field by field.
function flatten_params!(arg_exprs, type_exprs, @nospecialize(T), val_expr)
    if T <: TileArray
        push!(arg_exprs, :($val_expr.ptr))
        push!(type_exprs, fieldtype(T, :ptr))
        sizes_T = fieldtype(T, :sizes)
        for i in 1:fieldcount(sizes_T)
            push!(arg_exprs, :($val_expr.sizes[$i]))
            push!(type_exprs, fieldtype(sizes_T, i))
        end
        strides_T = fieldtype(T, :strides)
        for i in 1:fieldcount(strides_T)
            push!(arg_exprs, :($val_expr.strides[$i]))
            push!(type_exprs, fieldtype(strides_T, i))
        end
    elseif is_ghost_type(T)
        # contribute nothing
    elseif isprimitivetype(T)
        push!(arg_exprs, val_expr)
        push!(type_exprs, T)
    else
        for i in 1:fieldcount(T)
            flatten_params!(arg_exprs, type_exprs, fieldtype(T, i),
                            :(getfield($val_expr, $i)))
        end
    end
    return
end

# How launches behave. In a dry run (`dry`), as while `autotune` compiles its
# candidates, a launch selects and loads its kernel and checks its grid, but
# returns before submitting it. `observed`, set by `tuned` to identify the code it
# launches, collects the kernel of every launch, dry runs included. One scoped
# value rather than two, as every binding makes `with` cost more.
struct LaunchMode
    dry::Bool
    observed::Union{Nothing, Vector{TileKernel}}
end
const launch_mode = ScopedValue(LaunchMode(false, nothing))

is_dry_run() = launch_mode[].dry

# Reports a launch of `kernel` with grid `blocks` to the observer, and returns
# whether it is a dry run.
function observe_launch(kernel::TileKernel, blocks)
    mode = launch_mode[]
    mode.observed === nothing || push!(mode.observed, kernel)
    mode.dry || return false
    checked_grid(blocks)
    return true
end

# A kernel call acquires its arrays' memory for the launch's stream before calling
# the kernel, which a dry run, submitting nothing, must not do.
function CUDACore.kernel_launch(kernel::TileKernel, call::CUDACore.KernelCall{TileBackend};
                                kwargs...)
    is_dry_run() && return kernel(call.arguments...; kwargs...)
    return @invoke CUDACore.kernel_launch(kernel::AbstractKernel, call::CUDACore.KernelCall;
                                          kwargs...)
end

# `convert=Val(...)` is the AbstractKernel callable convention from CUDACore;
# `@cuda` passes `convert=Val(false)` because it converted the arguments
# already. Arguments are always taken as converted, so direct `kernel(args...)`
# calls must convert them first.
@generated function (k::TileKernel{F})(args::Vararg{Any, N}; convert=Val(false),
                                       kwargs...) where {F, N}
    leaves = Tuple(array_leaves(args))
    # The kernel assumes the argument types and the overlap pattern it was
    # compiled for. Another one (from a `launch=false` kernel or a rebound
    # call) needs a variant: an array of another type can differ in the layout
    # facts its `ArraySpec` records, such as alignment.
    tt = Tuple{args...}
    select = if tt == k.parameters[2]
        :(same_labels(k.labels, labels) ? k : variant(k, $tt, labels, $leaves))
    else
        :(variant(k, $tt, labels, $leaves))
    end
    quote
        labels = overlap_labels(args...)
        kernel = $select
        observe_launch(kernel, get(kwargs, :blocks, 1)) && return nothing
        launch_params(kernel.fun, kernel_params(k.f, args...); kwargs...)
        return nothing
    end
end

# The kernel parameters that the kernel function `f` and the arguments `args`
# flatten to, as a tuple. Its type only depends on the arrays' element types,
# ranks and index types, not on their layouts, so code taking the parameters
# rather than the arguments isn't compiled again for every layout.
#
# `@generated` so that flattening folds to a tuple of field loads; flattening at
# run time costs ~400 ns per launch, even for trivial kernels.
@generated function kernel_params(f, args::Vararg{Any, N}) where {N}
    arg_exprs = Any[]
    type_exprs = Any[]
    # The kernel function comes first: the values it captures are parameters too.
    flatten_params!(arg_exprs, type_exprs, f, :f)
    for i in 1:N
        flatten_params!(arg_exprs, type_exprs, args[i], :(args[$i]))
    end
    return :(Base.@_inline_meta; ($(arg_exprs...),))
end

# The grid `blocks` of a launch as a tuple, checked against Tile IR's limit.
function checked_grid(blocks)
    grid_dims = blocks isa Integer ? (blocks,) : blocks
    for (i, dim) in enumerate(grid_dims)
        if dim > MAX_GRID_DIM
            error("Grid[$i] exceeds 24-bit limit: max=$MAX_GRID_DIM, got=$dim. " *
                  "Use multiple kernel launches for larger workloads.")
        end
    end
    return grid_dims
end

# Launch `fun` with the parameters `params`, see `kernel_params`.
@noinline function launch_params(fun::CuFunction, params::P; blocks=1, threads=1,
                                 kwargs...) where {P <: Tuple}
    grid_dims = checked_grid(blocks)
    # The implicit KernelState comes last, as in codegen.
    state = KernelState()
    # Note: threads=1 lets the driver use the cubin's EIATTR_REQNTID metadata
    # which specifies the actual thread count (typically 128 for Tile kernels).
    cudacall(fun, Tuple{P.parameters..., UInt32}, params..., state.seed;
             blocks=grid_dims, threads, kwargs...)
    return nothing
end

# A kernel function as CUDACore launches it, taking the parameters of the call
# rather than its arguments (see `compile_and_launch`).
struct ParamsKernel
    fun::CuFunction
end
(k::ParamsKernel)(params::Vararg{Any, N}; kwargs...) where {N} =
    launch_params(k.fun, params; kwargs...)


#=============================================================================
 Launch-time overlap detection

 Alias analysis gives every kernel array its own alias class, which lets
 accesses to different arrays reorder. That is only sound when the arrays do
 not overlap in memory, so each launch checks the arrays it passes. Arrays that
 overlap are listed in `alias_groups`, a compile setting: a kernel is compiled
 per overlap pattern, and the common pattern, none, costs a few comparisons.
=============================================================================#

# `(argument index, field path)` of each TileArray in arguments of types `TT`,
# in flattening order. Argument index 2 is the first argument (1 is the kernel
# function), matching `Argument(i)` in the kernel's IR.
function array_leaves(@nospecialize(TT))
    leaves = Tuple{Int, Tuple{Vararg{Int}}}[]
    for (i, T) in enumerate(TT)
        collect_array_leaves!(leaves, T, i + 1, ())
    end
    return leaves
end

function collect_array_leaves!(leaves, @nospecialize(T), n::Int, path::Tuple{Vararg{Int}})
    if T <: TileArray
        push!(leaves, (n, path))
    elseif !is_ghost_type(T) && !isprimitivetype(T) && isstructtype(T)
        for i in 1:fieldcount(T)
            collect_array_leaves!(leaves, fieldtype(T, i), n, (path..., i))
        end
    end
    return leaves
end

# Byte range `[lo, hi)` an array can access; empty (`lo >= hi`) for an empty array.
@inline function memory_range(arr::TileArray{T, N}) where {T, N}
    lo = hi = reinterpret(Int, arr.ptr)
    for d in 1:N
        n = Int(arr.sizes[d])
        n == 0 && return (0, 0)
        extent = (n - 1) * Int(arr.strides[d]) * sizeof(T)
        extent < 0 ? (lo += extent) : (hi += extent)
    end
    return (lo, hi + sizeof(T))
end

@inline overlaps(a::Tuple{Int, Int}, b::Tuple{Int, Int}) =
    a[1] < a[2] && b[1] < b[2] && a[1] < b[2] && b[1] < a[2]

@inline function any_overlap(ranges::NTuple{N, Tuple{Int, Int}}) where {N}
    for i in 1:N, j in i+1:N
        overlaps(ranges[i], ranges[j]) && return true
    end
    return false
end

# Label each range with the smallest index in its overlap component, or 0 when
# it overlaps no other range. Tuples only, so a launch allocates nothing.
@inline function component_labels(ranges::NTuple{L, Tuple{Int, Int}}) where {L}
    labels = ntuple(identity, Val(L))
    changed = true
    while changed
        changed = false
        for i in 1:L, j in i+1:L
            if labels[i] != labels[j] && overlaps(ranges[i], ranges[j])
                m = min(labels[i], labels[j])
                labels = Base.setindex(Base.setindex(labels, m, i), m, j)
                changed = true
            end
        end
    end
    return drop_singletons(labels)
end

# Zero the labels no other range shares.
@inline drop_singletons(labels::NTuple{L, Int}) where {L} =
    ntuple(i -> shares_label(labels, i) ? labels[i] : 0, Val(L))

@inline function shares_label(labels::NTuple{L, Int}, i::Int) where {L}
    for j in 1:L
        j != i && labels[j] == labels[i] && return true
    end
    return false
end

"""
    overlap_labels(args...) -> NTuple{L, Int}

For each of the `L` TileArrays in converted kernel arguments `args` (see
`array_leaves`), 0 when its memory overlaps no other array's, and otherwise the
index of the first array in its overlap group. Computed on every launch, so it
allocates nothing. Ranges are conservative: arrays that interleave without
sharing an element still count as overlapping.
"""
@generated function overlap_labels(args::Vararg{Any, N}) where {N}
    leaves = array_leaves(args)
    none = ntuple(_ -> 0, length(leaves))
    length(leaves) < 2 && return :($none)
    ranges = map(leaves) do (n, path)
        ex = :(args[$(n - 1)])
        for i in path
            ex = :(getfield($ex, $i))
        end
        :(memory_range($ex))
    end
    :(Base.@_inline_meta; range_labels(($(ranges...),)))
end

# The labels of `ranges`. Out of line, as it only depends on the number of
# arrays, while `overlap_labels` is compiled for every layout of them.
@noinline function range_labels(ranges::NTuple{L, Tuple{Int, Int}}) where {L}
    any_overlap(ranges) || return ntuple(_ -> 0, Val(L))
    return component_labels(ranges)
end

# The groups that `labels` describe for arrays at `leaves`: each group lists the
# leaves sharing a nonzero label, in leaf order, and groups are ordered by
# their first leaf. A canonical form, so equal patterns share a compiled kernel.
function labels_to_groups(labels::Tuple{Vararg{Int}}, leaves)
    all(iszero, labels) && return ()
    groups = Tuple{Vararg{Tuple{Int, Tuple{Vararg{Int}}}}}[]
    for g in sort!(unique!(filter(!iszero, collect(labels))))
        push!(groups, Tuple(leaves[i] for i in eachindex(labels) if labels[i] == g))
    end
    return Tuple(groups)::AliasGroups
end

function groups_to_labels(@nospecialize(groups::AliasGroups), leaves)
    labels = zeros(Int, length(leaves))
    for group in groups
        # A loop rather than a comprehension, whose type would follow the group's.
        members = Int[]
        for leaf in group
            i = findfirst(==(leaf), leaves)
            i === nothing && throw(ArgumentError("alias group $group names no array argument"))
            push!(members, i)
        end
        labels[members] .= minimum(members)
    end
    return labels
end

"""
    alias_groups(args...) -> AliasGroups

Groups of the TileArrays in converted kernel arguments `args` whose memory
ranges overlap, as `(argument index, field path)` leaves; `()` when none do.
"""
@generated function alias_groups(args::Vararg{Any, N}) where {N}
    leaves = Tuple(array_leaves(args))
    :(labels_to_groups(overlap_labels(args...), $leaves))
end

@inline function same_labels(a::Vector{Int}, b::Tuple{Vararg{Int}})
    length(a) == length(b) || return false
    for i in eachindex(a)
        @inbounds a[i] == b[i] || return false
    end
    return true
end

# The kernel `k` compiled for launch arguments of types `tt` whose arrays, at
# `leaves`, carry overlap `labels`. Compilation is cached, so this costs a cache
# lookup.
@noinline variant(k::TileKernel, @nospecialize(tt), labels::Tuple{Vararg{Int}},
                  leaves)::TileKernel =
    cufunction(k.f, tt; k.opts..., alias_groups=labels_to_groups(labels, leaves))

# A kernel call compiles from the converted arguments' types, so compile for
# their overlap pattern here rather than for disjoint arrays and then a variant.
CUDACore.kernel_compile(call::CUDACore.KernelCall{TileBackend}; kwargs...) =
    compile_converted(values(kwargs), call.f, call.arguments...)

# The kernel for the converted function `f` and arguments `args`, compiled with
# options `opts`.
function compile_converted(opts::NamedTuple, f::F, args::Vararg{Any, N}) where {F, N}
    tt = argument_types(args...)
    labels = overlap_labels(args...)
    # The type of a grouping differs with the grouping, so only the common case,
    # disjoint arrays, keeps the lookup's type known here.
    all(iszero, labels) && return lookup_kernel(f, tt, kernel_options(; opts..., alias_groups=()))
    return overlapping_kernel(f, tt, labels, opts)::TileKernel{F, tt}
end

@noinline function overlapping_kernel(f, @nospecialize(tt), labels, opts)
    groups = labels_to_groups(labels, array_leaves(tt.parameters))
    return cufunction(f, tt; opts..., alias_groups=groups)
end

@generated argument_types(args::Vararg{Any, N}) where {N} =
    :(Base.@_inline_meta; Tuple{$(args...)})


#=============================================================================
 `@cuda backend=cuTile`

 The types of converted arguments are only known at run time: a `TileArray`'s
 type records the index type and layout facts of the array it was converted
 from. Rather than building CUDACore's `KernelCall` around them, which
 constructs its types at run time, `@cuda` converts the kernel function and
 its arguments once and passes them to a function specialized on their types,
 behind which compiling and launching are static. Kernel calls (`KernelCall`,
 `kernel_compile`, `kernel_launch`) take CUDACore's path, converting with the
 same adaptor and compiling and launching with the same functions.
=============================================================================#

function CUDACore.kernel_pipeline(backend::TileBackend, f::F, ::Val{launch},
                                  args::Vararg{Any, N}; launch_kwargs::NamedTuple=(;),
                                  compiler_kwargs...) where {F, launch, N}
    managed = Managed[]
    GC.@preserve f args begin
        convert_and_launch(backend, managed, Val(launch), launch_kwargs,
                           values(compiler_kwargs), f, args...)
    end
end

# Converts each argument to a separate value, so that the call below dispatches
# on their types rather than constructing a tuple type at run time.
@generated function convert_and_launch(backend, managed, launch::Val, launch_kwargs,
                                       compiler_kwargs, f, args::Vararg{Any, N}) where {N}
    converted = [:(kernel_convert(backend, args[$i], managed)) for i in 1:N]
    quote
        kernel_f = kernel_convert(backend, f, managed)
        compile_and_launch(backend, managed, launch, launch_kwargs, compiler_kwargs,
                           kernel_f, $(converted...))
    end
end

@noinline function compile_and_launch(backend, managed, ::Val{launch}, launch_kwargs,
                                      compiler_kwargs, f::F,
                                      args::Vararg{Any, N}) where {launch, F, N}
    kernel = compile_converted(compiler_kwargs, f, args...)
    if launch && !observe_launch(kernel, get(launch_kwargs, :blocks, 1))
        # Acquires the arrays' memory on the launch's stream. Launches the
        # parameters, whose types don't depend on the arrays' layouts, so that
        # the launch is compiled once for all of them.
        CUDACore.managed_kernel_launch(backend, ParamsKernel(kernel.fun),
                                       kernel_params(f, args...), managed; launch_kwargs...)
    end
    return kernel
end


#=============================================================================
 launch: high-level convenience wrapper, retained as the function-call entry
 point alongside `@cuda backend=cuTile …`.
=============================================================================#

"""
    launch(f, grid, args...; sm_arch=nothing, opt_level=nothing,
           num_ctas=nothing, occupancy=nothing, num_worker_warps=nothing,
           dependent=false, stream=CUDACore.stream(), name=nothing)

Compile and launch a Tile IR kernel. `f` and `args` are converted as by
`cuTileconvert` (CuArray → TileArray, Type → Constant). Equivalent to
`@cuda backend=cuTile blocks=grid f(args...)` modulo
slight kwarg naming.

Set `dependent=true` on a consumer kernel to allow it to overlap with the
preceding kernel in `stream`. The producer should call
[`grid_dependency_control_launch_dependents`](@ref), and the consumer must call
[`grid_dependency_control_wait`](@ref) before accessing the producer's results.

# Example
```julia
using CUDA, cuTile

a = CUDA.zeros(Float32, 1024); b = CUDA.ones(Float32, 1024); c = similar(a)

function vadd_kernel(a::cuTile.TileArray{Float32,1}, b::cuTile.TileArray{Float32,1},
                     c::cuTile.TileArray{Float32,1})
    pid = cuTile.bid(1)
    ta = cuTile.load(a, (pid,), (16,))
    tb = cuTile.load(b, (pid,), (16,))
    cuTile.store(c, (pid,), ta + tb)
    return
end

cuTile.launch(vadd_kernel, 64, a, b, c)
```
"""
function launch(@nospecialize(f), grid, args...;
                sm_arch::Union{VersionNumber, Nothing}=nothing,
                opt_level::Union{Int, Nothing}=nothing,
                num_ctas::Union{Int, Nothing}=nothing,
                occupancy::Union{Int, Nothing}=nothing,
                num_worker_warps::Union{Int, Nothing}=nothing,
                dependent::Bool=false,
                stream=CUDACore.stream(),
                name::Union{String, Nothing}=nothing)
    # As `@cuda` does, so that the launch acquires its arrays' memory on `stream`.
    CUDACore.kernel_pipeline(TileBackend(), f, Val(true), args...;
                             launch_kwargs=(; blocks=grid, dependent, stream),
                             sm_arch, opt_level, num_ctas, occupancy, num_worker_warps, name)
    return nothing
end

"""
    device_sm_arch() -> VersionNumber

The compute capability of the current CUDA device, e.g. `v"12.0"`.
"""
device_sm_arch() = capability(device())


#=============================================================================
 Version reporting
=============================================================================#

"""
    versioninfo([io::IO=stdout])

Print information about the active `tileiras`, the bytecode version
cuTile.jl will emit for it, and any user overrides set via
`LocalPreferences.toml`.
"""
function versioninfo(io::IO=stdout)
    println(io, "cuTile toolchain:")

    toolchain = tileir_toolchain()
    install = tileiras_override === nothing ? "artifact installation" : "local installation"
    println(io, "- tileiras $(toolchain.tileiras_version), $install")

    bv = toolchain.bytecode_version
    bv_src = bytecode_version_override === nothing ? "auto-detected" : "set via preference"
    max_bv = toolchain.max_bytecode_version
    max_suffix = bv == max_bv ? "" : " (tileiras accepts through v$(max_bv.major).$(max_bv.minor))"
    println(io, "- bytecode v$(bv.major).$(bv.minor), $bv_src$max_suffix")
end
