import cuTile, CUDA
using ParallelTestRunner
using Pkg
using InteractiveUtils: versioninfo

# Device tests need a GPU able to execute the selected Tile IR bytecode;
# codegen and other host-side tests only need `tileiras`.
const device_tests = CUDA.functional() && !isempty(CUDA.devices()) &&
    let requirement = cuTile.tile_ir_requirement(CUDA.capability(first(CUDA.devices())))
        requirement !== nothing && cuTile.bytecode_version() >= requirement[2]
    end
device_tests ||
    @warn "No GPU able to execute Tile IR bytecode v$(cuTile.bytecode_version()); only running host-side tests"

# Load helpers, cuTileTestRecord, and ParallelTestRunner overrides on the main
# process. The same file is re-`include`d on every worker via `init_worker_code`
# below; the record type must exist on both sides of the Malt boundary.
include(joinpath(@__DIR__, "setup.jl"))

# Precompile dependencies from `[sources]` before launching workers.
Pkg.precompile()

@info "Julia information:\n" * sprint(io -> versioninfo(io))
CUDA.functional() && @info "CUDA information:\n" * sprint(io -> CUDA.versioninfo(io))
@info "cuTile information:\n" * sprint(io -> cuTile.versioninfo(io))


## test discovery

testsuite = find_tests(@__DIR__)
delete!(testsuite, "setup")
delete!(testsuite, "objcache_child")

if !device_tests
    # Besides device/, a couple of host and extension tests launch kernels too.
    for name in keys(testsuite)
        if startswith(name, "device/") ||
           name in ("host/broadcast", "host/mapreduce",
                    "extensions/DLFP8Types", "extensions/Microfloats/device")
            delete!(testsuite, name)
        end
    end
end

# Tests that disassemble Tile IR need `tileirdisasm`, which ships with CUDA 13.4+.
if !cuTile.tileir_disassembler_available()
    @warn "No Tile IR disassembler available; skipping codegen tests"
    for name in keys(testsuite)
        if startswith(name, "codegen/") ||
           name in ("extensions/DLFP8Types", "extensions/Microfloats/codegen")
            delete!(testsuite, name)
        end
    end
end

# Add examples to the test suite (only on Julia 1.12+, where they're supported)
examples_root = joinpath(@__DIR__, "..", "examples")
if VERSION >= v"1.12" && device_tests
    for (name, body) in find_tests(examples_root)
        path = joinpath(examples_root, name * ".jl")
        readline(path) == "# EXCLUDE FROM TESTING" && continue
        dir = dirname(path)
        testsuite["examples/$name"] = quote
            cd($dir) do
                redirect_stdout(devnull) do
                    $body
                    @eval main()
                end
            end
        end
    end
end


## GPU-memory-based parallelism

args = parse_args(ARGS)

# Pick the first visible device and use its free memory to cap worker count.
# (Set `CUDA_VISIBLE_DEVICES` to choose which device is used.)
gpu_jobs = if device_tests
    first_gpu = first(CUDA.devices())
    gpu_free = CUDA.device!(CUDA.free_memory, first_gpu)
    max(1, Int(gpu_free) ÷ (2 * 2^30))
else
    typemax(Int)
end

if args.jobs === nothing
    default_jobs = min(ParallelTestRunner.default_njobs(), gpu_jobs)
    args = ParallelTestRunner.ParsedArgs(
        Some(default_jobs), args.verbose, args.quickfail, args.list,
        args.custom, args.positionals,
    )
end


## worker setup

const init_worker_code = quote
    include($(joinpath(@__DIR__, "setup.jl")))
end

const init_code = quote
    using CUDA
    using cuTile
    import cuTile as ct
    import GPUCompiler
    using Base.ScopedValues: with

    using FileCheck

    # Supply the Julia argument types that compiler passes read from the IR.
    function hand_ir(f, argtypes)
        R = cuTile.R
        ir = R.IR(Any[Core.Compiler.widenconst(T) for T in argtypes])
        R.batch!(ir) do
            R.setlayer!(ir, R.JuliaInfo(Any[argtypes...], Any[], Expr[], nothing, nothing))
            f(ir, R.Builder(ir))
        end
        return ir
    end

    # The operations of `ir`, every region, in program order.
    all_ops(ir) = (out = cuTile.R.Op[]; cuTile.R.walk(op -> push!(out, op), ir); out)
end


## run

runtests(cuTile, args;
         testsuite, init_code, init_worker_code,
         RecordType = cuTileTestRecord)
