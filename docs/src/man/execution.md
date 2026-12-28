# Compiling and Launching

A cuTile kernel is an ordinary Julia function until you launch it. This chapter
covers what happens at that point: how arguments cross to the device, which of
them are compile-time values, what counts as a distinct kernel, and how the
results are cached.

Persistent settings are package preferences. For example:

```toml
[cuTile]
compiler_timeout_seconds = 60
disk_cache = true
```

The timeout covers each `tileiras` invocation. On expiry, cuTile terminates the
compiler and reports a [`TileCompilerTimeoutError`](@ref cuTile.TileCompilerTimeoutError).
Except on Windows, the processes the compiler started, such as `ptxas`, are terminated
with it.

```@docs
cuTile.TileCompilerTimeoutError
```

Launching requires CUDA.jl to be imported. It supplies the `CuArray` type, the
compiler artifacts, and the stream the kernel runs on.


## Launch paths

Two equivalent entry points:

```julia
using CUDA, cuTile
import cuTile as ct

grid = cld(n, tile_size)

@cuda backend=cuTile blocks=grid vadd(a, b, c, ct.Constant(tile_size))   # macro form
ct.launch(vadd, grid, a, b, c, ct.Constant(tile_size))                   # functional form
```

`@cuda backend=cuTile` routes CUDA.jl's launch macro through cuTile's compiler;
[`ct.launch`](@ref cuTile.launch) is the same operation without the macro, which
is easier to call from generated code or when the argument list is built
programmatically. Both accept the optimization hints described in
[Performance](performance.md), and both use the current task-bound CUDA stream;
pass `stream=other_stream` to either form to choose a different one. See
CUDA.jl's [task and stream
documentation](https://cuda.juliagpu.org/stable/usage/multitasking/) for the
stream model shared by both packages.

`blocks` sizes the grid, in up to three dimensions. It counts *blocks*, so it is
almost always a ceiling division of the problem size by the tile shape. Inside
the kernel, a block finds its place in the grid with `ct.bid`; see [Programming
Model](programming_model.md#The-grid).


## Programmatic dependent launch

[Programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)
can overlap the tail of a producer kernel with an independent preamble in the
next kernel on the same stream. The producer signals when the consumer may
start, and the consumer waits before reading the producer's results:

```julia
function producer(a, producer_out)
    ct.grid_dependency_control_launch_dependents()

    # This work may overlap with the consumer's preamble.
    tile = ct.load(a, 1, (32,))
    ct.store(producer_out, 1, tile)
    return
end

function consumer(b, producer_out, out)
    tile = ct.load(b, 1, (32,)) # Independent work can run before the wait.

    ct.grid_dependency_control_wait()
    ct.store(out, 1, tile + ct.load(producer_out, 1, (32,)))
    return
end

stream = CUDA.stream()
@cuda backend=cuTile blocks=1 stream producer(a, producer_out)
@cuda backend=cuTile blocks=1 dependent=true stream consumer(b, producer_out, out)
```

The `dependent=true` attribute belongs on the consumer launch. Every producer
block should call `ct.grid_dependency_control_launch_dependents`; a block that
exits without calling it triggers completion implicitly. The consumer must call
`ct.grid_dependency_control_wait` before accessing any producer results because
the producer's signal does not make its writes visible.

Overlap is opportunistic. Correctness must not require the kernels to run
concurrently, as doing so can deadlock. Without `dependent=true`, normal stream
serialization still applies. Programmatic dependent launch requires Tile IR
13.4 and compute capability 9.0 or newer.


## Argument conversion

Arguments do not reach the kernel as the types you passed. Each is converted
first:

| Host argument | Kernel parameter |
|---------------|------------------|
| `CuArray{T,N}` | [`ct.TileArray{T,N,I,Spec}`](programming_model.md#Arrays-and-tiles) |
| `ct.Constant(x)` | `x` with its ordinary type, and no runtime parameter |
| other `isbits` values | themselves, as a by-value parameter |

A `TileArray` is then flattened further: its base pointer, sizes and strides
each become a separate kernel parameter. This is why a kernel taking three
vectors and a constant tile size has nine runtime parameters rather than four.

Array sizes and strides use `Int32` when they fit, and switch to `Int64`
automatically when a size, a stride, or the offset of the last element exceeds
the 32-bit range. The last condition covers arrays with more than
`typemax(Int32)` elements, such as a 65536×65536 matrix, whose sizes and strides
all fit while their element offsets do not. The index width is part of the
converted argument type, so crossing that boundary compiles a new kernel.

Use `ct.TileArray(array; index=Int64)` or `index=Int32` to select the width
explicitly. An explicit `Int32` is honored as long as every size and stride
fits, even when element offsets do not. `ct.load` and `ct.store` stay correct in
that case, but `ct.gather`, `ct.scatter` and `@view` compute offsets in the
index type, which then overflows.

Strides must be non-negative. Converting an array with a negative stride, such
as the reversed view `view(x, n:-1:1)`, throws an `ArgumentError`; copy it into
a new array first. The same goes for a reshaped view whose elements are not
evenly spaced along each dimension, such as `vec(view(A, 1:8, :))` of a 16×16
matrix.


## Compile-time arguments

A tile's shape is part of its type, so any value used as a tile shape has to be
known to the compiler rather than passed at runtime. [`ct.Constant`](@ref
cuTile.Constant) is how a host value becomes a compile-time one: it encodes the
value in its own type parameters, so the compiler sees the value itself and not
merely its type.

Wrap it at the *launch site*; the kernel signature keeps its plain annotation:

```julia
function kernel(a, b, tile_size::Int)
    tile = ct.load(a; index=1, shape=(tile_size,))
    ...
end

@cuda backend=cuTile blocks=grid kernel(a, b, ct.Constant(16))
```

That asymmetry is deliberate, and is the opposite of cuTile Python, which
annotates the parameter and passes a plain value; see
[Comparison](comparison.md#Compile-time-constants).

A `Constant` argument generates no kernel parameter: the value is embedded in
the code, so it costs nothing at runtime. It does mean that each distinct value
produces a distinct kernel.


## What makes a distinct kernel

cuTile compiles one kernel per combination of *converted* argument types,
exactly as Julia compiles one method instance per combination of argument types.
These things therefore trigger a recompile:

**The element type and rank of each array**, as you would expect.

**Each array's index width.** Sizes and strides normally use `Int32`, but an
array with a size, a stride or an element offset outside that range uses
`Int64` and therefore has a different converted type.

**Each `Constant` value**, since it lands in the type. `ct.Constant(64)` and
`ct.Constant(128)` have types `Constant{Int64,64}` and `Constant{Int64,128}`, so
a tile-size sweep compiles a kernel per size, which is the point, but worth
knowing before sweeping a hundred of them.

**Each array's memory layout**, via the [`ct.ArraySpec`](@ref cuTile.ArraySpec)
carried in the `TileArray` type. The spec records what the compiler may assume
about the array:

- base pointer alignment in bytes,
- whether the array is contiguous (`stride[1] == 1`),
- per-dimension stride and shape divisibility,
- whether two distinct in-bounds indices may alias.

These are read off each `CuArray`'s runtime layout at launch, so you never write
one down. But they do mean that arrays which look interchangeable are not:

```julia-repl
julia> typeof(ct.TileArray(CUDA.rand(Float32, 1024)))
cuTile.TileArray{Float32, 1, Int32, cuTile.ArraySpec{1, 128, true, (0,), (16,), false, (false,)}()}

julia> typeof(ct.TileArray(view(CUDA.rand(Float32, 2048), 1:2:2048)))
cuTile.TileArray{Float32, 1, Int32, cuTile.ArraySpec{1, 128, false, (0,), (16,), false, (false,)}()}
```

The strided view is not contiguous, so it compiles to a second, more
conservative specialization. That is a correctness feature, but it is also a
common reason a kernel is unexpectedly slow; see
[Performance](performance.md#Array-specialization).

**Which arrays overlap in memory.** cuTile lets accesses to different arrays
proceed out of order, which is only correct when the arrays do not share memory.
Each launch therefore compares the address ranges of the arrays it passes,
including arrays inside tuple and struct arguments. A launch that passes
overlapping arrays, such as `kernel(x, x)` or two views of one buffer, compiles a
separate kernel that keeps the accesses through those arrays in order. The check
is conservative: arrays that interleave without sharing an element, such as the
even and odd columns of one matrix, also count as overlapping.


## Caching

Compilation results are cached at two levels, and neither needs configuring for
normal use.

Within a session, a compiled kernel is attached to the underlying Julia
`CodeInstance`, so invalidation rides on Julia's ordinary method-invalidation
machinery: redefining the kernel or a method it depends on invalidates the
corresponding compiled result.

Across sessions, the Tile IR → CUBIN step is cached in Julia's object cache, so
the second run of a program skips the `tileiras` invocation entirely. Entries
are keyed on the bytecode plus the compiler identity, architecture and
optimization level, so a toolchain upgrade simply produces new entries rather
than stale hits. The `disk_cache` preference disables this tier when set to
`false`. The store itself is Julia's: on Julia 1.14 it is the runtime's object
cache, shared with the JIT and living in the depot; on older versions
CompilerCaching.jl provides an equivalent store in its scratch space. Either way
it is configured through the same environment variables: `JULIA_OBJCACHE=0`
disables it, `JULIA_OBJCACHE_PATH` relocates it, and `JULIA_OBJCACHE_CAPACITY`
sets its size in bytes (default 512 MiB), with least-recently-used eviction
beyond that. The former `cache_dir` and `cache_size_bytes` preferences no longer
apply; cuTile warns at load time if they are still set.

### Precompiling kernels

The first launch of a kernel in a session infers and compiles it, which takes
on the order of a second for a kernel with loops and matrix multiplications.
The object cache only saves the `tileiras` step of that. A package that
defines kernels can move the rest to precompilation, with a
[PrecompileTools.jl](https://github.com/JuliaLang/PrecompileTools.jl) workload
that launches them once:

```julia
module MyKernels

using CUDA, cuTile, PrecompileTools
import cuTile as ct

function vadd(a, b, c, tile)
    bid = ct.bid(1)
    ct.store(c; index=bid, tile=ct.load(a; index=bid, shape=(tile,)) +
                                ct.load(b; index=bid, shape=(tile,)))
    return
end

@setup_workload begin
    # launching needs a GPU; without one, the package still precompiles
    if CUDA.functional()
        a = CUDA.rand(Float32, 1024); b = similar(a); c = similar(a)
        @compile_workload begin
            @cuda backend=cuTile blocks=1 vadd(a, b, c, ct.Constant(1024))
        end
    end
end

end
```

The package image then holds the inferred kernel and its CUBIN, so the first
launch in a session takes about as long as any other. Compiled kernels are only
reused for the exact argument types the workload launched them with (see
[What makes a distinct kernel](@ref)), and the CUBIN only for the GPU
architecture it was built for: on another GPU, the first launch still compiles
the kernel's binary, but reuses its inferred code.
