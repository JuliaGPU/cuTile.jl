# Performance

This chapter describes advanced performance tuning for cuTile kernels.

## Choosing tile sizes

Tile sizes are ordinary [`ct.Constant`](execution.md#Compile-time-arguments) arguments
and hints are launch keywords, so the best values for a kernel can be found by trying
them. [`ct.autotune`](@ref cuTile.autotune) does that. It takes a function that
performs the launch for one configuration, and a search space, here every combination
of the values given for each field:

```julia
space = (tm=(128, 64, 256), tn=(128, 64, 256), tk=(32, 16, 64), occupancy=(2, 1, 4))
result = ct.autotune(space) do (; tm, tn, tk, occupancy)
    @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) occupancy=occupancy matmul(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(tk))
end
```

`result.best` is the selected configuration, and displaying `result` ranks all of them:

```
TuningResult: best of 81 configurations is (tm = 64, tn = 128, tk = 32, occupancy = 2)
compiled in 4.0 s, timed in 3.5 s
  time (ms)          samples  configuration
      2.422    1.0×       10  tm = 64, tn = 128, tk = 32, occupancy = 2  ← best
      2.449   1.01×       10  tm = 128, tn = 64, tk = 32, occupancy = 2
      2.457   1.01×       10  tm = 128, tn = 64, tk = 16, occupancy = 4
      ⋮
      81.12   33.5×        1  tm = 256, tn = 256, tk = 16, occupancy = 4
```

This is the `Float32` matmul example at 4096³ on an RTX 5080, with the kernels already
in the disk cache; compiling all 81 from scratch took 10–20 s. The first configuration
of the space, which the example uses by default, came 10th at 1.03×.

A field can also hold several compiler hints at once, as a `NamedTuple` that is splatted
into `@cuda`. An empty one leaves the kernel's own `@compiler_options` in effect:

```julia
space = (tm=(128, 64), tn=(128, 64),
         hints=((;), (occupancy=2,), (occupancy=2, num_worker_warps=8)))
result = ct.autotune(space) do (; tm, tn, hints)
    @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) hints... matmul(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(32))
end
```

The search compiles every configuration first, concurrently, and then times them in
turns, dropping the configurations that fall far behind. Configurations within 2% of
the fastest count as equally fast, and the earliest of them in the space wins, so put
the configuration you would use without tuning first. A configuration that fails to
compile is reported in the table and skipped. The compiled kernels are the ones a
later launch with the same arguments uses, so launching the winner needs no
compilation, and the compiled code is cached on disk (see
[Caching](execution.md#Caching)), so that searching again in a later session mostly
skips `tileiras`.

The search launches every configuration many times on the same arrays. A kernel that
reads what it writes, such as one that accumulates into its output, needs its inputs
restored before each launch: pass a `setup` function, which is called with the
configuration before every launch, or tune on scratch data whose contents do not
matter. `ct.autotune` does not remember its result: use `result.best` to choose the
values in your code, or let the launch site look them up, as described next.

The search times the GPU work of each launch with CUDA events. Before each timed sample,
it queues a short kernel that keeps the GPU busy while the host launches the calls of
the sample, so that these run back to back and the host's launch overhead, which can
exceed the time of a short kernel, is left out. That needs a launch function that
queues its work without waiting for the GPU. For short kernels, a sample times a batch
of calls that takes about a millisecond; with `setup`, a sample times a single call,
which the events resolve to a few microseconds.
The calls of a batch run on whatever the previous call left in the GPU's L2 cache, as
the launches of an application usually do.

The following starting points were measured on an RTX 5080 (sm_120) with `tileiras`
13.5, using the examples, without locked clocks.

**Matrix multiplication with a `Float32` accumulator.** Use 128×128 output tiles, and
pick `tk` so that a tile spans 128 bytes along K. With `occupancy=2` (see below), the
matmul example then reaches these fractions of cuBLAS, which also accumulates in
`Float32` (for `Float16` it also writes `Float32` output, where the example writes
`Float16`):

| Operands | `tm × tn × tk` | 4096³, % of cuBLAS |
|----------|----------------|--------------------|
| `Float16`, `BFloat16` | 128 × 128 × 64 | 98% |
| `Float32` converted to `TFloat32` | 128 × 128 × 32 | 95% |

The previous default of 64×64×64 reached 83–86% for `TFloat32`. Doubling `tk` to 64
for `TFloat32` cost 21–27% of the throughput in the batched example, and 256×128×32
`TFloat32` tiles reached about half of cuBLAS.

**Too small for the tensor cores.** Tiles that are too small to map onto a tensor-core
instruction compile to ordinary FMA instructions, without an error. Check with
`tileiras` remarks (CUDA 13.4 or newer):

```julia
ct.@device_code_tiled remarks=true @cuda backend=cuTile blocks=grid matmul(args...)
```

Look for the `RemarkTensorCoreMMA` entry. It says either `MMA operation successfully
optimized to use Tensor Cores` or `MMA operation failed to optimize to use Tensor
Cores, it is using FMA instructions instead`, the latter for instance with 16×16×16
`Float16` tiles. See [Debugging](debugging.md) for the other ways to inspect a kernel.

**Kernels that loop over a row.** When each block walks along a dimension, as the
layer-norm example does, fewer and wider tiles mean fewer iterations. The main kernel of
that example's backward pass also takes a lock once per iteration. Going from 1024- to
4096-element tiles there, together with the narrower tiles for its final reduction
described next, cut the pass from 0.78 to 0.33 ms on 4096×4096 inputs. On wider rows,
8192-element tiles were slower than 4096-element ones.

**Kernels that launch a block per tile.** Here the tile size sets the grid, and too few
blocks leave most of the GPU idle. The layer-norm example's final reduction over columns
ran as a single block with 4096-element tiles and took 142 µs, against 11 µs with
128-element tiles.

**Compiler hints.** Of the [kernel configuration](#Kernel-configuration) options,
`occupancy` made the most consistent difference. On sm_120, `occupancy=2` made the
128×128 tiles above up to 15% faster (batched `TFloat32` matmul: 45 → 51 TFLOPS), and
the fused mixture-of-experts kernel 1.4× faster (27 → 39 TFLOPS). It also made some
larger tiles about 3× slower, for example 128×256×32 `Float16`, and `occupancy=4` did
the same to 128×128 tiles. Tune occupancy together with the tile size, not separately.
`num_ctas=2`, which cuTile Python's matmul sample sets on sm_100, on its own made the
recommended tiles slower on sm_120, and added nothing on top of `occupancy=2`.
`num_worker_warps=8` changed the matrix multiplications by a few percent either way
without `occupancy=2`, and cost up to 12% with it, but sped up the mixture-of-experts
kernel about as much as `occupancy=2` did.

Hints tuned on one architecture need not suit another. `ct.ByTarget` selects a hint
per compute capability, which the examples use as follows:

```julia
ct.@compiler_options num_ctas=ct.ByTarget(v"10.0" => 2) occupancy=ct.ByTarget(v"12.0" => 2)
```

`ByTarget` matches compute capabilities exactly: `v"12.0"` does not apply to sm_121.
It only covers compiler hints. Tile sizes are chosen on the host, so choosing them per
architecture takes a check of `CUDA.capability(CUDA.device())`.


## Tuned launches

[`ct.@tuned`](@ref cuTile.@tuned) makes a launch use the configuration that tuning
found, on whatever GPU, element type and array layout it runs with. The call site lists
the candidates as `autotune` takes them, and `ct.@tuned` calls the function with the
chosen one:

```julia
function matmul!(C, A, B; miss::Symbol=:default)
    M, N = size(C)
    ct.@tuned(miss=miss, tm=(128, 64, 256), tn=(128, 64, 256), occupancy=(2, 1, 4)) do (; tm, tn, occupancy)
        @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) occupancy=occupancy matmul(
            A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(32))
    end
end
```

Without a tuning record for this launch, the first configuration is used, so list the
values you would pick by hand first. The `miss` keyword changes that: `matmul!(C, A, B;
miss=:search)` instead searches the space with `ct.autotune` the first time, saves the
winner as a record, and launches it; every later call, in this session or another, uses
the record, whatever it passes as `miss`. `miss=:error` throws an error that names the
kernels and the directories searched, for instance in a package's tests, to notice when
its shipped records no longer apply (pass an empty `store`, such as `store=mktempdir()`,
so that only the shipped records count). A search takes seconds (the 81 configurations
of the `ct.autotune` example above took about 8 s with their kernels in the disk cache,
and 10–20 s without), so searching is off by default and is for the code that calls
`matmul!` to ask for. A library can offer one switch for all its tuned launches by
defaulting the keyword to a setting of its own, as cuDNN.jl's `autotune` keyword does.

The space can also be given positionally, as a collection of `NamedTuple`s, which is how
to leave out combinations: `ct.@tuned(((; tm, tn) for tm in (128, 64), tn in (128, 64) if
tm >= tn); miss) do (; tm, tn) … end`.

### Which record applies

Records are found by what the launch compiles to, not by a name. Before choosing,
`ct.@tuned` calls the function once with the first configuration while launches only
compile, as `autotune` does, and looks up the record for the code of the kernels this
launches, the search space and the GPU's compute capability. A record therefore applies
again after a restart or in another installation, and stops applying when the code that
the first configuration compiles to changes: when the kernel or anything it calls is
edited, or when it is launched on another element type or array layout (a view instead
of a whole array, for instance). Another search makes a new record; nothing needs to be
declared or invalidated by hand. Changes that only affect other configurations, such as
code reached only with larger tiles, are not noticed.

Values that change which configuration is fastest without changing the kernel's code
are not seen, the size of the problem in particular. Pass them as `key`, rounded so that
similar values share a record: `ct.@tuned(key=(nextpow(2, M), nextpow(2, N)), …)`.

Every call identifies its launch this way, which costs less host time than the launch,
and the choice is remembered for the rest of the session by the compiled kernels, `key`,
the space and the GPU. Calls that launch other code, because they pass another value as
a `ct.Constant` (a head dimension, say), other element types or arrays of another
layout, or because a kernel was redefined, therefore find their own record; only values
that do not change the code need to be passed as `key`.

### What the launch function may do

The function passed to `ct.@tuned` is called more than once: to identify the launch, and
many times during a search. It must only compute on the host and launch cuTile kernels
on the task's stream, and which kernels it launches must not depend on the results of
earlier launches in the same call. Other GPU work in it, such as a `copyto!` or a
CUDA.jl kernel, runs on every call, also while identifying the launch. The function must
launch from its own task: launches from tasks that it spawns are not supported. A
function that launches no cuTile kernel is rejected.

A kernel compiled ahead with `@cuda launch=false` and kept across a redefinition of the
kernel function still runs the code it was compiled from, but its record is looked up
for the code of the current definition.

A search launches the kernels many times on the arrays the call was given. For a kernel
that reads what it writes, pass `setup`, which the call that searches calls with the
configuration before every launch of the search and once more before the launch that
counts, to restore the inputs (see `ct.autotune`). Searching while capturing a CUDA graph throws an error. When
several tasks reach a launch that has no record at the same time, one of them searches
and the others wait for it, then launch with the result.

### Where records are kept

Each record is a small TOML file holding the chosen configuration, its time and that of
the first configuration (unless that failed), the times of up to five of the fastest
configurations, and the GPU, cuTile and `tileiras` versions it was made with. Calls in a
package keep them in a scratch space of that package, which
[`ct.tuning_store`](@ref cuTile.tuning_store)`(MyLib)` returns and which is removed
with the package; calls outside a package, as in a script or the REPL, use the scratch
space `Scratch.@get_scratch!` uses there (the active project's if it is a package, and
otherwise a global one). Pass `store=dir` to keep them in a directory of your choice. When the
store cannot be written to, the record is kept in memory for the session and a warning
is shown. [`ct.clear_tuning!`](@ref cuTile.clear_tuning!)`(MyLib)` deletes the records of
a package and makes this session forget its choices, so that the next call with
`miss=:search` searches again, unless a shipped record applies. Deleting one of the files
does the same for one record from the next session on.

A package can ship records for the GPUs it was tuned on: tune, copy the files from its
store into a directory of the repository, and pass that directory as `shipped`:

```julia
ct.@tuned(shipped=joinpath(pkgdir(MyLib), "tuning"), miss=miss, tm=…) do cfg … end
```

A shipped record applies wherever cuTile generates the same code for the launch, in
practice with the same cuTile minor version, on a GPU of the same compute capability.
Records made on a GPU with the same name come first, then those from other GPUs; within
each, the store comes before the shipped records, so that a user's own search takes
precedence. As the search space is part of what identifies a record, changing it, even
only the order of its values, also takes new records.

The examples in the repository launch their kernels this way, with their hand-picked
tile sizes and hints as the first configuration. They ship no records, as tuning results
depend on the GPU; their `run` functions take `miss=:search`, which the benchmark runner
passes when asked:

```bash
julia --project=examples examples/benchmarks.jl --search matmul fmha
```

This searches the launches that have no record yet, keeps the new records in the global
scratch space (see `ct.tuning_store(Main)`), and reports the times with them. Later runs,
with or without `--search`, use these records.


## Kernel configuration

`ct.@compiler_options` sets optimization hints inside a kernel function body:

```julia
function matmul(A, B, C, ...)
    ct.@compiler_options num_ctas=ct.ByTarget(v"10.0" => 2) occupancy=8
    ...
end
```

| Option | Description | Valid values |
|--------|-------------|--------------|
| `num_ctas` | Number of CTAs in a CGA | Powers of 2 from 1 to 16 |
| `occupancy` | Target concurrent CTAs per SM | 1–32 |
| `opt_level` | Optimization level | 0–3 |
| `num_worker_warps` | Worker warps per CTA in a warp-specialized kernel | 4 or 8; powers of 2 from 1 to 32 with bytecode v13.5 |

Values can be plain scalars or `ct.ByTarget(...)` for per-architecture dispatch.
`ByTarget` maps compute capabilities to values, with an optional default:

```julia
ct.@compiler_options num_ctas=ct.ByTarget(v"10.0" => 4, v"12.0" => 2; default=1)
```

Hints can also be passed as keyword arguments to `@cuda backend=cuTile` or
`ct.code_tiled`, which take precedence over `@compiler_options`.

These correspond to the hints described in the Tile IR [optimization
guide](https://docs.nvidia.com/cuda/tile-ir/latest/sections/optimization_guide.html),
which documents what each one does to code generation.


## Load/store hints

`ct.load` and `ct.store` accept optional keyword arguments that influence memory
traffic scheduling:

| Hint | Description |
|------|-------------|
| `latency` | DRAM traffic weight hint, integer 1 (low) to 10 (high). Default: compiler-inferred. |
| `allow_tma` | Whether to allow Tensor Memory Accelerator lowering. Default: allowed. |


## Array specialization

Kernels are specialized on each array's layout, as described under [what makes a
distinct kernel](execution.md#What-makes-a-distinct-kernel). The performance
consequence is worth stating separately: a contiguous, 128-byte-aligned array
whose dimensions divide evenly by the tile shape compiles to code without
tile-boundary handling and with wider vectorized accesses. Views and unusual
strides weaken those guarantees, which shows up as a different and slower
specialization rather than as an error.


## Register usage and local memory

`tileiras` decides how many registers each thread uses. When a tile
configuration needs more than are available, values spill to local memory,
which lives in device memory and is much slower to access. Compiling a kernel
does not report this; query the compiled kernel instead, as for any CUDA.jl
kernel:

```julia
k = @cuda backend=cuTile launch=false kernel(args...)
CUDA.registers(k)       # registers per thread
CUDA.memory(k).local    # bytes of local memory per thread
```

Pass the arguments and compiler options you intend to launch with. Arrays with
another layout, or arrays that overlap in memory, select another compiled
kernel, whose resource usage can differ.

Local memory can also hold stack data, but in the kernels `tileiras` generates
it is a sign of spilling. For example, with 128×128 tiles the FMHA example (at
its benchmark size, with `tileiras` 13.5) uses 888 bytes of local memory per
thread on an RTX 5080 and runs about twice as slow as with 64×64 tiles, which
use none. Smaller tiles reduce register pressure; a lower `occupancy` hint can
let each thread use more registers.
