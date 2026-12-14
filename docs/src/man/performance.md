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

The search compiles the candidates concurrently, skips those that fail and times
the rest in rounds. It drops slow candidates early. Among the survivors within 2%
of the fastest, the first wins, so list your default first. The compiled kernels
are [cached](execution.md#Caching) for later launches. Use `result.best` directly
or save the choice with [`ct.@tuned`](#Tuned-launches).

The candidates share the same arrays. If the kernel reads what it writes, pass a
`setup` function to restore the inputs before each launch, or tune on scratch data.

Tile sizes can change the order of accumulation and hence the accuracy. Pass
`verify` to reject results outside your tolerance. Here the search computes a
reference once, then checks the output after each candidate's warm-up. Filling
`C` with `NaN` before each launch catches a grid that leaves some tiles unwritten.
Otherwise those tiles could still contain the previous candidate's correct result.

```julia
check_matmul = () -> begin
    reference = A * B
    () -> isapprox(C, reference; rtol=1e-2)
end
result = ct.autotune(space; verify=check_matmul, setup=cfg -> fill!(C, NaN32)) do (; tm, tn, hints)
    @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) hints... matmul(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(32))
end
```

A `false` result skips the candidate before timing. If none pass, the search
throws. An exception from the checker or a GPU fault stops the search immediately.

CUDA events time the work on the GPU. A short delay kernel gives the host time to
queue the launches before timing starts, so keep the launch function asynchronous.
Short calls run in batches of about a millisecond, without flushing the GPU's L2
cache between calls. With `setup`, each sample times a single call, which the
events resolve to a few microseconds.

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

[`ct.@tuned`](@ref cuTile.@tuned) launches a kernel with a saved configuration.
List the candidates as for `ct.autotune`, with your default first.

```julia
function matmul!(C, A, B; miss::Symbol=:default)
    M, N = size(C)
    ct.@tuned(miss=miss, tm=(128, 64, 256), tn=(128, 64, 256), occupancy=(2, 1, 4)) do (; tm, tn, occupancy)
        @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) occupancy=occupancy matmul(
            A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(32))
    end
end
```

The `miss` keyword controls when to search.

- `:default` uses the first configuration when no record applies.
- `:search` looks for a record made on the same GPU model with the same version of
  `tileiras`. If none exists, it runs `ct.autotune`, saves the winner and launches it.
- `:error` throws if no record applies. To check a package's shipped records in tests,
  pass an empty local store with `store=mktempdir()`.

A search can take seconds. The 81 configurations above took about 8 s with the kernels
in the disk cache and 10–20 s without. A library can expose the choice to callers as in
`matmul!(C, A, B; miss=:search)`, or give all its tuned launches a common default as
cuDNN.jl does with its `autotune` keyword.

The space can also be given positionally, as a collection of `NamedTuple`s, which is how
to leave out combinations: `ct.@tuned(((; tm, tn) for tm in (128, 64), tn in (128, 64) if
tm >= tn); miss) do (; tm, tn) … end`.

### Which record applies

On each call, `ct.@tuned` runs the function once with the first configuration and
kernel launches disabled. The resulting kernel code, the search space, the GPU's
compute capability and the optional `key` identify the record. Even reordering the
candidates changes which record applies. The session remembers the choice, so
subsequent calls can skip reading the file.

Changes to the code generated for the first configuration invalidate the record.
This includes changes due to `ct.Constant` values, element types or array layout.
Changes confined to other configurations, such as a branch taken only for larger
tiles, go unnoticed.

Array sizes matter too. cuTile specializes on the largest power of two up to 16
that divides each dimension. For example, 4096×4096 and 4096×4224 can share a
record, while 4095×4095 and 4104×4096 can produce different code and need their
own records. With only the 4096×4096 record, a call for a different specialization
uses the first configuration by default.

Use `key` when the best choice depends on more than the generated code. For example,
4096×4096 and 8192×8192 have the same divisibility properties but may favor different
tiles. Pass `key=(nextpow(2, M), nextpow(2, N))` to tune each size class separately.

### What the launch function may do

Keep the function passed to `ct.@tuned` to host calculations and cuTile launches on
the calling task's stream. Only cuTile launches are suppressed while identifying
the kernels and compiling candidates. A `copyto!` or CUDA.jl kernel runs every time.
Launch at least one cuTile kernel, all from the calling task. The choice of kernels
cannot depend on the results of earlier launches in the same call.

A kernel compiled ahead with `@cuda launch=false` and kept across a redefinition of the
kernel function still runs the code it was compiled from, but its record is looked up
for the code of the current definition.

If a kernel reads what it writes, pass `setup` to restore its inputs. The call that
searches runs `setup(config)` before each launch in the search and once more before
the final launch. Calls that skip the search skip `setup` too.

`ct.@tuned` also accepts `verify`. Only a search builds the checker and runs it.
A record hit trusts the saved choice, and a fallback to the first configuration
runs unchecked. Include the accuracy requirement in `key`, e.g.
`key=(nextpow(2, M), nextpow(2, N), rtol)`, to keep records for different
tolerances separate from each other and from unchecked searches.

Searching during CUDA graph capture throws an error. When several tasks request the
same search, one searches and the others wait for the record.

### Where records are kept

Each TOML file records the chosen configuration, its time, the default's time if
available, up to five of the fastest trials and the GPU and software versions.
The filename includes the GPU model and `tileiras` version so different machines
can share a store without overwriting each other's results.

[`ct.tuning_store`](@ref cuTile.tuning_store)`(MyLib)` returns the scratch directory
for calls in `MyLib`. Scratch.jl manages its lifetime. Outside a package, calls use
the active project's scratch space if it has a UUID, and a global one otherwise.
Pass `store=dir` to choose another directory. If writing fails, cuTile warns and
keeps the result in memory for the session.

[`ct.clear_tuning!`](@ref cuTile.clear_tuning!)`(MyLib)` removes that package's
records and clears the session's choices. To forget a single record, delete the
file and start a fresh session.

A package can ship records for the GPUs it was tuned on: tune, copy the files from its
store into a directory of the repository, and pass that directory as `shipped`:

```julia
ct.@tuned(shipped=joinpath(pkgdir(MyLib), "tuning"), miss=miss, tm=…) do cfg … end
```

Both directories are checked for a record from the same GPU model and `tileiras`
version. With `miss=:default` or `:error`, cuTile also accepts a match from the
same model with a different compiler version, then from another model with the
same compute capability. At each step the local store takes precedence over
`shipped`. Keep the filenames intact when copying records.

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
