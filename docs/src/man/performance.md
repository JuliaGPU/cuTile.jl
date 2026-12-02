# Performance

This chapter describes advanced performance tuning for cuTile kernels.

## Choosing tile sizes

cuTile.jl has no autotuner. Tile sizes are ordinary
[`ct.Constant`](execution.md#Compile-time-arguments) arguments, so tuning them is a
loop on the host, with every configuration compiling its own kernel:

```julia
for (tm, tn, tk) in ((64, 128, 64), (128, 128, 32), (128, 128, 64))
    launch() = @cuda backend=cuTile blocks=cld(M, tm) * cld(N, tn) matmul(
        A, B, C, ct.Constant(tm), ct.Constant(tn), ct.Constant(tk))
    launch()                                        # compile
    t = minimum(CUDA.@elapsed(launch()) for _ in 1:20)
    println((tm, tn, tk), ": ", round(t * 1000; digits=3), " ms")
end
```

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
