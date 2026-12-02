# Debugging

## Printing and assertions

| Operation | Description |
|-----------|-------------|
| `print(args...)` | Print values |
| `println(args...)` | Print values with newline |
| `ct.@assert cond [msg]` | Abort kernel if condition is false |

Standard Julia `print`/`println` work inside kernels. String constants and tiles
can be mixed freely; format specifiers are inferred from element types at
compile time. String interpolation is supported.

```julia
println("Block ", ct.bid(1), ": tile=", tile)
println("result=$result")  # string interpolation
ct.@assert idx <= n "index out of bounds"
```

These are debugging aids and are not optimized for performance.


## Inspecting generated Tile IR

The generated Tile IR can be inspected with `ct.code_tiled`:

```julia
ct.code_tiled(vadd, Tuple{ct.TileArray{Float32, 1, Int32, ct.ArraySpec{1}(128, true, (0,), (32,))},
                          ct.TileArray{Float32, 1, Int32, ct.ArraySpec{1}(128, true, (0,), (32,))},
                          ct.TileArray{Float32, 1, Int32, ct.ArraySpec{1}(128, true, (0,), (32,))},
                          ct.Constant{Int64, 16}})
```

Spelling out those types is only worth it when you have no GPU, since
`code_tiled` does not need CUDA.jl. Otherwise let the launch site derive them
for you with `ct.@device_code_tiled`, described next.

`code_tiled` disassembles the bytecode with `tileirdisasm`, which ships with the
CUDA 13.4 and newer compiler artifacts. Without a GPU, `CUDA_Compiler_jll`
selects no artifact, so pick one with its `version` preference, e.g.
`version = "13.5"` under `[CUDA_Compiler_jll]` in `LocalPreferences.toml`.

By default `code_tiled` compiles for the active CUDA device with the
toolchain's bytecode version, so its output matches what a launch emits,
including architecture-dependent `ct.@compiler_options` hints. Pass `sm_arch`
to target another architecture, or to inspect code without a CUDA device, and
`bytecode_version` to emit an older version. Combinations the bytecode does
not support are rejected, so an older `bytecode_version` may need an explicit
`sm_arch` on older devices.

To inspect several stages with the same compilation options, create a job:

```julia
job = ct.tile_job(vadd, argtypes; sm_arch=v"10.0", num_ctas=2)
ct.code_typed(job)
ct.code_structured(job)
ct.code_tiled(job)
```

With a CUDA 13.4 or newer `tileiras`, pass `remarks=true` to compile the Tile IR
and print optimization diagnostics after it:

```julia
ct.code_tiled(vadd, argtypes; remarks=true, sm_arch=v"10.0")
```

The remarks report successful and failed optimizations, including tensor-core
selection and memory alignment issues. Remarks are generated afresh for
reflection and are not read from or written to the compilation cache.


## Inspecting PTX and SASS

The output of `tileiras` can be inspected with `ct.code_ptx` and
`ct.code_sass`, taking the same signature as `ct.code_tiled`:

```julia
ct.code_ptx(vadd, argtypes; sm_arch=v"10.0")
ct.code_sass(vadd, argtypes; sm_arch=v"10.0")
```

`code_ptx` shows the thread-level SIMT program the tile-level kernel is
lowered to, with every compiler decision (thread mapping, CTA size,
pipelining, synchronization) already made; `code_sass` shows the final machine
code, disassembled with `nvdisasm`. Both compile the Tile IR with `tileiras`
but do not need a GPU.

!!! warning "PTX reflection is unstable"
    PTX is an implementation detail of `tileiras`, not an interface, and may
    stop being produced or recorded at any time. `code_ptx` reads it from an
    undocumented debug section of the CUBIN and will be removed with it.

Note that `tileiras` always generates architecture-specific code: targeting
`sm_arch=v"10.0"` produces `sm_100a` PTX and SASS, which only runs on that
exact architecture. Launches therefore always compile for the active device,
and reject an explicit `sm_arch` that differs from it.


## Intercepting a launch

`@device_code_*` macros intercept compilation during a kernel launch, deriving
the argument types from the actual `CuArray`s:

```julia-repl
julia> ct.@device_code_tiled @cuda backend=cuTile blocks=cld(vector_size, tile_size) vadd(a, b, c, ct.Constant(tile_size))
// vadd(cuTile.TileArray{Float32, 1, Int32, cuTile.ArraySpec{1, 128, true, (0,), (16,), false, (false,)}()}, …)

cuda_tile.module @kernels {
  entry @vadd(%arg0: tile<ptr<f32>>, …) {
    ...
    return
  }
}
```

Pass `remarks=true` to include `tileiras` optimization remarks for every
intercepted kernel:

```julia
ct.@device_code_tiled remarks=true @cuda backend=cuTile blocks=grid kernel(args...)
```

The following macros are available:

| Macro | Output |
|-------|--------|
| `ct.@device_code_warntype` | Typed Julia IR with type-instability highlighting |
| `ct.@device_code_typed` | Typed Julia IR after overlay resolution, returned per job |
| `ct.@device_code_structured` | Structured IR (after control-flow structurization) |
| `ct.@device_code_tiled` | Final Tile IR (MLIR textual format) |
| `ct.@device_code_ptx` | PTX generated by `tileiras` (unstable, as above) |
| `ct.@device_code` | Every stage, written to files in a directory (see [Dumping device code](@ref)) |

The first two are shared with GPUCompiler: cuTile reports its
compilations through the same hook as the LLVM backends, so
`CUDA.@device_code_typed` and `CUDA.@device_code_warntype` cover cuTile
launches as well, including expressions that launch kernels of both kinds.
`@device_code_typed` returns a dictionary
from job to typed code rather than printing.
Both Julia-level views use cuTile's optimized inferred code, including constant
argument specializations. `CUDA.@device_code_ptx` also includes cuTile launches.
The cuTile-specific stage macros only inspect cuTile jobs and ignore other backends;
they report an error when the expression contains no cuTile compilations.

The macros use the launch's actual target, constant arguments, and compilation
hints, including when the compiled kernel is already cached. Each distinct
job is inspected once per macro invocation. Hooks are scoped to the current task
and inherited by child tasks; nested macros restore the enclosing hook.

For the machine code, `CUDA.@device_code_sass` works for cuTile kernels: it
intercepts module loads at the driver level (via CUPTI), showing the binary
that was actually loaded — complete with Julia source locations, since
`tileiras` compiles with line info. Under Nsight or another active profiler,
which conflicts with CUPTI, use `ct.code_sass` on the signature instead.


## Dumping device code

`ct.@device_code` writes every compilation stage of the kernels an expression
compiles to a directory, from typed Julia IR down to SASS. It is cuTile's
counterpart of `CUDA.@device_code`, which covers only the LLVM back-ends:

```julia
ct.@device_code dir="repro" debuginfo=false @cuda backend=cuTile blocks=grid vadd(a, b, c, ct.Constant(16))
```

This writes `vadd.typed.jl`, `vadd.structured.jl`, `vadd.tile` (the Tile IR
bytecode), `vadd.mlir`, `vadd.cubin`, `vadd.ptx` and `vadd.sass` to `repro`,
with the launch's target, constant arguments and compilation hints. A stage
that fails is recorded in `vadd.err` instead of stopping the dump: when
`tileiras` crashes, the bytecode it crashed on is still written.

To report a `tileiras` problem, send `vadd.tile` and `vadd.txt`. The text file
records the kernel's signature, the `tileiras` command cuTile assembles it
with, and the `tileiras` version:

```
❯ cd repro && tileiras vadd.tile -o vadd.cubin --gpu-name sm_120 -O3 --lineinfo
❯ tileirdisasm vadd.tile
```

By default the bytecode records the source location of every operation,
including absolute paths to the kernel's file and to cuTile's sources.
`debuginfo=false` leaves them out of `vadd.tile` and `vadd.mlir`, at the cost
of line information in the assembled code; check that the problem still
reproduces without them. The typed IR always includes source locations.

To launch `vadd.cubin` without Julia, pass its parameters in the order
cuTile flattens the arguments: first the values the kernel function captures,
if it is a closure, then each argument. A `TileArray` becomes its base pointer,
its sizes and its strides (in elements, of the array's index type, `Int32` or
`Int64`); a scalar is passed as is, other structs are flattened field by field,
and arguments passed as `ct.Constant` or of zero size take no parameter. A final
`UInt32` seeds the kernel's random number streams. The entry signature in
`vadd.mlir` lists the parameters with their types. The block size
is recorded in the CUBIN, which the driver applies when the kernel is launched
with a block of one thread, as cuTile does. Use the launch's grid, and arrays
that meet every assumption the kernel was compiled with: what each array's
`ArraySpec` records (alignment, divisibility, contiguity) and the overlap
between arrays.

Setting `JULIA_CUTILE_DUMP_BYTECODE` writes the bytecode of every kernel the
session compiles, without changing the code:

```
❯ JULIA_CUTILE_DUMP_BYTECODE=/tmp/julia_tiles julia --project -e 'using cuTile; ...'
Dumping TILEIR bytecode to file: /tmp/julia_tiles/example.ln42.cutile
```

Unlike the macro, this writes nothing for kernels that were compiled earlier
and cached, such as those in a package's precompilation image. This is the same
mechanism cuTile Python exposes through `CUDA_TILE_DUMP_BYTECODE`, so bytecode
from both can be compared directly.
