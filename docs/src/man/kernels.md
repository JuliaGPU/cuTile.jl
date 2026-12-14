# Writing Kernels

A cuTile kernel is an ordinary Julia function. There is no decorator or macro to apply; the
only requirement is that it returns `nothing`:

```julia
import cuTile as ct

function vadd(a, b, c, tile_size::Int)
    pid = ct.bid(1)
    tile_a = ct.load(a; index=pid, shape=(tile_size,))
    tile_b = ct.load(b; index=pid, shape=(tile_size,))
    ct.store(c; index=pid, tile=tile_a + tile_b)
    return
end
```

Argument types may be left unannotated, as above, or constrained — annotating with
`ct.TileArray{T, N}` documents the expected rank and element type and gives better errors:

```julia
function vadd(a::ct.TileArray{T,1}, b::ct.TileArray{T,1}, c::ct.TileArray{T,1},
              tile_size::Int) where {T}
```

Note that `tile_size` is annotated as a plain `Int` even though a tile shape has to be a
compile-time value. That is because the wrapping happens at the launch site, not in the
signature: see [compile-time arguments](execution.md#Compile-time-arguments). Launching,
argument conversion and specialization are all covered in
[Compiling and Launching](execution.md).


## Control flow

Standard Julia control flow works inside kernels and is compiled to structured Tile IR
operations:

| Construct | Description |
|-----------|-------------|
| `if`/`elseif`/`else` | Conditional branching |
| `for i in start:stop` | Counted loops |
| `for i in start:step:stop` | Stepped loops |
| `while cond ... end` | While loops |

Write a counted loop as `for k in a:b` or `for k in a:s:b` with a positive
constant step. The compiler can emit a Tile IR `for` when it can prove the
trip count is exact. A negative or runtime step may require a general loop.
To avoid overflow near `typemax`, the compiler can shift a unit range with
a known start, widen a narrow counter or handle the last iteration separately.

With a runtime `Int32` bound `n`, the following loop can wrap and continue
forever at `typemax(Int32)`. It stays a general Tile IR `loop`.

```julia
k = Int32(1)
while k <= n
    # ...
    k += Int32(1)
end
```

On 64-bit Julia, `k += 1` would widen the counter. To iterate over a finite
`Int32` range, use `for k in Int32(1):n`. A general loop can slow a kernel
down even when the branch containing it is never taken.


## Differences from Julia

Kernels compile with Julia semantics wherever Tile IR can express them, but
exceptions, some conversions, and bounds handling need different machinery.
See [Differences from Julia](julia_differences.md).
