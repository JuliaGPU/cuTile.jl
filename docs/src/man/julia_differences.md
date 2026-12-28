# Differences from Julia

cuTile kernels are ordinary Julia functions, and cuTile.jl uses Julia semantics
where Tile IR can express them. This page covers the important exceptions.


## Exceptions become traps

Tile IR has no exceptions or stack unwinding. A conditional `throw`, `error`,
or failing `Base.@assert` becomes a device-side assertion; an unconditional
one becomes a compile-time diagnostic. `try`/`catch` is not supported. Use
`ct.@assert` for explicit runtime checks.


## Per-element branches run both arms

A scalar function broadcast or mapped over a tile (`f.(tile)`) runs once for
the whole tile, so a branch on an element's value (`x < 0 ? a : b`, or the
special cases in Base's `asin` and `hypot`) cannot jump. Instead, both arms are
computed for every element and each element selects its own result. This
requires both arms to be free of side effects such as memory accesses or
printing. A `throw` in an arm becomes an assertion that no element takes it.
Loops whose trip count depends on the element's value are not supported.

A scalar argument of a broadcast becomes a tile as well, so in `f.(tile, n)` a
loop up to `n` is rejected too. Pass the scalar as `f.(tile, Ref(n))`, or
capture it with `map(x -> f(x, n), tile)`, to keep it a scalar. It then also
keeps its own type, instead of taking the tile's element type (see
[Scalars in a broadcast take the tile's element type](@ref)).


## Unchecked conversions are explicit

Conversions to an integer type check their values as in Julia: `T(x)`,
`convert(T, x)` and storing a tile into an array of another element type keep
the value or report an `InexactError`. `Int8(Int16(300))`, `UInt32(Int8(-1))`,
`Int32(3.5f0)` and `Int32(NaN32)` fail. `trunc(Int32, x)` and
`round(Int32, x, RoundToZero)` fail only when the truncated value is out of
range. Like other exceptions (see above), a failed check is a device-side
assertion: it prints `InexactError` with the failing positions, and the launch
fails. A conversion of a constant that always runs and does not fit fails
compilation instead.

The unchecked forms are explicit, as in Julia: `x % T` keeps the low bits of an
integer, `unsafe_trunc(T, x)` truncates a float toward zero with an unspecified
result out of range, and `reinterpret(T, x)` keeps the bits of a value of the
same width. A check costs a few comparisons and an assertion per element. On an
RTX 5080, that cost nothing for a constant that fits, which Julia converts at
compile time, or for a kernel converting a 2^26-element `Int64` array to
`Int32`, which is limited by memory bandwidth. Inside a compute-bound loop it
can dominate: converting an `Int64` tile to `Int32` once per iteration of a loop
ran 6–8× slower with the check than with `% Int32`. Where a value is known to
fit, use the unchecked form. Tile IR does not allow an assertion in the function
combining the elements of a `reduce` or `accumulate`, so convert before the
reduction, or use the unchecked form there.


## Scalars in a broadcast take the tile's element type

In Julia, a scalar takes part in promotion: `x .+ 1` over a `Vector{Int32}`
returns `Int64` elements, and `x .* 2.5` over a `Vector{Float16}` returns
`Float64`. In a kernel, a scalar argument of a broadcast is first converted to
the element type of the first tile argument of the same kind (integer,
floating-point or `Bool`), so `tile .+ 1` stays `Int32` and `tile .* 2.5` stays
`Float16`. This keeps a literal from widening a narrow tile, and every operation
on it, to 64 bits. A scalar of an explicit type such as `Int64(1)` is converted
too. An integer the element type cannot hold reports an `InexactError`, at
compile time for a constant (`uint8_tile .+ 300`) and as a device-side
assertion otherwise, while a floating-point value can round to infinity.
A part of the broadcast expression that involves only scalars, such as `x .* y`
in `tile .+ x .* y`, is computed once in the scalars' own types, and its result
follows the same rules as a scalar argument.

Functions whose operands Julia keeps independently typed are exempt when
broadcast directly, because there the conversion would change the result
instead of preventing a widening: `<<`, `>>`, `>>>` (the count does not affect
the result type), `copysign` and `flipsign` (only the sign of the second operand
matters), and `oftype` with a scalar first operand (it names the result type).
`1 .<< counts` thus returns `Int64` elements for a `UInt8` tile of counts, as in
Julia; write `Int32(1) .<< counts` for a 32-bit shift. A scalar passed to a
function that calls these, as in `((x, n) -> x << n).(1, counts)`, is still
converted.

To get Julia's promotion elsewhere, convert the tile (`Int64.(tile) .+ 1`) or
use the scalar inside the function rather than passing it as an argument
(`map(x -> x + 1, tile)` or `(x -> x + 1).(tile)`).


## Tile bounds handling is not `BoundsError`

Julia bounds checks are protective: a correct access has the same result with
or without its check. Tile IR's checked memory operations instead define
partial edge tiles: loads pad missing elements and stores clip them. A tile
whose origin is valid may still extend past the array, so that padding or
clipping is part of a correct kernel's result.

Consequently, `@inbounds` does not alter `ct.load` or `ct.store` bounds
handling. `@inbounds` and `--check-bounds` still control ordinary Julia
`@boundscheck` blocks in a kernel, such as checks in Base range indexing. For
tile memory, use `check_bounds=false` only as an explicit promise that the
whole tile lies within its array. It drops padding, selects Tile IR's unchecked
encoding, and requires bytecode v13.4 or newer.
