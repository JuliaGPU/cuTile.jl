#=============================================================================
 Foreign calls: functions of SIMT libraries (Tile IR SIMT preview)
=============================================================================#

public Tilelib, foreign_call

"""
    Tilelib(path; version)

A tile library: a `.tilelib` file that provides functions for
[`foreign_call`](@ref), such as those of NVIDIA's MathDx libraries. `path` is
resolved to an absolute, canonical path, and must exist.

`version` identifies the library and everything it uses to generate code (e.g.
the MathDx release behind a MathDx tile library). cuTile.jl does not read the
file: compiled kernels are cached, in memory, in package images and on disk, by
the path and version, so change the version whenever the library or one of its
dependencies changes.

Use a `Tilelib` in kernels as a constant, e.g. by binding it to a `const` global.

!!! warning "Experimental"
    Tile libraries use the SIMT preview of CUDA 13.5, which NVIDIA may change or
    remove in any release. See [SIMT library calls](@ref).
"""
struct Tilelib
    path::String
    version::String

    function Tilelib(path::AbstractString; version::AbstractString)
        isempty(version) && throw(ArgumentError("the version of a Tilelib must not be empty"))
        isfile(path) || throw(ArgumentError("tile library $(repr(path)) is not a file"))
        return new(realpath(path), version)
    end
end

Base.show(io::IO, lib::Tilelib) =
    print(io, "Tilelib(", repr(lib.path), "; version=", repr(lib.version), ")")

"""
    foreign_call(libs, symbol, params, Results, inputs...) -> Tuple

Call the function `symbol` of the tile library `libs` from a kernel, on the
tiles and scalars `inputs`, and return its results as a tuple of tiles of the
types in `Results`.

- `libs`: a [`Tilelib`](@ref), or a non-empty tuple of them, that
  `tileiras` loads to resolve the call. All calls in a kernel see every library
  any of them names.
- `symbol`: the name of the function, a constant `Symbol` or `String`.
- `params`: a constant tuple of integers (that fit in an `Int64`), strings and
  element types (such as `Float32`), passed to the library as they are. Their meaning is defined by
  the library, which may use them to select an implementation.
- `Results`: a `Tuple` type of concrete `Tile` types, in Julia's dimension
  order, e.g. `Tuple{ct.Tile{Float32, Tuple{2, 64}}}`. A scalar result is a
  0-dimensional tile, `ct.Tile{T, Tuple{}}`.
- `inputs`: tiles and scalars. Tiles have Julia's dimension order here too.

All of `libs`, `symbol`, `params` and `Results` must be known at compile time;
they do not become kernel arguments.

Libraries define their functions in terms of Tile IR shapes, which list the
dimensions of a Julia tile in reverse: a Julia `Tile{T, Tuple{2, N, R}}` is a
Tile IR tile of shape `(R, N, 2)`. `params` is passed unchanged, so axes and
extents in it follow the library's (Tile IR) convention.

The compiler assumes that a call may read and write any memory, and keeps it
in program order with all other memory operations.

Requires Tile IR bytecode 13.5 and a `tileiras` 13.5.

# Example

Transform `R` complex vectors of length `N` with cuFFTDx's tile library. Its
`fft` function takes a tile of interleaved complex numbers of Tile IR shape
`(d0, d1, d2, 2)` and the parameters `(axis, d0, d1, d2, T)`:

```julia
const CUFFTDX = ct.Tilelib("/path/to/cufftdx.tilelib"; version="0.5.0")

function fft_kernel(src::ct.TileArray{Float32,3}, dst::ct.TileArray{Float32,3})
    x = ct.load(src; index=(1, 1, 1), shape=(2, N, R))
    x = reshape(x, (2, N, R, 1))           # Tile IR shape (1, R, N, 2)
    (y,) = ct.foreign_call(CUFFTDX, :fft, (2, 1, R, N, Float32),
                           Tuple{ct.Tile{Float32, Tuple{2, N, R, 1}}}, x)
    ct.store(dst; index=(1, 1, 1), tile=reshape(y, (2, N, R)))
    return
end
```

!!! warning "Experimental"
    This uses the SIMT preview of CUDA 13.5, which NVIDIA may change or remove
    in any release. See [SIMT library calls](@ref).
"""
foreign_call(libs, symbol, params, ::Type{Results}, inputs::Vararg{Any, N}) where {Results, N} =
    Intrinsics.foreign_call(libs, symbol, params, Results, inputs...)
