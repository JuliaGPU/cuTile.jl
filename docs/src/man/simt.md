# SIMT library calls

```@meta
CurrentModule = cuTile
```

!!! warning "Experimental"
    Calling SIMT libraries uses a preview feature of CUDA 13.5 ("SIMT
    interoperability", see the [Tile IR
    documentation](https://docs.nvidia.com/cuda/tile-ir/latest/sections/prog_model.html)).
    NVIDIA does not keep preview features compatible between releases and may
    remove this one as early as CUDA 13.7, so the API described here may
    change or go away too.

A kernel can call functions of libraries that are written in CUDA's SIMT
(thread-level) programming model, such as the device-side math libraries of
NVIDIA's [MathDx](https://docs.nvidia.com/cuda/mathdx_tile/): cuFFTDx, cuBLASDx,
cuSolverDx and nvCOMPDx. Such a library comes as a *tile library*, a `.tilelib`
file that `tileiras` loads while compiling the kernel. For every call, the
library generates SIMT code specialized for the shapes and element types of the
call and the target GPU, and `tileiras` links it into the kernel, mapping the
call's tiles to the threads of the block.

The MathDx tile libraries are available as the file products of the
`libmathdx_jll` package (`libmathdx_jll.cufftdx_tilelib` and so on). MathDx 0.5
works with the `tileiras` of CUDA 13.5.


## Calling a library function

Describe the library with a [`Tilelib`](@ref), and call its functions with
[`foreign_call`](@ref):

```julia
using CUDA
import cuTile as ct

const CUFFTDX = ct.Tilelib("/path/to/cufftdx.tilelib"; version="0.5.0")

const N, R = 64, 4

function fft_kernel(src::ct.TileArray{Float32,3}, dst::ct.TileArray{Float32,3})
    x = ct.load(src; index=(1, 1, 1), shape=(2, N, R))
    x = reshape(x, (2, N, R, 1))
    (y,) = ct.foreign_call(CUFFTDX, :fft, (2, 1, R, N, Float32),
                           Tuple{typeof(x)}, x)
    ct.store(dst; index=(1, 1, 1), tile=reshape(y, (2, N, R)))
    return
end

x = CUDA.rand(ComplexF32, N, R)
src = reshape(reinterpret(Float32, x), 2, N, R)
dst = similar(src)
ct.launch(fft_kernel, 1, src, dst)
```

Besides the library and the function name, a call takes:

- constant parameters, passed to the library as they are: integers (that fit
  in an `Int64`), strings and element types. The library defines what they mean; MathDx uses them to
  select the algorithm and to state the shapes it should expect;
- the types of the results, as a `Tuple` type of tile types. A call always
  returns a tuple, also for one result (`(y,) = ...`) or none;
- the inputs, tiles and scalars.

Unlike `ccall`, `foreign_call` infers the argument types from its inputs. The
constant parameters specialize the library function and do not describe the
types of its arguments. The return type is always a tuple of tile types.

A function can have several results. cuSolverDx's Cholesky factorization, for
example, returns the factors of a batch of matrices and a status for each:

```julia
const CUSOLVERDX = ct.Tilelib("/path/to/cusolverdx.tilelib"; version="0.5.0")

const M, B = 8, 4

function cholesky_kernel(a::ct.TileArray{Float32,3}, info::ct.TileArray{Int32,1})
    A = ct.load(a; index=(1, 1, 1), shape=(M, M, B))
    status = zeros(Int32, (B,))
    U, status = ct.foreign_call(CUSOLVERDX, :cholesky,
                                ("potrf", "lower", B, M, Float32),
                                Tuple{typeof(A), typeof(status)}, A, status)
    ct.store(a; index=(1, 1, 1), tile=U)
    ct.store(info; index=1, tile=status)
    return
end
```

cuTile.jl does not check calls against the library: see the library's
documentation for the functions it provides and the parameters and shapes they
expect (MathDx documents them through its Python wrappers). A call that the
library does not accept fails when `tileiras` compiles the kernel.


## Shapes and layout

Tile types and shapes are in Julia's order in `foreign_call`, as everywhere
else in cuTile.jl. Libraries, however, define their functions in terms of Tile
IR, which lists the dimensions of a tile in the opposite order: the Julia tile
`(2, N, R, 1)` above is the Tile IR tile `(1, R, N, 2)`, which is the shape
cuFFTDx expects, with the transform along its axis 2 (of length `N`) and the
real and imaginary parts in its last dimension. Constant parameters are passed
unchanged, so axes and extents in them use the library's (Tile IR) order.

This also means that a library reads the elements of a tile in row-major
order. A Julia matrix is therefore transposed in the library's view: in the
Cholesky example, the factor of the `"lower"` triangle that cuSolverDx computes
is the upper triangular factor `U` of the Julia matrix, with `U' * U ≈ A`.

Write a scalar result as a 0-dimensional tile, e.g. `ct.Tile{Int32, Tuple{}}`.
Tiles with a dimension of size zero can't be passed or returned.


## Libraries and caching

A `Tilelib` is identified by its path and its version. cuTile.jl does not read
the file: compiled kernels are cached in memory, in package images and on disk
by that identity. Change the version whenever the library or anything it uses to
generate code changes (for MathDx, the MathDx release), or the cache may return
kernels compiled with the old library.

Every library that a call names is linked into the kernel, and `tileiras`
resolves all calls of the kernel against all of them, by name. Avoid libraries
that provide functions of the same name in one kernel. A kernel can't use two
versions of the library at one path.


## Memory ordering

The compiler can't tell what memory a library function accesses, so it assumes
that a call may read and write any memory: the call is never removed, and is
kept in program order with every other memory operation of the kernel, as if it
were an acquire operation. This also makes the call unsuitable for the combiner
of a reduction or scan.

The tokens that order the call only order it within the block. They don't
synchronize with other blocks or make the call's effects visible to them.


## Julia functions

!!! warning "Experimental"
    Calling Julia functions this way relies on tile library features that
    NVIDIA's documentation of CUDA 13.5 excludes from support, and on behavior
    of `tileiras` that is not documented. It may break with any CUDA update.

A kernel can also call a Julia function that CUDA.jl compiles, as SIMT code,
on every element of tiles. Wrap the function with [`simt`](@ref), declaring
what it returns, and call the result in the kernel:

```julia
elu(x) = x > 0f0 ? x : expm1(x)

function gemm_elu(C, A, B, act)
    # ... accumulate `acc` ...
    ct.store(C; index=(i, j), tile=Float16.(act(acc)))
    return
end
ct.launch(gemm_elu, grid, C, A, B, ct.simt(elu; returns=Float32))
```

cuTile.jl generates a tile library for every distinct call when it compiles
the kernel: CUDA.jl compiles a wrapper around the function to LTO-IR for the
kernel's target, which `tileiras` packs with a description of the call and
links into the kernel, where it is usually inlined. The libraries are kept in a
scratch space of cuTile.jl. When the function, or a function it calls, is
redefined, and CUDA.jl compiles different code for it, the kernel is compiled
again.

The function can use what CUDA.jl supports in device code, including loops and
branches on each element's value that tile code cannot express, but it must not
throw. Many functions of Base check their arguments and throw, `sqrt` of a
value that may be negative for example, which is rejected unless the check is
optimized away (`sqrt(abs(x))`, or `@fastmath sqrt(x)`, which does not check).

```@docs
simt
```

## Requirements

Compiling a kernel with foreign calls or SIMT functions requires Tile IR
bytecode 13.5 and a `tileiras` 13.5 (any update of CUDA 13.5). SIMT functions
also need CUDA.jl to use a compiler of the same CUDA version. cuTile.jl selects bytecode 13.5 by
default when `tileiras` 13.5 is in use. Inputs are limited to tiles and
scalars; there is no way yet to pass a pointer to device memory.
