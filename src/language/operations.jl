# cuTile DSL operations


#=============================================================================
 View construction on TileArrays
=============================================================================#

# All operations in this section derive a new TileArray with adjusted
# sizes/strides (and sometimes rank) without touching the underlying memory.
# They mirror the AbstractArray methods Julia Base provides for ordinary
# arrays (`Base.view`, `Base.permutedims`, `Base.transpose`, `Base.reshape`)
# and are defined as regular methods on `TileArray` — TileArray is its own
# type, not an `AbstractArray` subtype, so there's no Base method to shadow
# and no need for the `@overlay` mechanism. The new aggregate is built via
# the regular Julia inner constructor `TileArray{T,N,I,S}(ptr, sizes, strides)`;
# Julia's SROA pass eliminates the temporary struct so the IR sees direct
# field references at each downstream use.
#
# Doing the size/stride arithmetic at the language level keeps it in the SCI
# so it benefits from constant folding, strength reduction, LICM, etc.

#-----------------------------------------------------------------------------
# view / @view → unsafe_view
#-----------------------------------------------------------------------------

# Two methods dispatch TileArray views. The affine method just below
# (`Vararg{SliceIndex, N}`) wins by specificity for index tuples that are all
# `:`/UnitRange/StepRange, deriving a sub-range TileArray. Every other
# combination — a `Tile` index, scalar `Int`s, `CartesianIndex`, a rank
# mismatch, … — routes to the less-specific `_gather_scatter_tile_view`, which
# either builds a `GatherScatterTileView` (one 1D integer `Tile` plus unit
# ranges/`:`) or throws an `ArgumentError`. Such throws reached from inlined
# kernel code are rendered as clean `CodegenErrors` by the deferred-codegen
# machinery, so they surface with their own message.
const SliceIndex = Union{Colon, UnitRange{<:Integer}, StepRange{<:Integer, <:Integer}}
Base.maybeview(arr::TileArray{T, N}, inds::Vararg{SliceIndex, N}) where {T, N} =
    Base.view(arr, inds...)
function Base.view(arr::TileArray{T, N}, inds::Vararg{SliceIndex, N}) where {T, N}
    check_slice_bounds(inds)
    unsafe_view(arr, Val(1), inds)
end

# A Tile index selects GatherScatterView construction. This fallback is less
# specific than the affine-only method above, so existing `:`/UnitRange views
# keep returning TileArray values unchanged.
Base.maybeview(arr::TileArray, inds...) = Base.view(arr, inds...)
Base.view(arr::TileArray{T, N}, inds...) where {T, N} =
    _gather_scatter_tile_view(arr, inds)

@generated function _gather_scatter_tile_view(arr::TileArray{T, N}, inds::I) where {T, N, I <: Tuple}
    types = I.parameters
    length(types) == N || return :(throw(ArgumentError(
        "GatherScatterView: index count $(length(inds)) does not match parent rank $N")))
    N >= 2 || return :(throw(ArgumentError(
        "GatherScatterView requires a 2D or higher-rank TileArray")))

    sparse_dims = Int[i for (i, index_type) in enumerate(types) if index_type <: Tile]
    isempty(sparse_dims) && return :(throw(ArgumentError(
        "unsupported index types for a TileArray view; supported: Colon, " *
        "UnitRange, or StepRange (affine views), or exactly one 1D integer " *
        "Tile plus unit ranges/Colon (gather/scatter views). Scalar indices " *
        "are not supported; use a length-1 range.")))
    if length(sparse_dims) != 1
        msg = "GatherScatterView requires exactly one Tile index; found $(length(sparse_dims))"
        return :(throw(ArgumentError($msg)))
    end
    sparse_dim = only(sparse_dims)
    sparse_type = types[sparse_dim]
    eltype(sparse_type) <: Integer && ndims(sparse_type) == 1 ||
        return :(throw(ArgumentError(
            "GatherScatterView sparse index must be a one-dimensional integer Tile")))

    for (dim, index_type) in enumerate(types)
        dim == sparse_dim && continue
        index_type <: Union{Colon, AbstractUnitRange{<:Integer}} ||
            return :(throw(ArgumentError(
                "GatherScatterView dense indices must be `:` or integer AbstractUnitRange values")))
    end

    return :(GatherScatterTileView{typeof(arr), typeof(inds), $sparse_dim}(arr, inds))
end

"""
    sliced_arraytype(SrcT) -> Type{<:TileArray}

Result `TileArray` type for a slice of `SrcT`. Conservative ArraySpec drops
alignment to 0 and zeros all per-axis `shape_div_by`. Existing stride
divisibility is preserved. A StepRange on axis 1 clears contiguity; a
UnitRange and StepRanges on other axes preserve it. A future divisibility
analysis can recover tighter facts from the IR.
"""
function sliced_arraytype(@nospecialize(SrcT::Type{<:TileArray});
                          stepped_axis::Union{Int, Nothing}=nothing)
    spec = array_spec(SrcT)
    elem_T = eltype(SrcT)
    N = ndims(SrcT)
    I = indextype(SrcT)
    spec === nothing && return TileArray{elem_T, N, I}
    # A StepRange scales that axis' element stride. The step is a runtime value
    # not encoded in the type (`2:1:20` is still a StepRange), so column-major
    # axis-1 contiguity must be dropped conservatively even when the step
    # happens to be one; constprop of a literal step could recover it later.
    new_contiguous = spec.contiguous && stepped_axis !== 1
    new_spec = ArraySpec{N, 0, new_contiguous, spec.stride_div_by, ntuple(_ -> 0, N),
                         spec.may_alias_internally, ntuple(_ -> false, N)}()
    return TileArray{elem_T, N, I, new_spec}
end

# Empty tuple: all axes walked, return the accumulated slice.
unsafe_view(arr::TileArray, ::Val, ::Tuple{}) = arr
# `:` is a no-op; advance to the next axis.
function unsafe_view(arr::TileArray, ::Val{Axis}, inds::Tuple{Colon, Vararg}) where {Axis}
    unsafe_view(arr, Val(Axis + 1), Base.tail(inds))
end
# UnitRange: derive the new components and package via the TileArray
# constructor. SROA elides the temporary aggregate so the IR sees direct
# field references at each downstream use.
function unsafe_view(arr::TileArray, ::Val{Axis},
                     inds::Tuple{UnitRange, Vararg}) where {Axis}
    r = inds[1]
    size_elem_T = eltype(fieldtype(typeof(arr), :sizes))
    # Julia 1-indexed inclusive [first, last] → 0-indexed half-open [start, stop).
    # `stop = last(r)` because inclusive 1-indexed end == half-open 0-indexed end
    # (e.g. 3:10 is 8 elements → [2, 10) in 0-indexed half-open).
    start_0 = size_elem_T(first(r)) - size_elem_T(1)
    stop_0 = size_elem_T(last(r))
    new_axis_size = stop_0 - start_0
    offset_elems = start_0 * arr.strides[Axis]
    new_base = Intrinsics.to_scalar(Intrinsics.offset(Tile(arr.ptr), Tile(offset_elems)))
    new_sizes = ntuple(i -> i == Axis ? new_axis_size : arr.sizes[i], Val(ndims(arr)))
    new_strides = ntuple(i -> arr.strides[i], Val(ndims(arr)))
    sub = sliced_arraytype(typeof(arr))(new_base, new_sizes, new_strides)
    unsafe_view(sub, Val(Axis + 1), Base.tail(inds))
end
# Positive StepRange: as for a Julia SubArray, the new element stride is the
# parent stride scaled by the range step. This remains a TensorView; tile-origin
# striding is a separate StridedView feature.
function unsafe_view(arr::TileArray, ::Val{Axis},
                     inds::Tuple{StepRange, Vararg}) where {Axis}
    r = inds[1]
    size_elem_T = eltype(fieldtype(typeof(arr), :sizes))
    start_0 = size_elem_T(first(r)) - size_elem_T(1)
    new_axis_size = size_elem_T(length(r))
    range_step = size_elem_T(step(r))
    offset_elems = start_0 * arr.strides[Axis]
    new_base = Intrinsics.to_scalar(Intrinsics.offset(Tile(arr.ptr), Tile(offset_elems)))
    new_sizes = ntuple(i -> i == Axis ? new_axis_size : arr.sizes[i], Val(ndims(arr)))
    new_strides = ntuple(i -> i == Axis ? arr.strides[i] * range_step : arr.strides[i],
                         Val(ndims(arr)))
    sub = sliced_arraytype(typeof(arr); stepped_axis=Axis)(new_base, new_sizes, new_strides)
    unsafe_view(sub, Val(Axis + 1), Base.tail(inds))
end

# Per-range bounds asserts. The tuple methods recurse via `inds[1]`/`Base.tail`
# (rather than `foreach`/`map`/`ntuple`) because constprop on `UnitRange`
# endpoints survives only through direct indexing — every higher-order
# alternative we tried widened `Const(3:10)` to `UnitRange{Int}` and left the
# literal range alive into codegen. `@constprop :aggressive` on each step is
# what propagates Const-ness through the helper boundary so that
# `first(r) >= T(1)` folds at literal call sites like `@view a[0:10]`.
#
# Only `start >= 1` is checked: Julia's `unitrange_last` already clamps
# `last(r)` to `>= first(r) - 1`, so a `last >= start - 1` assert would always
# pass at runtime.
check_slice_bounds(::Tuple{}) = nothing
Base.@constprop :aggressive function check_slice_bounds(inds::Tuple)
    check_slice_bounds(inds[1])
    check_slice_bounds(Base.tail(inds))
end
check_slice_bounds(::Colon) = nothing
Base.@constprop :aggressive function check_slice_bounds(r::UnitRange{T}) where {T<:Integer}
    Intrinsics.assert(first(r) >= T(1), "@view: slice start must be ≥ 1")
    return
end
Base.@constprop :aggressive function check_slice_bounds(r::StepRange{T, S}) where {T<:Integer, S<:Integer}
    Intrinsics.assert(first(r) >= T(1), "@view: slice start must be ≥ 1")
    Intrinsics.assert(step(r) > S(0), "@view: slice step must be positive")
    return
end


#=============================================================================
 permutedims / transpose / reshape on TileArray
=============================================================================#

# These derive a new TileArray with adjusted sizes/strides (and sometimes a
# different rank) without touching the underlying memory. The new aggregate
# is built via the regular `TileArray{T,N,I,S}(ptr, sizes, strides)` inner
# constructor; SROA eliminates the temporary so the IR sees direct field
# references at each downstream use.

"""
    permuted_arraytype(SrcT, ::Val{Perm}) -> Type{<:TileArray}

Result `TileArray` type for `permutedims(arr, Perm)`. Permutes the per-axis
spec fields; alignment is preserved (the base pointer is unchanged); the
contiguous flag is preserved iff `Perm[1] == 1` (since contiguity tracks
`stride[1] == 1`).
"""
function permuted_arraytype(@nospecialize(SrcT::Type{<:TileArray}),
                            ::Val{Perm}) where {Perm}
    spec = array_spec(SrcT)
    elem_T = eltype(SrcT)
    N = ndims(SrcT)
    I = indextype(SrcT)
    spec === nothing && return TileArray{elem_T, N, I}
    new_contiguous = spec.contiguous && Perm[1] == 1
    new_stride_div_by = ntuple(i -> spec.stride_div_by[Perm[i]], Val(N))
    new_shape_div_by  = ntuple(i -> spec.shape_div_by[Perm[i]],  Val(N))
    new_singleton = ntuple(i -> spec.singleton[Perm[i]], Val(N))
    new_spec = ArraySpec{N, spec.alignment, new_contiguous,
                         new_stride_div_by, new_shape_div_by,
                         spec.may_alias_internally, new_singleton}()
    return TileArray{elem_T, N, I, new_spec}
end

function unsafe_permutedims(arr::TileArray{T, N}, ::Val{Perm}) where {T, N, Perm}
    Perm isa NTuple{N, Int} ||
        throw(ArgumentError("permutedims: Perm must be an NTuple{$N, Int}, got $Perm"))
    all(axis -> 1 <= axis <= N, Perm) ||
        throw(ArgumentError("permutedims: axis order contains an out-of-range axis: $Perm"))
    allunique(Perm) ||
        throw(ArgumentError("permutedims: axis order must be a permutation; an axis is repeated: $Perm"))
    new_sizes = ntuple(i -> arr.sizes[Perm[i]], Val(N))
    new_strides = ntuple(i -> arr.strides[Perm[i]], Val(N))
    permuted_arraytype(typeof(arr), Val(Perm))(arr.ptr, new_sizes, new_strides)
end

"""
    reshaped_arraytype(SrcT, ::Val{NewShape}) -> Type{<:TileArray}

Result `TileArray` type for `reshape(arr, NewShape)`. Strides are recomputed
column-major (so the result is contiguous by construction). Alignment is
preserved; per-axis `shape_div_by` is set from `NewShape` literals where
known. Reshape is only meaningful when the source is fully dense
column-major; the language-level overlay should reject non-contiguous
sources.
"""
function reshaped_arraytype(@nospecialize(SrcT::Type{<:TileArray}),
                            ::Val{NewShape}) where {NewShape}
    spec = array_spec(SrcT)
    elem_T = eltype(SrcT)
    I = indextype(SrcT)
    M = length(NewShape)
    new_shape_div_by = ntuple(i -> NewShape[i], Val(M))
    new_singleton = ntuple(i -> NewShape[i] == 1, Val(M))
    # Reshape recomputes dense column-major strides, so the result layout is
    # injective regardless of the source's internal-aliasing flag.
    if spec === nothing
        new_spec = ArraySpec{M, 0, true, ntuple(_ -> 0, Val(M)), new_shape_div_by,
                             false, new_singleton}()
    else
        new_spec = ArraySpec{M, spec.alignment, true,
                             ntuple(_ -> 0, Val(M)), new_shape_div_by,
                             false, new_singleton}()
    end
    return TileArray{elem_T, M, I, new_spec}
end

function unsafe_reshape(arr::TileArray{T, N}, ::Val{NewShape}) where {T, N, NewShape}
    size_elem_T = eltype(fieldtype(typeof(arr), :sizes))
    new_sizes = _typed_shape(size_elem_T, Val(NewShape))
    # Column-major strides: stride[1]=1, stride[i]=stride[i-1]*new_sizes[i-1].
    # Uses cumprod-style accumulation via a @generated helper to keep the
    # tuple build closure-free (closures over kernel-local values don't
    # lower cleanly).
    new_strides = _column_major_strides(new_sizes)
    reshaped_arraytype(typeof(arr), Val(NewShape))(arr.ptr, new_sizes, new_strides)
end

@generated function _typed_shape(::Type{T}, ::Val{Shape}) where {T, Shape}
    exprs = [:(T($s)) for s in Shape]
    Expr(:tuple, exprs...)
end

@generated function _column_major_strides(sizes::NTuple{M, T}) where {M, T}
    M == 0 && return :(())
    exprs = Expr[]
    push!(exprs, :(s1 = oneunit(T)))
    args = [:s1]
    for i in 2:M
        prev = Symbol(:s, i - 1)
        cur = Symbol(:s, i)
        push!(exprs, :($cur = $prev * sizes[$(i - 1)]))
        push!(args, cur)
    end
    quote
        $(exprs...)
        $(Expr(:tuple, args...))
    end
end

#-----------------------------------------------------------------------------
# permutedims / transpose → unsafe_permutedims
#-----------------------------------------------------------------------------

Base.permutedims(arr::TileArray{T, N}, perm::NTuple{N, Int}) where {T, N} =
    unsafe_permutedims(arr, Val(perm))
Base.permutedims(arr::TileArray{T, N}, ::Val{Perm}) where {T, N, Perm} =
    unsafe_permutedims(arr, Val(Perm))

# 2D transpose = permutedims(arr, (2, 1)). 1D transpose is intentionally
# not provided — Julia Base would reshape to (1, N), but TileArrays produced
# from a 1D source would have stride-1 in both dims and are rarely useful;
# users can call `permutedims(arr, Val((1,)))` or work with the 1D directly.
Base.transpose(arr::TileArray{T, 2}) where {T} =
    unsafe_permutedims(arr, Val((2, 1)))

#-----------------------------------------------------------------------------
# reshape → unsafe_reshape
#-----------------------------------------------------------------------------

# Reshape requires a contiguous (column-major dense) source TileArray. Only
# the `stride[1] == 1` half of that is encoded in `ArraySpec.contiguous`;
# the rest (stride[i] == prod(size[1:i-1])) is the caller's responsibility.
# The check fires `Intrinsics.assert(true, ...)` for contiguous specs (which
# the assert emitter elides) and `Intrinsics.assert(false, ...)` for
# non-contiguous specs (a compile-time-known kernel abort).
function Base.reshape(arr::TileArray{T, N}, ::Val{NewShape}) where {T, N, NewShape}
    spec = array_spec(typeof(arr))
    Intrinsics.assert(spec !== nothing && spec.contiguous,
                      "reshape: TileArray must be contiguous (stride[1] == 1)")
    unsafe_reshape(arr, Val(NewShape))
end
Base.reshape(arr::TileArray, dims::NTuple{<:Any, Int}) = reshape(arr, Val(dims))
Base.reshape(arr::TileArray, dims::Int...) = reshape(arr, Val(dims))


# Helpers to deinterleave (acc1, elem1, acc2, elem2, ...) into separate tuples
@inline _deinterleave_accs(a, e, rest...) = (a, _deinterleave_accs(rest...)...)
@inline _deinterleave_accs() = ()
@inline _deinterleave_elems(a, e, rest...) = (e, _deinterleave_elems(rest...)...)
@inline _deinterleave_elems() = ()

#=============================================================================
 Load/Store
=============================================================================#

public bid, num_blocks, num_tiles, load, store, gather, scatter,
       Rounding, PaddingMode
export eachtile

"""
Padding mode for load operations.
Use these constants with ct.load to specify out-of-bounds behavior.
"""
@enumx PaddingMode begin
    Undetermined = 0
    Zero = 1
    NegZero = 2
    Nan = 3
    PosInf = 4
    NegInf = 5
end

"""
Rounding mode for floating-point operations.
Use with `@fpmode` to set the rounding mode for a block of code.
"""
@enumx Rounding begin
    NearestEven = 0
    Zero = 1
    NegInf = 2
    PosInf = 3
    Approx = 4
    Full = 5
end

"""
    bid(axis) -> Int32

Get the block ID along the given axis (1=x, 2=y, 3=z).
Returns 1-indexed block ID.
"""
@inline bid(axis::Integer) = Intrinsics.get_tile_block_id(axis - One()) + One()

"""
    num_blocks(axis) -> Int32

Get the grid size along the given axis (1=x, 2=y, 3=z).
"""
@inline num_blocks(axis::Integer) = Intrinsics.get_num_tile_blocks(axis - One())

# Kernels launched with `@cuda` can also use CUDA.jl's names for the block index and grid
# size. These are not `@consistent_overlay`: the host methods always throw, so concrete
# evaluation would infer `Union{}`.
Base.Experimental.@overlay cuTileMethodTable @inline CUDACore.blockIdx() =
    (x=bid(1), y=bid(2), z=bid(3))
Base.Experimental.@overlay cuTileMethodTable @inline CUDACore.gridDim() =
    (x=num_blocks(1), y=num_blocks(2), z=num_blocks(3))
Base.Experimental.@overlay cuTileMethodTable CUDACore.threadIdx() =
    throw(ArgumentError("threadIdx() is not supported in tile kernels: a block computes on whole tiles"))
Base.Experimental.@overlay cuTileMethodTable CUDACore.blockDim() =
    throw(ArgumentError("blockDim() is not supported in tile kernels: a block computes on whole tiles"))

"""
    num_tiles(arr::TileArray, axis::Integer, shape::NTuple{M, Int}) -> Int32

Get the number of tiles along a specific axis of an array, given the tile shape.
Axis is 1-indexed. Equivalent to cld(size(arr, axis), shape[axis]).

# Example
```julia
# For a 1024x768 matrix with 32x32 tiles:
# num_tiles(arr, 1, (32, 32)) returns cld(1024, 32) = 32
# num_tiles(arr, 2, (32, 32)) returns cld(768, 32) = 24
```
"""
@inline function num_tiles(arr::TileArray, axis::Integer, shape::NTuple{<:Any, Int})
    tv = Intrinsics.make_tensor_view(typeof(arr), arr.ptr, arr.sizes, arr.strides)
    pv = Intrinsics.make_partition_view(tv, shape, PaddingMode.Undetermined, nothing)
    Intrinsics.get_index_space_shape(pv, axis - One())  # convert to 0-indexed
end

@inline function num_tiles(arr::AbstractTileArray, axis::Integer, shape::NTuple{<:Any, Int})
    Int32(cld(size(arr, axis), shape[axis]))
end

@inline zero_based_indices(::Type{Int32}, indices::Tuple{Vararg{Integer, N}}) where {N} =
    promote(indices...) .- One()
@generated function zero_based_indices(::Type{Int64},
                                       indices::Tuple{Vararg{Integer, N}}) where {N}
    Expr(:tuple, [:(Int64(indices[$d]) - Int64(1)) for d in 1:N]...)
end
@inline zero_based_indices(arr::TileArray, indices::Tuple) =
    zero_based_indices(indextype(arr), indices)

# Match a shape tuple to a target rank N by padding trailing 1s or squeezing trailing singletons.
@generated function _match_shape(::Val{Shape}, ::Val{N}) where {Shape, N}
    M = length(Shape)
    M == N && return :($Shape)
    if M < N
        padded = (Shape..., ntuple(_ -> 1, N - M)...)
        return :($padded)
    end
    trailing = M - something(findlast(!=(1), Shape), 0)
    trailing >= M - N || error("cannot squeeze shape $Shape to rank $N: ",
                               "need to drop $(M-N) trailing singletons but only found $trailing")
    kept = Shape[1:N]
    return :($kept)
end

# Pad a short tile shape with trailing 1s, or squeeze trailing singletons, to
# reach the array rank. Rejects a shape whose non-singleton tail can't be dropped.
function normalize_eachtile_shape(shape::Tuple, rank::Int, name::String)
    length(shape) == rank && return shape
    if length(shape) < rank
        return (shape..., ntuple(_ -> 1, rank - length(shape))...)
    end
    trailing = length(shape) - something(findlast(!=(1), shape), 0)
    trailing >= length(shape) - rank ||
        throw(ArgumentError("eachtile: cannot squeeze $name $shape to rank $rank; " *
                            "only trailing singleton dimensions may be removed"))
    return shape[1:rank]
end

# Normalize a user `step` (already length-matched to the user `tile_shape`) to
# the array rank, following the same pad/squeeze as the tile shape. Padded
# (trailing) dimensions default to the corresponding `view_shape` entry — the
# "step defaults to tile shape" rule applied per dimension — so a short
# `tile_shape`/`step` pair stays consistent (padded dims are unit-step
# singletons). Squeezed trailing dimensions (already validated as singletons by
# the tile-shape normalization) simply drop their step entries.
function normalize_eachtile_step(step::Tuple, view_shape::Tuple, rank::Int)
    M = length(step)
    M == rank && return step
    M < rank && return (step..., ntuple(i -> view_shape[M + i], rank - M)...)
    return step[1:rank]
end

@generated function build_tiled_view(a::A, ::Val{Requested}, ::Val{Step}, ::Val{Padding},
                                     ::Val{Order}) where
        {A<:TileArray, Requested, Step, Padding, Order}
    Requested isa Tuple || throw(ArgumentError(
        "eachtile: tile_shape must be a compile-time tuple, got $(typeof(Requested))"))
    rank = ndims(A)
    view_shape = normalize_eachtile_shape(Requested, rank, "tile_shape")
    normalized_step = if Step === nothing
        view_shape
    elseif Step isa Tuple
        # A short `step` must not silently overlap the padded tile dimensions
        # (Python requires `traversal_steps` at full rank). Require it to carry
        # one entry per user tile dimension, then normalize both together.
        length(Step) == length(Requested) || throw(ArgumentError(
            "eachtile: step $Step must match tile_shape $Requested in length " *
            "($(length(Step)) vs $(length(Requested))); pass one step per tile dimension"))
        normalize_eachtile_step(Step, view_shape, rank)
    else
        throw(ArgumentError("eachtile: step must be a compile-time tuple or nothing, got $(typeof(Step))"))
    end
    all(step -> step isa Integer && step > 0, normalized_step) ||
        throw(ArgumentError("eachtile: step must contain strictly positive integers, got $normalized_step"))
    if Order !== nothing
        Order isa Tuple ||
            throw(ArgumentError("eachtile: order must be a compile-time tuple or nothing, got $(typeof(Order))"))
        length(Order) == rank && all(o -> o isa Integer, Order) && isperm(Order) ||
            throw(ArgumentError("eachtile: order must be a permutation of 1:$rank, got $Order"))
    end
    result_type = TiledView{A, Tuple{Requested...}, Tuple{view_shape...},
                            Tuple{normalized_step...}, Padding, Order}
    return :($result_type(a))
end

"""
    eachtile(a, tile_shape; step=nothing, order=nothing,
             padding_mode=PaddingMode.Undetermined)

Create an immutable device-side collection of fixed-shape tiles over `a`.
`step` controls the distance between adjacent tile origins: the default and
`step == tile_shape` create adjacent partitions, smaller values overlap, and
larger values leave gaps. Unlike `@view a[1:2:end]`, which changes element
strides inside an array, `eachtile` changes tile origins.

`order` is the same 1-indexed logical-to-physical dimension mapping as the
`order` kwarg of [`load`](@ref)/[`store`](@ref): `tile_shape[i]`, `step[i]`,
and tile index `i` describe tile dimension `i`, which maps to array dimension
`order[i]`.

Unequal tile shape and step require Tile IR bytecode v13.3 or newer. All are
compile-time tuples; tile indices are 1-based and partial edge tiles use the
given padding mode on loads and clipped stores.
"""
@inline function eachtile(a::TileArray, tile_shape::Tuple;
                          step::Union{Tuple, Nothing}=nothing,
                          order::Union{Tuple, Nothing}=nothing,
                          padding_mode::PaddingMode.T=PaddingMode.Undetermined)
    build_tiled_view(a, Val(tile_shape), Val(step), Val(padding_mode), Val(order))
end

@inline function make_tile_view(tiles::TiledView{A, RequestedShape, Shape, Shape, Padding},
                                padding=Padding) where {A, RequestedShape, Shape, Padding}
    parent = tiles.parent
    tv = Intrinsics.make_tensor_view(typeof(parent), parent.ptr, parent.sizes, parent.strides)
    Intrinsics.make_partition_view(tv, tiled_view_shape(tiles), padding, tiled_view_order(tiles))
end
@inline function make_tile_view(tiles::TiledView{A, RequestedShape, Shape, Step, Padding},
                                padding=Padding) where {A, RequestedShape, Shape, Step, Padding}
    parent = tiles.parent
    tv = Intrinsics.make_tensor_view(typeof(parent), parent.ptr, parent.sizes, parent.strides)
    Intrinsics.make_strided_view(tv, tiled_view_shape(tiles), tiled_view_step(tiles), padding,
                                 tiled_view_order(tiles))
end

@inline load_tile_view(view::PartitionView, latency, allow_tma, indices, check_bounds,
                       memory_order, memory_scope) =
    Intrinsics.load_partition_view(view, latency, allow_tma, indices, check_bounds,
                                   memory_order, memory_scope)
@inline load_tile_view(view::StridedView, latency, allow_tma, indices, check_bounds,
                       memory_order, memory_scope) =
    Intrinsics.load_strided_view(view, latency, allow_tma, indices, check_bounds,
                                 memory_order, memory_scope)
@inline store_tile_view(view::PartitionView, tile, latency, allow_tma, indices, check_bounds,
                        memory_order, memory_scope) =
    Intrinsics.store_partition_view(view, tile, latency, allow_tma, indices, check_bounds,
                                    memory_order, memory_scope)
@inline store_tile_view(view::StridedView, tile, latency, allow_tma, indices, check_bounds,
                        memory_order, memory_scope) =
    Intrinsics.store_strided_view(view, tile, latency, allow_tma, indices, check_bounds,
                                  memory_order, memory_scope)

@inline function load(tiles::TiledView{A}, index::Tuple{Vararg{Integer, N}};
                      check_bounds::Bool=true,
                      latency::Union{Int, Nothing}=nothing,
                      allow_tma::Union{Bool, Nothing}=nothing,
                      memory_order::MemoryOrder.T=MemoryOrder.Weak,
                      memory_scope::Union{MemScope.T, Nothing}=nothing) where {A, N}
    N == ndims(tiles) || throw(ArgumentError("eachtile: expected $(ndims(tiles)) tile indices, got $N"))
    view = check_bounds ? make_tile_view(tiles) :
                          make_tile_view(tiles, PaddingMode.Undetermined)
    tile = load_tile_view(view, latency, allow_tma,
                          zero_based_indices(tiles.parent, index), check_bounds,
                          memory_order, memory_scope)
    reshape(tile, tiled_view_requested_shape(tiles))
end
@inline function load(tiles::TiledView, index::Integer; kwargs...)
    load(tiles, (index,); kwargs...)
end
@inline function load(tiles::TiledView; index, kwargs...)
    load(tiles, index; kwargs...)
end

@inline function store(tiles::TiledView{A}, index::Tuple{Vararg{Integer, N}}, tile::Tile;
                       check_bounds::Bool=true,
                       latency::Union{Int, Nothing}=nothing,
                       allow_tma::Union{Bool, Nothing}=nothing,
                       memory_order::MemoryOrder.T=MemoryOrder.Weak,
                       memory_scope::Union{MemScope.T, Nothing}=nothing) where {T, A<:TileArray{T}, N}
    N == ndims(tiles) || throw(ArgumentError("eachtile: expected $(ndims(tiles)) tile indices, got $N"))
    stored = convert(Tile{T}, tile)
    reshaped = _reshape_to_rank(stored, Val(ndims(tiles)))
    view = make_tile_view(tiles)
    store_tile_view(view, reshaped, latency, allow_tma,
                    zero_based_indices(tiles.parent, index), check_bounds,
                    memory_order, memory_scope)
    return stored
end
@inline function store(tiles::TiledView, index::Integer, tile::Tile; kwargs...)
    store(tiles, (index,), tile; kwargs...)
end
@inline function store(tiles::TiledView; index, tile::Tile, kwargs...)
    store(tiles, index, tile; kwargs...)
end

# In kernels, `size` on a TiledView defers the tile count to the Tile IR
# backend (`get_index_space_shape`) instead of baking in the host `cld`
# formula; this matches cuTile Python's `TiledView.num_tiles` lowering.
@overlay function Base.size(tiles::TiledView)
    view = make_tile_view(tiles)
    ntuple(i -> Intrinsics.get_index_space_shape(view, i - One()), Val(ndims(tiles)))
end
@overlay function Base.size(tiles::TiledView, d::Integer)
    d > ndims(tiles) && return Int32(1)
    view = make_tile_view(tiles)
    Intrinsics.get_index_space_shape(view, d - One())
end

@overlay function Base.getindex(tiles::TiledView{A}, indices::Vararg{Integer, N}) where {A, N}
    load(tiles, indices)
end
Base.Experimental.@consistent_overlay cuTileMethodTable function Base.setindex!(
        tiles::TiledView{A}, tile::Tile, indices::Vararg{Integer, N}) where {A, N}
    store(tiles, indices, tile)
    return tiles
end

# Reshape a tile to match target rank N, preserving data layout.
@inline function _reshape_to_rank(tile::Tile, ::Val{N}) where {N}
    new_shape = _match_shape(Val(size(tile)), Val(N))
    reshape(tile, new_shape)
end


"""
    load(arr::TileArray, index, shape; order=nothing, padding_mode=PaddingMode.Undetermined,
         check_bounds=true, latency=nothing, allow_tma=nothing,
         memory_order=MemoryOrder.Weak, memory_scope=nothing) -> Tile

Load a tile from a TileArray at the given index with the specified shape.
Index is 1-indexed. Shape must be compile-time constant.

# Dimension Ordering
- `order`: Optional tuple specifying the logical-to-physical dimension mapping (1-indexed).
  For example, `order=(2, 1)` indicates dimension 2 is contiguous in memory,
  enabling coalesced loads from transposed/permuted arrays.
  `index[i]` and `shape[i]` describe tile dim `i`, which maps to source dim `order[i]`.
  Default: `nothing` → identity `(1, 2, ..., N)`.

# Padding Modes

For a tile that partially extends beyond the array boundaries, out-of-bounds
elements are filled according to `padding_mode`. If the tile lies entirely
outside the array, the behavior is undefined regardless of `padding_mode`.

- `PaddingMode.Undetermined`: Unspecified behavior for OOB access
- `PaddingMode.Zero`: Return zero for OOB elements
- `PaddingMode.NegZero`: Return negative zero for OOB elements
- `PaddingMode.Nan`: Return NaN for OOB elements
- `PaddingMode.PosInf`: Return positive infinity for OOB elements
- `PaddingMode.NegInf`: Return negative infinity for OOB elements

# Optimization Hints
- `check_bounds`: Set to `false` to promise the entire tile is in bounds. Requires Tile IR v13.4+.
- `latency`: Optional latency hint (1-10), or nothing for compiler default
- `allow_tma`: Whether TMA (Tensor Memory Accelerator) is allowed (default: nothing, compiler decides)
- `memory_order`: `Weak`, `Relaxed`, or `Acquire`
- `memory_scope`: Required for non-weak ordering; one of [`MemScope`](@ref)

# Example
```julia
tile = ct.load(arr, (bid,), (TILE_N,); padding_mode=ct.PaddingMode.Zero, latency=3)

# Load from a transposed array with coalesced access
tile = ct.load(arr, (bidy, bidx), (TN, TM); order=(2, 1))
```
"""
@inline function load(arr::TileArray, index, shape::NTuple{<:Any, Int};
                      order::Union{NTuple{<:Any, Int}, Nothing}=nothing,
                      padding_mode::PaddingMode.T=PaddingMode.Undetermined,
                      check_bounds::Bool=true,
                      latency::Union{Int, Nothing}=nothing,
                      allow_tma::Union{Bool, Nothing}=nothing,
                      memory_order::MemoryOrder.T=MemoryOrder.Weak,
                      memory_scope::Union{MemScope.T, Nothing}=nothing)
    matched = _match_shape(Val(shape), Val(ndims(arr)))
    tv = Intrinsics.make_tensor_view(typeof(arr), arr.ptr, arr.sizes, arr.strides)
    pv = check_bounds ?
         Intrinsics.make_partition_view(tv, matched, padding_mode, order) :
         Intrinsics.make_partition_view(tv, matched, PaddingMode.Undetermined, order)
    tile = Intrinsics.load_partition_view(
        pv, latency, allow_tma, zero_based_indices(arr, index), check_bounds,
        memory_order, memory_scope)
    reshape(tile, shape)
end

# Scalar index → wrap in tuple
@inline function load(arr::TileArray, index::Integer, shape::NTuple{<:Any, Int}; kwargs...)
    load(arr, (index,), shape; kwargs...)
end

# Convert 1-based indices to 0-based offsets of the array's index type `I`
# (`Int32` or `Int64`), which holds every in-bounds offset. With a bounds check,
# an index that does not fit in `I` becomes `typemax(I)` for the check to
# exclude: subtracting one in a narrower type or wrapping it into `I` could
# bring it into range, and a checked conversion would fail where an
# out-of-bounds index is only masked. Without one, the caller promises indices
# in bounds, which fit.
@inline _array_indices(::Type{I}, indices::Tile, check_bounds::Bool) where {I} =
    check_bounds ? _array_index.(I, indices) : (indices .% I) .- one(I)
@inline _array_index(::Type{I}, i::J) where {I, J <: Integer} =
    J === I ? i - one(I) : ifelse(converts_exactly(I, i), (i % I) - one(I), typemax(I))
@inline _array_index(::Type{I}, i::Bool) where {I} = I(i) - one(I)

@inline _gather_scatter_sparse_index(::Type{I}, index::Tile) where {I<:Integer} =
    _array_indices(I, index, true)

Base.@constprop :aggressive function _gather_scatter_dense_index(
        ::Type{I}, index::AbstractUnitRange{J}) where {I<:Integer, J<:Integer}
    Intrinsics.assert(first(index) >= one(J), "GatherScatterView: dense range start must be ≥ 1")
    # A start that does not fit in `I` fails its conversion: unlike a sparse
    # index, it cannot be moved out of bounds without `start + i` overflowing.
    I(first(index)) - one(I)
end
# `:` starts at element 1 (0-based 0); its extent comes from the load/store shape.
_gather_scatter_dense_index(::Type{I}, ::Colon) where {I<:Integer} = zero(I)

Base.@constprop :aggressive function _check_gather_scatter_dense_shape(
        index::AbstractUnitRange{I}, expected::Integer) where {I<:Integer}
    Intrinsics.assert(length(index) == expected,
                      "GatherScatterView: dense range length must match tile shape")
    return
end
# `:` takes its extent from the tile shape, so there is no length to check.
_check_gather_scatter_dense_shape(::Colon, ::Integer) = nothing

@generated function _gather_scatter_indices(view::GatherScatterTileView{A, I, SparseDim}) where
        {A, I <: Tuple, SparseDim}
    expressions = Any[]
    index_type = indextype(A)
    for dim in 1:length(I.parameters)
        if dim == SparseDim
            push!(expressions, :(_gather_scatter_sparse_index($index_type, view.indices[$dim])))
        else
            push!(expressions, :(_gather_scatter_dense_index($index_type, view.indices[$dim])))
        end
    end
    Expr(:tuple, expressions...)
end

@generated function _check_gather_scatter_shape(view::GatherScatterTileView{A, I, SparseDim},
                                                 shape::NTuple{N, Int}) where
        {A, I <: Tuple, SparseDim, N}
    rank = ndims(A)
    # Both ranks are static here, so a mismatch is a compile-time error rather
    # than a device-side trap.
    if N != rank
        msg = "GatherScatterView: load/store shape rank $N does not match view rank $rank"
        return :(throw(ArgumentError($msg)))
    end
    checks = Any[]
    for dim in 1:length(I.parameters)
        dim == SparseDim && continue
        push!(checks, :(_check_gather_scatter_dense_shape(view.indices[$dim], shape[$dim])))
    end
    Expr(:block, checks...)
end

"""
    load(view::GatherScatterTileView, shape; padding_mode=PaddingMode.Undetermined,
         check_bounds=true, latency=nothing, allow_tma=nothing) -> Tile

Materialize a Julia gather/scatter view with an explicit static tile shape.
The sparse tile index and dense range starts are one-based at this boundary.
"""
@inline function load(view::GatherScatterTileView, shape::NTuple{<:Any, Int};
                      padding_mode::PaddingMode.T=PaddingMode.Undetermined,
                      check_bounds::Bool=true,
                      latency::Union{Int, Nothing}=nothing,
                      allow_tma::Union{Bool, Nothing}=nothing,
                      memory_order::MemoryOrder.T=MemoryOrder.Weak,
                      memory_scope::Union{MemScope.T, Nothing}=nothing)
    _check_gather_scatter_shape(view, shape)
    parent_array = parent(view)
    tensor_view = Intrinsics.make_tensor_view(typeof(parent_array), parent_array.ptr,
                                              parent_array.sizes, parent_array.strides)
    sparse_dim = gather_scatter_sparse_dim(view)
    gather_view = check_bounds ?
        Intrinsics.make_gather_scatter_view(tensor_view, shape, sparse_dim, padding_mode) :
        Intrinsics.make_gather_scatter_view(tensor_view, shape, sparse_dim,
                                            PaddingMode.Undetermined)
    Intrinsics.load_gather_scatter_view(
        gather_view, latency, allow_tma, _gather_scatter_indices(view), check_bounds,
        memory_order, memory_scope)
end

# Scalar indexing: arr[i, j, ...] → scalar T
@overlay function Base.getindex(arr::TileArray{T, N}, indices::Vararg{Integer, N}) where {T, N}
    tv = Intrinsics.make_tensor_view(typeof(arr), arr.ptr, arr.sizes, arr.strides)
    shape = ntuple(_ -> 1, Val(N))
    pv = Intrinsics.make_partition_view(tv, shape, PaddingMode.Undetermined, nothing)
    tile = Intrinsics.load_partition_view(
        pv, nothing, nothing, zero_based_indices(arr, indices), true,
        MemoryOrder.Weak, nothing)
    Intrinsics.to_scalar(reshape(tile, ()))
end

# Scalar indexing: tile[i, j, ...] → scalar T
@inline function Base.getindex(tile::Tile, indices::Vararg{Integer})
    shape = ntuple(_ -> 1, Val(length(indices)))
    subtile = extract(tile, indices, shape)
    Intrinsics.to_scalar(reshape(subtile, ()))
end

# Functional setindex: Base.setindex(tile, val, i, j, ...) → new Tile with element replaced
@inline function Base.setindex(tile::Tile, val, indices::Vararg{Integer})
    T = eltype(tile)
    S = size(tile)
    flat_len = prod(S)
    linear = _linear_index(S, _slice_indices(indices), 1)
    flat = reshape(tile, (flat_len,))
    idx = Intrinsics.iota((flat_len,), Int32)
    mask = idx .== linear
    val_tile = broadcast_to(Tile(T(val)), (flat_len,))
    new_flat = ifelse.(mask, val_tile, flat)
    reshape(new_flat, S)
end

# 0-indexed column-major linear index from 0-indexed indices, `axis` being the
# dimension of the first one
@inline _linear_index(::Tuple{}, ::Tuple{}, axis::Int) = Int32(0)
@inline _linear_index(S::NTuple{N, Int}, indices::NTuple{N, Int32}, axis::Int) where {N} =
    Intrinsics.check_constant_index(indices[1], S[1], axis) +
    Int32(S[1]) * _linear_index(Base.tail(S), Base.tail(indices), axis + 1)

# Keyword argument version → extract and delegate
@inline function load(arr::TileArray; index, shape, kwargs...)
    load(arr, index, shape; kwargs...)
end

"""
    store(arr::TileArray, index, tile::Tile; order=nothing, check_bounds=true,
          latency=nothing, allow_tma=nothing, memory_order=MemoryOrder.Weak,
          memory_scope=nothing) -> Tile

Store a tile to a TileArray at the given index. Index is 1-indexed.
Returns the stored tile (enables chaining and helps constant folding).

For a tile that partially extends beyond the array boundaries, out-of-bounds
elements are ignored. If the tile lies entirely outside the array, the
behavior is undefined.

# Dimension Ordering
- `order`: Optional tuple specifying the logical-to-physical dimension mapping (1-indexed).
  Must match the `order` used in the corresponding `load` for permuted arrays.
  `index[i]` and `shape[i]` describe tile dim `i`, which maps to destination dim `order[i]`.
  Default: `nothing` → identity `(1, 2, ..., N)`.

# Optimization Hints
- `check_bounds`: Set to `false` to promise the entire tile is in bounds. Requires Tile IR v13.4+.
- `latency`: Optional latency hint (1-10), or nothing for compiler default
- `allow_tma`: Whether TMA (Tensor Memory Accelerator) is allowed (default: nothing, compiler decides)
- `memory_order`: `Weak`, `Relaxed`, or `Release`
- `memory_scope`: Required for non-weak ordering; one of [`MemScope`](@ref)
"""
@inline function store(arr::TileArray{T}, index, tile::Tile{T};
                       order::Union{NTuple{<:Any, Int}, Nothing}=nothing,
                       check_bounds::Bool=true,
                       latency::Union{Int, Nothing}=nothing,
                       allow_tma::Union{Bool, Nothing}=nothing,
                       memory_order::MemoryOrder.T=MemoryOrder.Weak,
                       memory_scope::Union{MemScope.T, Nothing}=nothing) where {T}
    reshaped = _reshape_to_rank(tile, Val(ndims(arr)))
    _store_reshaped(
        arr, reshaped, order, check_bounds, latency, allow_tma, memory_order, memory_scope,
        zero_based_indices(arr, index))
    return tile  # XXX: enables constant folding; remove when possible (see "constant folding" test)
end
@inline function store(arr::TileArray{T}, index, tile::Tile; kwargs...) where {T}
    store(arr, index, convert(Tile{T}, tile); kwargs...)
end

# Scalar index → wrap in tuple
@inline function store(arr::TileArray{T}, index::Integer, tile::Tile{T}; kwargs...) where {T}
    store(arr, (index,), tile; kwargs...)
end
@inline function store(arr::TileArray, index::Integer, tile::Tile; kwargs...)
    store(arr, (index,), tile; kwargs...)
end

"""
    store(view::GatherScatterTileView, tile; check_bounds=true,
          latency=nothing, allow_tma=nothing) -> Tile

Store through a Julia gather/scatter view. Repeated sparse indices retain Tile
IR's undefined conflicting-store semantics and are conservatively token-ordered.
"""
@inline function store(view::GatherScatterTileView{A}, tile::Tile;
                       check_bounds::Bool=true,
                       latency::Union{Int, Nothing}=nothing,
                       allow_tma::Union{Bool, Nothing}=nothing,
                       memory_order::MemoryOrder.T=MemoryOrder.Weak,
                       memory_scope::Union{MemScope.T, Nothing}=nothing) where {T, A<:TileArray{T}}
    stored = convert(Tile{T}, tile)
    shape = size(stored)
    _check_gather_scatter_shape(view, shape)
    parent_array = parent(view)
    tensor_view = Intrinsics.make_tensor_view(typeof(parent_array), parent_array.ptr,
                                              parent_array.sizes, parent_array.strides)
    gather_view = Intrinsics.make_gather_scatter_view(
        tensor_view, shape, gather_scatter_sparse_dim(view), PaddingMode.Undetermined)
    Intrinsics.store_gather_scatter_view(
        gather_view, stored, latency, allow_tma, _gather_scatter_indices(view), check_bounds,
        memory_order, memory_scope)
    return stored
end

# Scalar value → wrap in 1-element tile and store
@inline function store(arr::TileArray{T}, index, val::Number; kwargs...) where {T}
    shape = ntuple(_ -> 1, Val(ndims(arr)))
    tile = reshape(Intrinsics.from_scalar(convert(T, val), Tuple{}), shape)
    store(arr, index, tile; kwargs...)
end
@inline function store(arr::TileArray, index::Integer, val::Number; kwargs...)
    store(arr, (index,), val; kwargs...)
end

@inline function _store_reshaped(arr::TileArray{T}, tile::Tile{T},
                                 order, check_bounds, latency, allow_tma,
                                 memory_order, memory_scope,
                                 indices::NTuple{<:Any, <:Integer}) where {T}
    tv = Intrinsics.make_tensor_view(typeof(arr), arr.ptr, arr.sizes, arr.strides)
    pv = Intrinsics.make_partition_view(tv, size(tile), PaddingMode.Undetermined, order)
    Intrinsics.store_partition_view(pv, tile, latency, allow_tma, indices, check_bounds,
                                    memory_order, memory_scope)
end

# Keyword argument version - dispatch to positional version
@inline function store(arr::TileArray; index, tile::Tile,
                       order::Union{NTuple{<:Any, Int}, Nothing}=nothing,
                       check_bounds::Bool=true,
                       latency::Union{Int, Nothing}=nothing,
                       allow_tma::Union{Bool, Nothing}=nothing,
                       memory_order::MemoryOrder.T=MemoryOrder.Weak,
                       memory_scope::Union{MemScope.T, Nothing}=nothing)
    store(arr, index, tile; order, check_bounds, latency, allow_tma,
          memory_order, memory_scope)
end

# Scalar store: arr[i, j, ...] = val
# NOTE: Cannot use @overlay (which adds @assume_effects :foldable) because
# setindex! is a side-effecting operation returning nothing — the compiler
# would DCE the entire call as a pure function with unused result.
Base.Experimental.@consistent_overlay cuTileMethodTable function Base.setindex!(arr::TileArray{T, N}, val::Number, indices::Vararg{Integer, N}) where {T, N}
    shape = ntuple(_ -> 1, Val(N))
    tile = reshape(Intrinsics.from_scalar(convert(T, val), Tuple{}), shape)
    store(arr, indices, tile)
    return
end

# Combine two masks with AND (dispatch-based to avoid Union types).
@inline _combine_masks(a::Tile, b::Tile) = a .& b
@inline _combine_masks(a::Tile, ::Nothing) = a
@inline _combine_masks(::Nothing, b::Tile) = b
@inline _combine_masks(::Nothing, ::Nothing) = nothing

# 1D bounds mask: index < size (unsigned comparison catches negative indices)
# After 1→0 index conversion, valid indices are >= 0. Reinterpreting as unsigned
# makes negative values wrap to large values, so a single .< catches both cases.
@inline function _bounds_mask_1d(indices::Tile{I}, array) where {I<:Integer}
    U = unsigned(I)
    reinterpret.(U, indices) .< reinterpret(U, size(array, 1))
end

# 2D bounds mask: idx0 < size0 && idx1 < size1 (unsigned)
@inline function _bounds_mask_2d(idx0::Tile{I}, idx1::Tile{I}, array, S) where {I<:Integer}
    U = unsigned(I)
    size0_bc = broadcast_to(Tile(reinterpret(U, size(array, 1))), S)
    size1_bc = broadcast_to(Tile(reinterpret(U, size(array, 2))), S)
    mask0 = reinterpret.(U, idx0) .< size0_bc
    mask1 = reinterpret.(U, idx1) .< size1_bc
    mask0 .& mask1
end

# Padding tile for gather: zero(T) when no custom padding requested.
@inline _pad_value(::Nothing, ::Type{T}, S) where {T} = broadcast_to(Tile(zero(T)), S)
@inline _pad_value(val, ::Type{T}, S) where {T} = broadcast_to(Tile(T(val)), S)

# Gather load: dispatch on mask type. No mask → maskless load (fast path).
@inline function _gather_load(ptr_tile, latency, final_mask::Tile, padding_value, ::Type{T}, S) where {T}
    padding = _pad_value(padding_value, T, S)
    Intrinsics.load_ptr_tko(ptr_tile, latency, final_mask, padding)
end
@inline function _gather_load(ptr_tile, latency, ::Nothing, padding_value, ::Type{T}, S) where {T}
    Intrinsics.load_ptr_tko(ptr_tile, latency)
end

# Scatter store: dispatch on mask type. No mask → maskless store (fast path).
@inline function _scatter_store(ptr_tile, tile, latency, final_mask::Tile)
    Intrinsics.store_ptr_tko(ptr_tile, tile, latency, final_mask)
end
@inline function _scatter_store(ptr_tile, tile, latency, ::Nothing)
    Intrinsics.store_ptr_tko(ptr_tile, tile, latency)
end

"""
    gather(array::TileArray{T, 1}, indices::Tile{I, S}; kwargs...) -> Tile{T, S}

Gather elements from a 1D array using index tile.
Indices are 1-indexed. Out-of-bounds indices return `padding_value` (default: zero).

# Keyword Arguments
- `mask`: Optional `Tile{Bool}` — additional mask AND'd with automatic bounds check
- `padding_value`: Value for masked-out elements (default: `zero(T)`)
- `check_bounds::Bool`: Compute automatic bounds mask (default: `true`). Set to `false`
  when indices are known to be in-bounds to skip the comparisons.
- `latency`: Optional latency hint (1-10), or nothing for compiler default

# Example
```julia
base = (bid - 1) * TILE
indices = base .+ ct.arange(TILE)
tile = ct.gather(arr, indices; mask=valid_mask, padding_value=-1.0f0)
```
"""
@inline function gather(array::TileArray{T, 1, I}, indices::Tile{J};
                        mask=nothing,
                        padding_value=nothing,
                        check_bounds::Bool=true,
                        latency::Union{Int, Nothing}=nothing) where
        {T, I, J <: Integer}
    array_indices = _array_indices(I, indices, check_bounds)
    ptr_tile = Intrinsics.offset(Tile(array.ptr), array_indices)

    bounds_mask = check_bounds ? _bounds_mask_1d(array_indices, array) : nothing
    final_mask = _combine_masks(bounds_mask, mask)
    _gather_load(ptr_tile, latency, final_mask, padding_value, T, size(indices))
end

"""
    gather(array::TileArray{T, 2}, indices::Tuple{Tile, Tile}; kwargs...) -> Tile{T, S}

Gather elements from a 2D array using a tuple of index tiles.
Indices are 1-indexed. Index tiles are broadcast to a common shape.

# Keyword Arguments
- `mask`: Optional `Tile{Bool}` — additional mask AND'd with automatic bounds check
- `padding_value`: Value for masked-out elements (default: `zero(T)`)
- `check_bounds::Bool`: Compute automatic bounds mask (default: `true`). Set to `false`
  when indices are known to be in-bounds to skip the comparisons.
- `latency`: Optional latency hint (1-10), or nothing for compiler default
"""
@inline function gather(array::TileArray{T, 2, I}, indices::Tuple{Tile{J0}, Tile{J1}};
                        mask=nothing,
                        padding_value=nothing,
                        check_bounds::Bool=true,
                        latency::Union{Int, Nothing}=nothing) where
        {T, I, J0 <: Integer, J1 <: Integer}
    S = broadcast_shape(size(indices[1]), size(indices[2]))
    idx0_array = _array_indices(I, broadcast_to(indices[1], S), check_bounds)
    idx1_array = _array_indices(I, broadcast_to(indices[2], S), check_bounds)

    stride0_0d = Tile(array.strides[1])
    stride1_0d = Tile(array.strides[2])
    stride0 = broadcast_to(stride0_0d, S)
    stride1 = broadcast_to(stride1_0d, S)

    linear_idx = idx0_array .* stride0 + idx1_array .* stride1
    ptr_tile = Intrinsics.offset(Tile(array.ptr), linear_idx)

    bounds_mask = check_bounds ? _bounds_mask_2d(idx0_array, idx1_array, array, S) : nothing
    final_mask = _combine_masks(bounds_mask, mask)
    _gather_load(ptr_tile, latency, final_mask, padding_value, T, S)
end

"""
    scatter(array::TileArray{T, 1}, indices::Tile{I, S}, tile::Tile{T, S}; kwargs...) -> Nothing

Scatter elements to a 1D array at index tile positions.
Indices are 1-indexed. Out-of-bounds indices are ignored.

# Keyword Arguments
- `mask`: Optional `Tile{Bool}` — additional mask AND'd with automatic bounds check
- `check_bounds::Bool`: Compute automatic bounds mask (default: `true`). Set to `false`
  when indices are known to be in-bounds to skip the comparisons.
- `latency`: Optional latency hint (1-10), or nothing for compiler default

# Example
```julia
base = (bid - 1) * TILE
indices = base .+ ct.arange(TILE)
ct.scatter(arr, indices, result_tile; mask=valid_mask)
```
"""
@inline function scatter(array::TileArray{T, 1, I}, indices::Tile{J, S}, tile::Tile{<:Any, S};
                         mask=nothing,
                         check_bounds::Bool=true,
                         latency::Union{Int, Nothing}=nothing) where
        {T, I, J <: Integer, S}
    stored = convert(Tile{T}, tile)
    array_indices = _array_indices(I, indices, check_bounds)
    ptr_tile = Intrinsics.offset(Tile(array.ptr), array_indices)

    bounds_mask = check_bounds ? _bounds_mask_1d(array_indices, array) : nothing
    final_mask = _combine_masks(bounds_mask, mask)
    _scatter_store(ptr_tile, stored, latency, final_mask)
end

"""
    scatter(array::TileArray{T, 2}, indices::Tuple{Tile, Tile}, tile::Tile; kwargs...) -> Nothing

Scatter elements to a 2D array at index tile positions.
Indices are 1-indexed. Index tiles and value tile must broadcast to same shape.

# Keyword Arguments
- `mask`: Optional `Tile{Bool}` — additional mask AND'd with automatic bounds check
- `check_bounds::Bool`: Compute automatic bounds mask (default: `true`). Set to `false`
  when indices are known to be in-bounds to skip the comparisons.
- `latency`: Optional latency hint (1-10), or nothing for compiler default
"""
@inline function scatter(array::TileArray{T, 2, I}, indices::Tuple{Tile{J0}, Tile{J1}}, tile::Tile;
                         mask=nothing,
                         check_bounds::Bool=true,
                         latency::Union{Int, Nothing}=nothing) where
        {T, I, J0 <: Integer, J1 <: Integer}
    stored = convert(Tile{T}, tile)

    # Broadcast indices to common shape
    S = broadcast_shape(broadcast_shape(size(indices[1]), size(indices[2])), size(stored))
    tile_bc = broadcast_to(stored, S)

    idx0_array = _array_indices(I, broadcast_to(indices[1], S), check_bounds)
    idx1_array = _array_indices(I, broadcast_to(indices[2], S), check_bounds)

    # Get strides and broadcast to tile shape
    stride0_0d = Tile(array.strides[1])
    stride1_0d = Tile(array.strides[2])
    stride0 = broadcast_to(stride0_0d, S)
    stride1 = broadcast_to(stride1_0d, S)

    # Compute linear index = idx0 * stride0 + idx1 * stride1
    linear_idx = idx0_array .* stride0 + idx1_array .* stride1
    ptr_tile = Intrinsics.offset(Tile(array.ptr), linear_idx)

    bounds_mask = check_bounds ? _bounds_mask_2d(idx0_array, idx1_array, array, S) : nothing
    final_mask = _combine_masks(bounds_mask, mask)
    _scatter_store(ptr_tile, tile_bc, latency, final_mask)
end

#=============================================================================
 Factory
=============================================================================#

public arange

"""
    arange(shape; dtype=Int32, start=1, step=1) -> Tile{dtype, shape}
    arange(n; dtype=Int32, start=1, step=1) -> Tile{dtype, Tuple{n}}

Create a 1D tile with values [1, 2, 3, ..., n] (1-indexed).

# Example
```julia
indices = ct.arange(16)              # Int32 [1, 2, ..., 16]
indices = ct.arange(16; dtype=Int64) # Int64 [1, 2, ..., 16]
odd = ct.arange(16; start=1, step=2) # Int32 [1, 3, ..., 31]
```
"""
@inline function arange(shape::NTuple{1, Int}; dtype::Type{T}=Int32,
                        start::Number=1, step::Number=1) where {T}
    result = Intrinsics.iota(shape, T)
    step == 1 || (result = result .* T(step))
    start == 0 || (result = result .+ T(start))
    return result
end
@inline arange(n::Int; kwargs...) = arange((n,); kwargs...)

# Internal: create a tile filled with a constant value.
# Used by Base.fill/zeros/ones overlays (see overlays.jl).
@inline _full(value, ::Type{T}, shape::NTuple{N, Int}) where {N, T} =
    Intrinsics.constant(shape, Tile(T(value)), T)
@inline _full(value::Tile, ::Type, shape::NTuple{N, Int}) where {N} =
    Intrinsics.constant(shape, value, eltype(value))

#=============================================================================
 Shape & DType
=============================================================================#

public broadcast_to

"""
    broadcast_to(tile::Tile{T, S}, shape::NTuple{N, Int}) -> Tile{T, shape}

Explicitly broadcast a tile to a target shape.

# Example
```julia
row = ct.load(arr, (1, 1), (1, 128))  # Shape (1, 128)
expanded = ct.broadcast_to(row, (64, 128))  # Shape (64, 128)
```
"""
@inline broadcast_to(tile::Tile{T}, shape::NTuple{<:Any, Int}) where {T} =
    Intrinsics.broadcast(tile, shape)

"""
    reshape(tile::Tile{T, S}, shape::NTuple{N, Int}) -> Tile{T, shape}

Reshape a tile to a new shape. The total number of elements must remain the same.

# Example
```julia
tile = ct.load(arr, (1, 1), (4, 8))  # Shape (4, 8), 32 elements
reshaped = reshape(tile, (2, 16))  # Shape (2, 16), still 32 elements
```
"""
@inline function Base.reshape(tile::Tile{T}, shape::NTuple{<:Any, Int}) where {T}
    size(tile) === shape && return tile
    Intrinsics.reshape(tile, shape)
end
@inline Base.reshape(tile::Tile{T}, dims::Int...) where {T} = reshape(tile, dims)

"""
    repeat(tile::Tile, counts::Integer...) -> Tile

Repeat a tile along each dimension (outer repetition), matching `Base.repeat`.
`counts[i]` is the number of times to tile the whole tile along dimension `i`;
dimensions beyond `length(counts)` are repeated once, and counts beyond
`ndims(tile)` introduce new trailing dimensions.

`counts` must be compile-time constants, and every resulting dimension
`size(tile, i) * counts[i]` (as well as the new repeat dimensions) must be a
power of two.

# Example
```julia
tile = ct.load(arr, (1, 1), (4, 8))  # Shape (4, 8)
tiled = repeat(tile, 2, 2)           # Shape (8, 16)
```
"""
Base.repeat(tile::Tile, counts::Integer...) = repeat(tile; outer = counts)

"""
    repeat(tile::Tile; inner=nothing, outer=nothing) -> Tile

Keyword form of `repeat`, matching `Base.repeat`. `inner[i]` repeats each element
`inner[i]` times along dimension `i` (inner repetition), while `outer[i]` tiles the
whole tile `outer[i]` times along dimension `i` (outer repetition). When both are
given, the inner repetition is applied first. Each of `inner`/`outer` may be an
`Integer` or a tuple, and must be a compile-time constant.

# Example
```julia
tile = ct.load(arr, (1, 1), (2, 4))     # Shape (2, 4)
repeat(tile; inner=(2, 1), outer=(1, 2)) # Shape (4, 8)
```
"""
function Base.repeat(tile::Tile; inner = nothing, outer = nothing)
    t = inner === nothing ? tile :
        _repeat(tile, :inner, inner isa Integer ? (inner,) : Tuple(inner))
    return outer === nothing ? t :
           _repeat(t, :outer, outer isa Integer ? (outer,) : Tuple(outer))
end

# Implements both inner and outer repetition by reshaping the tile to interleave
# a singleton dimension next to each data dimension, broadcasting that singleton
# up to the repeat count, then collapsing each pair back together. For outer
# repetition the data dimension is the fast (inner) one within each pair; for
# inner repetition the repeat count is. Shapes derive from the tile type and the
# (constant) counts, so const-prop folds them away.
function _repeat(tile::Tile, mode::Symbol, counts::Tuple{Vararg{Integer}})
    sz = size(tile)
    N = ndims(tile)
    M = length(counts)
    P = max(N, M)
    szp = ntuple(i -> i <= N ? sz[i] : 1, P)
    cntp = ntuple(i -> i <= M ? Int(counts[i]) : 1, P)

    # Nothing to repeat and no new dimensions: identity.
    (all(==(1), cntp) && P == N) && return tile

    data_first = mode === :outer
    interleaved = ntuple(2P) do j
        pair, lo = divrem(j - 1, 2)
        (lo == 0) == data_first ? szp[pair + 1] : 1
    end
    target = ntuple(2P) do j
        pair, lo = divrem(j - 1, 2)
        (lo == 0) == data_first ? szp[pair + 1] : cntp[pair + 1]
    end
    final = ntuple(i -> szp[i] * cntp[i], P)

    t = reshape(tile, interleaved)
    t = broadcast_to(t, target)
    return reshape(t, final)
end

"""
    permutedims(tile::Tile{T, S}, perm) -> Tile{T, permuted_shape}

Permute the dimensions of a tile according to the given permutation.
The permutation uses 1-indexed axes (Julia convention).

# Example
```julia
tile = ct.load(arr, (1, 1, 1), (2, 3, 4))  # Shape (2, 3, 4)
permuted = permutedims(tile, (3, 1, 2))    # Shape (4, 2, 3)
```
"""
@inline Base.permutedims(tile::Tile{T}, perm::NTuple{<:Any, Int}) where {T} =
    Intrinsics.permute(tile, map(p -> p - 1, perm))
@inline Base.permutedims(tile::Tile{T}, ::Val{Perm}) where {T, Perm} =
    Intrinsics.permute(tile, map(p -> p - 1, Perm))

"""
    permutedims(tile::Tile{T, Tuple{M, N}}) -> Tile{T, Tuple{N, M}}

Permute a 2D tile, swapping its dimensions. Defaults to permutation `(2, 1)`.

Equivalent to `transpose`.

---

    permutedims(tile::Tile{T, Tuple{N}}) -> Tile{T, Tuple{1, N}}

Reshape a 1D tile into a `1 × N` row tile.

Equivalent to `transpose`.
"""
@generated function Base.permutedims(tile::T) where {T <: Tile}
    n = ndims(T)
    first_dim = n >= 1 ? size(T, 1) : nothing

    if n == 2
        return :(Intrinsics.permute(tile, (1, 0)))
    elseif n == 1
        return :(Intrinsics.reshape(tile, (1, $first_dim)))
    else
        return :(throw(ArgumentError("permutedims(tile) only works for 1D or 2D tiles")))
    end
end

"""
    transpose(tile::Tile{T, Tuple{M, N}}) -> Tile{T, Tuple{N, M}}

Transpose a 2D tile, swapping its dimensions.

---

    transpose(tile::Tile{T, Tuple{N}}) -> Tile{T, Tuple{1, N}}

Reshape a 1D tile into a `1 × N` row tile.

Equivalent to single-arg `permutedims`.
"""
@generated function Base.transpose(tile::T) where {T <: Tile}
    n = ndims(T)
    first_dim = n >= 1 ? size(T, 1) : nothing

    if n == 2
        return :(Intrinsics.permute(tile, (1, 0)))
    elseif n == 1
        return :(Intrinsics.reshape(tile, (1, $first_dim)))
    else
        return :(throw(ArgumentError("transpose(tile) only works for 1D or 2D tiles")))
    end
end

# Width-convert a rank-1 tile to element type `T` (rank-1 in, rank-1 out).
@inline function reinterpret_width(::Type{T}, flat::Tile{S}) where {T, S}
    bs = bitwidth(S)
    bt = bitwidth(T)
    if bs == bt
        return Intrinsics.bitcast(flat, T)                          # same width
    elseif bt == 8
        return Intrinsics.bitcast(Intrinsics.pack(flat), T)         # S → bytes → T8
    elseif bs == 8
        return Intrinsics.unpack(Intrinsics.bitcast(flat, UInt8), T)  # S8 → bytes → T
    else
        return Intrinsics.unpack(Intrinsics.pack(flat), T)          # S → bytes → T
    end
end

# Result shape for `reinterpret(T, x)`: rescale the leading (column-major)
# dimension by the element-width ratio, like `reinterpret(T, ::AbstractArray)`.
@inline function reinterpret_scaled_shape(::Type{T}, ::Type{S}, sz::NTuple{N, Int}) where {T, S, N}
    bs = bitwidth(S)
    bt = bitwidth(T)
    N == 0 && return ()   # 0-D: only equal-width is valid; cross-width caught at emit
    return (fld(sz[1] * bs, bt), Base.tail(sz)...)
end

# Result shape for `reinterpret(reshape, T, x)`: drop the leading dim on widening
# (it must equal the ratio), prepend one on narrowing, like the array version.
@inline function reinterpret_reshape_shape(::Type{T}, ::Type{S}, sz::NTuple{N, Int}) where {T, S, N}
    bs = bitwidth(S)
    bt = bitwidth(T)
    bs == bt && return sz
    N == 0 && return ()   # cross-width on a 0-D tile is invalid; caught at emit
    return bt > bs ? Base.tail(sz) : (div(bs, bt), sz...)
end

@inline function check_reinterpret_eltypes(::Type{T}, ::Type{S}) where {T, S}
    (T === Bool || S === Bool) &&
        throw(ArgumentError("reinterpret does not support Bool tile elements"))
    return
end

"""
    Base.reinterpret(::Type{T}, x::Tile) -> Tile{T}

Reinterpret the *whole tile* `x` as a tile of element type `T`, like
`reinterpret(T, ::AbstractArray)`: the underlying bits are viewed as a contiguous
(column-major) block and the leading dimension is rescaled by the ratio of
element widths. Lowers to `cuda_tile.bitcast` for equal widths and to
`cuda_tile.pack`/`unpack` (via `reshape` to rank-1) when widths differ.

This is how sub-byte formats move through global memory: a `Tile{UInt8,Tuple{N}}`
reinterprets to a `Tile{Float4_E2M1FN,Tuple{2N}}` and back, so FP4 data can be stored
in a `UInt8` array. The total bit-width is preserved, so it must divide evenly.

Note `reinterpret.(T, x)` (with a dot) is the unrelated *element-wise* broadcast,
which keeps the shape and requires `T` to be the same width as `eltype(x)`.
`Bool` is not supported as either element type.

```julia
bytes = ct.load(a, pid, (8,))                 # Tile{UInt8,Tuple{8}}
fp4   = reinterpret(Float4_E2M1FN, bytes)     # Tile{Float4_E2M1FN,Tuple{16}}
vals  = convert(ct.Tile{Float32}, fp4)        # widen for compute
```
"""
@inline function Base.reinterpret(::Type{T}, x::Tile) where {T}
    check_reinterpret_eltypes(T, eltype(x))
    rshape = reinterpret_scaled_shape(T, eltype(x), size(x))
    flat = Intrinsics.reshape(x, (prod(size(x)),))
    return Intrinsics.reshape(reinterpret_width(T, flat), rshape)
end

"""
    Base.reinterpret(reshape, ::Type{T}, x::Tile) -> Tile{T}

The `reshape`-form whole-tile reinterpret, mirroring
`reinterpret(reshape, T, ::AbstractArray)`: instead of rescaling the leading
dimension it *removes* it when widening (the leading dim must equal
`bitwidth(T) ÷ bitwidth(eltype(x))`) and *prepends* one when narrowing.
"""
@inline function Base.reinterpret(::typeof(reshape), ::Type{T}, x::Tile) where {T}
    check_reinterpret_eltypes(T, eltype(x))
    rshape = reinterpret_reshape_shape(T, eltype(x), size(x))
    flat = Intrinsics.reshape(x, (prod(size(x)),))
    return Intrinsics.reshape(reinterpret_width(T, flat), rshape)
end

@inline Base.convert(::Type{Tile{T}}, tile::Tile{T}) where {T} = tile
@inline Base.convert(::Type{Tile{T2}}, tile::Tile{T1, Shape}) where {T1, T2, Shape} =
    length(tile) == 0 ? Tile{T2, Shape}() : map(T2, tile)
@inline Base.convert(::Type{Tile{T}}, x::Number) where {T} = Tile(convert(T, x))

#=============================================================================
 Reduction
=============================================================================#

"""
    map(f, a::Tile{<:Any,S}, rest::Tile{<:Any,S}...) -> Tile

Apply function `f` element-wise across one or more same-shaped tiles.
The function `f` must be a zero-size callable (singleton or capture-free lambda).
All tiles must have the same shape `S` — use broadcasting (`.+` etc.) or explicit
`broadcast_to` for shape-mismatched operands.

Tiles with a restricted float element type only accept the same `f` as
broadcasting does (conversion, `ifelse`, comparisons); anything else, including
a lambda that merely casts, is rejected.

# Examples
```julia
result = map(abs, tile)           # Element-wise absolute value
result = map(x -> x * x, tile)   # Element-wise square
result = map(+, a, b)            # Element-wise addition (same shape required)
```
"""
@inline Base.map(f, a::Tile{<:Any,S}, rest::Tile{<:Any,S}...) where {S} =
    _apply_broadcast(f, a, rest...)

reduction_dims(dim::Integer, ::Tuple) = Int(dim)
function reduction_dims(dims, shape::Tuple)
    isempty(dims) && return ()
    eltype(dims) <: Integer || throw(ArgumentError("reduced dimension(s) must be integers"))
    invalid = min(Int(minimum(dims)), Int(maximum(dims)))
    # Pass invalid dimensions through to Intrinsics.reduce for validation.
    invalid < 1 && return invalid
    reduction_dims(dims, shape, 1)
end
reduction_dims(::Colon, ::Tuple) = Colon()
reduction_dims(::Any, ::Tuple{}, ::Integer) = ()
function reduction_dims(dims, shape::Tuple, dim::Integer)
    rest = reduction_dims(dims, Base.tail(shape), dim + 1)
    dim in dims ? (dim, rest...) : rest
end

# The dimension to use when none is given, which only vectors allow
default_dim(::Tile{<:Any,<:Tuple{Any}}) = 1
default_dim(::Tile) = throw(UndefKeywordError(:dims))

function reduce_tiles(tiles::Tuple, dim::Integer, f, init::Tuple)
    dim > ndims(first(tiles)) && return tiles
    Intrinsics.reduce(tiles, dim - 1, f, init)
end
reduce_tiles(tiles::Tuple, ::Tuple{}, ::Any, ::Tuple) = tiles
reduce_tiles(tiles::Tuple, dims::Tuple, f, init::Tuple) =
    reduce_tiles(Intrinsics.reduce(tiles, first(dims) - 1, f, init),
                 Base.tail(dims), f, init)
function reduce_tiles(tiles::Tuple, ::Colon, f, init::Tuple)
    shape = size(first(tiles))
    reduced = reduce_tiles(tiles, reduction_dims(1:length(shape), shape), f, init)
    map(tile -> Intrinsics.to_scalar(reshape(tile, ())), reduced)
end

function reduce_tile(tile::Tile, dim::Integer, f, init)
    dim > ndims(tile) && return tile
    Intrinsics.reduce((tile,), dim - 1, f, (init,))[1]
end
reduce_tile(tile::Tile, dims, f, init) = reduce_tiles((tile,), dims, f, (init,))[1]

# The type to reduce or scan elements of type `T` in. Tile IR uses one type for the
# elements, the accumulator and the result, so when `op` widens integers, as `+` does
# for `Bool`, the elements are converted beforehand. That requires `op` to also
# return this type for the converted elements. In other cases, `T` is kept, and
# `emit_subprogram!` reports an `op` that returns another type.
reduction_eltype(op, ::Type{T}) where {T} = T
function reduction_eltype(op, ::Type{T}) where {T<:Union{Bool,ScalarInt}}
    R = Base.promote_op(op, T, T)
    R === T && return T
    isconcretetype(R) && R <: Union{Bool,ScalarInt} || return T
    widens = typemin(R) <= typemin(T) && typemax(T) <= typemax(R)
    widens && Base.promote_op(op, R, R) === R ? R : T
end

reduce_init(op, ::Type{T}, init) where {T} = T(init)
reduce_init(op, ::Type{T}, ::Nothing) where {T} = T(neutral_element(op, T))

"""
    mapreduce(f, op, tile::Tile{T,S}; dims=:, [init])
    mapreduce(f, op, tile1, tile2, ...; dims=:, [init])
    mapreduce(identity, op, tile1, tile2, ...; dims=:, init)

Reduce one or more tiles along `dims` using a binary reduction operator.

`dims` must be a compile-time constant and may be an integer, an iterable of
integers, or `:`. Dimensions form a region, so order and repetitions do not
matter and dimensions above `ndims(tile)` are no-ops. Reduced dimensions are
retained with size 1; `:`, the default, reduces all dimensions and returns a
scalar.

The single-tile form reduces a single tile along `dims` with identity element
`init`. It defaults to `GPUArrays.neutral_element` of the operator and the
element type after mapping and any widening (see below), which is known for
operators such as `+`, `*`, `max`, `min`, `&`, `|` and `xor`.

When a map function `f` other than `identity` is provided, it is applied
element-wise via `map` before reduction. With several same-shaped tiles, it takes
an element of each.

With `identity` as the map function, several same-shaped tiles are instead
reduced simultaneously: `op` receives two tuples `(accumulators...)` and
`(elements...)` and must return a tuple of updated accumulators. Each tile
requires a corresponding entry in the `init` tuple, and has one in the tuple of
results.

`op` must return the type of the (mapped) elements. Except when reducing several
tiles simultaneously, it can also return a wider integer type for integer
elements: one of at most 64 bits that can hold every value of the elements' type.
The elements are first converted to that type, for which `op` must return the same
type. Reducing a `Bool` tile with `+` thus counts the true elements as an `Int`.

# Examples
```julia
sums = mapreduce(identity, +, tile; dims=2)
sum_of_squares = mapreduce(x -> x * x, +, tile; dims=2)
total = mapreduce(identity, +, tile)
dot_product = mapreduce(*, +, tile1, tile2)
custom = mapreduce(abs, (x, y) -> x + y, tile; dims=2, init=zero(Float32))

# Simultaneous reduction of two tiles
vals, idxs = mapreduce(identity, reducer, vals_tile, idx_tile;
                       dims=1, init=(typemin(Float32), Int32(0)))
```
"""
@inline function Base.mapreduce(::typeof(identity), f, tile::Tile{T,S};
                                dims=:, init=nothing) where {T<:Number, S}
    R = reduction_eltype(f, T)
    reduce_tile(convert(Tile{R}, tile), reduction_dims(dims, size(tile)), f,
                reduce_init(f, R, init))
end

@inline function Base.mapreduce(f, op, tile::Tile{T,S};
                                dims=:, init=nothing) where {T<:Number, S}
    reduce(op, map(f, tile); dims, init)
end

@inline function Base.mapreduce(f, op, tile1::Tile{<:Any,S}, tile2::Tile{<:Any,S},
                                tiles::Tile{<:Any,S}...; dims=:, init=nothing) where {S}
    reduce(op, map(f, tile1, tile2, tiles...); dims, init)
end

@inline function Base.mapreduce(::typeof(identity), f,
                                tile1::Tile{<:Any,S}, tile2::Tile{<:Any,S},
                                tiles::Tile{<:Any,S}...;
                                dims=:,
                                init::Tuple{Any, Any, Vararg{Any}}) where {S}
    all_tiles = (tile1, tile2, tiles...)
    function _combiner(args...)
        f(_deinterleave_accs(args...), _deinterleave_elems(args...))
    end
    reduce_tiles(all_tiles, reduction_dims(dims, size(tile1)), _combiner, init)
end

"""
    reduce(f, tile::Tile{T,S}; dims=:, [init])

Reduce a tile along the specified dimensions using binary function `f` with
identity element `init`. See [`mapreduce`](@ref) for supported `dims` values and
when `init` can be omitted.

# Example
```julia
sums = reduce(+, tile; dims=2)
total = reduce(+, tile)
```
"""
@inline function Base.reduce(f, tile::Tile{T,S}; dims=:, init=nothing) where {T<:Number, S}
    mapreduce(identity, f, tile; dims, init)
end

for (f, op) in [(:sum, :(+)), (:prod, :(*))]
    @eval @inline Base.$f(tile::Tile{<:Union{Integer,AbstractFloat}}; dims=:, init=nothing) =
        reduce($op, tile; dims, init)
end

@inline _max_ignore_nan(x, y) = Intrinsics.maxf(x, y, false)
@inline _max_propagate_nan(x, y) = Intrinsics.maxf(x, y, true)
@inline _min_ignore_nan(x, y) = Intrinsics.minf(x, y, false)
@inline _min_propagate_nan(x, y) = Intrinsics.minf(x, y, true)

for (f, dim_helper, ignore_op, propagate_op, integer_op) in [
    (:maximum, :_maximum_dim, :_max_ignore_nan, :_max_propagate_nan, :max),
    (:minimum, :_minimum_dim, :_min_ignore_nan, :_min_propagate_nan, :min),
]
    @eval @inline $dim_helper(tile::Tile{T}, dims, ::Val{P}, init) where {T<:AbstractFloat, P} =
        reduce(P ? $propagate_op : $ignore_op, tile; dims,
               init=init === nothing ? neutral_element($integer_op, T) : init)
    @eval @inline $dim_helper(tile::Tile{T}, dims, ::Val, init) where {T<:Integer} =
        reduce($integer_op, tile; dims, init)

    @eval @inline function Base.$f(tile::Tile{T,S}; dims=:, init=nothing,
                                   propagate_nan::Bool=false) where {T<:Number, S}
        propagate = propagate_nan ? Val(true) : Val(false)
        $dim_helper(tile, dims, propagate, init)
    end
end

"""
    any(tile::Tile{Bool,S}; dims=:)

Logical OR reduction over `dims`.
"""
@inline Base.any(tile::Tile{Bool,S}; dims=:) where {S} =
    reduce(|, tile; dims, init=false)

"""
    all(tile::Tile{Bool,S}; dims=:)

Logical AND reduction over `dims`.
"""
@inline Base.all(tile::Tile{Bool,S}; dims=:) where {S} =
    reduce(&, tile; dims, init=true)

"""
    count(tile::Tile{Bool,S}; dims=:)

Count true elements along `dims`. To count the elements that satisfy a
predicate, pass it as the first argument:

# Example
```julia
n_positive = count(x -> x > 0.0f0, tile; dims=1)
```
"""
@inline function Base.count(tile::Tile{Bool,S}; dims=:) where {S}
    sum(convert(Tile{Int32}, tile); dims)
end

# Reductions with a function applied to each element first
for reduction in (:sum, :prod, :maximum, :minimum, :any, :all, :count)
    @eval @inline Base.$reduction(f, tile::Tile{<:Number}; kwargs...) =
        $reduction(map(f, tile); kwargs...)
end

"""
    argmax(tile::Tile{T,S}; dims) -> Tile{Int32, reduced_shape}
    argmax(tile::Tile{T,Tuple{N}}) -> Int32

Return 1-indexed positions of maximum values along `dims`. For a 1-dimensional tile,
`dims` can be omitted to return the position as a scalar.
Ties are broken by smallest index.

# Example
```julia
indices = argmax(tile; dims=2)  # Column indices of max per row
```
"""
struct ArgMaxReducer{T, PropagateNan} end
@inline function (::ArgMaxReducer{T, PropagateNan})(accs, elems) where {T, PropagateNan}
    val_acc, idx_acc = accs
    val_elem, idx_elem = elems
    strict = val_acc > val_elem
    eq = val_acc == val_elem
    if T <: AbstractFloat
        acc_nan = isnan(val_acc)
        elem_nan = isnan(val_elem)
        strict |= PropagateNan ? (acc_nan & !elem_nan) : (!acc_nan & elem_nan)
        eq |= acc_nan & elem_nan
    end
    cond = strict | (eq & (idx_acc < idx_elem))
    (ifelse(cond, val_acc, val_elem), ifelse(cond, idx_acc, idx_elem))
end

@inline function Base.argmax(tile::Tile{T}; dims::Union{Integer,Colon}=:,
                             propagate_nan::Bool=false) where {T<:Number}
    if dims isa Colon
        indices = argmax(tile; dims=default_dim(tile), propagate_nan)
        return Intrinsics.to_scalar(reshape(indices, ()))
    end
    n = size(tile, Int(dims))
    indices = reshape(Intrinsics.iota((n,), Int32),
                      ntuple(i -> i == dims ? n : 1, ndims(tile)))
    indices = broadcast_to(indices, size(tile))

    reducer = propagate_nan ? ArgMaxReducer{T, true}() : ArgMaxReducer{T, false}()
    _, idx = mapreduce(identity, reducer, tile, indices; dims, init=(typemin(T), Int32(0)))
    idx .+ one(Int32)
end

"""
    argmin(tile::Tile{T,S}; dims) -> Tile{Int32, reduced_shape}
    argmin(tile::Tile{T,Tuple{N}}) -> Int32

Return 1-indexed positions of minimum values along `dims`. For a 1-dimensional tile,
`dims` can be omitted to return the position as a scalar.
Ties are broken by smallest index.

# Example
```julia
indices = argmin(tile; dims=2)  # Column indices of min per row
```
"""
struct ArgMinReducer{T, PropagateNan} end
@inline function (::ArgMinReducer{T, PropagateNan})(accs, elems) where {T, PropagateNan}
    val_acc, idx_acc = accs
    val_elem, idx_elem = elems
    strict = val_elem > val_acc
    eq = val_acc == val_elem
    if T <: AbstractFloat
        acc_nan = isnan(val_acc)
        elem_nan = isnan(val_elem)
        strict |= PropagateNan ? (acc_nan & !elem_nan) : (!acc_nan & elem_nan)
        eq |= acc_nan & elem_nan
    end
    cond = strict | (eq & (idx_acc < idx_elem))
    (ifelse(cond, val_acc, val_elem), ifelse(cond, idx_acc, idx_elem))
end

@inline function Base.argmin(tile::Tile{T}; dims::Union{Integer,Colon}=:,
                             propagate_nan::Bool=false) where {T<:Number}
    if dims isa Colon
        indices = argmin(tile; dims=default_dim(tile), propagate_nan)
        return Intrinsics.to_scalar(reshape(indices, ()))
    end
    n = size(tile, Int(dims))
    indices = reshape(Intrinsics.iota((n,), Int32),
                      ntuple(i -> i == dims ? n : 1, ndims(tile)))
    indices = broadcast_to(indices, size(tile))

    reducer = propagate_nan ? ArgMinReducer{T, true}() : ArgMinReducer{T, false}()
    _, idx = mapreduce(identity, reducer, tile, indices; dims, init=(typemax(T), Int32(0)))
    idx .+ one(Int32)
end


check_drop_dims(tile::Tile, dims::Tuple) = check_drop_dims(tile, dims, ())
check_drop_dims(::Tile, ::Tuple{}, ::Tuple) = nothing
function check_drop_dims(tile::Tile, dims::Tuple, seen::Tuple)
    dim = first(dims)
    1 <= dim <= ndims(tile) ||
        throw(ArgumentError("dropped dims must be in range 1:ndims(A)"))
    size(tile, dim) == 1 || throw(ArgumentError("dropped dims must all be size 1"))
    dim in seen && throw(ArgumentError("dropped dims must be unique"))
    check_drop_dims(tile, Base.tail(dims), (seen..., dim))
end

drop_shape(shape::Tuple, dims::Tuple) = drop_shape(shape, dims, 1)
drop_shape(::Tuple{}, ::Tuple, ::Integer) = ()
function drop_shape(shape::Tuple, dims::Tuple, dim::Integer)
    rest = drop_shape(Base.tail(shape), dims, dim + 1)
    dim in dims ? rest : (first(shape), rest...)
end

"""
    dropdims(tile::Tile{T,S}; dims) -> Tile{T, squeezed_shape}

Remove the singleton dimensions in `dims` from a tile.

# Example
```julia
sums = sum(tile; dims=(1, 2))
scalar_tile = dropdims(sums; dims=(1, 2))
```
"""
function Base.dropdims(tile::Tile; dims::Union{Integer,Dims})
    region = dims isa Integer ? (Int(dims),) : dims
    check_drop_dims(tile, region)
    reshape(tile, drop_shape(size(tile), region))
end

#=============================================================================
 Scan (Prefix Sum) Operations
=============================================================================#

"""
    accumulate(f, tile::Tile{T,S}; dims::Integer, [init], rev::Bool=false) -> Tile

Scan (prefix sum) along the specified dimension using binary function `f` with
identity element `init`. The `dims` axis is 1-indexed, and is optional for
1-dimensional tiles. As with reductions, a dimension above `ndims(tile)` is a
no-op. `dims`, `init` and `rev` must be compile-time constants.

`f` can be any associative function. `init` defaults to `GPUArrays.neutral_element`
of `f` and the element type of the result, which is known for operators such as
`+`, `*`, `max`, `min`, `&`, `|` and `xor`. Unlike in Base, it cannot be an
arbitrary starting value.

The result has the shape and element type of `tile`, unless `f` widens integers:
as in [`mapreduce`](@ref), `+` over a `Bool` tile returns an `Int` tile.
"""
@inline function Base.accumulate(f, tile::Tile{T,S};
                                 dims::Union{Nothing,Integer}=nothing,
                                 init=nothing, rev::Bool=false) where {T<:Number, S}
    R = reduction_eltype(f, T)
    widened = convert(Tile{R}, tile)
    dim = dims === nothing ? default_dim(tile) : Int(dims)
    dim > ndims(tile) && return widened
    Intrinsics.scan((widened,), dim - 1, f, (reduce_init(f, R, init),), rev)[1]
end

for (f, op) in [(:cumsum, :(+)), (:cumprod, :(*))]
    @eval @inline Base.$f(tile::Tile{<:Union{Integer,AbstractFloat}};
                          dims::Union{Nothing,Integer}=nothing, rev::Bool=false) =
        accumulate($op, tile; dims, rev)
end

#=============================================================================
 Matrix multiplication
=============================================================================#

"""
    muladd(a::Tile, b::Tile, acc::Tile; fast_acc::Bool=false) -> Tile

Matrix multiply-accumulate `a * b + acc` over tiles, lowering to
`cuda_tile.mmaf` (float) or `cuda_tile.mmai` (`i8 × i8 → i32`).

`a`/`b` are 2-D matrices `(M, K)` × `(K, N)` → `(M, N)`; a 1-D operand is
promoted (vec-mat / mat-vec) and any trailing dimensions (≥3-D) are treated as
broadcast batch dims, lifting `Base.muladd`'s shape rules to tiles. `acc`
carries the result dtype, which must be one tileiras allows for the input dtype
(f16/f32 for f16 and f8; f32 for bf16/tf32; f64 for f64; i32 for i8).

`fast_acc` enables fast accumulation (lower accumulator precision for
throughput); it is valid only for FP8 inputs and requires Tile IR v13.3+.

The rounding mode and flush-to-zero setting of an enclosing [`@fpmode`](@ref)
do not apply to the matrix multiplication.
"""
function Base.muladd(a::Tile{T1, SA}, b::Tile{T2, SB}, acc::Tile{T3, SC};
                             fast_acc::Bool=false) where {T1, T2, T3, SA, SB, SC}
    # SA, SB, SC type parameters avoid ambiguity with the scalar `muladd`
    # methods during codegen.
    _muladd(a, b, acc, Val(ndims(a)), Val(ndims(b)), fast_acc)
end

# 2D × 2D: MmaFOp with swapped operands for row-major Tile IR
# Julia (M,K)*(K,N) → TileIR (K,M)*(N,K) → mmaf(b,a,acc) → TileIR (N,M) → Julia (M,N)
function _muladd(a::Tile, b::Tile, acc::Tile, ::Val{2}, ::Val{2}, fast_acc::Bool)
    Intrinsics.mma(b, a, acc, fast_acc)
end

# Vec-mat (1D × 2D): reshape (M,) → (M, 1), MmaFOp, acc is already (M, N)
function _muladd(a::Tile, b::Tile, acc::Tile, ::Val{1}, ::Val{2}, fast_acc::Bool)
    a2d = reshape(a, (size(a, 1), 1))
    _muladd(a2d, b, acc, Val(2), Val(2), fast_acc)
end

# Mat-vec (2D × 1D): reshape b (K,) → (K, 1), acc (M,) → (M, 1), MmaFOp, squeeze back
function _muladd(a::Tile, b::Tile, acc::Tile, ::Val{2}, ::Val{1}, fast_acc::Bool)
    M, K = size(a, 1), size(b, 1)
    b2d = reshape(b, (K, 1))
    acc2d = reshape(acc, (M, 1))
    result = _muladd(a, b2d, acc2d, Val(2), Val(2), fast_acc)
    reshape(result, (M,))
end

# Vec-vec (1D × 1D): not supported
function _muladd(::Tile, ::Tile, ::Tile, ::Val{1}, ::Val{1}, ::Bool)
    throw(ArgumentError("Vector-vector multiply-accumulate is not supported."))
end

# Batched mat-vec / vec-mat (≥3D × 1D or 1D × ≥3D): not supported, unsqueeze manually
function _muladd(::Tile, ::Tile, ::Tile, ::Val{1}, ::Val{NB}, ::Bool) where {NB}
    NB >= 3 || throw(ArgumentError("unreachable"))
    throw(ArgumentError("Batched vec-mat is not supported. Reshape the 1D operand to 2D first."))
end
function _muladd(::Tile, ::Tile, ::Tile, ::Val{NA}, ::Val{1}, ::Bool) where {NA}
    NA >= 3 || throw(ArgumentError("unreachable"))
    throw(ArgumentError("Batched mat-vec is not supported. Reshape the 1D operand to 2D first."))
end

# Batched matmul (≥3D × ≥3D): trailing batch dims with broadcast
# Julia convention: first two dims are matrix (M,K)/(K,N), trailing dims are batch.
# With row-major Tile IR shapes, Julia (M,K,B) → TileIR (B,K,M), so:
#   1. Broadcast batch dims to a common shape
#   2. Flatten batch dims into one via reshape (no permute needed!)
#   3. MmaFOp with swapped operands: mmaf(b, a, acc)
#   4. Unflatten batch dims via reshape
function _muladd(a::Tile{T1, SA}, b::Tile{T2, SB}, acc::Tile{T3, SC},
                 ::Val{NA}, ::Val{NB}, fast_acc::Bool) where {T1, T2, T3, SA, SB, SC, NA, NB}
    sa = size(a)
    sb = size(b)

    # Matrix dims are first two; batch dims are trailing
    M = sa[1]; K = sa[2]; N = sb[2]
    a_batch = sa[3:end]
    b_batch = sb[3:end]

    # Broadcast batch dims (pad shorter with trailing 1s, then broadcast)
    n_batch = max(length(a_batch), length(b_batch))
    a_batch_padded = (a_batch..., ntuple(Returns(1), n_batch - length(a_batch))...)
    b_batch_padded = (b_batch..., ntuple(Returns(1), n_batch - length(b_batch))...)
    batch_shape = max.(a_batch_padded, b_batch_padded)
    B_flat = prod(batch_shape)

    # Reshape + broadcast to align batch dims (still trailing)
    a_bc = broadcast_to(reshape(a, (M, K, a_batch_padded...)), (M, K, batch_shape...))
    b_bc = broadcast_to(reshape(b, (K, N, b_batch_padded...)), (K, N, batch_shape...))
    acc_bc = broadcast_to(acc, (M, N, batch_shape...))
    # Flatten batch dims to one — no permute needed since row-major Tile IR
    # already has batch as the leading (slowest) dimension
    a_3d = reshape(a_bc, (M, K, B_flat))
    b_3d = reshape(b_bc, (K, N, B_flat))
    acc_3d = reshape(acc_bc, (M, N, B_flat))
    # MmaFOp with swapped operands for row-major convention
    result_3d = Intrinsics.mma(b_3d, a_3d, acc_3d, fast_acc)
    # Unflatten batch dims
    reshape(result_3d, (M, N, batch_shape...))
end

#=============================================================================
 Block-scaled matrix multiply-accumulate
=============================================================================#

public muladd_scaled

"""
    muladd_scaled(a, a_scale, b, b_scale, acc) -> Tile

Block-scaled matrix multiply-accumulate `(a ⊙ a_scale) * (b ⊙ b_scale) + acc`,
lowering to `cuda_tile.mmaf_scaled` (Tile IR v13.3+, Blackwell). Each scale
element multiplies a contiguous block of `B = K ÷ K_s` elements along the K
dimension of its operand, so `a_scale`/`b_scale` match `a`/`b` in every
dimension except K, where they have `K_s ≤ K` entries.

`a`/`b` are low-precision floats (`f8e4m3fn`, `f8e5m2`, or `f4e2m1fn`),
`a_scale`/`b_scale` are `f8e8m0fnu`, `f8e4m3fn`, or `f8e5m3fnu`, and `acc` is
`f32`. Shapes follow [`muladd`](@ref): 2-D `(M, K)` × `(K, N)`, mat-vec, and
trailing batch dims; vec-mat is unsupported (it would collapse K, leaving
nothing to scale).
"""
function muladd_scaled(a::Tile{Ta, SA}, a_scale::Tile, b::Tile{Tb, SB}, b_scale::Tile,
                               acc::Tile) where {Ta, Tb, SA, SB}
    _muladd_scaled(a, a_scale, b, b_scale, acc, Val(ndims(a)), Val(ndims(b)))
end

# 2D × 2D: swap operands (and their scales) for row-major Tile IR, exactly as
# `_muladd` swaps for `mma`.
function _muladd_scaled(a::Tile, a_scale::Tile, b::Tile, b_scale::Tile, acc::Tile,
                                ::Val{2}, ::Val{2})
    Intrinsics.mma_scaled(b, b_scale, a, a_scale, acc)
end

# Mat-vec (2D × 1D): the K-vector `b` (and its scale) gain a trailing N=1 dim;
# `acc` becomes (M, 1); then squeeze back to (M,). K — the scaled dimension —
# is preserved, so block scaling is well-defined.
function _muladd_scaled(a::Tile, a_scale::Tile, b::Tile, b_scale::Tile, acc::Tile,
                                ::Val{2}, ::Val{1})
    M, K, Ks = size(a, 1), size(b, 1), size(b_scale, 1)
    b2d = reshape(b, (K, 1))
    b_scale2d = reshape(b_scale, (Ks, 1))
    acc2d = reshape(acc, (M, 1))
    result = _muladd_scaled(a, a_scale, b2d, b_scale2d, acc2d, Val(2), Val(2))
    reshape(result, (M,))
end

# Vec-mat (1D × 2D): promoting `a` to (M, 1) collapses K to 1, leaving no K
# dimension to block-scale. Unsupported — reshape to 2D and supply a matching
# K_s scale instead.
function _muladd_scaled(::Tile, ::Tile, ::Tile, ::Tile, ::Tile, ::Val{1}, ::Val{2})
    throw(ArgumentError("Scaled vec-mat is not supported (the K dimension collapses to 1, which cannot be block-scaled)."))
end

# Vec-vec (1D × 1D): not supported.
function _muladd_scaled(::Tile, ::Tile, ::Tile, ::Tile, ::Tile, ::Val{1}, ::Val{1})
    throw(ArgumentError("Scaled vector-vector multiply-accumulate is not supported."))
end

# Batched mat-vec / vec-mat (≥3D × 1D or 1D × ≥3D): not supported.
function _muladd_scaled(::Tile, ::Tile, ::Tile, ::Tile, ::Tile, ::Val{1}, ::Val{NB}) where {NB}
    throw(ArgumentError("Batched scaled vec-mat is not supported."))
end
function _muladd_scaled(::Tile, ::Tile, ::Tile, ::Tile, ::Tile, ::Val{NA}, ::Val{1}) where {NA}
    throw(ArgumentError("Batched scaled mat-vec is not supported."))
end

# Batched (≥3D × ≥3D): trailing batch dims with broadcast, mirroring `_muladd`.
# Scales carry the same batch dims as their operands; a_scale's batch must match
# a's batch (likewise b_scale/b), then both broadcast to the common batch shape.
function _muladd_scaled(a::Tile{Ta, SA}, a_scale::Tile{Tas, SAS},
                        b::Tile{Tb, SB}, b_scale::Tile{Tbs, SBS},
                        acc::Tile{Tc, SC},
                        ::Val{NA}, ::Val{NB}) where {Ta, Tas, Tb, Tbs, Tc,
                                                     SA, SAS, SB, SBS, SC, NA, NB}
    sa = size(a);  sas = size(a_scale)
    sb = size(b);  sbs = size(b_scale)

    # Matrix dims are first two; batch dims are trailing.
    M = sa[1]; K = sa[2]; N = sb[2]
    Ksa = sas[2]   # a_scale K_s (a_scale is (M, K_s, batch...))
    Ksb = sbs[1]   # b_scale K_s (b_scale is (K_s, N, batch...))
    a_batch  = sa[3:end];  b_batch  = sb[3:end]
    as_batch = sas[3:end]; bs_batch = sbs[3:end]

    # Broadcast batch dims (pad shorter with trailing 1s, then broadcast).
    n_batch = max(length(a_batch), length(b_batch))
    a_batch_padded  = (a_batch...,  ntuple(Returns(1), n_batch - length(a_batch))...)
    b_batch_padded  = (b_batch...,  ntuple(Returns(1), n_batch - length(b_batch))...)
    as_batch_padded = (as_batch..., ntuple(Returns(1), n_batch - length(as_batch))...)
    bs_batch_padded = (bs_batch..., ntuple(Returns(1), n_batch - length(bs_batch))...)
    batch_shape = max.(a_batch_padded, b_batch_padded)
    B_flat = prod(batch_shape)

    # Reshape + broadcast to align batch dims (still trailing).
    a_bc  = broadcast_to(reshape(a,       (M, K, a_batch_padded...)),  (M, K, batch_shape...))
    b_bc  = broadcast_to(reshape(b,       (K, N, b_batch_padded...)),  (K, N, batch_shape...))
    as_bc = broadcast_to(reshape(a_scale, (M, Ksa, as_batch_padded...)), (M, Ksa, batch_shape...))
    bs_bc = broadcast_to(reshape(b_scale, (Ksb, N, bs_batch_padded...)), (Ksb, N, batch_shape...))
    acc_bc = broadcast_to(acc, (M, N, batch_shape...))
    # Flatten batch dims to one — no permute needed since row-major Tile IR
    # already has batch as the leading (slowest) dimension.
    a_3d  = reshape(a_bc, (M, K, B_flat))
    b_3d  = reshape(b_bc,  (K, N, B_flat))
    as_3d = reshape(as_bc, (M, Ksa, B_flat))
    bs_3d = reshape(bs_bc, (Ksb, N, B_flat))
    acc_3d = reshape(acc_bc, (M, N, B_flat))
    # mmaf_scaled with swapped operands for row-major convention.
    result_3d = Intrinsics.mma_scaled(b_3d, bs_3d, a_3d, as_3d, acc_3d)
    # Unflatten batch dims.
    reshape(result_3d, (M, N, batch_shape...))
end

# Matrix multiplication: A * B = muladd(A, B, zeros)
# Note: SA, SB type parameters required to avoid ambiguity with scalar*tile methods during codegen
#
# Result dtype semantics: the accumulator runs in tileiras' preferred acc
# dtype for `T1` (e.g. Float32 for BFloat16 inputs) and the result is then
# downcast to `T1`. Mirrors cuTile Python's mma → astype(input_dtype) →
# reshape flow, so `bf16 * bf16` returns a `Tile{BFloat16}` rather than
# accidentally widening to `Float32`.
@inline function Base.:(*)(a::Tile{T1, SA}, b::Tile{T2, SB}) where {T1, T2, SA, SB}
    _matmul(a, b, Val(ndims(a)), Val(ndims(b)))
end

@inline _matmul_acc_dtype(::Type{T}) where {T} = first_allowed_acc_dtype(T)
@inline _matmul_acc_dtype(::Type{T}) where {T <: Integer} = T
@inline _matmul_finalize(result::Tile{Tacc}, ::Type{Tin}) where {Tacc, Tin} =
    Tacc === Tin ? result : convert(Tile{Tin}, result)

# 2D × 2D → (M, N)
@inline function _matmul(a::Tile{T1}, b::Tile, ::Val{2}, ::Val{2}) where {T1}
    Tacc = _matmul_acc_dtype(T1)
    acc = zeros(Tacc, (size(a, 1), size(b, 2)))
    _matmul_finalize(muladd(a, b, acc), T1)
end

# Vec-mat (1D × 2D) → (M, N)
@inline function _matmul(a::Tile{T1}, b::Tile, ::Val{1}, ::Val{2}) where {T1}
    Tacc = _matmul_acc_dtype(T1)
    acc = zeros(Tacc, (size(a, 1), size(b, 2)))
    _matmul_finalize(muladd(a, b, acc), T1)
end

# Mat-vec (2D × 1D) → (M,)
@inline function _matmul(a::Tile{T1}, b::Tile, ::Val{2}, ::Val{1}) where {T1}
    Tacc = _matmul_acc_dtype(T1)
    acc = zeros(Tacc, (size(a, 1),))
    _matmul_finalize(muladd(a, b, acc), T1)
end

# Vec-vec (1D × 1D): not supported
@generated function _matmul(::Tile, ::Tile, ::Val{1}, ::Val{1})
    return :(throw(ArgumentError("Vector-vector multiplication is not supported. Use dot(a, b) for inner products, or reshape explicitly.")))
end

# Batched (≥3D × ≥3D) → (M, N, batch...)
@generated function _matmul(a::Tile{T1, SA}, b::Tile{T2, SB},
                            ::Val{NA}, ::Val{NB}) where {T1, T2, SA, SB, NA, NB}
    sa = Tuple(SA.parameters)
    sb = Tuple(SB.parameters)
    a_batch = sa[3:end]
    b_batch = sb[3:end]
    n_batch = max(length(a_batch), length(b_batch))
    a_batch_padded = (a_batch..., ntuple(_ -> 1, n_batch - length(a_batch))...)
    b_batch_padded = (b_batch..., ntuple(_ -> 1, n_batch - length(b_batch))...)
    batch_shape = map(max, a_batch_padded, b_batch_padded)
    M = sa[1]; N = sb[2]
    out_shape = (M, N, batch_shape...)
    quote
        Tacc = _matmul_acc_dtype(T1)
        acc = zeros(Tacc, $out_shape)
        _matmul_finalize(muladd(a, b, acc), T1)
    end
end

# Batched × 1D: not supported — unsqueeze the 1D operand manually
@generated function _matmul(::Tile, ::Tile, ::Val{NA}, ::Val{1}) where {NA}
    NA >= 3 || return :(throw(ArgumentError("unreachable")))
    return :(throw(ArgumentError("Batched mat-vec is not supported. Reshape the 1D operand to 2D first.")))
end
@generated function _matmul(::Tile, ::Tile, ::Val{1}, ::Val{NB}) where {NB}
    NB >= 3 || return :(throw(ArgumentError("unreachable")))
    return :(throw(ArgumentError("Batched vec-mat is not supported. Reshape the 1D operand to 2D first.")))
end

#=============================================================================
 Selection
=============================================================================#

public extract, insert

"""
    extract(tile::Tile{T, S}, index::NTuple{N, Integer}, shape::NTuple{N, Int}) -> Tile{T, shape}

Extract a sub-tile from a tile at the given slice indices.

**IMPORTANT:** The `index` parameter specifies SLICE INDICES, not element offsets!

For each dimension, the source tile is divided into `S[i] ÷ shape[i]` non-overlapping slices.
The `index[i]` selects which slice to extract (1-indexed).

The `index` may be known only at run time, while `shape` must be a compile-time constant.
A constant index that is out of bounds is a compilation error; for a run-time index, the
behavior is undefined.

# Example: Extracting quadrants from an 8×8 tile
```julia
tile = ct.load(arr, (1, 1), (8, 8))
# 8÷4 = 2 slices per dimension, so valid indices are {1, 2} × {1, 2}
tl = ct.extract(tile, (1, 1), (4, 4))  # Top-left (rows 1-4, cols 1-4)
bl = ct.extract(tile, (2, 1), (4, 4))  # Bottom-left (rows 5-8, cols 1-4)
tr = ct.extract(tile, (1, 2), (4, 4))  # Top-right (rows 1-4, cols 5-8)
br = ct.extract(tile, (2, 2), (4, 4))  # Bottom-right (rows 5-8, cols 5-8)
```
"""
@inline extract(tile::Tile, index::Tuple{Vararg{Integer}}, shape::NTuple{<:Any, Int}) =
    Intrinsics.extract(tile, _slice_indices(index), shape)
@inline extract(tile::Tile, ::Val{Index}, ::Val{Shape}) where {Index, Shape} =
    Intrinsics.extract(tile, _slice_indices(Index), Shape)

# Convert 1-based slice indices to the 0-based `Int32` of Tile IR. An index that
# does not fit stays out of bounds, for codegen to reject if it is a constant.
@inline _slice_indices(index::Tuple) = map(i -> _array_index(Int32, i), index)

"""
    insert(tile::Tile, index, value::Tile) -> Tile

Return a copy of `tile` with the non-overlapping subtile at the 1-indexed
slice `index` replaced by `value`. This is the inverse of [`extract`](@ref),
treats `index` the same way, and requires Tile IR v13.4 or newer.
"""
@inline insert(tile::Tile, index::Tuple{Vararg{Integer}}, value::Tile) =
    Intrinsics.insert(tile, _slice_indices(index), value)
@inline insert(tile::Tile, ::Val{Index}, value::Tile) where {Index} =
    Intrinsics.insert(tile, _slice_indices(Index), value)
@inline insert(tile::Tile{T}, index::Tuple{Vararg{Integer}}, value::Number) where {T} =
    insert(tile, index, Tile(T(value)))

#=============================================================================
 Assume
=============================================================================#

public assume_divisible_by

"""
    assume_divisible_by(x::Integer, divisor::Integer) -> typeof(x)

Declare that `x` is divisible by `divisor`, a compiler hint that propagates
through arithmetic and can e.g. prove alignment for derived indices and
pointer offsets, enabling wider memory operations.

The caller is responsible for the correctness of the claim; behavior is
undefined if `x` is not actually divisible by `divisor` at runtime.

`divisor` must be a positive integer constant.

# Examples
```julia
n = ct.assume_divisible_by(n, 128)
ptr_offset = base + n  # compiler knows this is 128-divisible
```
"""
@inline assume_divisible_by(x::Integer, divisor::Integer) =
    Intrinsics.assume(x, DivBy(Int(divisor)))

#=============================================================================
 Grid dependency control
=============================================================================#

public grid_dependency_control_launch_dependents, grid_dependency_control_wait

"""
    grid_dependency_control_launch_dependents()

Allow dependent kernels later in the same stream to start executing. At least
one thread in every block must call this function; blocks that exit without
calling it trigger completion implicitly.

This does not make the current kernel's writes visible to a dependent kernel.
The dependent kernel must call [`grid_dependency_control_wait`](@ref) before
accessing them.

Requires Tile IR 13.4 or newer.
"""
@inline grid_dependency_control_launch_dependents() =
    Intrinsics.gdc_launch_dependents_tko()

"""
    grid_dependency_control_wait()

Wait for prerequisite kernels to complete and make their global-memory writes
visible to the current kernel. All accesses to their results must occur after
this call.

Requires Tile IR 13.4 or newer.
"""
@inline grid_dependency_control_wait() = Intrinsics.gdc_wait_tko()

#=============================================================================
 Assert
=============================================================================#

public @assert

"""
    @assert cond [message]

Assert that `cond` is true, aborting the kernel with `message` on failure.
If no message is given, the stringified condition is used.

Works like `Base.@assert` but compiles to a Tile IR assert op.
Failed assertions are **fatal** — they crash the kernel and corrupt the
CUDA context (not a catchable exception).

# Examples
```julia
ct.@assert bid > Int32(0)
ct.@assert bid > Int32(0) "bid must be positive"
```
"""
macro assert(cond)
    msg = string(cond)
    :($(Intrinsics.assert)($(esc(cond)), $msg))
end
macro assert(cond, msg)
    :($(Intrinsics.assert)($(esc(cond)), $(esc(msg))))
end

#=============================================================================
 @compiler_options macro
=============================================================================#

const _COMPILER_OPTION_NAMES = Set([:num_ctas, :occupancy, :opt_level, :num_worker_warps])

"""
    @compiler_options key=val...

Specify per-architecture optimization hints inside a kernel function body.
Hints are embedded as `:meta` nodes and resolved at compile time based on
the target `sm_arch`.

Supported options: `num_ctas`, `occupancy`, `opt_level`, `num_worker_warps`.

Values can be plain scalars or `ByTarget(...)` for per-architecture dispatch.

# Examples
```julia
function my_kernel(A, B)
    ct.@compiler_options num_ctas=2
    ...
end

function my_kernel(A, B)
    ct.@compiler_options num_ctas=ByTarget(v"10.0" => 2, v"12.0" => 4) occupancy=8
    ...
end
```
"""
macro compiler_options(args...)
    isempty(args) && error("@compiler_options requires at least one key=val pair")

    # Validate and collect hints
    hints = Pair{Symbol, Any}[]
    for h in args
        h isa Expr && h.head === :(=) || error("@compiler_options: expected key=val, got $h")
        key = h.args[1]::Symbol
        key in _COMPILER_OPTION_NAMES || error("@compiler_options: unknown option '$key'; expected one of $(_COMPILER_OPTION_NAMES)")
        push!(hints, key => h.args[2])
    end

    # Evaluate hint values at macro expansion time and embed directly in :meta nodes.
    # Core.eval is needed because :meta nodes are not processed by lowering — they
    # pass through as-is, so their arguments must be concrete values in the AST.
    metas = Expr[]
    for (key, val) in hints
        evaluated = Core.eval(__module__, val)
        # Validate concrete values (including inside ByTarget)
        if evaluated isa ByTarget
            for v in values(evaluated.targets)
                validate_hint(key, v)
            end
            evaluated.default !== nothing && validate_hint(key, something(evaluated.default))
        else
            validate_hint(key, evaluated)
        end
        push!(metas, Expr(:meta, :cuTile, key, evaluated))
    end

    return Expr(:block, metas...)
end


#=============================================================================
 @fpmode macro
=============================================================================#

"""
    @fpmode [rounding_mode=Rounding.X] [flush_to_zero=bool] begin ... end

Set the floating-point mode for all FP operations in the block, including those
inside inlined function calls. Nested `@fpmode` blocks inherit unspecified
fields from the outer scope. The settings must be compile-time constants, such
as literals or `Constant` kernel arguments.

The mode is advisory: it is passed only to operations that take a rounding mode
or flush-to-zero setting, and the others ignore it without error. Element-wise
`+`, binary `-`, `*`, `/`, `fma` and `sqrt` take both settings, `tanh` the
rounding mode (Tile IR v13.2+), `exp` only `Rounding.Approx` (`Float32`, Tile
IR v13.3+), and `exp2`, `rsqrt`, `max` and `min` flush-to-zero. Which values
are accepted depends on the operation and the element type; for example,
flush-to-zero generally requires `Float32`, and only a few `Float32` operations
such as `/` accept `Rounding.Approx` or `Rounding.Full` (full-range approximate
division, within 2 ulp without `Approx`'s `|b| > 2^126` underflow). Reductions
and scans (`sum`, `maximum`, `accumulate`, `reduce`, ...) apply the mode to
their combiner.

Matrix multiplication (`muladd` and `*` on matrix tiles) takes neither setting,
as Tile IR's `mmaf` has none. Where a matrix product needs a directed rounding
mode, it has to be written with element-wise operations, e.g. as a sum of outer
products, which forgoes the tensor cores.

Leaving the block early, with a `return` from an inlined function or a `break`
out of a loop, can apply the wrong mode to the code that follows.

# Examples
```julia
ct.@fpmode rounding_mode=ct.Rounding.Approx flush_to_zero=true begin
    acc = acc ./ l_i   # uses Approx rounding + FTZ
    p = exp2.(qk)      # uses FTZ
end

# Nesting: inner inherits FTZ from outer
ct.@fpmode rounding_mode=ct.Rounding.Zero flush_to_zero=true begin
    x = a + b                                        # Zero + FTZ
    ct.@fpmode rounding_mode=ct.Rounding.NearestEven begin
        y = c + d                                    # NearestEven + FTZ (inherited)
    end
end
```
"""
macro fpmode(args...)
    length(args) < 1 && error("@fpmode requires at least a block argument")

    block = args[end]
    block isa Expr && block.head === :block || error("@fpmode: last argument must be a begin...end block")

    rounding_mode = nothing
    flush_to_zero = nothing

    for arg in args[1:end-1]
        arg isa Expr && arg.head === :(=) || error("@fpmode: expected key=val, got $arg")
        key = arg.args[1]
        if key === :flush_to_zero
            flush_to_zero = arg.args[2]
        elseif key === :rounding_mode
            rounding_mode = arg.args[2]
        else
            error("@fpmode: unknown option '$key'; expected rounding_mode or flush_to_zero")
        end
    end

    rm_expr = rounding_mode === nothing ? :nothing : esc(rounding_mode)
    ftz_expr = flush_to_zero === nothing ? :nothing : esc(flush_to_zero)

    quote
        $(Intrinsics.fpmode_begin)($rm_expr, $ftz_expr)
        local __fpmode_result__ = $(esc(block))
        $(Intrinsics.fpmode_end)()
        __fpmode_result__
    end
end
