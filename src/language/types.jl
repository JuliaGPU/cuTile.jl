public AbstractTileArray, TileArray, ArraySpec, Tile, Constant, TFloat32, similar_type,
       indextype,
       bitwidth,
       ScalarInt, ScalarFloat, IntTile, FloatTile, TileOrInt, TileOrFloat,
       TileOrScalar

"""
    AbstractTileArray{T, N}

Supertype for N-dimensional kernel array arguments with element type `T`.
"""
abstract type AbstractTileArray{T, N} end

Base.eltype(::Type{<:AbstractTileArray{T}}) where T = T
Base.ndims(::Type{<:AbstractTileArray{<:Any,N}}) where N = N
Base.eltype(arr::AbstractTileArray) = eltype(typeof(arr))
Base.ndims(arr::AbstractTileArray) = ndims(typeof(arr))

"""Memory ordering for loads, stores, and atomic operations."""
@enumx MemoryOrder begin
    Weak = 0
    Relaxed = 1
    Acquire = 2
    Release = 3
    AcqRel = 4
end

"""Scope of threads participating in an ordered memory operation."""
@enumx MemScope begin
    Block = 0
    Device = 1
    System = 2
end


"""
    ArraySpec{N}

Specialization hints for N-dimensional array arguments. Encoded as a type
parameter to enable kernel specialization based on array properties.

# Fields
- `alignment::Int`: Base pointer alignment in bytes (0 = unknown)
- `contiguous::Bool`: Whether stride[1] == 1 (contiguous in first dimension)
- `stride_div_by::NTuple{N,Int}`: Per-dimension stride divisibility (0 = unknown)
- `shape_div_by::NTuple{N,Int}`: Per-dimension shape divisibility (0 = unknown)
- `singleton::NTuple{N,Bool}`: Axes whose size and stride are both one
- `may_alias_internally::Bool`: Whether two distinct in-bounds indices may
  refer to the same memory location (e.g. a zero or repeated stride).
  `false` asserts the layout is internally non-overlapping, which enables
  optimizations such as loop-parallel stores; `compute_array_spec` derives
  it exactly from the runtime sizes/strides.

Common alignment values:
- 0: Unknown/unaligned
- 16: 16-byte aligned (enables basic vectorization)
- 128: 128-byte aligned (optimal for TMA on Blackwell)

Divisibility values enable optimizations:
- `stride_div_by[i] = 4` means `stride[i]` is divisible by 4 (enables vectorized access)
- `shape_div_by[i] = 16` means `shape[i]` is divisible by 16 (no tile boundary handling needed)
"""
struct ArraySpec{N, Alignment, Contiguous, StrideDivBy, ShapeDivBy, MayAliasInternally,
                 Singleton}
    # Validate invariants once per concrete spec type (this struct is a
    # singleton, so the inner constructor runs on every instantiation but
    # the result is then cached as a type parameter). Catches synthetic
    # specs that combine `contiguous=true` with a contradictory divisor on
    # the first stride. Singleton axes are exempt because their stride has no
    # address contribution.
    function ArraySpec{N, Alignment, Contiguous, StrideDivBy, ShapeDivBy,
                       MayAliasInternally, Singleton}() where
            {N, Alignment, Contiguous, StrideDivBy, ShapeDivBy, MayAliasInternally,
             Singleton}
        Singleton isa NTuple{N, Bool} || throw(ArgumentError(
            "ArraySpec: singleton must be an NTuple{$N, Bool}; got $Singleton"))
        if Contiguous && N >= 1 && !Singleton[1]
            sdb1 = StrideDivBy[1]
            (sdb1 == 0 || sdb1 == 1) || throw(ArgumentError(
                "ArraySpec: contiguous=true requires stride_div_by[1] ∈ {0, 1} " *
                "(stride[1]=1, and 1 % d == 0 only for d ∈ {0, 1}); got $sdb1"))
        end
        MayAliasInternally isa Bool || throw(ArgumentError(
            "ArraySpec: MayAliasInternally must be a Bool; got $MayAliasInternally"))
        new{N, Alignment, Contiguous, StrideDivBy, ShapeDivBy, MayAliasInternally,
            Singleton}()
    end
end

# Constructors
function ArraySpec{N}(alignment::Int, contiguous::Bool,
                      stride_div_by::NTuple{N,Int}, shape_div_by::NTuple{N,Int},
                      may_alias_internally::Bool=false,
                      singleton::NTuple{N,Bool}=ntuple(_ -> false, N)) where N
    ArraySpec{N, alignment, contiguous, stride_div_by, shape_div_by,
              may_alias_internally, singleton}()
end

function ArraySpec(alignment::Int, contiguous::Bool)
    # 0-dimensional fallback (scalar pointers)
    ArraySpec{0, alignment, contiguous, (), (), false, ()}()
end

function ArraySpec{N}(alignment::Int, contiguous::Bool) where N
    # N-dimensional with no divisibility info
    ArraySpec{N}(alignment, contiguous, ntuple(_ -> 0, N), ntuple(_ -> 0, N))
end

# Property access — preserves existing dot-syntax (spec.alignment, etc.). The
# compiler reads specs whose type it doesn't know statically, so this isn't
# specialized on each spec.
function Base.getproperty(@nospecialize(spec::ArraySpec), s::Symbol)
    P = typeof(spec).parameters
    s === :alignment            && return P[2]::Int
    s === :contiguous           && return P[3]::Bool
    s === :stride_div_by        && return P[4]::Tuple{Vararg{Int}}
    s === :shape_div_by         && return P[5]::Tuple{Vararg{Int}}
    s === :may_alias_internally && return P[6]::Bool
    s === :singleton            && return P[7]::Tuple{Vararg{Bool}}
    getfield(spec, s)
end

Base.propertynames(::ArraySpec) = (:alignment, :contiguous, :stride_div_by, :shape_div_by,
                                   :may_alias_internally, :singleton)
Base.ndims(::ArraySpec{N}) where N = N

"""
    compute_alignment(ptr_int)

Compute largest power-of-2 alignment of a pointer address (up to 128 bytes).
Returns 0 for null pointers.
"""
function compute_alignment(ptr_int::Int)
    ptr_int == 0 && return 0
    for align in (128, 64, 32, 16, 8, 4, 2, 1)
        if ptr_int % align == 0
            return align
        end
    end
    return 0
end

"""
    compute_divisibility(value, max_divisor=16)

Compute largest power-of-2 that divides `value` (up to max_divisor).
Returns 0 if value is 0 or not divisible by any power of 2.
"""
function compute_divisibility(value::Integer, max_divisor::Int=16)
    value == 0 && return 0
    divisor = 1
    while divisor < max_divisor && value % (divisor * 2) == 0
        divisor *= 2
    end
    return divisor >= 2 ? divisor : 0  # Only return if at least divisible by 2
end

"""
    layout_may_alias_internally(sizes, strides) -> Bool

Whether two distinct in-bounds index tuples may map to the same linear
offset. Returns `false` only when the strided layout is provably injective:
each dimension's absolute stride must exceed the total span of all
smaller-strided dimensions (the standard non-overlapping strided layout
criterion, which C-/Fortran-contiguous and sliced layouts all satisfy). Zero
or repeated strides on dimensions with extent > 1, and layouts that fail the
(sufficient, not necessary) criterion, report `true` — conservative for
consumers that require non-overlap.
"""
function layout_may_alias_internally(sizes::NTuple{N, <:Integer},
                                     strides::NTuple{N, <:Integer}) where N
    # Express the sorted-stride criterion pairwise to avoid allocating and
    # sorting a temporary vector on every kernel launch. The division form
    # also avoids overflowing while computing a span that already reaches
    # the current stride.
    for i in 1:N
        size_i = Int(sizes[i])
        size_i > 1 || continue
        stride_i = abs(Int(strides[i]))
        iszero(stride_i) && return true

        span = 0
        for j in 1:N
            j == i && continue
            size_j = Int(sizes[j])
            size_j > 1 || continue
            stride_j = abs(Int(strides[j]))
            iszero(stride_j) && return true
            stride_j == stride_i && return true
            stride_j < stride_i || continue

            remaining = stride_i - 1 - span
            size_j - 1 > remaining ÷ stride_j && return true
            span += (size_j - 1) * stride_j
        end
    end
    return false
end

"""
    array_layout(ptr, sizes, strides) -> Tuple

The layout facts an [`ArraySpec`](@ref) records for an array at `ptr` with
`sizes` and `strides` (in elements), as plain values in the order of
`ArraySpec{N}`'s arguments:

- `alignment`: pointer alignment in bytes
- `contiguous`: whether `strides[1] == 1`
- `stride_div_by`: per-dimension stride divisibility (enables vectorized access)
- `shape_div_by`: per-dimension shape divisibility (eliminates boundary checks)
- `may_alias_internally`: see [`layout_may_alias_internally`](@ref)
- `singleton`: axes whose size and stride are both one
"""
function array_layout(ptr::Ptr{T}, sizes::NTuple{N, <:Integer},
                      strides::NTuple{N, <:Integer}) where {T, N}
    elem_size = sizeof(T)

    # Pointer alignment
    alignment = compute_alignment(Int(ptr))

    # Contiguity (first dimension)
    contiguous = N > 0 && strides[1] == 1

    # Per-dimension stride divisibility
    # For stride to enable 16-byte vectorization, stride * elem_size must be divisible by 16
    # E.g., for Float32 (4 bytes): stride must be divisible by 4 to get 16-byte alignment
    stride_div_by = ntuple(Val(N)) do i
        sizes[i] == 1 && strides[i] == 1 && return 16 ÷ elem_size
        stride_bytes = strides[i] * elem_size
        # Check if stride in bytes is 16-byte divisible
        if stride_bytes % 16 == 0
            # Return divisibility in elements (not bytes)
            return 16 ÷ elem_size
        end
        return 0
    end

    # Per-dimension shape divisibility (for tile boundary optimization)
    shape_div_by = ntuple(Val(N)) do i
        compute_divisibility(sizes[i], 16)
    end

    singleton = ntuple(i -> sizes[i] == 1 && strides[i] == 1, Val(N))

    return (alignment, contiguous, stride_div_by, shape_div_by,
            layout_may_alias_internally(sizes, strides), singleton)
end

"""
    compute_array_spec(ptr, sizes, strides) -> ArraySpec

The [`ArraySpec`](@ref) of an array at `ptr` with `sizes` and `strides`; see
[`array_layout`](@ref).
"""
compute_array_spec(ptr::Ptr, sizes::NTuple{N, <:Integer}, strides::NTuple{N, <:Integer}) where {N} =
    ArraySpec{N}(array_layout(ptr, sizes, strides)...)

function validate_axis_order(order, rank::Integer, first_axis::Integer, context::AbstractString)
    order isa Tuple || throw(ArgumentError("$context: axis order must be a tuple, got $(typeof(order))"))
    length(order) == rank ||
        throw(ArgumentError("$context: axis order length $(length(order)) does not match rank $rank"))
    all(axis -> axis isa Integer && first_axis <= axis < first_axis + rank, order) ||
        throw(ArgumentError("$context: axis order contains an out-of-range axis: $order"))
    allunique(order) ||
        throw(ArgumentError("$context: axis order must be a permutation; an axis is repeated: $order"))
    return nothing
end


"""
    TileArray{T, N, I, S}

Represents an N-dimensional array argument to a kernel with element type `T`
and index type `I`. `I` is `Int32` unless an array size or stride requires
`Int64`. `S::ArraySpec` holds layout specialization information.

Unlike raw pointers, TileArray carries size and stride information that is
passed to the kernel as runtime parameters, enabling dynamic array sizes.

The specialization parameter `S` drives kernel compilation - different
specializations (e.g., aligned vs unaligned) produce different cubins.

# Fields
- `ptr::Ptr{T}`: Base pointer to array data
- `sizes::NTuple{N, I}`: Size in each dimension
- `strides::NTuple{N, I}`: Stride in each dimension (in elements)
"""
struct TileArray{T, N, I<:Union{Int32, Int64}, S} <: AbstractTileArray{T, N}
    ptr::Ptr{T}
    sizes::NTuple{N, I}
    strides::NTuple{N, I}
end
Base.size(arr::TileArray) = arr.sizes
function Base.size(arr::TileArray{<:Any, N, I}, d::Integer) where {N, I}
    d < 1 && error("arraysize: dimension out of range") # from Array method
    return d > N ? one(I) : arr.sizes[d]
end
Base.length(arr::TileArray) = prod(size(arr))

"""
    indextype(array_or_type)

Return the integer type used for a `TileArray`'s sizes, strides, and address
calculations.
"""
indextype(::Type{<:TileArray{<:Any, <:Any, I}}) where {I} = I
indextype(arr::TileArray) = indextype(typeof(arr))

# Return the ArraySpec value (fourth type parameter) if present
function array_spec(@nospecialize(T::Type{<:TileArray}))
    T isa DataType || return nothing  # UnionAll types don't have full parameters
    length(T.parameters) >= 4 || return nothing
    S = T.parameters[4]
    S isa ArraySpec && return S
    nothing
end
array_spec(arr::TileArray) = array_spec(typeof(arr))

"""
    TileArray(ptr, sizes, strides)

Create a TileArray from a pointer, sizes, and strides.
Computes the ArraySpec automatically based on alignment, contiguity, and divisibility.
Strides must be non-negative, so reversed views such as `view(x, n:-1:1)` are rejected.
"""
function TileArray(ptr::Ptr{T}, sizes::NTuple{N, I}, strides::NTuple{N, I}) where
        {T, N, I<:Union{Int32, Int64}}
    # Codegen tells the Tile IR compiler that every stride is non-negative.
    all(>=(0), strides) ||
        throw(ArgumentError("TileArray strides must be non-negative, got $strides"))
    new_tilearray(tilearray_type(ptr, sizes, strides), (ptr, sizes, strides))
end

# Constructs a `TA`. Dispatching on a `Val` is several times cheaper than calling
# a type that is only known at run time. The fields are passed as one value,
# which the dynamic call boxes once rather than per field.
new_tilearray(::Val{TA}, fields::Tuple) where {TA} = TA(fields...)

# `Val(TA)` for the TileArray type `TA` of an array with this layout. Building the
# `ArraySpec` type costs several times the rest of a conversion, which runs on
# every launch, so the types are memoized by their layout facts.
function tilearray_type(ptr::Ptr{T}, sizes::NTuple{N, I}, strides::NTuple{N, I}) where
        {T, N, I}
    layout = array_layout(ptr, sizes, strides)
    memo = tilearray_types(T, Val(N), I)
    for (key, TA) in Base.@atomic :acquire memo.entries
        key === layout && return TA
    end
    TA = Val(TileArray{T, N, I, ArraySpec{N}(layout...)})
    add_tilearray_type!(memo, layout, TA)
    return TA
end

# Untyped, so that the code storing types is compiled once rather than per rank.
# `Base.@atomic` throughout, as cuTile defines its own `@atomic` (and Julia 1.11
# rejects that definition once the name has been used for Base's).
mutable struct TileArrayTypes
    Base.@atomic entries::Vector{Pair{Any, Val}}
    TileArrayTypes() = new(Pair{Any, Val}[])
end

# Enough for the layouts an array type takes in a workload, while keeping the scan
# of a hit short when many layouts are seen.
const TILEARRAY_TYPES_SIZE = 16

# Copy on write, so lookups need no lock, and newest first, dropping the oldest. A
# store that loses a race is dropped, which only costs a later miss.
@noinline function add_tilearray_type!(memo::TileArrayTypes, @nospecialize(layout),
                                     @nospecialize(TA::Val))
    entries = Base.@atomic :acquire memo.entries
    new_entries = Pair{Any, Val}[Pair{Any, Val}(layout, TA)]
    for i in 1:min(length(entries), TILEARRAY_TYPES_SIZE - 1)
        push!(new_entries, entries[i])
    end
    @atomicreplace :acquire_release :monotonic memo.entries entries => new_entries
    return
end

# A memo per element type, rank and index type, as a constant in the caller's
# code. A generator that runs again only creates another, empty memo.
@generated function tilearray_types(::Type{T}, ::Val{N}, ::Type{I}) where {T, N, I}
    memo = TileArrayTypes()
    return :($memo)
end

# Narrowest index type that represents the sizes, the strides, and the linear
# offset of every element. The offset of the last element can exceed
# `typemax(Int32)` when no single size or stride does, e.g. for a 65536×65536
# matrix.
function array_indextype(sizes, strides)
    fits(x) = typemin(Int32) <= x <= typemax(Int32)
    all(fits, sizes) && all(fits, strides) || return Int64
    extent = sum(((sz, st),) -> max(Int64(sz) - 1, 0) * abs(Int64(st)), zip(sizes, strides); init=Int64(0))
    return fits(extent) ? Int32 : Int64
end

function check_indextype(@nospecialize(I))
    I === Int32 || I === Int64 ||
        throw(ArgumentError("TileArray index type must be Int32 or Int64, got $I"))
    return I
end

"""
    TileArray(arr; index=nothing)

Create a TileArray from a device array (CuArray or similar).
Automatically extracts pointer, sizes, strides, and computes ArraySpec.
Sizes and strides use `Int32` when they and the linear offset of every element
fit, and `Int64` otherwise. Pass `index=Int32` or `index=Int64` to select the
width explicitly. An explicit `Int32` only requires the sizes and strides to fit;
if element offsets do not, `gather`, `scatter` and `@view` on the array overflow.

This method works with any array type that supports:
- `pointer(arr)` - returns device pointer
- `size(arr)` - returns array dimensions
- `strides(arr)` - returns array strides
"""
TileArray(arr::AbstractArray; index=nothing) = tilearray(arr, device_pointer(arr), index)
TileArray(arr::PermutedDimsArray; index=nothing) =
    tilearray(arr, device_pointer(parent(arr)), index)

# `arr`, whose memory starts at `ptr`, with index type `index`. Out of line, so
# that it's compiled per array type rather than for every kernel.
@noinline function tilearray(arr::AbstractArray{T, N}, ptr::Ptr{T}, index) where {T, N}
    arr_sizes = size(arr)
    arr_strides = strides(arr)
    I = check_indextype(something(index, array_indextype(arr_sizes, arr_strides)))
    # A branch per index type, so that the conversion is type-stable up to the layout.
    if I === Int32
        TileArray(ptr, Int32.(arr_sizes), Int32.(arr_strides))
    else
        TileArray(ptr, Int64.(arr_sizes), Int64.(arr_strides))
    end
end

# Device arrays hand out device pointer types (e.g. `CuPtr`), which TileArray
# stores reinterpreted as `Ptr`. A `pointer` that already is a `Ptr` means host
# memory, which would compile fine but fault when dereferenced on device.
function device_pointer(arr::AbstractArray{T}) where T
    ptr = pointer(arr)
    ptr isa Ptr &&
        throw(ArgumentError("cannot create a TileArray from host memory ($(typeof(arr)))"))
    reinterpret(Ptr{T}, ptr)
end


"""
    Tile{T, Shape}

Represents a tile of data with element type `T` and static shape `Shape`.
Shape is a tuple type encoding the tile dimensions (e.g. `Tuple{16, 32}`).

This is an opaque handle like `Ptr`: tile data exists only as Tile IR values.
The byte payload is never read; it keeps concrete tile types from becoming
singletons so inference preserves distinct tile SSA values.
"""
primitive type Tile{T, Shape} 8 end

(::Type{Tile{T, Shape}})() where {T, Shape} = reinterpret(Tile{T, Shape}, 0x00)

"""
    Tile(val::T) -> Tile{T, Tuple{}}

Create a 0-dimensional (scalar) tile from a scalar value (`Number` or
`Ptr`). This is used internally to convert scalars to tiles for
broadcasting and to wrap pointer fields (`arr.ptr`) before passing
them to ptr-consuming intrinsics that expect `Tile{Ptr{T}, S}`.

In kernel code, this is compiled to a ConstantOp.
"""
@inline function Tile(val::T) where {T <: Union{Number, Ptr}}
    # Wrap scalar as 0D tile via from_scalar — this is eliminated by
    # scalar_elim_pass! along with all other from_scalar calls, so no
    # special-casing of Tile constructors is needed in the pass.
    cuTile.Intrinsics.from_scalar(val, Tuple{})
end

# No-op: pass-through for values already wrapped as Tile
@inline Tile(tile::Tile) = tile

#=============================================================================
 View Types
=============================================================================#

"""
    TensorView{T, N}

Opaque type representing a TensorView in Tile IR.
Created by `make_tensor_view` from a TileArray.

Uses mutable struct to prevent constant folding by Julia.
"""
mutable struct TensorView{T, N} end

Base.eltype(::Type{<:TensorView{T}}) where {T} = T
Base.eltype(::TensorView{T}) where {T} = T
Base.ndims(::Type{<:TensorView{<:Any, N}}) where {N} = N
Base.ndims(::TensorView{<:Any, N}) where {N} = N

"""
    PartitionView{T, N, Shape}

Opaque type representing a PartitionView in Tile IR.
Created by `make_partition_view` from a TensorView with a tile shape.

Uses mutable struct to prevent constant folding by Julia.
"""
mutable struct PartitionView{T, N, Shape} end

Base.eltype(::Type{<:PartitionView{T}}) where {T} = T
Base.eltype(::PartitionView{T}) where {T} = T
Base.ndims(::Type{<:PartitionView{<:Any, N}}) where {N} = N
Base.ndims(::PartitionView{<:Any, N}) where {N} = N
# Fix: return VALUES not type (Shape is Tuple{64, 32}, return (64, 32))
Base.size(::Type{<:PartitionView{<:Any, <:Any, Shape}}) where {Shape} = Tuple(Shape.parameters)
Base.size(::Type{<:PartitionView{<:Any, <:Any, Shape}}, d::Integer) where {Shape} = Shape.parameters[d]
Base.size(pv::PartitionView) = size(typeof(pv))
Base.size(pv::PartitionView, d::Integer) = size(typeof(pv), d)

"""
    StridedView{T, N, Shape, Steps}

Opaque Tile IR view with a fixed tile shape and a distinct traversal stride
between adjacent tile origins. It is an internal compiler carrier; public
array-of-tiles operations use `eachtile` instead.
"""
mutable struct StridedView{T, N, Shape, Steps} end

Base.eltype(::Type{<:StridedView{T}}) where {T} = T
Base.eltype(::StridedView{T}) where {T} = T
Base.ndims(::Type{<:StridedView{<:Any, N}}) where {N} = N
Base.ndims(::StridedView{<:Any, N}) where {N} = N
Base.size(::Type{<:StridedView{<:Any, <:Any, Shape}}) where {Shape} = Tuple(Shape.parameters)
Base.size(::Type{<:StridedView{<:Any, <:Any, Shape}}, d::Integer) where {Shape} = Shape.parameters[d]
Base.size(sv::StridedView) = size(typeof(sv))
Base.size(sv::StridedView, d::Integer) = size(typeof(sv), d)

"""
    TiledView{A, RequestedShape, ViewShape, Step, Padding, Order}

Internal immutable array-of-tiles wrapper returned by `eachtile`. Shape, step,
and order live in the type because Tile IR view types require compile-time
values; the parent is the sole runtime field. `Order` is the 1-indexed
tile-dim-to-array-dim permutation (or `nothing` for identity), matching the
`order` kwarg of `ct.load`/`ct.store`.
"""
struct TiledView{A, RequestedShape, ViewShape, Step, Padding, Order}
    parent::A
end

Base.parent(tiles::TiledView) = tiles.parent
Base.ndims(::Type{<:TiledView{A}}) where {A} = ndims(A)
Base.ndims(tiles::TiledView) = ndims(typeof(tiles))

# The element of a `TiledView` is a whole tile of the user-requested shape:
# `load` reshapes the view tile back to `RequestedShape`, which may be a lower
# rank than the rank-normalized `ViewShape`.
Base.eltype(::Type{<:TiledView{A, RequestedShape}}) where
        {T, A<:TileArray{T}, RequestedShape} = Tile{T, RequestedShape}
Base.eltype(tiles::TiledView) = eltype(typeof(tiles))

# Type-parameter accessors. Defined on the type (single source of truth) with
# an instance forwarder for convenience.
tiled_view_requested_shape(::Type{<:TiledView{A, RequestedShape}}) where {A, RequestedShape} =
    Tuple(RequestedShape.parameters)
tiled_view_shape(::Type{<:TiledView{A, RequestedShape, ViewShape}}) where
        {A, RequestedShape, ViewShape} = Tuple(ViewShape.parameters)
tiled_view_step(::Type{<:TiledView{A, RequestedShape, ViewShape, Step}}) where
        {A, RequestedShape, ViewShape, Step} = Tuple(Step.parameters)
tiled_view_order(::Type{<:TiledView{A, RequestedShape, ViewShape, Step, Padding, Order}}) where
        {A, RequestedShape, ViewShape, Step, Padding, Order} = Order
tiled_view_requested_shape(tiles::TiledView) = tiled_view_requested_shape(typeof(tiles))
tiled_view_shape(tiles::TiledView) = tiled_view_shape(typeof(tiles))
tiled_view_step(tiles::TiledView) = tiled_view_step(typeof(tiles))
tiled_view_order(tiles::TiledView) = tiled_view_order(typeof(tiles))

"""
    size(tiles::TiledView[, d])

Number of tiles along each axis. On the host this is computed as
`cld(size(parent, d), step[d])` for launch-grid sizing. Inside kernels the
same call is overlaid to query the Tile IR backend via
`get_index_space_shape` (matching cuTile Python's `TiledView.num_tiles`
lowering), since the strided index-space formula is the backend's contract,
not ours.
"""
function Base.size(tiles::TiledView)
    steps = tiled_view_step(typeof(tiles))
    order = tiled_view_order(typeof(tiles))
    dims = something(order, ntuple(identity, Val(ndims(tiles))))
    I = indextype(tiles.parent)
    ntuple(i -> cld(size(tiles.parent, dims[i]), I(steps[i])), Val(ndims(tiles)))
end
function Base.size(tiles::TiledView, d::Integer)
    d < 1 && error("arraysize: dimension out of range")
    d > ndims(tiles) ? one(indextype(tiles.parent)) : size(tiles)[d]
end

"""
    GatherScatterView{T, N, Shape, SparseDim}

Opaque Tile IR GatherScatterView value. `SparseDim` is a one-based Julia
dimension; bytecode emission reverses it at the column-major boundary.
"""
mutable struct GatherScatterView{T, N, Shape, SparseDim} end

Base.eltype(::Type{<:GatherScatterView{T}}) where {T} = T
Base.eltype(::GatherScatterView{T}) where {T} = T
Base.ndims(::Type{<:GatherScatterView{<:Any, N}}) where {N} = N
Base.ndims(::GatherScatterView{<:Any, N}) where {N} = N
Base.size(::Type{<:GatherScatterView{<:Any, <:Any, Shape}}) where {Shape} = Tuple(Shape.parameters)
Base.size(::Type{<:GatherScatterView{<:Any, <:Any, Shape}}, d::Integer) where {Shape} = Shape.parameters[d]
Base.size(view::GatherScatterView) = size(typeof(view))
Base.size(view::GatherScatterView, d::Integer) = size(typeof(view), d)

"""
    GatherScatterTileView{A, I, SparseDim}

Language-level descriptor for a Julia `view` with one sparse tile index and
unit ranges in every other dimension. It is deliberately not an
`AbstractArray`: direct indexing, iteration, broadcast, and mutation are not
part of the GatherScatterView surface. `load` and `store` materialize it.
"""
struct GatherScatterTileView{A, I, SparseDim}
    parent::A
    indices::I
end

Base.parent(view::GatherScatterTileView) = view.parent
Base.parentindices(view::GatherScatterTileView) = view.indices
Base.eltype(::Type{<:GatherScatterTileView{A}}) where {A} = eltype(A)
Base.eltype(view::GatherScatterTileView) = eltype(typeof(view))
Base.ndims(::Type{<:GatherScatterTileView{A}}) where {A} = ndims(A)
Base.ndims(view::GatherScatterTileView) = ndims(typeof(view))
# A `Colon` dense dimension has no length of its own; report the parent extent.
_gather_scatter_extent(view::GatherScatterTileView, ::Colon, d) = size(parent(view), d)
_gather_scatter_extent(::GatherScatterTileView, index, ::Any) = length(index)
Base.size(view::GatherScatterTileView) =
    ntuple(i -> _gather_scatter_extent(view, view.indices[i], i), Val(ndims(view)))
Base.size(view::GatherScatterTileView, d::Integer) =
    _gather_scatter_extent(view, view.indices[d], d)

# One-based Julia sparse dimension. Defined on the type (single source of
# truth) with an instance forwarder, as for the `TiledView` accessors.
gather_scatter_sparse_dim(::Type{<:GatherScatterTileView{A, I, SparseDim}}) where {A, I, SparseDim} =
    SparseDim
gather_scatter_sparse_dim(view::GatherScatterTileView) = gather_scatter_sparse_dim(typeof(view))

"""
    Constant{T, V}

Zero-size launch wrapper that makes a kernel argument a compile-time constant.
Construct one at the launch site; the kernel receives the wrapped value with
its ordinary type.

```julia
function kernel(a, tile_size::Int)
    tile = ct.load(a; index=ct.bid(1), shape=(tile_size,))
    return
end

@cuda backend=cuTile blocks=grid kernel(a, ct.Constant(16))
```

The value is encoded in `Constant`'s type and generates no runtime kernel
parameter. Each distinct value produces a separate kernel specialization.
"""
struct Constant{T, V}
    function Constant{T, V}() where {T, V}
        # Ghost types have no runtime check on `V`, so an out-of-range integer
        # literal would silently truncate during codegen (e.g.
        # `Constant{Int8, 1024}` becoming `Int8(0)`). Reject mismatches up
        # front with the same `InexactError` Julia raises for `Int8(1024)`.
        # Floats and types-as-values are unaffected.
        if T <: Integer && V isa Integer && !(typemin(T) <= V <= typemax(T))
            throw(Base.InexactError(:Constant, T, V))
        end
        new{T, V}()
    end
end

# Convenience constructors that infer type from value. Through a `Val`, as
# dispatching on one is cheaper than calling a type only known at run time, which
# `Constant(n)` with a run-time `n` (e.g. a tile size chosen at run time) does.
Constant(val) = new_constant(Val(val))
new_constant(::Val{V}) where {V} = Constant{typeof(V), V}()
Constant(val::Type{T}) where {T} = Constant{Type{T}, T}()

# Extract constant value - @inline ensures this folds to a constant in IR
@inline Base.getindex(::Constant{T, V}) where {T, V} = V

# Type accessors
Base.eltype(::Type{Tile{T, Shape}}) where {T, Shape} = T
Base.eltype(::Tile{T, Shape}) where {T, Shape} = T
# Shape is always a tuple TYPE (e.g., Tuple{16, 32}). Convert to value for user convenience.
Base.size(::Type{Tile{T, Shape}}) where {T, Shape} = Tuple(Shape.parameters)
Base.size(::Type{Tile{T, Shape}}, d::Integer) where {T, Shape} = Shape.parameters[d]
Base.ndims(::Type{Tile{T, Shape}}) where {T, Shape} = length(Shape.parameters)
Base.size(::Tile{T, Shape}) where {T, Shape} = size(Tile{T, Shape})
Base.size(t::Tile, d::Integer) = size(typeof(t), d)
Base.ndims(::Tile{T, Shape}) where {T, Shape} = ndims(Tile{T, Shape})
Base.length(::Type{Tile{T, Shape}}) where {T, Shape} = prod(Tuple(Shape.parameters))
Base.length(t::Tile) = length(typeof(t))

"""
    similar_type(::Type{T}, ::Type{U}) -> Type
    similar_type(::Type{T}, ::Type{U}, new_shape::Tuple) -> Type

Reconstruct a [`Tile`](@ref) type with element type `U`, optionally reshaped to
`new_shape`. A scalar type `T` maps to the scalar type `U`, so operations that
must work uniformly on scalars and tiles can compute their result type without
branching on which they were given.

```julia
similar_type(Tile{UInt32, Tuple{16}}, Int32)      # Tile{Int32, Tuple{16}}
similar_type(Tile{UInt32, Tuple{16}}, Int8, (32,)) # Tile{Int8, Tuple{32}}
similar_type(Float32, Int32)                       # Int32
```
"""
function similar_type end

# The `<:Tile{T}` overload preserves the unionall: `similar_type(Tile{UInt32, S}
# where S, Int32) = Tile{Int32}` rather than falling through to the scalar
# fallback (which would otherwise lose the Tile-ness during inference of
# `bitcast`/`trunci` calls whose source has unbound Shape).
similar_type(::Type{Tile{T, Shape}}, ::Type{U}) where {T, Shape, U} = Tile{U, Shape}
similar_type(::Type{Tile{T, Shape}}, ::Type{U}, new_shape::Tuple) where {T, Shape, U} =
    Tile{U, Tuple{new_shape...}}
similar_type(::Type{<:Tile{T}}, ::Type{U}) where {T, U} = Tile{U}
similar_type(::Type, ::Type{T}) where {T} = T  # fallback for non-Tile types

"""
    bitwidth(::Type{T}) -> Int

Number of bits a single element of `T` occupies in a Tile IR tile. Used by the
whole-tile [`reinterpret`](@ref Base.reinterpret(::Type, ::Tile)) to scale the
tile shape across a change of element width (e.g. `UInt8` ↔ `Float4_E2M1FN`,
8 bits ↔ 4 bits).

The default is `8 * sizeof(T)`, which is correct for the standard integer and
floating-point types and for the byte-wide `Float8_*` formats. Sub-byte formats
whose `sizeof` rounds up to a whole byte (e.g. `Float4_E2M1FN`, 4 bits but
`sizeof == 1`) override this; the `Microfloats` extension forwards to
`Microfloats.bitwidth`, which derives the true width from the format's bit
fields. Matches the `bitwidth` convention used by `Microfloats`/`Narrow`.
"""
bitwidth(::Type{T}) where {T} = 8 * sizeof(T)


"""
    TFloat32 <: AbstractFloat

Tensor Float 32 - a 32-bit floating-point type optimized for tensor core operations.
Has the same range as Float32 (8 exponent bits) but reduced precision (10 mantissa bits).

Convert Float32 tiles to TFloat32 for tensor core acceleration:
```julia
a = ct.load(A, (bid_m, k), (tm, tk))
a_tf32 = convert(ct.Tile{ct.TFloat32}, a)
```

Note: This is a compile-time only type for Tile IR code generation.
"""
primitive type TFloat32 <: AbstractFloat 32 end

# Pack into TF32's 19 bits: Float32 layout, low 13 mantissa bits rounded
# (RNE) and dropped. Result occupies bits 0–18 of the returned UInt32.
function float_to_bits(value::Float64, ::Type{TFloat32})
    f32_bits = reinterpret(UInt32, Float32(value))
    sign = (f32_bits >> 31) & 0x1
    exp = (f32_bits >> 23) & 0xff
    mantissa23 = f32_bits & 0x007fffff

    if exp == 0xff
        mantissa10 = mantissa23 >> 13
        if mantissa23 != 0 && mantissa10 == 0
            # Truncated payload would turn NaN into Inf; restore a NaN bit.
            mantissa10 = UInt32(1)
        end
        return (sign << 18) | (exp << 10) | mantissa10
    end

    truncated = mantissa23 >> 13
    dropped = mantissa23 & 0x1fff
    half = UInt32(1) << 12
    if dropped > half || (dropped == half && (truncated & 0x1) != 0)
        truncated += 0x1
    end

    if truncated >= 0x400
        truncated = 0x0
        exp += 0x1
        if exp >= 0xff
            return (sign << 18) | (UInt32(0xff) << 10)
        end
    end

    return (sign << 18) | (exp << 10) | truncated
end


#=============================================================================
 Type Unions

 These unions define the supported element types for Tile IR operations,
 matching the types in the Tile IR spec (sections 8.7 and 8.8).
=============================================================================#

"""Scalar integer types supported by Tile IR (i8, i16, i32, i64)."""
const ScalarInt = Union{Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64}

"""Scalar floating-point types supported by Tile IR (f16, bf16, tf32, f32, f64)."""
const ScalarFloat = Union{Float16, BFloat16, Float32, Float64, TFloat32}

"""
    is_restricted_float(::Type) -> Bool

True if `T` is a restricted float: a storage / tensor-core operand format whose
op coverage is intentionally limited (no general arithmetic, reductions or
scans). Used by the broadcast / `map` gate, by `reduce` / `scan`, and by the
tile arithmetic guards ([`check_arithmetic`](@ref)) to reject unsupported
element types early with a clear error rather than letting tileiras fail
downstream.

`TFloat32` is built in; package extensions register their own types by adding
methods (e.g. `DLFP8TypesExt` for `Float8_E4M3FN`). Mirrors cuTile Python's
`NumericDTypeCategories.RestrictedFloat`.
"""
is_restricted_float(::Type) = false
is_restricted_float(::Type{TFloat32}) = true

"""Integer tile types."""
const IntTile{S} = Tile{T, S} where {T <: ScalarInt}

"""Floating-point tile types."""
const FloatTile{S} = Tile{T, S} where {T <: ScalarFloat}

"""Scalar or tile of element type T."""
const TileOrScalar{T} = Union{T, Tile{T}}

"""Integer values (scalar or tile)."""
const TileOrInt = TileOrScalar{<:ScalarInt}

"""Floating-point values (scalar or tile)."""
const TileOrFloat = TileOrScalar{<:ScalarFloat}


#=============================================================================
 One Singleton

 Singleton that adopts the type of the other operand in arithmetic.
 `x - One()` returns the same type as `x`, enabling clean index normalization
 with `promote(index...) .- One()`.
=============================================================================#

"""
    One()

Singleton that adopts the type of the other operand in arithmetic.
`x - One()` returns the same type as `x`.

Used internally for 1-to-0 index conversion that preserves types after promotion.
"""
struct One end
@inline Base.:-(x::T, ::One) where {T<:Integer} = x - one(T)
@inline Base.:+(x::T, ::One) where {T<:Integer} = x + one(T)
@inline Base.:-(::One, x::T) where {T<:Integer} = one(T) - x
@inline Base.:+(::One, x::T) where {T<:Integer} = one(T) + x
@inline Base.Broadcast.broadcastable(o::One) = Ref(o)


#=============================================================================
 ByTarget: Per-architecture optimization hints
=============================================================================#

"""
    ByTarget{T}

Per-architecture value that resolves to a concrete `T` based on the target
GPU's compute capability. Use with `@compiler_options` to specify
architecture-specific optimization hints.

# Example
```julia
function my_kernel(...)
    ct.@compiler_options num_ctas=ByTarget(v"10.0" => 2, v"12.0" => 4)
    ...
end
```
"""
struct ByTarget{T}
    default::Union{Some{T}, Nothing}
    targets::Dict{VersionNumber, T}
end

function ByTarget(pairs::Pair{VersionNumber, T}...; default=nothing) where T
    d = isnothing(default) ? nothing : Some{T}(default)
    ByTarget{T}(d, Dict{VersionNumber, T}(pairs...))
end

function ByTarget(pairs::Pair{VersionNumber}...; default=nothing)
    T = promote_type(typeof(default === nothing ? first(pairs).second : default),
                     map(p -> typeof(p.second), pairs)...)
    d = isnothing(default) ? nothing : Some{T}(T(default))
    ByTarget{T}(d, Dict{VersionNumber, T}(pairs...))
end

"""
    resolve(bt::ByTarget{T}, cap::VersionNumber) -> Union{T, Nothing}

Resolve a `ByTarget` value for a specific compute capability.
Returns the architecture-specific value, the default, or `nothing`.
"""
function resolve(bt::ByTarget{T}, cap::VersionNumber) where T
    val = get(bt.targets, cap, nothing)
    val !== nothing && return val
    bt.default !== nothing && return something(bt.default)
    return nothing
end

# Pass-through: plain values resolve to themselves
resolve(val, ::VersionNumber) = val
resolve(::Nothing, ::VersionNumber) = nothing

"""
    validate_hint(key::Symbol, val)

Validate a kernel optimization hint value. Throws `ArgumentError` for invalid values.

- `num_ctas`: power of 2 in [1, 16]
- `occupancy`: integer in [1, 32]
- `opt_level`: integer in [0, 3]
- `num_worker_warps`: power of 2 in [1, 32]; values other than 4 and 8 require
  bytecode v13.5, which is checked when the kernel is compiled
"""
function validate_hint(key::Symbol, val)
    val === nothing && return
    if key === :num_ctas
        val isa Integer || throw(ArgumentError("num_ctas must be an integer, got $(typeof(val))"))
        1 <= val <= 16 || throw(ArgumentError("num_ctas must be between 1 and 16, got $val"))
        ispow2(val) || throw(ArgumentError("num_ctas must be a power of 2, got $val"))
    elseif key === :occupancy
        val isa Integer || throw(ArgumentError("occupancy must be an integer, got $(typeof(val))"))
        1 <= val <= 32 || throw(ArgumentError("occupancy must be between 1 and 32, got $val"))
    elseif key === :opt_level
        val isa Integer || throw(ArgumentError("opt_level must be an integer, got $(typeof(val))"))
        0 <= val <= 3 || throw(ArgumentError("opt_level must be between 0 and 3, got $val"))
    elseif key === :num_worker_warps
        val isa Integer || throw(ArgumentError("num_worker_warps must be an integer, got $(typeof(val))"))
        1 <= val <= 32 || throw(ArgumentError("num_worker_warps must be between 1 and 32, got $val"))
        ispow2(val) || throw(ArgumentError("num_worker_warps must be a power of 2, got $val"))
    else
        throw(ArgumentError("unknown hint key: $key"))
    end
end
