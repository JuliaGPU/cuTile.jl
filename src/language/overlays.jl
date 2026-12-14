# Method Overlay Infrastructure for cuTile Compilation
#
# Defines the @overlay macro and type conversion overlays.
# Arithmetic and math overlays are defined in arithmetic.jl and math.jl.

macro overlay(ex)
    esc(:(Base.Experimental.@consistent_overlay cuTileMethodTable Base.@assume_effects :foldable $ex))
end


#=============================================================================
 StepRange Construction
=============================================================================#

# Base.steprange_last uses exceptions, checked remainder and an out-of-line
# overflow path. Compute the distance and remainder with unsigned arithmetic.
# Tile IR integers are signless, so the bitcasts are free. Keep `urem_int`
# visible until RegionIR recognizes the range's last element and emptiness
# test during loop promotion.
@overlay function Base.steprange_last(start::T, step::T, stop::T) where {T<:Base.BitInteger}
    valid = step != zero(step)
    Intrinsics.assert(valid, "ArgumentError: step cannot be zero")
    valid || return start  # avoid a zero divisor if execution continues
    stop == start && return stop
    if step > zero(step)
        stop < start && return start - oneunit(step)  # empty range
        remain = Core.Intrinsics.bitcast(T, Core.Intrinsics.urem_int(unsigned(stop - start), unsigned(step)))
        return stop - remain
    else
        stop > start && return start + oneunit(step)  # empty range
        remain = Core.Intrinsics.bitcast(T, Core.Intrinsics.urem_int(unsigned(start - stop), unsigned(-step)))
        return stop + remain
    end
end


#=============================================================================
 Type Conversions
=============================================================================#

# Type tuples for metaprogramming specific overlays
# Generic overlays don't take precedence over Core's Int64(x::BuiltinInts) etc.
const SignedInts = (Int8, Int16, Int32, Int64)
const UnsignedInts = (UInt8, UInt16, UInt32, UInt64)
const Floats = (Float16, BFloat16, Float32, TFloat32, Float64)

"""
    converts_exactly(T, x) -> Bool

Whether Julia's `T(x)` keeps the value of `x` rather than throwing an
`InexactError`. Conversions in a kernel assert this before converting.
"""
function converts_exactly end

# Integer to integer. As in Julia, a conversion keeps the value or reports an
# `InexactError`; `x % T` is the wrapping form. The check compares `x` against
# the bounds of `T` that the source type can exceed, so a lossless pair needs
# none, and an equal-width change of signedness tests only the sign.
for T in (SignedInts..., UnsignedInts...), S in (SignedInts..., UnsignedInts...)
    T === S && continue
    lo = max(Int128(typemin(T)), Int128(typemin(S)))
    hi = min(Int128(typemax(T)), Int128(typemax(S)))
    checks = Expr[]
    lo > typemin(S) && push!(checks, :(x >= $(S(lo))))
    hi < typemax(S) && push!(checks, :(x <= $(S(hi))))
    if isempty(checks)
        @eval converts_exactly(::Type{$T}, x::$S) = true
        @eval @overlay $T(x::$S) = x % $T
    else
        @eval converts_exactly(::Type{$T}, x::$S) = $(foldl((a, b) -> :($a & $b), checks))
        @eval @overlay function $T(x::$S)
            Intrinsics.assert(converts_exactly($T, x), $("InexactError: $T(::$S)"))
            x % $T
        end
    end
end

# Bool to integer (zero-extend: false→0, true→1)
for T in (SignedInts..., UnsignedInts...)
    @eval @overlay $T(x::Bool) = Intrinsics.exti(x, $T, Signedness.Unsigned)
end

# Integer extension/truncation (via rem). Tile IR integers are signless: a
# wider target extends by the source's signedness, a narrower one truncates,
# and one of equal width keeps the bits.
@overlay Base.rem(x::T, ::Type{S}) where {T <: ScalarInt, S <: ScalarInt} =
    S === T ? x :
    sizeof(S) > sizeof(T) ? Intrinsics.exti(x, S, T <: Signed ? Signedness.Signed : Signedness.Unsigned) :
    sizeof(S) < sizeof(T) ? Intrinsics.trunci(x, S) : Intrinsics.bitcast(x, S)

# Float to float
for T in Floats, S in Floats
    T === S && continue
    @eval @overlay $T(x::$S) = Intrinsics.ftof(x, $T)
    @eval Base.Experimental.@consistent_overlay cuTileMethodTable $T(x::$S, r::Base.Rounding.RoundingMode) = Intrinsics.ftof(x, $T, r)
end
for T in Floats
    @eval Base.Experimental.@consistent_overlay cuTileMethodTable $T(x::$T, ::Base.Rounding.RoundingMode) = x
end
for T in Floats, S in (SignedInts..., UnsignedInts..., Bool)
    @eval Base.Experimental.@consistent_overlay cuTileMethodTable function $T(x::$S, ::Base.Rounding.RoundingMode)
        throw(ArgumentError("rounding modes are only supported for float-to-float conversions"))
    end
end

# Integer to float
for F in Floats
    for I in SignedInts
        @eval @overlay $F(x::$I) = Intrinsics.itof(x, $F, Signedness.Signed)
    end
    for I in UnsignedInts
        @eval @overlay $F(x::$I) = Intrinsics.itof(x, $F, Signedness.Unsigned)
    end
    @eval @overlay $F(x::Bool) = Intrinsics.itof(x, $F, Signedness.Unsigned)
end

# Float to integer (via unsafe_trunc)
for F in Floats
    for I in SignedInts
        @eval @overlay Base.unsafe_trunc(::Type{$I}, x::$F) = Intrinsics.ftoi(x, $I, Signedness.Signed)
    end
    for I in UnsignedInts
        @eval @overlay Base.unsafe_trunc(::Type{$I}, x::$F) = Intrinsics.ftoi(x, $I, Signedness.Unsigned)
    end
end

# Float to integer. As in Julia, `I(x)` requires an integer within the range of
# `I`, `trunc(I, x)` (and `round(I, x, RoundToZero)`) a value that truncates
# into it, and both report an `InexactError` otherwise; `unsafe_trunc` does not
# check. The bounds are Base's (base/float.jl): `typemin(I) - 1` is exact in
# `F` when `I` is unsigned or narrower than `F`; otherwise no float lies
# strictly between it and `typemin(I)`, and `typemax(I)` rounds up to the
# exclusive bound `typemax(I) + 1`.
"""
    truncates_into(I, x) -> Bool

Whether Julia's `trunc(I, x)` returns rather than throwing an `InexactError`.
Conversions in a kernel assert this before truncating.
"""
function truncates_into end

for F in (Float32, Float64), I in (SignedInts..., UnsignedInts...)
    if I <: Unsigned || sizeof(I) < sizeof(F)
        trunc_lo = :($(F(typemin(I)) - one(F)) < x)
        hi = F(typemax(I)) + one(F)
    else
        trunc_lo = :($(F(typemin(I))) <= x)
        hi = F(typemax(I))
    end
    @eval converts_exactly(::Type{$I}, x::$F) =
        ($(F(typemin(I))) <= x) & (x < $hi) & (floor(x) == x)
    @eval truncates_into(::Type{$I}, x::$F) = $trunc_lo & (x < $hi)
end
# Every value of a narrower float is a `Float32` value.
for F in (Float16, BFloat16, TFloat32)
    @eval converts_exactly(::Type{I}, x::$F) where {I <: ScalarInt} =
        converts_exactly(I, Float32(x))
    @eval truncates_into(::Type{I}, x::$F) where {I <: ScalarInt} =
        truncates_into(I, Float32(x))
end

# Execution can continue past a failed assertion, and `ftoi` of a value it
# cannot represent is undefined, so a value that fails the check converts zero.
for F in Floats, I in (SignedInts..., UnsignedInts...)
    y = F in (Float32, Float64) ? :x : :(Float32(x))
    @eval @overlay function $I(x::$F)
        y = $y
        exact = converts_exactly($I, y)
        Intrinsics.assert(exact, $("InexactError: $I(::$(nameof(F)))"))
        unsafe_trunc($I, ifelse(exact, y, zero(y)))
    end
    @eval @overlay function Base.round(::Type{$I}, x::$F, ::Base.Rounding.RoundingMode{:ToZero})
        y = $y
        into = truncates_into($I, y)
        Intrinsics.assert(into, $("InexactError: trunc($I, ::$(nameof(F)))"))
        unsafe_trunc($I, ifelse(into, y, zero(y)))
    end
end
# BFloat16s defines `trunc` itself rather than through `round`.
for I in (SignedInts..., UnsignedInts...)
    @eval @overlay Base.trunc(::Type{$I}, x::BFloat16) = round($I, x, RoundToZero)
end


#=============================================================================
 Printing
=============================================================================#

# Override all print/println entry points from coreio.jl to bypass stdout
# and route directly to the print_tko Tile IR instruction.
# Uses @consistent_overlay (not @overlay) because print has side effects.
Base.Experimental.@consistent_overlay cuTileMethodTable Base.print(x) =
    Intrinsics.print_tko(x)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.print(x1, x2) =
    Intrinsics.print_tko(x1, x2)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.print(xs...) =
    Intrinsics.print_tko(xs...)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.println() =
    Intrinsics.print_tko("\n")
Base.Experimental.@consistent_overlay cuTileMethodTable Base.println(x) =
    Intrinsics.print_tko(x, "\n")
Base.Experimental.@consistent_overlay cuTileMethodTable Base.println(x1, x2) =
    Intrinsics.print_tko(x1, x2, "\n")
Base.Experimental.@consistent_overlay cuTileMethodTable Base.println(xs...) =
    Intrinsics.print_tko(xs..., "\n")

# String interpolation support: route string() to format_string intrinsic.
# For all-constant args, the interpreter constant-folds via :foldable effects.
# For args containing Tiles, the format_string intrinsic is emitted in the IR
# and later fused into print_tko by the print fusion pass.
@overlay Base.string(xs...) = Intrinsics.format_string(xs...)


#=============================================================================
 Tile Constructors
=============================================================================#

Base.Experimental.@consistent_overlay cuTileMethodTable Base.fill(v, dims::NTuple{N, Int}) where {N} =
    _full(v, typeof(v), dims)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.zeros(::Type{T}, dims::NTuple{N, Int}) where {T, N} =
    _full(zero(T), T, dims)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.ones(::Type{T}, dims::NTuple{N, Int}) where {T, N} =
    _full(one(T), T, dims)


#=============================================================================
 Array construction
=============================================================================#

## empty literals

Base.Experimental.@consistent_overlay cuTileMethodTable Base.getindex(::Type{T}) where {T<:Number} =
    Tile{T, Tuple{0}}()
Base.Experimental.@consistent_overlay cuTileMethodTable Base.vect() =
    throw(ArgumentError("empty array literal `[]`: cannot infer an element type; use a typed literal like `Float32[]`"))

## tile and scalar concatenation

# The concatenation overlays are not `@consistent_overlay`: native Base treats a tile
# as a scalar element, so the native call can throw where the overlay succeeds, and
# concrete evaluation (which runs the native method) would infer `Union{}`.

const TileElem = Union{Tile, Number}

@generated function promote_tile_elements(xs::Tuple)
    types = xs.parameters
    T = mapreduce(type -> type <: Tile ? eltype(type) : type, promote_type, types)
    elements = Any[]
    for i in eachindex(types)
        push!(elements, :(convert(Tile{$T}, xs[$i])))
    end
    Expr(:tuple, elements...)
end

typed_tile_elements(::Type{T}, xs) where {T} =
    map(x -> convert(Tile{T}, x), xs)

function pad_tile(tile::Tile{T}, rank) where {T}
    shape = size(tile)
    length(shape) == rank && return tile
    padded = (shape..., ntuple(_ -> 1, rank - length(shape))...)
    length(tile) == 0 && return Tile{T, Tuple{padded...}}()
    Intrinsics.broadcast(tile, padded)
end

function cat_split(widths, target, i=1, total=0)
    i == length(widths) && return length(widths) ÷ 2
    total += widths[i]
    total == target ? i : cat_split(widths, target, i + 1, total)
end

# a balanced tree of pairwise concatenations of the tiles `keep[first:last]`
function cat_tree_expr(keep, widths, dim, first, last)
    first == last && return :(tiles[$(keep[first])])
    split = first - 1 + cat_split(widths[first:last], sum(widths[first:last]) ÷ 2)
    :(Intrinsics.cat(($(cat_tree_expr(keep, widths, dim, first, split)),
                      $(cat_tree_expr(keep, widths, dim, split + 1, last))), $(dim - 1)))
end

cat_tree(tiles, dim) = cat_tree(tiles, Val(dim))

@generated function cat_tree(tiles::Tuple, ::Val{dim}) where {dim}
    types = tiles.parameters
    shapes = map(size, types)
    rank = length(first(shapes))
    keep = Int[]

    has_empty = false
    for shape in shapes
        if 0 in shape
            has_empty = true
            break
        end
    end

    if has_empty
        for d in 1:rank
            d == dim && continue
            extents = Int[]
            for shape in shapes
                push!(extents, shape[d])
            end
            allequal(extents) || return :(throw(DimensionMismatch(
                $("mismatch in dimension $d extents of concatenated tiles: $(Tuple(extents))"))))
        end

        result = ntuple(rank) do d
            if d == dim
                total = 0
                for shape in shapes
                    total += shape[d]
                end
                total
            else
                first(shapes)[d]
            end
        end
        if prod(result) == 0
            T = mapreduce(eltype, promote_type, types)
            return :(Tile{$T, $(Tuple{result...})}())
        end

        # A nonempty result can only retain positive-volume operands.
        for i in eachindex(types)
            shapes[i][dim] > 0 && push!(keep, i)
        end
    else
        append!(keep, eachindex(types))
    end

    widths = Int[]
    for i in keep
        push!(widths, shapes[i][dim])
    end

    cat_tree_expr(keep, widths, dim, 1, length(widths))
end

function cat_tiles(tiles::Tuple{Vararg{Tile}}, dim)
    dim > 0 || throw(ArgumentError("concatenation dimension must be positive"))
    rank = max(dim, maximum(ndims, tiles))
    cat_tree(map(tile -> pad_tile(tile, rank), tiles), dim)
end

cat_layout(tiles, layout, row_first) = cat_layout(tiles, Val(layout), Val(row_first))

@generated function cat_layout(tiles::Tuple, ::Val{layout}, ::Val{row_first}) where {layout, row_first}
    isempty(layout) && return :(throw(ArgumentError("hvncat layout cannot be empty")))
    shaped = first(layout) isa Tuple
    rank = max(length(layout) == 1 && shaped && row_first ? 2 : length(layout),
               maximum(ndims, tiles.parameters))
    nodes = Any[]
    for i in eachindex(tiles.parameters)
        push!(nodes, :(pad_tile(tiles[$i], $rank)))
    end
    counts = ones(Int, length(nodes))

    function fixed_groups(nodes, counts, n, dim)
        length(nodes) % n == 0 || return nothing
        grouped = Any[]
        grouped_counts = Int[]
        for first in 1:n:length(nodes)
            indices = first:first + n - 1
            push!(grouped, :(cat_tree(($(nodes[indices]...),), $dim)))
            push!(grouped_counts, sum(counts[indices]))
        end
        grouped, grouped_counts
    end

    function shaped_groups(nodes, counts, targets, dim)
        grouped = Any[]
        grouped_counts = Int[]
        first = 1
        for target in targets
            total = 0
            last = first - 1
            while last < length(counts) && total < target
                last += 1
                total += counts[last]
            end
            total == target || return nothing
            push!(grouped, :(cat_tree(($(nodes[first:last]...),), $dim)))
            push!(grouped_counts, total)
            first = last + 1
        end
        first == length(nodes) + 1 || return nothing
        grouped, grouped_counts
    end

    if shaped
        all(level -> level isa Tuple && all(x -> x isa Int && x > 0, level), layout) ||
            return :(throw(ArgumentError("`shape` argument must consist of positive integers")))
        for (level, targets) in enumerate(layout)
            dim = row_first && level < 3 ? 3 - level : level
            result = shaped_groups(nodes, counts, targets, dim)
            result === nothing && return :(throw(DimensionMismatch("hvncat shape levels do not nest evenly")))
            nodes, counts = result
        end
    else
        all(x -> x isa Int && x > 0, layout) ||
            return :(throw(ArgumentError("`dims` argument must contain positive integers")))
        prod(layout) == length(nodes) ||
            return :(throw(ArgumentError("argument count does not match specified shape")))
        axes = length(layout) == 1 ? (1,) :
               row_first ? (2, 1, (3:length(layout))...) : ntuple(identity, length(layout))
        for dim in axes
            result = fixed_groups(nodes, counts, layout[dim], dim)
            result === nothing && return :(throw(DimensionMismatch("hvncat shape levels do not nest evenly")))
            nodes, counts = result
        end
    end

    length(nodes) == 1 || return :(throw(DimensionMismatch("hvncat layout does not form one tile")))
    only(nodes)
end

function cat_dimensions(tiles, dim::Integer)
    dim > 0 || throw(ArgumentError("All cat dimensions must be positive integers, but got $dim"))
    cat_tiles(tiles, Int(dim))
end

cat_dimensions(tiles, dims::Tuple{Vararg{Integer}}) =
    cat_dimensions(tiles, Val(dims))

@generated function cat_dimensions(tiles, ::Val{dims}) where {dims}
    isempty(dims) && return :(throw(ArgumentError("cat dimensions cannot be empty")))
    any(<=(0), dims) && return :(throw(ArgumentError(
        "All cat dimensions must be positive integers, but got $dims")))
    canonical = Tuple(sort!(unique(Int[dims...])))
    length(canonical) == 1 && return :(cat_tiles(tiles, $(only(canonical))))

    types = tiles.parameters
    shapes = map(size, types)
    rank = max(maximum(canonical), maximum(length, shapes))
    padded = map(shape -> (shape..., ntuple(_ -> 1, rank - length(shape))...), shapes)
    T = mapreduce(eltype, promote_type, types)

    coords = Any[()]
    for _ in canonical
        next = Any[]
        for i in eachindex(types), prefix in coords
            push!(next, (prefix..., i))
        end
        coords = next
    end

    cells = Any[]
    for coord in coords
        shape = ntuple(rank) do dim
            position = findfirst(==(dim), canonical)
            position === nothing ? padded[1][dim] : padded[coord[position]][dim]
        end
        if all(==(first(coord)), coord)
            push!(cells, :(pad_tile(tiles[$(first(coord))], $rank)))
        elseif 0 in shape
            push!(cells, :(Tile{$T, $(Tuple{shape...})}()))
        else
            push!(cells, :(zeros($T, $(shape...))))
        end
    end

    layout = ntuple(dim -> dim in canonical ? length(types) : 1, rank)
    :(cat_layout(($(cells...),), $layout, false))
end


cat_dimensions(tiles, dims) =
    cat_dimensions(tiles, Val(dims))

cat_dims_value(dims) = dims
cat_dims_value(::Val{D}) where {D} = D

Base.@constprop :aggressive function hvncat_tiles(tiles, dim)
    if iszero(dim)
        length(tiles) == 1 || throw(ArgumentError(
            "a 0-dimensional array may only contain exactly one element"))
        return only(tiles)
    end
    cat_tiles(tiles, dim)
end

rows_to_dimshape(rows) = all(==(rows[1]), rows) ? (length(rows), rows[1]) : (rows, (sum(rows),))

Base.Experimental.@overlay cuTileMethodTable Base.vcat(x::TileElem, xs::TileElem...) =
    cat_tiles(promote_tile_elements((x, xs...)), 1)
Base.Experimental.@overlay cuTileMethodTable Base.hcat(x::TileElem, xs::TileElem...) =
    cat_tiles(promote_tile_elements((x, xs...)), 2)
Base.Experimental.@overlay cuTileMethodTable Base.hvcat(rows::Tuple{Vararg{Int}}, x::TileElem, xs::TileElem...) =
    cat_layout(promote_tile_elements((x, xs...)), rows_to_dimshape(rows), true)
Base.Experimental.@overlay cuTileMethodTable Base.hvncat(dim::Int, x::TileElem, xs::TileElem...) =
    hvncat_tiles(promote_tile_elements((x, xs...)), dim)
Base.Experimental.@overlay cuTileMethodTable Base.hvncat(layout::Tuple, row_first::Bool, x::TileElem, xs::TileElem...) =
    cat_layout(promote_tile_elements((x, xs...)), layout, row_first)
Base.Experimental.@overlay cuTileMethodTable Base.cat(x::TileElem, xs::TileElem...; dims) =
    cat_dimensions(promote_tile_elements((x, xs...)), cat_dims_value(dims))

Base.Experimental.@overlay cuTileMethodTable Base.typed_vcat(::Type{T}, x::TileElem, xs::TileElem...) where {T<:Number} =
    cat_tiles(typed_tile_elements(T, (x, xs...)), 1)
Base.Experimental.@overlay cuTileMethodTable Base.typed_hcat(::Type{T}, x::TileElem, xs::TileElem...) where {T<:Number} =
    cat_tiles(typed_tile_elements(T, (x, xs...)), 2)
Base.Experimental.@overlay cuTileMethodTable Base.typed_hvcat(::Type{T}, rows::Tuple{Vararg{Int}}, x::TileElem, xs::TileElem...) where {T<:Number} =
    cat_layout(typed_tile_elements(T, (x, xs...)), rows_to_dimshape(rows), true)
Base.Experimental.@overlay cuTileMethodTable Base.typed_hvncat(::Type{T}, dim::Int, x::TileElem, xs::TileElem...) where {T<:Number} =
    hvncat_tiles(typed_tile_elements(T, (x, xs...)), dim)
Base.Experimental.@overlay cuTileMethodTable Base.typed_hvncat(::Type{T}, layout::Tuple, row_first::Bool, x::TileElem, xs::TileElem...) where {T<:Number} =
    cat_layout(typed_tile_elements(T, (x, xs...)), layout, row_first)

Base.Experimental.@consistent_overlay cuTileMethodTable Base.vect(x::Number, xs::Number...) =
    cat_tiles(promote_tile_elements((x, xs...)), 1)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.getindex(::Type{T}, x::Number, xs::Number...) where {T<:Number} =
    cat_tiles(typed_tile_elements(T, (x, xs...)), 1)
Base.Experimental.@consistent_overlay cuTileMethodTable Base.vect(x::TileElem, xs::TileElem...) =
    throw(ArgumentError("comma-separated tile literals are not supported; use concatenation syntax"))
