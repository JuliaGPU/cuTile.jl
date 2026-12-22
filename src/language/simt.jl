#=============================================================================
 SIMT functions: Julia functions compiled by CUDA.jl, called on tiles
 (Tile IR SIMT preview)
=============================================================================#

"""
    SIMTFunction{F, R}

A Julia callable `F`, compiled as SIMT code by CUDA.jl, that tile code calls
element by element with results of type `R`. See [`simt`](@ref).
"""
struct SIMTFunction{F, R}
    f::F
end

# The element types a SIMT function can take and return; they have a Tile IR
# element type, and the same representation in Julia's memory as in Tile IR's.
const SIMTScalar = Union{Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64,
                         Float16, BFloat16, Float32, Float64}

"""
    simt(f; returns::Type) -> SIMTFunction

Make `f` callable from tile code as SIMT code, which CUDA.jl compiles. Calling
the returned value on tiles, inside a kernel, calls `f` once per element:

```julia
act = ct.simt(x -> x > 0f0 ? x : expm1(x); returns=Float32)

function kernel(a, b, act)
    t = ct.load(a; index=ct.bid(1), shape=(128,))
    ct.store(b; index=ct.bid(1), tile=act(t))
    return
end
ct.launch(kernel, cld(length(a), 128), a, b, act)
```

The arguments of a call are tiles of one shape, which `f` sees element by
element, and scalars and 0-dimensional tiles, which every call of `f` shares.
`f` returns a value of type `returns`, or a tuple of values if `returns` is a
`Tuple` type, and the call returns a tile of that shape (or a tuple of tiles).
On scalars only, as in the combiner of a reduction, `f` is called once and the
call returns its result.
Element types are `Bool`, the integer types of up to 64 bits and `Float16`,
`BFloat16`, `Float32` and `Float64`.

`f` may be a closure. The values it captures are passed to the kernel as
arguments, so calling a closure that captures other values does not compile the
kernel again. Captured values must be scalars of these types, or immutable
structs and tuples of them.

`f` runs as a CUDA.jl device function, with CUDA.jl's math functions and
floating-point semantics. It must compute its results from its arguments
alone: it must not throw, access memory, synchronize, print or depend on
which thread runs it. Calls are independent, and may run in any order, more
than once, or not at all if their results are unused. `f` is also called on
the padding of tiles that are loaded across the edge of an array.

The kernel compiles `f` when it compiles, for its target. Redefining `f`, or a
function it calls, compiles the kernel again on its next launch.

!!! warning "Experimental"
    This uses the SIMT preview of CUDA 13.5, which NVIDIA may change or remove
    in any release, and the way it generates tile libraries is not supported by
    NVIDIA. It requires Tile IR bytecode 13.5 and a `tileiras` 13.5.
"""
function simt(f::F; returns::Type) where {F}
    R = returns
    valid = R isa DataType && (R <: SIMTScalar ||
            R <: Tuple && !isempty(R.parameters) &&
            all(T -> T isa DataType && T <: SIMTScalar, R.parameters))
    valid || throw(ArgumentError(
        "simt: `returns` must be a scalar type or a tuple type of them, got $R"))
    simt_captures(F)  # reject what cannot be captured
    return SIMTFunction{F, R}(f)
end

"""
    simt_captures(F) -> Vector{Pair{Vector{Int}, DataType}}

The values a callable of type `F` captures: for every scalar leaf of its fields,
in field order, the path of field indices to it and its type. Ghost fields
contribute nothing.
"""
function simt_captures(@nospecialize(F::Type))
    leaves = Pair{Vector{Int}, DataType}[]
    collect_captures!(leaves, F, Int[], F)
    return leaves
end

function collect_captures!(leaves, @nospecialize(T), path::Vector{Int}, @nospecialize(F))
    T isa DataType && isconcretetype(T) && !ismutabletype(T) || throw(ArgumentError(
        "simt: $F captures a value of type $T, which is not a scalar or an " *
        "immutable struct or tuple of them"))
    if isprimitivetype(T)
        T <: SIMTScalar || throw(ArgumentError(
            "simt: $F captures a value of type $T, which SIMT functions do not support"))
        push!(leaves, copy(path) => T)
    elseif !(isbitstype(T) && sizeof(T) == 0)  # ghosts have no runtime value
        for i in 1:fieldcount(T)
            collect_captures!(leaves, fieldtype(T, i), [path; i], F)
        end
    end
    return leaves
end

# The captured values of `f`, as `simt_captures` orders them.
@generated function simt_capture_values(f)
    values = map(simt_captures(f)) do (path, _)
        foldl((ex, i) -> :(getfield($ex, $i)), path; init=:f)
    end
    return Expr(:tuple, values...)
end

function (g::SIMTFunction{F, R})(args::Vararg{Any, N}) where {F, R, N}
    # as a tuple: a splat of many arguments does not compile
    simt_check_arguments(g, args)
    Intrinsics.simt_call(F, R, simt_capture_values(g.f)..., args...)
end

# Reject arguments a SIMT function cannot be called with, with a constant message.
@generated function simt_check_arguments(::SIMTFunction{F, R}, args::Tuple) where {F, R}
    # inference may not see how many arguments a long tuple holds
    operands = Base.isvatuple(args) ? nothing :
        length(simt_captures(F)) + fieldcount(args) + (R <: Tuple ? fieldcount(R) : 1)
    operands !== nothing && operands <= SIMT_MAX_OPERANDS || return :(throw(ArgumentError($(
        "simt: a call has more operands (captured values, arguments and results) " *
        "than the $SIMT_MAX_OPERANDS supported"))))
    args = fieldtypes(args)
    for (i, T) in enumerate(args)
        S = T <: Tile ? eltype(T) : T
        S <: SIMTScalar && continue
        return :(throw(ArgumentError($("simt: argument $i is of type $T; SIMT functions " *
                                       "take tiles and scalars of $SIMTScalar"))))
    end
    simt_call_shape(args) === nothing || return nothing
    shapes = join(unique(Tuple(T.parameters[2].parameters) for T in args
                         if T <: Tile && T.parameters[2] !== Tuple{}), ", ")
    return :(throw(ArgumentError($("simt: the tile arguments must be 0-dimensional or " *
                                   "have the same shape, got $shapes"))))
end
