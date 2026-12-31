# Floating-point mode scopes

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

The block can be left early, with `return`, `break`, `continue` or `@goto`;
the code that follows has the mode of the enclosing scope again. Jumping into
the block with `@goto` is an error.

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

    # A `try`/`finally` without a `finally`, with a scope, like `ScopedValues.@with`:
    # lowering leaves the scope wherever control leaves the block.
    Expr(:tryfinally, esc(block), nothing,
         :($(Intrinsics.fpmode_scope)($rm_expr, $ftz_expr)))
end
