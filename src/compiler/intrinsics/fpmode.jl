# Floating-point mode scope intrinsics (@fpmode)

"""
    Intrinsics.fpmode_begin(rounding_mode, flush_to_zero) -> Nothing

Begins an `@fpmode` scope with the given `rounding_mode` and
`flush_to_zero`. Both must be compile-time constants; `nothing` inherits the
setting from the enclosing scope.

`resolve_fpmodes!` gives the operations in the scope its mode and removes the
marker before the other passes run, so it never reaches codegen.
"""
@intrinsic fpmode_begin(rounding_mode, flush_to_zero)

"""
    Intrinsics.fpmode_end() -> Nothing

Ends the innermost `@fpmode` scope. Pairs with [`fpmode_begin`](@ref).
"""
@intrinsic fpmode_end()

tfunc(𝕃, ::typeof(Intrinsics.fpmode_begin), @nospecialize args...) = Nothing
efunc(::typeof(Intrinsics.fpmode_begin), effects::CC.Effects) =
    CC.Effects(effects; effect_free=CC.ALWAYS_FALSE)

tfunc(𝕃, ::typeof(Intrinsics.fpmode_end)) = Nothing
efunc(::typeof(Intrinsics.fpmode_end), effects::CC.Effects) =
    CC.Effects(effects; effect_free=CC.ALWAYS_FALSE)
