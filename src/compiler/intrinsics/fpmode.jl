# Floating-point mode scope intrinsic (@fpmode)

# Not an `@intrinsic`, as `@fpmode` also has to work outside of a kernel, where
# entering the current scope changes nothing.
@eval Intrinsics @noinline fpmode_scope(rounding_mode, flush_to_zero) = Core.current_scope()

@doc """
    Intrinsics.fpmode_scope(rounding_mode, flush_to_zero)

The scope that `@fpmode` runs its block in. Both settings must be compile-time
constants; `nothing` inherits the setting from the enclosing scope.

`resolve_fpmodes!` gives the operations in the scope its mode and removes the
scope before structurization, so it never reaches codegen.
""" Intrinsics.fpmode_scope

# Not a singleton type, or inference would replace the call with its instance.
tfunc(𝕃, ::typeof(Intrinsics.fpmode_scope), @nospecialize args...) =
    Union{Nothing, Base.ScopedValues.Scope}
