# cuTile's rules for the IR once scalar elimination has converted it (`TileLayer`), which
# `verify` checks in place of Julia's.

using cuTile: R, Tile
using cuTile.R: @k_str, Literal, if!, yield!, return!, arguments

# `if c {} else {}` on an argument of type `c`, or on `c` if it is a literal, converted
# (verified as built: `DEBUG`).
function branch_on(c)
    return hand_ir(Any[Any, c isa Literal ? Any : c]) do ir, b
        R.setlayer!(ir, ct.TileLayer())
        if!(b, c isa Literal ? c : arguments(ir, R.ROOT)[2]) do t, e, _
            yield!(t)
            yield!(e)
        end
        return!(b, Literal(nothing))
    end
end

@testset "a branch is on a truth value" begin
    messages(ir) = [i.message for i in R.verify(ir; throw = false)]
    # a `Bool` tile of any shape (a shaped one until if-conversion), or a `Bool` kernel
    # argument, which Julia's rule would refuse as a tile
    @test isempty(messages(branch_on(Tile{Bool, Tuple{}})))
    @test isempty(messages(branch_on(Tile{Bool, Tuple{16}})))
    @test isempty(messages(branch_on(Bool)))
    # a literal, quoted or not (a lift replaces a `Bool` phi with one input by its input)
    @test isempty(messages(branch_on(Literal(true))))
    @test isempty(messages(branch_on(Literal(QuoteNode(false)))))
    @test_throws "not a Bool tile" branch_on(Literal(1))
    @test_throws "not a Bool tile" branch_on(Tile{Int32, Tuple{}})
end

@testset "a loop goes on while a truth value says so" begin
    ir = first(only(R.code_structured(Tuple{Int}; profile = :single_exit) do n
        i = 0
        while i * i < n
            i += 1
        end
        return i
    end))
    cond = only(filter(op -> R.kind(ir, op) == k"scf.condition", all_ops(ir)))
    c = R.operand(ir, cond, :cond)
    converted(T) = R.batch!(() -> (R.setlayer!(ir, ct.TileLayer()); R.settype!(ir, c, T)), ir)
    converted(Tile{Bool, Tuple{}})
    # a shaped one too, which codegen reports: a loop in a function lifted over a tile
    # cannot depend on the element's value
    converted(Tile{Bool, Tuple{16}})
    @test_throws "not a Bool tile" converted(Tile{Int32, Tuple{}})
end

const EXPR_CONSTANT = :(error("evaluated"))
const REF_CONSTANT = GlobalRef(@__MODULE__, :UNDEFINED_NAME)
const QUOTE_CONSTANT = QuoteNode(1)
const INT_CONSTANT = 3

@testset "scalar elimination forwards a constant that is data" begin
    # `pi(x)` or a value statement `x` used twice: forwarding `x` to both uses evaluates
    # it twice when Julia evaluates it where it is used (an expression), and not at all
    # once unused. Returns what the statement keeps (nothing once forwarded) and what its
    # two users take.
    function forwarded(k, x)
        local users
        ir = hand_ir(Any[Any]) do ir, b
            v = R.value!(b, k, x; type = Any,
                         (k == k"julia.pi" ? (; attributes = (; type = Any)) : (;))...)
            users = [R.add!(b, k"julia.call", GlobalRef(Core, :tuple), v; types = (Any,))
                     for _ in 1:2]
            return!(b, Literal(nothing))
        end
        ct.convert_calls!(ir)
        kept = [R.operand(ir, op, :value) for op in all_ops(ir) if R.kind(ir, op) == k]
        return (isempty(kept) ? nothing : only(kept)), [only(ct.R.operands(ir, u, :args)) for u in users]
    end
    g(name) = GlobalRef(@__MODULE__, name)
    for k in (k"julia.pi", k"julia.value")
        @test forwarded(k, Literal(1)) == (nothing, [Literal(1), Literal(1)])
        # (Julia 1.11 reads a constant global in a statement of its own)
        @test forwarded(k, g(:INT_CONSTANT)) == (nothing, [Literal(3), Literal(3)])
        kept, args = forwarded(k, Literal(EXPR_CONSTANT))
        @test kept.value == EXPR_CONSTANT && all(a -> a isa R.Value, args)
        # a constant global whose value is an expression, a global or a quoted value
        # stays the global
        for name in (:EXPR_CONSTANT, :REF_CONSTANT, :QUOTE_CONSTANT)
            kept, args = forwarded(k, g(name))
            @test kept == g(name) && all(a -> a isa R.Value, args)
        end
    end
    # the same for an operand of any operation
    ir = hand_ir(Any[Any]) do ir, b
        for name in (:EXPR_CONSTANT, :INT_CONSTANT)
            R.add!(b, k"julia.call", GlobalRef(Core, :tuple), g(name); types = (Any,))
        end
        return!(b, Literal(nothing))
    end
    ct.convert_calls!(ir)
    @test [only(ct.R.operands(ir, op, :args)) for op in all_ops(ir) if ct.callee(ir, op) === tuple] ==
          [g(:EXPR_CONSTANT), Literal(3)]
end

@testset "a value that is never returned keeps its type" begin
    # `Union{}` is a subtype of every scalar type, but promoting it to a tile would hide
    # that the call making it never returns from DCE, which keeps such a call.
    local v
    ir = hand_ir(Any[Any]) do ir, b
        v = R.value!(b, k"julia.call", GlobalRef(Base, :error), Literal("never");
                     type = Union{})
        R.unreachable!(b)
    end
    ct.promote_scalar_types!(ir)
    @test R.type(ir, v) === Union{}
end
