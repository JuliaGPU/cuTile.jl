# Tests for dead code elimination (RegionIR's `dce!`) on the pipeline's IR.

using cuTile: R
using cuTile.R: @k_str

@testset "dce — a value computed for a dead loop" begin
    # The loop's exit value of `s` is `pid`, computed before the loop. Once
    # Julia has dropped the dead `s + pid`, the loop does nothing, and DCE
    # removes it, together with what only the loop used.
    spec = ct.ArraySpec{1}(16, true)
    kernel(a) = begin
        pid = ct.bid(1)
        s = pid
        for i in Int32(1):pid
            s = s + pid
            s = pid
        end
        a[pid] = s + pid
        return
    end
    argtypes = Tuple{ct.TileArray{Int32,1,Int32,spec}}

    # Canonicalization turns the loop's `===` test into a pure `cmpi`, the
    # state in which the pipeline reaches DCE.
    ir, _ = only(cuTile.code_structured(kernel, argtypes; optimize=false))
    cuTile.canonicalize!(ir)
    @test any(op -> R.kind(ir, op) == k"scf.for", all_ops(ir))
    R.dce!(ir)
    R.verify(ir)
    @test !any(op -> R.kind(ir, op) == k"scf.for", all_ops(ir))

    @test @filecheck begin
        @check_label "entry"
        @check "store_view_tko"
        code_tiled(kernel, argtypes)
    end
end
