# Tests for `dce_pass!`: dead code elimination on the StructuredIRCode.

using IRStructurizer: Block, ControlFlowOp, blocks, instructions, operands, terminator

# Call `f(block, inst)` for every instruction, nested regions included.
function foreach_inst(f, block::Block)
    for inst in instructions(block)
        f(block, inst)
        stmt = inst[:stmt]
        if stmt isa ControlFlowOp
            foreach(region -> foreach_inst(f, region), blocks(stmt))
        end
    end
end

# Alias statements (`%a = %b`), with the block that holds them.
function alias_insts(sci)
    found = Tuple{Block, Any}[]
    foreach_inst((block, inst) -> inst[:stmt] isa Core.SSAValue && push!(found, (block, inst)),
                 sci.entry)
    return found
end

# SSA values that are read, by an instruction or a terminator, but not defined.
function undefined_uses(sci)
    uses, defs = Set{Int}(), Set{Int}()
    use!(block, x) = for op in operands(block, x)
        op isa Core.SSAValue && push!(uses, op.id)
    end
    use!(sci.entry, terminator(sci.entry))
    foreach_inst(sci.entry) do block, inst
        push!(defs, inst.ssa_idx)
        use!(block, inst)
        if inst[:stmt] isa ControlFlowOp
            for region in blocks(inst[:stmt])
                term = terminator(region)
                term === nothing || use!(region, term)
            end
        end
    end
    return setdiff(uses, defs)
end

@testset "dce — alias of a value computed for a dead loop" begin
    # The structurizer turns the induction variable's exit value into an alias
    # statement (`%a = %b`) whose source is only computed for the loop. Once
    # Julia has dropped the dead `s + pid`, the loop does nothing, and DCE
    # removes it together with the source.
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
    function prepare()
        sci, _ = only(cuTile.code_structured(kernel, argtypes; optimize=false))
        cuTile.canonicalize!(sci)
        return sci
    end

    # the alias is dead, and goes with its source
    sci = prepare()
    @test length(alias_insts(sci)) == 1
    cuTile.dce_pass!(sci)
    @test isempty(undefined_uses(sci))
    @test isempty(alias_insts(sci))

    # a live alias keeps its source alive
    sci = prepare()
    block, inst = only(alias_insts(sci))
    source = inst[:stmt]
    yielded = operands(terminator(block))
    @test length(yielded) == 1
    yielded[1] = Core.SSAValue(inst.ssa_idx)
    cuTile.dce_pass!(sci)
    @test isempty(undefined_uses(sci))
    @test haskey(block, inst.ssa_idx) && haskey(block, source.id)

    @test @filecheck begin
        @check_label "entry"
        @check "store_view_tko"
        code_tiled(kernel, argtypes)
    end
end

@testset "dce — branch that only returns" begin
    # The `||` sends both of its true edges to the store, so the return sits in
    # a nested branch with no other effect. It decides whether the store runs.
    spec = ct.ArraySpec{1}(16, true)
    @test @filecheck begin
        @check_label "entry"
        @check "if"
        @check "if"
        @check "return"
        @check "store_view_tko"
        code_tiled(Tuple{ct.TileArray{Float32,1,Int32,spec}, Float32, Float32}) do a, x, y
            if x > 0f0 || y > 0f0
            else
                return
            end
            ct.store(a, ct.bid(1), ct.load(a, ct.bid(1), (16,)))
            return
        end
    end
end
