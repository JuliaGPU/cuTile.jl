# Foreign calls into NVIDIA's MathDx tile libraries. They are not redistributable, so
# these tests only run when JULIA_CUTILE_TEST_TILELIBS names a directory with
# `cufftdx.tilelib` and `cusolverdx.tilelib`, e.g. the `nvidia/cu13/lib` directory of
# the `nvidia-libmathdx-cu13` Python package.

using FFTW, LinearAlgebra

const TILELIB_DIR = get(ENV, "JULIA_CUTILE_TEST_TILELIBS", "")

if isempty(TILELIB_DIR)
    @info "Skipping foreign call tests: JULIA_CUTILE_TEST_TILELIBS is not set"
elseif !(cuTile.is_simt_preview_version(ct.bytecode_version()) &&
         cuTile.is_simt_preview_version(ct.tileiras_version()))
    @info "Skipping foreign call tests: they need Tile IR bytecode and tileiras 13.5"
else

const CUFFTDX = ct.Tilelib(joinpath(TILELIB_DIR, "cufftdx.tilelib"); version="test")
const CUSOLVERDX = ct.Tilelib(joinpath(TILELIB_DIR, "cusolverdx.tilelib"); version="test")

# Tile shapes, which kernels need as constants
const N, R = 64, 4
const M, B = 8, 4

# `R` transforms of length `N` of interleaved complex numbers: the Julia tile
# `(2, N, R, 1)` is `(1, R, N, 2)` in Tile IR, transformed along axis 2.
function fft_kernel(src::ct.TileArray{Float32,3}, dst::ct.TileArray{Float32,3})
    x = reshape(ct.load(src; index=(1, 1, 1), shape=(2, N, R)), (2, N, R, 1))
    (y,) = ct.foreign_call(CUFFTDX, :fft, (2, 1, R, N, Float32), Tuple{typeof(x)}, x)
    ct.store(dst; index=(1, 1, 1), tile=reshape(y, (2, N, R)))
    return
end

@testset "cuFFTDx" begin
    x = rand(ComplexF32, N, R)
    src = CuArray(reshape(reinterpret(Float32, vec(x)), 2, N, R))
    dst = similar(src)
    ct.launch(fft_kernel, 1, src, dst)
    y = reshape(reinterpret(ComplexF32, vec(Array(dst))), N, R)
    @test y ≈ fft(x, 1)
end

# A batch of `B` Cholesky factorizations of `M`×`M` matrices, with the status of
# each. Tile IR is row-major, so the factor of its lower triangle is the factor of
# the upper triangle of the Julia matrix.
function cholesky_kernel(a::ct.TileArray{Float32,3}, info::ct.TileArray{Int32,1})
    A = ct.load(a; index=(1, 1, 1), shape=(M, M, B))
    status = zeros(Int32, (B,))
    U, status = ct.foreign_call(CUSOLVERDX, :cholesky, ("potrf", "lower", B, M, Float32),
                                Tuple{typeof(A), typeof(status)}, A, status)
    ct.store(a; index=(1, 1, 1), tile=U)
    ct.store(info; index=1, tile=status)
    return
end

@testset "cuSolverDx" begin
    As = [let X = rand(Float32, M, M); X * X' + M * I end for _ in 1:B]
    a = CuArray(stack(As))
    info = CUDA.fill(Int32(-1), B)
    ct.launch(cholesky_kernel, 1, a, info)
    @test Array(info) == zeros(Int32, B)
    U = Array(a)
    for b in 1:B
        @test UpperTriangular(U[:, :, b])' * UpperTriangular(U[:, :, b]) ≈ As[b]
    end
end

end
