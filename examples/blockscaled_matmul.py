#!/usr/bin/env python3
"""
Block-scaled matrix multiplication example - cuTile Python

Combines cuTile Python's BlockScaledMatMul.py (MXFP8) and NVFP4ScaledMatMul.py (NVFP4)
samples into one kernel, with the harness the other examples use.
"""

# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import cuda.tile as ct
import nvtx

ConstInt = ct.Constant[int]

FORMATS = {
    # name: block size
    "mxfp8": 32,  # float8_e4m3fn elements, float8_e8m0fnu scales
    "nvfp4": 16,  # float4_e2m1fn elements (packed in bytes), float8_e4m3fn scales
}


def swizzle_32_4_4(scale):
    '''
    Prepare the original scale tensor to align with the expected tmem layout.
    With the innermost dimensions being (m1=32, m2=4, k1=4), and the outer dimensions
    being (m0=(M // (m1 * m2)), k0=(K_s // k1)).

    Reference: PTX ISA tcgen05.mma scale factor layout.
    https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x
    '''
    m1, m2, k1 = 32, 4, 4

    M, K_s = scale.shape
    m0 = M // (m1 * m2)
    k0 = K_s // k1
    scale = scale.reshape(m0, m2, m1, k0, k1).permute(0, 3, 2, 1, 4).contiguous()
    return scale.reshape(m0, k0, 32, 16)


def block_quantize_f8e4m3fn_f8e8m0fnu(x: torch.Tensor, block_size: int):
    F8E4M3FN_MAX = 448

    x_block = x.reshape(*x.shape[:-1], x.shape[-1] // block_size, block_size)
    block_amax = x_block.abs().amax(dim=-1, keepdim=True)
    block_scale = block_amax / F8E4M3FN_MAX
    block_scale = torch.pow(2.0, torch.ceil(torch.log2(block_scale)))
    block_scale_fp8 = block_scale.to(torch.float8_e8m0fnu)
    effective_block_scale = block_scale_fp8.to(x.dtype)

    x_block_scaled = x_block / torch.where(effective_block_scale == 0,
                                           torch.ones_like(effective_block_scale),
                                           effective_block_scale)
    x_block_scaled = x_block_scaled.to(torch.float8_e4m3fn).reshape(x.shape)
    block_scale_fp8 = block_scale_fp8.squeeze(-1)
    return x_block_scaled, block_scale_fp8, torch.ones(1, device=x.device)


def block_quantize_f4e2m1fn_f8e4m3fn(x: torch.Tensor, block_size: int):
    F4E2M1FN_MAX = 6
    F8E4M3FN_MAX = 448

    x_block = x.reshape(*x.shape[:-1], x.shape[-1] // block_size, block_size)
    block_amax = x_block.abs().amax(dim=-1, keepdim=True)
    global_amax = x.abs().amax()
    global_scale = global_amax / (F4E2M1FN_MAX * F8E4M3FN_MAX)
    block_scale = block_amax / (F4E2M1FN_MAX * torch.where(global_scale == 0,
                                                           torch.ones_like(global_scale),
                                                           global_scale))

    block_scale_fp8 = block_scale.to(torch.float8_e4m3fn)
    effective_block_scale = block_scale_fp8.to(x.dtype)
    effective_block_scale *= global_scale
    x_block_scaled = x_block / torch.where(effective_block_scale == 0,
                                           torch.ones_like(effective_block_scale),
                                           effective_block_scale)

    x_block_scaled_fp4_bits_packed = pack_e2m1(x_block_scaled)
    x_block_scaled = x_block_scaled_fp4_bits_packed.reshape(*x.shape[:-1], x.shape[-1] // 2)
    block_scale_fp8 = block_scale_fp8.squeeze(-1)
    return x_block_scaled, block_scale_fp8, global_scale.view((1,))


def pack_e2m1(x: torch.Tensor) -> torch.Tensor:
    """
    Input shape:  (..., K)
    Output shape: (..., K // 2)
    """
    assert x.dtype == torch.float32
    assert x.shape[-1] % 2 == 0

    mag = x.abs()

    lookup = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    midpoints = ((i + j) / 2 for i, j in zip(lookup[:-1], lookup[1:]))

    # the alternating > and >= comparisons select the even encoding
    # when a value lies exactly halfway between two values (round to nearest even encoding)
    encoding = 0
    for index, e in enumerate(midpoints):
        if index % 2:
            encoding += (mag >= e).to(torch.uint8)
        else:
            encoding += (mag > e).to(torch.uint8)

    # add the E2M1 sign bit
    encoding |= torch.signbit(x).to(torch.uint8) << 3

    # pack two E2M1 values into each byte
    packed = encoding[..., 0::2] | (encoding[..., 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2)


def unpack_e2m1_bytes_to_float(fp4_bytes: torch.Tensor) -> torch.Tensor:
    lookup = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=fp4_bytes.device,
    )
    low = fp4_bytes & 0x0F
    high = (fp4_bytes >> 4) & 0x0F
    low_values = lookup[(low & 0x7).long()]
    high_values = lookup[(high & 0x7).long()]
    low_values = torch.where((low & 0x8) != 0, -low_values, low_values)
    high_values = torch.where((high & 0x8) != 0, -high_values, high_values)
    values = torch.empty(
        (*fp4_bytes.shape[:-1], fp4_bytes.shape[-1] * 2),
        dtype=torch.float32,
        device=fp4_bytes.device,
    )
    values[..., 0::2] = low_values
    values[..., 1::2] = high_values
    return values


def swizzle_2d(M, N, tm, tn, GROUP_SIZE_M):
    # Get the global IDs of the current block in a 1D grid.
    bid = ct.bid(0)
    num_bid_m = ct.cdiv(M, tm)
    num_bid_n = ct.cdiv(N, tn)
    num_bid_in_group = GROUP_SIZE_M * num_bid_n
    group_id = bid // num_bid_in_group
    first_bid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_bid_m - first_bid_m, GROUP_SIZE_M)
    bid_m = first_bid_m + (bid % group_size_m)
    bid_n = (bid % num_bid_in_group) // group_size_m
    return bid_m, bid_n


def unswizzle_32_4_4(tile_swizzled_scale):
    '''
    Kernel-side inverse of ``swizzle_32_4_4``: take a tile loaded
    from the host swizzled scale tensor and recover the ``(M, K_s)``
    view that ``ct.mma_scaled`` expects.
    '''
    m1, m2, k1 = 32, 4, 4
    m0, k0, _, _ = tile_swizzled_scale.shape

    return (tile_swizzled_scale.reshape((m0, k0, m1, m2, k1))
                               .permute((0, 3, 2, 1, 4))
                               .reshape((m0 * m2 * m1, k0 * k1)))


def k_cols(A, tk: ConstInt):
    # Columns of an operand that hold tk elements along K: packed FP4 has two per byte.
    if A.dtype == ct.uint8:
        return tk // 2
    else:
        return tk


def load_operand(A, bid, k, tx: ConstInt, tk: ConstInt):
    if A.dtype == ct.uint8:
        a = ct.load(A, index=(bid, k), shape=(tx, tk // 2), padding_mode=ct.PaddingMode.ZERO)
        return ct.unpack_from_bytes(a.reshape((-1,)), ct.float4_e2m1fn).reshape((tx, tk))
    else:
        return ct.load(A, index=(bid, k), shape=(tx, tk), padding_mode=ct.PaddingMode.ZERO)


def load_scale(A_scale, bid, k, tx: ConstInt, tks: ConstInt):
    if len(A_scale.shape) == 2:
        return ct.load(A_scale, index=(bid, k), shape=(tx, tks), padding_mode=ct.PaddingMode.ZERO)
    else:
        swizzled = ct.load(A_scale, index=(bid, k, 0, 0), shape=(tx // 32 // 4, tks // 4, 32, 16),
                           padding_mode=ct.PaddingMode.ZERO)
        return unswizzle_32_4_4(swizzled)


@ct.kernel
def blockscaled_matmul_kernel(A, A_scale, B, B_scale, alpha, C,
                              tm: ConstInt, tn: ConstInt, tk: ConstInt, block_size: ConstInt):
    """
    Computes C = alpha * (A * A_scale) @ (B * B_scale).T, accumulating in float32.
    A is (M, K) and B is (N, K), or (M, K // 2) and (N, K // 2) bytes of packed FP4 values.
    Scales are 2D (M, K // block_size), or swizzled by `swizzle_32_4_4`.
    """
    GROUP_SIZE_M = 8
    M = C.shape[0]
    N = C.shape[1]
    bidx, bidy = swizzle_2d(M, N, tm, tn, GROUP_SIZE_M)
    tks = tk // block_size

    num_tiles_k = ct.num_tiles(A, axis=1, shape=(tm, k_cols(A, tk)))
    accumulator = ct.full((tm, tn), 0, dtype=ct.float32)

    for k in range(num_tiles_k):
        a = load_operand(A, bidx, k, tm, tk)
        a_scale = load_scale(A_scale, bidx, k, tm, tks)
        b = load_operand(B, bidy, k, tn, tk).permute((1, 0))
        b_scale = load_scale(B_scale, bidy, k, tn, tks).permute((1, 0))
        accumulator = ct.mma_scaled(a, a_scale, b, b_scale, accumulator)

    accumulator = accumulator * ct.load(alpha, index=(0,), shape=(1,))
    ct.store(C, index=(bidx, bidy), tile=accumulator)


#=============================================================================
# Example harness
#=============================================================================

def quantize(x, fmt):
    block_size = FORMATS[fmt]
    if fmt == "mxfp8":
        return block_quantize_f8e4m3fn_f8e8m0fnu(x, block_size)
    else:
        return block_quantize_f4e2m1fn_f8e4m3fn(x, block_size)


def prepare(*, benchmark: bool = False, M: int = None, N: int = None, K: int = None,
            fmt: str = "mxfp8", swizzle: bool = True):
    """Allocate, initialize and quantize data for block-scaled matmul."""
    if M is None:
        M = 4096 if benchmark else 512
    if N is None:
        N = 4096 if benchmark else 512
    if K is None:
        K = 4096 if benchmark else 768
    X = torch.rand((M, K), device="cuda")
    Y = torch.rand((N, K), device="cuda")
    A, A_scale, A_global = quantize(X, fmt)
    B, B_scale, B_global = quantize(Y, fmt)
    return {
        "X": X, "Y": Y,
        "A": A, "B": B,
        "A_scale": A_scale, "B_scale": B_scale,
        "alpha": A_global * B_global,
        "C": torch.empty((M, N), device="cuda", dtype=torch.float32),
        "fmt": fmt, "swizzle": swizzle,
        "M": M, "N": N, "K": K,
    }


def run(data, *, tm: int = 128, tn: int = 128, tk: int = 128, nruns: int = 1, warmup: int = 0):
    """Run the block-scaled matmul kernel with timing."""
    A, B, C = data["A"], data["B"], data["C"]
    if data["fmt"] == "nvfp4":
        A, B = A.view(torch.uint8), B.view(torch.uint8)
    A_scale, B_scale = data["A_scale"], data["B_scale"]
    M, N = data["M"], data["N"]
    block_size = FORMATS[data["fmt"]]
    if data["swizzle"]:
        if tm % 128 or tn % 128 or tk % (4 * block_size):
            raise ValueError("swizzled scales need tm and tn divisible by 128 "
                             f"and tk by {4 * block_size}")
        A_scale, B_scale = swizzle_32_4_4(A_scale), swizzle_32_4_4(B_scale)

    grid = (ct.cdiv(M, tm) * ct.cdiv(N, tn), 1, 1)
    stream = torch.cuda.current_stream()
    args = (A, A_scale, B, B_scale, data["alpha"], C, tm, tn, tk, block_size)

    ct.launch(stream, grid, blockscaled_matmul_kernel, args)
    for _ in range(warmup):
        ct.launch(stream, grid, blockscaled_matmul_kernel, args)
    torch.cuda.synchronize()

    times = []
    with nvtx.annotate("cuTile"):
        for i in range(nruns):
            with nvtx.annotate(f"run {i + 1}"):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                ct.launch(stream, grid, blockscaled_matmul_kernel, args)
                end.record(stream)
                end.synchronize()
                times.append(start.elapsed_time(end))  # ms

    return {"C": C, "times": times}


def dequantize(Q, Q_scale, fmt):
    block_size = FORMATS[fmt]
    if fmt == "nvfp4":
        values = unpack_e2m1_bytes_to_float(Q.view(torch.uint8))
    else:
        values = Q.to(torch.float32)
    return values * torch.repeat_interleave(Q_scale.to(torch.float32), block_size, dim=1)


def dequantized_product(data):
    fmt = data["fmt"]
    return data["alpha"] * (dequantize(data["A"], data["A_scale"], fmt) @
                            dequantize(data["B"], data["B_scale"], fmt).T)


def verify(data, result):
    """Verify against the dequantized and the unquantized products."""
    C = result["C"]
    torch.testing.assert_close(C, dequantized_product(data), atol=1e-4, rtol=1e-3)
    # Quantization error dominates the difference with the unquantized product.
    unquantized = data["X"] @ data["Y"].T
    assert torch.linalg.norm(C - unquantized) <= 0.05 * torch.linalg.norm(unquantized)


def supported():
    """Block-scaled MMA needs Blackwell."""
    return torch.cuda.get_device_capability()[0] >= 10


def metric(data):
    """Return (total_flops, unit) for throughput calculation."""
    # 2*M*N*K FLOPs (multiply-add = 2 ops)
    return 2 * data["M"] * data["N"] * data["K"], "TFLOPS"


#=============================================================================
# Reference implementations for benchmarking
#=============================================================================

def run_others(data, *, nruns: int = 1, warmup: int = 0):
    """Run cuBLASLt's block-scaled GEMM (through torch._scaled_mm) for comparison."""
    A, B = data["A"], data["B"]
    # cuBLASLt takes block scales in the swizzled layout.
    A_scale = swizzle_32_4_4(data["A_scale"]).flatten()
    B_scale = swizzle_32_4_4(data["B_scale"]).flatten()

    # NVFP4's alpha is applied outside the timed GEMM; the cuTile kernel fuses it.
    def gemm():
        return torch._scaled_mm(A, B.T, A_scale, B_scale, out_dtype=torch.float32)

    torch.testing.assert_close(gemm() * data["alpha"], dequantized_product(data),
                               atol=1e-4, rtol=1e-3)

    for _ in range(warmup):
        gemm()
    torch.cuda.synchronize()

    stream = torch.cuda.current_stream()
    times = []
    with nvtx.annotate("cuBLASLt"):
        for i in range(nruns):
            with nvtx.annotate(f"run {i + 1}"):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                gemm()
                end.record(stream)
                end.synchronize()
                times.append(start.elapsed_time(end))

    return {"cuBLASLt": times}


#=============================================================================
# Main
#=============================================================================

def test_blockscaled_matmul(M, N, K, fmt, swizzle=True, name=None):
    """Test block-scaled matmul with given parameters."""
    name = name or f"block-scaled matmul ({M}x{K}) @ ({N}x{K}).T, {fmt}" + \
        (" (swizzled)" if swizzle else "")
    print(f"--- {name} ---")
    data = prepare(M=M, N=N, K=K, fmt=fmt, swizzle=swizzle)
    result = run(data)
    verify(data, result)
    print("  passed")


def main():
    print("--- cuTile Block-Scaled Matrix Multiplication Examples ---\n")

    if not supported():
        print("Skipped: needs a Blackwell GPU (sm_100 or newer)")
        return

    for fmt in FORMATS:
        for swizzle in (False, True):
            test_blockscaled_matmul(512, 512, 768, fmt, swizzle)
    # Partial output tiles and a partial last K tile.
    for fmt in FORMATS:
        test_blockscaled_matmul(144, 176, 160, fmt, swizzle=False)
    test_blockscaled_matmul(256, 384, 192, "nvfp4")

    print("\n--- All block-scaled matmul examples completed ---")


if __name__ == "__main__":
    main()
