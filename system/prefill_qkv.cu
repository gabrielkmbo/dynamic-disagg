// Qwen3 BF16 prefill. Split packed QKV, normalize Q/K and apply NeoX RoPE in one launch.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <c10/macros/Macros.h>
#include <cuda_bf16.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int head_dim = 128;
constexpr int warps_per_block = 4;

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void split_norm_rope(const bf16* __restrict__ packed, const bf16* __restrict__ qw,
        const bf16* __restrict__ kw, const bf16* __restrict__ cos, const bf16* __restrict__ sin,
        const int64_t* __restrict__ positions, bf16* __restrict__ q, bf16* __restrict__ k,
        bf16* __restrict__ v, int64_t rows, int hq, int hk, int64_t rope_rows, float eps) {
    const int lane = threadIdx.x % 32;
    const int heads = hq + 2 * hk;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * warps_per_block + threadIdx.x / 32;
    const int64_t row = index / heads;
    if (row >= rows) return;
    const int head = index % heads;
    const bf16* input = packed + index * head_dim;
    if (head >= hq + hk) {
        bf16* target = v + (row * hk + head - hq - hk) * head_dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) target[lane + j * 32] = input[lane + j * 32];
        return;
    }
    const bool query = head < hq;
    bf16* target = query ? q + (row * hq + head) * head_dim : k + (row * hk + head - hq) * head_dim;
    const bf16* weight = query ? qw : kw;
    float x[4], sums[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(input[lane + j * 32]);
        sums[j] = x[j] * x[j];
    }
    // Keep the same 32-element reduction subtrees and BF16 rounding points as
    // the unfused norm and rotary operations. This also preserves BF16 KV bytes.
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) sums[j] += __shfl_xor_sync(0xffffffff, sums[j], delta);
    }
    const float sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    const float variance = __fadd_rn(__fmul_rn(sum, 1.0f / head_dim), eps);
    float scale;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(scale) : "f"(variance));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = round_bf16(round_bf16(x[j] * scale) * __bfloat162float(weight[lane + j * 32]));
    }
    const int64_t position = positions[row];
    CUDA_KERNEL_ASSERT(position >= 0 && position < rope_rows);
    const int64_t pos = position * head_dim;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        const float rotated = j < 2 ? -x[j + 2] : x[j - 2];
        target[col] = __float2bfloat16_rn(round_bf16(x[j] * __bfloat162float(cos[pos + col])) +
                                          round_bf16(rotated * __bfloat162float(sin[pos + col])));
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> prefill_qkv(const at::Tensor& packed,
        const at::Tensor& qw, const at::Tensor& kw, const at::Tensor& cos, const at::Tensor& sin,
        const at::Tensor& positions, int64_t hq, int64_t hk, double eps) {
    const auto rows = packed.size(0);
    TORCH_CHECK(hq > 0 && hk > 0 && packed.dim() == 2 && packed.size(1) == (hq + 2 * hk) * head_dim,
                "expected packed QKV with 128 channels per head");
    TORCH_CHECK(qw.sizes() == at::IntArrayRef({head_dim}) && qw.sizes() == kw.sizes() &&
                cos.dim() == 2 && cos.size(1) == head_dim && cos.sizes() == sin.sizes(),
                "invalid norm weights or rotary tables");
    for (const at::Tensor* t : {&packed, &qw, &kw, &cos, &sin}) {
        TORCH_CHECK(t->device() == packed.device() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(),
                    "expected contiguous BF16 tensors on one accelerator");
    }
    TORCH_CHECK(positions.device() == packed.device() && positions.scalar_type() == at::kLong &&
                positions.dim() == 1 && positions.numel() == rows && positions.is_contiguous(),
                "expected one contiguous int64 position per token");
    c10::cuda::CUDAGuard guard(packed.device());
    auto q = at::empty({rows, hq, head_dim}, packed.options());
    auto k = at::empty({rows, hk, head_dim}, packed.options());
    auto v = at::empty_like(k);
    const auto ptr = [](const at::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr<at::BFloat16>()); };
    if (rows) {
        const auto blocks = (rows * (hq + 2 * hk) + warps_per_block - 1) / warps_per_block;
        split_norm_rope<<<blocks, warps_per_block * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
            ptr(packed), ptr(qw), ptr(kw), ptr(cos), ptr(sin), positions.data_ptr<int64_t>(),
            ptr(q), ptr(k), ptr(v), rows, hq, hk, cos.size(0), eps);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q, k, v};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cs349e_prefill, m) {
    m.def("qkv(Tensor packed, Tensor qw, Tensor kw, Tensor cos, Tensor sin, Tensor positions, "
          "int hq, int hk, float eps) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(cs349e_prefill, CUDA, m) {
    m.impl("qkv", TORCH_FN(prefill_qkv));
}
