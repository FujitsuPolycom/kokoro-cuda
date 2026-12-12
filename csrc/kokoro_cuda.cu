// kokoro_cuda.cu - SM80+ WMMA Tensor-Core & DSP CUDA Kernels for Kokoro-82M
//
// Self-contained device kernels requiring zero external CUDA libraries
// (no cuDNN, no cuBLAS, no cuFFT, no TensorRT).
//
// Targets SM80+ (Ampere, Orin SM87, Ada SM89, Hopper SM90, Blackwell SM100/SM120).
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "kokoro_cuda.cu requires SM80+ (__CUDA_ARCH__ >= 800)"
#endif

using namespace nvcuda;

// ============================================================================
// 1. WMMA Tensor-Core FP16 GEMM kernels (SM80+)
//    BM=64, BN=64, 4 warps (128 threads), 2x2 WMMA 16x16x16 per warp
// ============================================================================

// C[M, N] = A[M, K] @ B[K, N] + bias (bias_mode: 0=none, 1=row bias[m], 2=col bias[n])
// C_stride: row stride of C in elements (supports tiled Conv1d writing directly into [C_out, L_total])
extern "C" __global__ void wmma_gemm_nn_f16_f32(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K,
    int C_stride, int C_col_off,
    int bias_mode, int add_c)
{
    const int BM = 64, BN = 64, BK = 32;
    __shared__ union {
        struct {
            __half As[64][40];
            __half Bs[32][72];
        } ab;
        float Cs[64][68];
    } smem;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int wy = warp_id >> 1;
    int wx = warp_id & 1;

    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    bool full_m = (bm + BM <= M);
    bool full_n = (bn + BN <= N);
    bool a_aligned = (((uintptr_t)A & 7U) == 0);
    bool b_aligned = (((uintptr_t)B & 7U) == 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        bool full_k = (k0 + BK <= K);
        // Load A tile [64, 32] = 2048 halfs (16 per thread, or 4 x half4)
        if (full_m && full_k && a_aligned && ((K & 3) == 0)) {
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int q = tid + step * 128; // 0..511 (64 rows x 8 half4s)
                int r = q >> 3;
                int c4 = (q & 7) << 2;
                *reinterpret_cast<uint2*>(&smem.ab.As[r][c4]) =
                    *reinterpret_cast<const uint2*>(&A[(size_t)(bm + r) * K + (k0 + c4)]);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < BM * BK; idx += 128) {
                int r = idx >> 5;
                int c = idx & 31;
                int gm = bm + r;
                int gk = k0 + c;
                smem.ab.As[r][c] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : __float2half(0.0f);
            }
        }
        // Load B tile [32, 64] = 2048 halfs (16 per thread, or 4 x half4)
        if (full_k && full_n && b_aligned && ((N & 3) == 0)) {
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int q = tid + step * 128; // 0..511 (32 rows x 16 half4s)
                int r = q >> 4;
                int c4 = (q & 15) << 2;
                *reinterpret_cast<uint2*>(&smem.ab.Bs[r][c4]) =
                    *reinterpret_cast<const uint2*>(&B[(size_t)(k0 + r) * N + (bn + c4)]);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < BK * BN; idx += 128) {
                int r = idx >> 6;
                int c = idx & 63;
                int gk = k0 + r;
                int gn = bn + c;
                smem.ab.Bs[r][c] = (gk < K && gn < N) ? B[(size_t)gk * N + gn] : __float2half(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(fa[i], &smem.ab.As[wy * 32 + i * 16][ks], 40);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(fb[j], &smem.ab.Bs[ks][wx * 32 + j * 16], 72);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&smem.Cs[wy * 32 + i * 16][wx * 32 + j * 16], acc[i][j], 68, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        int gm = bm + r;
        int gn = bn + c;
        if (gm < M && gn < N) {
            float v = smem.Cs[r][c];
            if (bias_mode == 1) v += bias[gm];
            else if (bias_mode == 2) v += bias[gn];
            size_t out_idx = (size_t)gm * C_stride + (C_col_off + gn);
            if (add_c) v += C[out_idx];
            C[out_idx] = v;
        }
    }
}

// C[M, N] = A[M, K] @ B[N, K]^T + bias (B is row-major [N, K])
extern "C" __global__ void wmma_gemm_nt_f16_f32(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K,
    int bias_mode, int add_c)
{
    const int BM = 64, BN = 64, BK = 16;
    __shared__ union {
        struct {
            __half As[64][24];
            __half Bs[64][24];
        } ab;
        float Cs[64][68];
    } smem;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int wy = warp_id >> 1;
    int wx = warp_id & 1;

    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int idx = tid; idx < BM * BK; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gm = bm + r;
            int gk = k0 + c;
            smem.ab.As[r][c] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : __float2half(0.0f);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gn = bn + r;
            int gk = k0 + c;
            smem.ab.Bs[r][c] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : __float2half(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            wmma::load_matrix_sync(fa[i], &smem.ab.As[wy * 32 + i * 16][0], 24);
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::load_matrix_sync(fb[j], &smem.ab.Bs[wx * 32 + j * 16][0], 24);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&smem.Cs[wy * 32 + i * 16][wx * 32 + j * 16], acc[i][j], 68, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        int gm = bm + r;
        int gn = bn + c;
        if (gm < M && gn < N) {
            float v = smem.Cs[r][c];
            if (bias_mode == 1) v += bias[gm];
            else if (bias_mode == 2) v += bias[gn];
            if (add_c) v += C[(size_t)gm * N + gn];
            C[(size_t)gm * N + gn] = v;
        }
    }
}

// Small GEMV for AdaIN style projections: y[M] = W[M, K] @ x[K] + bias[M] (K=128)
extern "C" __global__ void gemv_f16_f32(
    const __half* __restrict__ W,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M, int K)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float sum = bias ? bias[m] : 0.0f;
    const __half* row = W + (size_t)m * K;
    for (int k = 0; k < K; ++k) {
        sum = fmaf(__half2float(row[k]), x[k], sum);
    }
    y[m] = sum;
}

// ============================================================================
// 2. Conversions, Transpose, Concat, Gather, Embeddings
// ============================================================================

extern "C" __global__ void f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

extern "C" __global__ void f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Copy slice of [C, L_total] starting at col_off of width L_tile into FP16 [C, L_tile]
extern "C" __global__ void copy_slice_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst,
    int C, int L_total, int col_off, int L_tile)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * L_tile) return;
    int c = (int)(idx / L_tile);
    int l = (int)(idx % L_tile);
    dst[idx] = __float2half(src[(size_t)c * L_total + col_off + l]);
}

extern "C" __global__ void transpose_2d_f32(const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[c * rows + r] = src[idx];
}

// Gather along last dim: src [C, N], aln_idx [T] -> dst [C, T]
extern "C" __global__ void gather_cols_f32(const float* __restrict__ src, const int* __restrict__ aln_idx, float* __restrict__ dst, int C, int N, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T) return;
    int c = idx / T;
    int t = idx % T;
    dst[idx] = src[c * N + aln_idx[t]];
}

// Gather along rows: src [N, D], aln_idx [T] -> dst [T, D]
extern "C" __global__ void gather_rows_f32(const float* __restrict__ src, const int* __restrict__ aln_idx, float* __restrict__ dst, int D, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    dst[idx] = src[aln_idx[t] * D + d];
}

// Concat [N, D1] and broadcast style [D2] -> [N, D1+D2]
extern "C" __global__ void concat_style_rows_f32(const float* __restrict__ x, const float* __restrict__ s, float* __restrict__ out, int N, int D1, int D2) {
    int D = D1 + D2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int n = idx / D;
    int d = idx % D;
    out[idx] = (d < D1) ? x[n * D1 + d] : s[d - D1];
}

// ALBERT embedding: word[ids[n]] + pos[n] + tok_type[0] -> [N, 128]
extern "C" __global__ void albert_embed_f16_f32(
    const int* __restrict__ ids,
    const __half* __restrict__ word_emb,
    const __half* __restrict__ pos_emb,
    const __half* __restrict__ tok_emb,
    float* __restrict__ out,
    int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;
    int n = idx / D;
    int d = idx % D;
    int id = ids[n];
    float v = __half2float(word_emb[id * D + d])
            + __half2float(pos_emb[n * D + d])
            + __half2float(tok_emb[d]);
    out[idx] = v;
}

// TextEncoder embedding: word[ids[n]] -> transposed [D, N]
extern "C" __global__ void embed_transposed_f16_f32(
    const int* __restrict__ ids,
    const __half* __restrict__ emb,
    float* __restrict__ out,
    int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D * N) return;
    int d = idx / N;
    int n = idx % N;
    out[idx] = __half2float(emb[ids[n] * D + d]);
}

// ============================================================================
// 3. Normalization, Activations, Elementwise
// ============================================================================

extern "C" __global__ void layernorm_rows_f32(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int N, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float sm[256];

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = x[row * D + d] + (res ? res[row * D + d] : 0.0f);
        out[row * D + d] = v;
        sum += v;
    }
    sm[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)D;
    __syncthreads();

    float vsum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = out[row * D + d] - mean;
        vsum += diff * diff;
    }
    sm[tid] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sm[0] / (float)D + eps);

    for (int d = tid; d < D; d += blockDim.x) {
        float v = (out[row * D + d] - mean) * inv_std;
        if (gamma) v = v * gamma[d] + beta[d];
        out[row * D + d] = v;
    }
}

extern "C" __global__ void adalayernorm_rows_f32(
    const float* __restrict__ x,
    const float* __restrict__ style_proj,
    float* __restrict__ out,
    int N, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    __shared__ float sm[256];

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += x[row * D + d];
    sm[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)D;
    __syncthreads();

    float vsum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = x[row * D + d] - mean;
        vsum += diff * diff;
    }
    sm[tid] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sm[0] / (float)D + eps);

    for (int d = tid; d < D; d += blockDim.x) {
        float v = (x[row * D + d] - mean) * inv_std;
        out[row * D + d] = (1.0f + style_proj[d]) * v + style_proj[D + d];
    }
}

extern "C" __global__ void layernorm_cols_lrelu_f32(
    float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int C, int N, float eps, float neg_slope)
{
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    __shared__ float sm[256];

    float sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) sum += x[c * N + n];
    sm[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)C;
    __syncthreads();

    float vsum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float diff = x[c * N + n] - mean;
        vsum += diff * diff;
    }
    sm[tid] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sm[0] / (float)C + eps);

    for (int c = tid; c < C; c += blockDim.x) {
        float v = (x[c * N + n] - mean) * inv_std * gamma[c] + beta[c];
        if (v < 0.0f) v *= neg_slope;
        x[c * N + n] = v;
    }
}

// Fused AdaIN1d + optional activation for channel-first x[C, L] (pure FP32 two-pass):
// act_mode: 0=none, 1=LeakyReLU(0.2), 2=Snake1d(alpha[c])
extern "C" __global__ void adain1d_fused_f32(
    const float* __restrict__ x,
    const float* __restrict__ style_proj,
    const float* __restrict__ alpha,
    float* __restrict__ out,
    int C, int L, int act_mode)
{
    int c = blockIdx.x;
    if (c >= C) return;
    int tid = threadIdx.x;
    __shared__ float sm[256];

    const float* row = x + (size_t)c * L;
    float* dst = out + (size_t)c * L;

    float sum = 0.0f;
    for (int l = tid; l < L; l += blockDim.x) sum += row[l];
    sm[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)L;
    __syncthreads();

    float vsum = 0.0f;
    for (int l = tid; l < L; l += blockDim.x) {
        float diff = row[l] - mean;
        vsum = fmaf(diff, diff, vsum);
    }
    sm[tid] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sm[0] / (float)L + 1e-5f);
    float scale = (1.0f + style_proj[c]) * inv_std;
    float shift = style_proj[C + c] - scale * mean;
    float a = (act_mode == 2 && alpha) ? alpha[c] : 1.0f;
    float inv_a = (act_mode == 2 && alpha) ? (1.0f / a) : 1.0f;

    for (int l = tid; l < L; l += blockDim.x) {
        float v = fmaf(row[l], scale, shift);
        if (act_mode == 1) {
            if (v < 0.0f) v *= 0.2f;
        } else if (act_mode == 2) {
            float sv = __sinf(a * v);
            v = fmaf(inv_a, sv * sv, v);
        }
        dst[l] = v;
    }
}

extern "C" __global__ void gelu_new_inplace_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    const float k = 0.7978845608028654f;
    float t = tanhf(k * (v + 0.044715f * v * v * v));
    x[i] = 0.5f * v * (1.0f + t);
}

extern "C" __global__ void leaky_relu_f32(const float* __restrict__ src, float* __restrict__ dst, int n, float neg_slope) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = src[i];
    dst[i] = (v < 0.0f) ? (v * neg_slope) : v;
}

extern "C" __global__ void add_scaled_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (a[i] + b[i]) * scale;
}

extern "C" __global__ void scale_inplace_f32(float* __restrict__ x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] *= scale;
}

// ============================================================================
// 4. ALBERT Multi-Head Self-Attention (12 heads, head_dim=64, N <= 512)
// ============================================================================

extern "C" __global__ void albert_attention_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int N, int num_heads, int head_dim)
{
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int tid = threadIdx.x;
    int D = num_heads * head_dim;
    int h_off = h * head_dim;

    __shared__ float scores[512];
    __shared__ float q_vec[64];
    __shared__ float s_sum;

    q_vec[tid] = Q[qi * D + h_off + tid];
    __syncthreads();

    for (int kj = tid; kj < N; kj += 64) {
        const float* k_ptr = K + kj * D + h_off;
        float dot = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 64; ++d) dot = fmaf(q_vec[d], k_ptr[d], dot);
        scores[kj] = dot * 0.125f;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e30f;
        for (int kj = 0; kj < N; ++kj) if (scores[kj] > mx) mx = scores[kj];
        float sm = 0.0f;
        for (int kj = 0; kj < N; ++kj) {
            float e = expf(scores[kj] - mx);
            scores[kj] = e;
            sm += e;
        }
        s_sum = 1.0f / sm;
    }
    __syncthreads();

    float inv_sum = s_sum;
    float acc = 0.0f;
    for (int kj = 0; kj < N; ++kj) {
        acc = fmaf(scores[kj] * inv_sum, V[kj * D + h_off + tid], acc);
    }
    out[qi * D + h_off + tid] = acc;
}

// ============================================================================
// 5. Persistent Single-Launch BiLSTM Recurrence (2 blocks: fwd & bwd, H=256)
// ============================================================================

extern "C" __global__ void bilstm_recurrence_h256(
    const float* __restrict__ gates_fwd,
    const float* __restrict__ gates_bwd,
    const __half* __restrict__ W_hh_fwd,
    const __half* __restrict__ W_hh_bwd,
    float* __restrict__ out,
    int T)
{
    int dir = blockIdx.x;
    int tid = threadIdx.x;
    const int H = 256;

    const float* gates = (dir == 0) ? gates_fwd : gates_bwd;
    const __half* Whh = (dir == 0) ? W_hh_fwd : W_hh_bwd;
    int out_off = dir * H;

    __shared__ float h_prev[256];
    h_prev[tid] = 0.0f;
    float c_val = 0.0f;
    __syncthreads();

    for (int step = 0; step < T; ++step) {
        int t = (dir == 0) ? step : (T - 1 - step);
        const float* gx = gates + (size_t)t * 1024;

        float gi = gx[tid];
        float gf = gx[tid + 256];
        float gg = gx[tid + 512];
        float go = gx[tid + 768];

        const __half* wi = Whh + (size_t)(tid) * H;
        const __half* wf = Whh + (size_t)(tid + 256) * H;
        const __half* wg = Whh + (size_t)(tid + 512) * H;
        const __half* wo = Whh + (size_t)(tid + 768) * H;

        #pragma unroll 4
        for (int k = 0; k < 256; ++k) {
            float hk = h_prev[k];
            gi = fmaf(__half2float(wi[k]), hk, gi);
            gf = fmaf(__half2float(wf[k]), hk, gf);
            gg = fmaf(__half2float(wg[k]), hk, gg);
            go = fmaf(__half2float(wo[k]), hk, go);
        }

        float i_gate = 1.0f / (1.0f + expf(-gi));
        float f_gate = 1.0f / (1.0f + expf(-gf));
        float g_gate = tanhf(gg);
        float o_gate = 1.0f / (1.0f + expf(-go));

        c_val = fmaf(f_gate, c_val, i_gate * g_gate);
        float h_new = o_gate * tanhf(c_val);
        out[(size_t)t * 512 + out_off + tid] = h_new;
        __syncthreads();
        h_prev[tid] = h_new;
        __syncthreads();
    }
}

// ============================================================================
// 6. Conv1d im2col, ConvTranspose1d col2im, Depthwise Pool, Upsample, ReflectionPad
// ============================================================================

extern "C" __global__ void im2col_1d_f32_to_f16(
    const float* __restrict__ x,
    __half* __restrict__ col,
    int C_in, int L_in, int K, int stride, int pad, int dilation,
    int t_start, int t_count)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C_in * K * t_count;
    if (idx >= total) return;
    int t_local = (int)(idx % t_count);
    size_t row = idx / t_count;
    int k = (int)(row % K);
    int c = (int)(row / K);
    int in_pos = (t_start + t_local) * stride - pad + k * dilation;
    float v = (in_pos >= 0 && in_pos < L_in) ? x[(size_t)c * L_in + in_pos] : 0.0f;
    col[idx] = __float2half(v);
}

extern "C" __global__ void conv1d_direct_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C_in, int C_out, int L_in, int L_out, int K, int stride, int pad)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_out * L_out) return;
    int co = idx / L_out;
    int t = idx % L_out;
    float acc = bias ? bias[co] : 0.0f;
    for (int ci = 0; ci < C_in; ++ci) {
        const float* xr = x + (size_t)ci * L_in;
        const float* wr = w + ((size_t)co * C_in + ci) * K;
        for (int k = 0; k < K; ++k) {
            int pos = t * stride - pad + k;
            if (pos >= 0 && pos < L_in) acc = fmaf(xr[pos], wr[k], acc);
        }
    }
    y[idx] = acc;
}

extern "C" __global__ void col2im_1d_tiled_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C_out, int K, int stride, int pad,
    int L_in_total, int l_in_start, int L_tile, int L_out,
    int is_first_tile)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C_out * L_out;
    if (idx >= total) return;
    int c = (int)(idx / L_out);
    int l_out = (int)(idx % L_out);

    float acc = is_first_tile ? (bias ? bias[c] : 0.0f) : y[idx];
    int p = l_out + pad;
    int rem = p % stride;
    if (rem < 0) rem += stride;
    for (int k = rem; k < K; k += stride) {
        int l_in = (p - k) / stride;
        if (l_in >= l_in_start && l_in < l_in_start + L_tile && l_in < L_in_total) {
            acc += col[((size_t)c * K + k) * L_tile + (l_in - l_in_start)];
        }
    }
    y[idx] = acc;
}

extern "C" __global__ void depthwise_pool_up2x_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C, int L_in)
{
    int L_out = 2 * L_in;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * L_out) return;
    int c = (int)(idx / L_out);
    int lo = (int)(idx % L_out);
    float acc = bias[c];
    const float* xr = x + (size_t)c * L_in;
    const float* wr = w + (size_t)c * 3;
    if ((lo & 1) == 0) {
        int li = lo >> 1;
        acc = fmaf(wr[1], xr[li], acc);
    } else {
        int li_prev = lo >> 1;
        acc = fmaf(wr[2], xr[li_prev], acc);
        if (li_prev + 1 < L_in) {
            acc = fmaf(wr[0], xr[li_prev + 1], acc);
        }
    }
    y[idx] = acc;
}

extern "C" __global__ void upsample_nearest2x_f32(const float* __restrict__ x, float* __restrict__ y, int C, int L) {
    int L2 = 2 * L;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * L2) return;
    int c = (int)(idx / L2);
    int l2 = (int)(idx % L2);
    y[idx] = x[(size_t)c * L + (l2 >> 1)];
}

extern "C" __global__ void reflection_pad_left1_f32(const float* __restrict__ x, float* __restrict__ y, int C, int L) {
    int L1 = L + 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)C * L1) return;
    int c = (int)(idx / L1);
    int l = (int)(idx % L1);
    int src_l = (l == 0) ? (L > 1 ? 1 : 0) : (l - 1);
    y[idx] = x[(size_t)c * L + src_l];
}

// ============================================================================
// 7. 20-pt Hann-Windowed STFT (har_source -> har[22, L_stft]) & iSTFT (conv_post -> wav)
// ============================================================================

extern "C" __global__ void stft_20pt_hop5_f32(
    const float* __restrict__ x,
    float* __restrict__ har,
    int L_audio, int L_stft)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= L_stft) return;
    const float PI2_20 = 6.28318530717958647692f / 20.0f;

    float win_x[20];
    #pragma unroll
    for (int m = 0; m < 20; ++m) {
        int orig = f * 5 + m - 10;
        if (orig < 0) orig = -orig;
        else if (orig >= L_audio) orig = 2 * L_audio - 2 - orig;
        float w = 0.5f * (1.0f - cosf(PI2_20 * (float)m));
        win_x[m] = w * x[orig];
    }

    for (int k = 0; k < 11; ++k) {
        float re = 0.0f, im = 0.0f;
        float freq = PI2_20 * (float)k;
        #pragma unroll
        for (int m = 0; m < 20; ++m) {
            float ang = freq * (float)m;
            float s, c;
            sincosf(ang, &s, &c);
            re = fmaf(win_x[m], c, re);
            im = fmaf(-win_x[m], s, im);
        }
        har[(size_t)k * L_stft + f] = sqrtf(re * re + im * im);
        har[(size_t)(11 + k) * L_stft + f] = atan2f(im, re);
    }
}

extern "C" __global__ void post_istft_20pt_hop5_f32(
    const float* __restrict__ conv_post,
    float* __restrict__ wav,
    int L_audio, int L_stft)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= L_audio) return;
    const float PI2_20 = 6.28318530717958647692f / 20.0f;

    int p = n + 10;
    int f_min = (p - 19 + 4) / 5;
    if (f_min < 0) f_min = 0;
    int f_max = p / 5;
    if (f_max >= L_stft) f_max = L_stft - 1;

    float num = 0.0f;
    float den = 0.0f;

    for (int f = f_min; f <= f_max; ++f) {
        int m = p - 5 * f;
        float w = 0.5f * (1.0f - cosf(PI2_20 * (float)m));
        float sp0 = expf(fminf(conv_post[0 * (size_t)L_stft + f], 15.0f));
        float ph0 = sinf(conv_post[11 * (size_t)L_stft + f]);
        float val = sp0 * cosf(ph0);

        float sp10 = expf(fminf(conv_post[10 * (size_t)L_stft + f], 15.0f));
        float ph10 = sinf(conv_post[21 * (size_t)L_stft + f]);
        float sign10 = (m & 1) ? -1.0f : 1.0f;
        val += sign10 * sp10 * cosf(ph10);

        float base_ang = PI2_20 * (float)m;
        #pragma unroll
        for (int k = 1; k < 10; ++k) {
            float sp = expf(fminf(conv_post[(size_t)k * L_stft + f], 15.0f));
            float ph = sinf(conv_post[(size_t)(11 + k) * L_stft + f]);
            val += 2.0f * sp * cosf(ph + base_ang * (float)k);
        }
        val *= 0.05f;
        num = fmaf(w, val, num);
        den = fmaf(w, w, den);
    }

    wav[n] = (den > 1e-11f) ? (num / den) : 0.0f;
}
