// kokoro_cuda_host.cpp - Pure CUDA Driver API Host Runtime for Kokoro-82M
//
// Loads libcuda.so.1 dynamically via dlopen() and executes the embedded SM80+
// cubin/fatbin kernels with zero libcudart, libcudnn, libcublas, libcufft,
// TensorRT, or ONNX Runtime dependencies.
//
// SPDX-License-Identifier: Apache-2.0

#include "kokoro_cuda.h"
#include "kokoro_cuda_fatbin.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// ============================================================================
// Thread-local error reporting
// ============================================================================
namespace {

thread_local std::string g_last_error;

void set_last_error(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_last_error.assign(buf);
    fprintf(stderr, "[kokoro_cuda] %s\n", buf);
}

void clear_last_error() {
    g_last_error.clear();
}

// ============================================================================
// Minimal CUDA Driver API definitions (loaded dynamically via dlopen)
// ============================================================================
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef uint64_t CUdeviceptr;

struct CudaApi {
    void* lib = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (*cuCtxPushCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxPopCurrent)(CUcontext*) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;

    bool load() {
        lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!lib) {
            set_last_error("dlopen(libcuda.so.1) failed: %s", dlerror());
            return false;
        }
        auto sym = [&](const char* v2, const char* v1 = nullptr) -> void* {
            void* p = dlsym(lib, v2);
            if (!p && v1) p = dlsym(lib, v1);
            return p;
        };
        cuInit              = (decltype(cuInit))sym("cuInit");
        cuDeviceGet         = (decltype(cuDeviceGet))sym("cuDeviceGet");
        cuCtxCreate         = (decltype(cuCtxCreate))sym("cuCtxCreate_v2", "cuCtxCreate");
        cuCtxDestroy        = (decltype(cuCtxDestroy))sym("cuCtxDestroy_v2", "cuCtxDestroy");
        cuCtxPushCurrent    = (decltype(cuCtxPushCurrent))sym("cuCtxPushCurrent_v2", "cuCtxPushCurrent");
        cuCtxPopCurrent     = (decltype(cuCtxPopCurrent))sym("cuCtxPopCurrent_v2", "cuCtxPopCurrent");
        cuStreamCreate      = (decltype(cuStreamCreate))sym("cuStreamCreate");
        cuStreamDestroy     = (decltype(cuStreamDestroy))sym("cuStreamDestroy_v2", "cuStreamDestroy");
        cuStreamSynchronize = (decltype(cuStreamSynchronize))sym("cuStreamSynchronize");
        cuMemAlloc          = (decltype(cuMemAlloc))sym("cuMemAlloc_v2", "cuMemAlloc");
        cuMemFree           = (decltype(cuMemFree))sym("cuMemFree_v2", "cuMemFree");
        cuMemcpyHtoDAsync   = (decltype(cuMemcpyHtoDAsync))sym("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
        cuMemcpyDtoHAsync   = (decltype(cuMemcpyDtoHAsync))sym("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
        cuMemcpyDtoDAsync   = (decltype(cuMemcpyDtoDAsync))sym("cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync");
        cuModuleLoadData    = (decltype(cuModuleLoadData))sym("cuModuleLoadData");
        cuModuleUnload      = (decltype(cuModuleUnload))sym("cuModuleUnload");
        cuModuleGetFunction = (decltype(cuModuleGetFunction))sym("cuModuleGetFunction");
        cuLaunchKernel      = (decltype(cuLaunchKernel))sym("cuLaunchKernel");

        if (!(cuInit && cuDeviceGet && cuCtxCreate && cuCtxDestroy &&
              cuCtxPushCurrent && cuCtxPopCurrent && cuStreamCreate &&
              cuStreamDestroy && cuStreamSynchronize && cuMemAlloc && cuMemFree &&
              cuMemcpyHtoDAsync && cuMemcpyDtoHAsync && cuMemcpyDtoDAsync &&
              cuModuleLoadData && cuModuleUnload && cuModuleGetFunction && cuLaunchKernel)) {
            set_last_error("Missing required CUDA Driver API symbols in libcuda.so.1");
            return false;
        }
        return true;
    }
};

struct CtxScope {
    const CudaApi& cu;
    bool active = false;
    CtxScope(const CudaApi& api, CUcontext ctx) : cu(api) {
        if (ctx && cu.cuCtxPushCurrent(ctx) == 0) {
            active = true;
        }
    }
    ~CtxScope() {
        if (active) {
            cu.cuCtxPopCurrent(nullptr);
        }
    }
};

#define CU_CHECK(expr) do { \
    CUresult _r = (expr); \
    if (_r != 0) { \
        set_last_error("CUDA driver error %d at %s:%d (%s)", _r, __FILE__, __LINE__, #expr); \
        return -1; \
    } \
} while (0)

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

inline size_t align256(size_t v) {
    return (v + 255ULL) & ~255ULL;
}

#pragma pack(push, 1)
struct WeightHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint8_t reserved[48];
};
struct WeightEntry {
    char name[80];
    int32_t dtype;
    int32_t ndim;
    int32_t shape[4];
    uint64_t offset;
    uint64_t nbytes;
};
struct VoicesHeader {
    char magic[8];
    uint32_t num_speakers;
    uint32_t max_len;
    uint32_t style_dim;
    uint8_t reserved[44];
};
#pragma pack(pop)

struct TensorRef {
    CUdeviceptr ptr = 0;
    int32_t dtype = 0;
    int32_t ndim = 0;
    int32_t shape[4] = {0, 0, 0, 0};
    uint64_t nbytes = 0;
};

} // namespace

// ============================================================================
// Engine implementation (opaque struct kokoro_engine)
// ============================================================================
struct kokoro_engine {
    CudaApi cu;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod = nullptr;

    CUfunction k_gemm_nn = nullptr;
    CUfunction k_gemm_nt = nullptr;
    CUfunction k_gemv = nullptr;
    CUfunction k_f32_to_f16 = nullptr;
    CUfunction k_f16_to_f32 = nullptr;
    CUfunction k_copy_slice_f16 = nullptr;
    CUfunction k_transpose = nullptr;
    CUfunction k_gather_cols = nullptr;
    CUfunction k_gather_rows = nullptr;
    CUfunction k_concat_style = nullptr;
    CUfunction k_albert_embed = nullptr;
    CUfunction k_embed_t = nullptr;
    CUfunction k_ln_rows = nullptr;
    CUfunction k_adaln_rows = nullptr;
    CUfunction k_ln_cols_lrelu = nullptr;
    CUfunction k_adain_fused = nullptr;
    CUfunction k_gelu_new = nullptr;
    CUfunction k_lrelu = nullptr;
    CUfunction k_add_scaled = nullptr;
    CUfunction k_scale = nullptr;
    CUfunction k_albert_attn = nullptr;
    CUfunction k_bilstm = nullptr;
    CUfunction k_im2col = nullptr;
    CUfunction k_conv1d_f32 = nullptr;
    CUfunction k_col2im = nullptr;
    CUfunction k_dw_pool = nullptr;
    CUfunction k_up2x = nullptr;
    CUfunction k_refpad = nullptr;
    CUfunction k_stft = nullptr;
    CUfunction k_post_istft = nullptr;

    CUdeviceptr d_weights = 0;
    size_t weights_bytes = 0;
    std::unordered_map<std::string, TensorRef> W;
    float h_msrc_w[9] = {0};
    float h_msrc_b = 0.0f;

    int voices_fd = -1;
    void* voices_map = nullptr;
    size_t voices_file_bytes = 0;
    uint32_t num_speakers = 0;
    uint32_t voices_max_len = 0;
    uint32_t voices_style_dim = 0;
    const uint16_t* voices_fp16 = nullptr;

    int max_tokens = KOKORO_CUDA_MAX_TOKENS;
    int max_frames = KOKORO_CUDA_DEFAULT_FRAMES;
    int max_stft = 0;
    int max_audio = 0;
    CUdeviceptr d_arena = 0;
    size_t scratch_bytes = 0;

    // Static arena slices (zero overlap in every stage)
    CUdeviceptr buf_a = 0;       // 128 * max_stft * 4B
    CUdeviceptr buf_b = 0;       // 128 * max_stft * 4B
    CUdeviceptr buf_c = 0;       // 128 * max_stft * 4B
    CUdeviceptr buf_d = 0;       // max(128 * max_stft * 4B, 4 * aux_each)
    CUdeviceptr buf_xin_f16 = 0; // 128 * max_stft * 2B
    CUdeviceptr buf_im2col = 0;  // 3,355,443 halfs (~6.4 MiB)
    CUdeviceptr buf_har = 0;     // 22 * max_stft * 4B
    CUdeviceptr buf_small = 0;   // 1 MiB
    // Stage A-E aliases inside buf_d (disjoint from buf_a/b/c, done before Stage G uses buf_d as xs_acc)
    CUdeviceptr buf_aux1 = 0;
    CUdeviceptr buf_aux2 = 0;
    CUdeviceptr buf_aux3 = 0;
    CUdeviceptr buf_aux4 = 0;

    int deterministic = 0;
    uint64_t rng_state = 0x123456789ABCDEFULL;
    std::string debug_dump_dir;

    std::vector<float> h_f0;
    std::vector<float> h_har_src;
    std::vector<float> h_dur_logits;
    std::vector<int32_t> h_aln_idx;

    inline CUdeviceptr wptr(const char* name) const {
        auto it = W.find(name);
        if (it == W.end()) {
            set_last_error("Missing weight tensor '%s'", name);
            return 0;
        }
        return it->second.ptr;
    }
    inline CUdeviceptr wptr_s(const std::string& name) const { return wptr(name.c_str()); }
    static inline unsigned int divup(int a, int b) { return (unsigned int)((a + b - 1) / b); }

    void dump_tensor(const char* name, CUdeviceptr dptr, size_t count) {
        if (debug_dump_dir.empty()) return;
        cu.cuStreamSynchronize(stream);
        std::vector<float> tmp(count);
        cu.cuMemcpyDtoHAsync(tmp.data(), dptr, count * sizeof(float), stream);
        cu.cuStreamSynchronize(stream);
        std::string path = debug_dump_dir + "/" + name + ".bin";
        FILE* f = fopen(path.c_str(), "wb");
        if (f) {
            fwrite(tmp.data(), sizeof(float), count, f);
            fclose(f);
        }
    }

    void op_f32_to_f16(CUdeviceptr src, CUdeviceptr dst, int n) {
        void* args[] = { &src, &dst, &n };
        cu.cuLaunchKernel(k_f32_to_f16, divup(n, 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr);
    }
    void op_f16_to_f32(CUdeviceptr src, CUdeviceptr dst, int n) {
        void* args[] = { &src, &dst, &n };
        cu.cuLaunchKernel(k_f16_to_f32, divup(n, 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr);
    }
    void op_linear(CUdeviceptr X_f32, CUdeviceptr W_f16, CUdeviceptr bias_f32, CUdeviceptr Y_f32,
                   CUdeviceptr tmp_f16, int M, int N, int K, int add_c = 0) {
        op_f32_to_f16(X_f32, tmp_f16, M * K);
        int bmode = bias_f32 ? 2 : 0;
        void* args[] = { &tmp_f16, &W_f16, &bias_f32, &Y_f32, &M, &N, &K, &bmode, &add_c };
        cu.cuLaunchKernel(k_gemm_nt, divup(N, 64), divup(M, 64), 1, 128, 1, 1, 0, stream, args, nullptr);
    }
    void op_gemv(CUdeviceptr W_f16, CUdeviceptr x_f32, CUdeviceptr bias_f32, CUdeviceptr y_f32, int M, int K) {
        void* args[] = { &W_f16, &x_f32, &bias_f32, &y_f32, &M, &K };
        cu.cuLaunchKernel(k_gemv, divup(M, 128), 1, 1, 128, 1, 1, 0, stream, args, nullptr);
    }
    void op_transpose(CUdeviceptr src, CUdeviceptr dst, int rows, int cols) {
        int tot = rows * cols;
        void* args[] = { &src, &dst, &rows, &cols };
        cu.cuLaunchKernel(k_transpose, divup(tot, 256), 1, 1, 256, 1, 1, 0, stream, args, nullptr);
    }

    void op_conv1d(CUdeviceptr X, CUdeviceptr W_f16, CUdeviceptr bias_f32, CUdeviceptr Y,
                   int C_in, int C_out, int L_in, int K, int stride, int pad, int dilation, int add_c = 0) {
        int L_out = (L_in + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
        int K_gemm = C_in * K;
        int max_halfs = 3355443;
        int tile = std::min(L_out, std::max(64, max_halfs / std::max(1, K_gemm)));
        if (tile < L_out && tile > 64) tile = (tile / 64) * 64;

        for (int t0 = 0; t0 < L_out; t0 += tile) {
            int tc = std::min(tile, L_out - t0);
            if (K == 1 && stride == 1 && pad == 0 && dilation == 1) {
                size_t total = (size_t)C_in * tc;
                void* a_cp[] = { &X, &buf_im2col, &C_in, &L_in, &t0, &tc };
                cu.cuLaunchKernel(k_copy_slice_f16, divup((int)total, 256), 1, 1, 256, 1, 1, 0, stream, a_cp, nullptr);
            } else {
                size_t total = (size_t)K_gemm * tc;
                void* a_im[] = { &X, &buf_im2col, &C_in, &L_in, &K, &stride, &pad, &dilation, &t0, &tc };
                cu.cuLaunchKernel(k_im2col, divup((int)total, 256), 1, 1, 256, 1, 1, 0, stream, a_im, nullptr);
            }
            int bmode = bias_f32 ? 1 : 0;
            void* a_gm[] = { &W_f16, &buf_im2col, &bias_f32, &Y, &C_out, &tc, &K_gemm, &L_out, &t0, &bmode, &add_c };
            cu.cuLaunchKernel(k_gemm_nn, divup(tc, 64), divup(C_out, 64), 1, 128, 1, 1, 0, stream, a_gm, nullptr);
        }
    }

    void op_conv_transpose1d(CUdeviceptr X, CUdeviceptr W_t_f16, CUdeviceptr bias_f32, CUdeviceptr Y,
                             CUdeviceptr col_buf_f32, size_t col_buf_floats,
                             int C_in, int C_out, int L_in, int K, int stride, int pad) {
        int L_out = (L_in - 1) * stride - 2 * pad + K;
        int M_gemm = C_out * K;
        int tile = std::min(L_in, std::max(64, (int)(col_buf_floats / (size_t)M_gemm)));
        if (tile < L_in && tile > 64) tile = (tile / 64) * 64;

        for (int l0 = 0; l0 < L_in; l0 += tile) {
            int lc = std::min(tile, L_in - l0);
            size_t total_cp = (size_t)C_in * lc;
            void* a_cp[] = { &X, &buf_im2col, &C_in, &L_in, &l0, &lc };
            cu.cuLaunchKernel(k_copy_slice_f16, divup((int)total_cp, 256), 1, 1, 256, 1, 1, 0, stream, a_cp, nullptr);

            int bmode = 0, add_c = 0, col_off = 0;
            CUdeviceptr null_bias = 0;
            void* a_gm[] = { &W_t_f16, &buf_im2col, &null_bias, &col_buf_f32, &M_gemm, &lc, &C_in, &lc, &col_off, &bmode, &add_c };
            cu.cuLaunchKernel(k_gemm_nn, divup(lc, 64), divup(M_gemm, 64), 1, 128, 1, 1, 0, stream, a_gm, nullptr);

            int is_first = (l0 == 0) ? 1 : 0;
            size_t tot_y = (size_t)C_out * L_out;
            void* a_c2i[] = { &col_buf_f32, &bias_f32, &Y, &C_out, &K, &stride, &pad, &L_in, &l0, &lc, &L_out, &is_first };
            cu.cuLaunchKernel(k_col2im, divup((int)tot_y, 256), 1, 1, 256, 1, 1, 0, stream, a_c2i, nullptr);
        }
    }

    void op_bilstm(CUdeviceptr X, const std::string& prefix, CUdeviceptr out,
                   CUdeviceptr tmp_g1, CUdeviceptr tmp_g2, int T, int D_in) {
        CUdeviceptr w_ih_f = wptr_s(prefix + ".weight_ih_l0");
        CUdeviceptr w_hh_f = wptr_s(prefix + ".weight_hh_l0");
        CUdeviceptr b_f    = wptr_s(prefix + ".bias_sum_l0");
        CUdeviceptr w_ih_r = wptr_s(prefix + ".weight_ih_l0_reverse");
        CUdeviceptr w_hh_r = wptr_s(prefix + ".weight_hh_l0_reverse");
        CUdeviceptr b_r    = wptr_s(prefix + ".bias_sum_l0_reverse");

        op_f32_to_f16(X, buf_im2col, T * D_in);
        int N1024 = 1024, bmode = 2, add_c = 0;
        void* a_f[] = { &buf_im2col, &w_ih_f, &b_f, &tmp_g1, &T, &N1024, &D_in, &bmode, &add_c };
        cu.cuLaunchKernel(k_gemm_nt, divup(1024, 64), divup(T, 64), 1, 128, 1, 1, 0, stream, a_f, nullptr);
        void* a_r[] = { &buf_im2col, &w_ih_r, &b_r, &tmp_g2, &T, &N1024, &D_in, &bmode, &add_c };
        cu.cuLaunchKernel(k_gemm_nt, divup(1024, 64), divup(T, 64), 1, 128, 1, 1, 0, stream, a_r, nullptr);

        void* a_rec[] = { &tmp_g1, &tmp_g2, &w_hh_f, &w_hh_r, &out, &T };
        cu.cuLaunchKernel(k_bilstm, 2, 1, 1, 256, 1, 1, 0, stream, a_rec, nullptr);
    }

    void op_adain_resblk1d(CUdeviceptr X, CUdeviceptr s, const std::string& prefix,
                           CUdeviceptr Y, CUdeviceptr tmp1, CUdeviceptr tmp2, CUdeviceptr style_proj_buf,
                           int C_in, int C_out, int L, bool upsample, bool learned_sc) {
        int L_out = upsample ? (2 * L) : L;
        int act_lrelu = 1;
        CUdeviceptr null_alpha = 0;

        op_gemv(wptr_s(prefix + ".norm1.fc.weight"), s, wptr_s(prefix + ".norm1.fc.bias"), style_proj_buf, 2 * C_in, 128);
        void* a_n1[] = { &X, &style_proj_buf, &null_alpha, &tmp1, &C_in, &L, &act_lrelu };
        cu.cuLaunchKernel(k_adain_fused, (unsigned)C_in, 1, 1, 256, 1, 1, 0, stream, a_n1, nullptr);

        CUdeviceptr conv1_in = tmp1;
        if (upsample) {
            CUdeviceptr pw = wptr_s(prefix + ".pool.weight");
            CUdeviceptr pb = wptr_s(prefix + ".pool.bias");
            size_t tot = (size_t)C_in * L_out;
            void* a_p[] = { &tmp1, &pw, &pb, &tmp2, &C_in, &L };
            cu.cuLaunchKernel(k_dw_pool, divup((int)tot, 256), 1, 1, 256, 1, 1, 0, stream, a_p, nullptr);
            conv1_in = tmp2;
        }
        CUdeviceptr conv1_out = (conv1_in == tmp1) ? tmp2 : tmp1;
        op_conv1d(conv1_in, wptr_s(prefix + ".conv1.weight"), wptr_s(prefix + ".conv1.bias"), conv1_out,
                  C_in, C_out, L_out, 3, 1, 1, 1, 0);

        op_gemv(wptr_s(prefix + ".norm2.fc.weight"), s, wptr_s(prefix + ".norm2.fc.bias"), style_proj_buf, 2 * C_out, 128);
        void* a_n2[] = { &conv1_out, &style_proj_buf, &null_alpha, &conv1_out, &C_out, &L_out, &act_lrelu };
        cu.cuLaunchKernel(k_adain_fused, (unsigned)C_out, 1, 1, 256, 1, 1, 0, stream, a_n2, nullptr);

        op_conv1d(conv1_out, wptr_s(prefix + ".conv2.weight"), wptr_s(prefix + ".conv2.bias"), Y,
                  C_out, C_out, L_out, 3, 1, 1, 1, 0);

        CUdeviceptr sc_ptr = X;
        if (upsample) {
            size_t tot = (size_t)C_in * L_out;
            void* a_up[] = { &X, &tmp1, &C_in, &L };
            cu.cuLaunchKernel(k_up2x, divup((int)tot, 256), 1, 1, 256, 1, 1, 0, stream, a_up, nullptr);
            sc_ptr = tmp1;
        }
        if (learned_sc) {
            op_conv1d(sc_ptr, wptr_s(prefix + ".conv1x1.weight"), 0, tmp2,
                      C_in, C_out, L_out, 1, 1, 0, 1, 0);
            sc_ptr = tmp2;
        }

        int tot_out = C_out * L_out;
        float inv_sqrt2 = 0.7071067811865475244f;
        void* a_add[] = { &Y, &sc_ptr, &Y, &tot_out, &inv_sqrt2 };
        cu.cuLaunchKernel(k_add_scaled, divup(tot_out, 256), 1, 1, 256, 1, 1, 0, stream, a_add, nullptr);
    }

    void op_gen_resblock(CUdeviceptr cur, CUdeviceptr xt1, CUdeviceptr xt2,
                         CUdeviceptr s, CUdeviceptr style_proj_buf,
                         const std::string& prefix, int C, int L, int K) {
        const int dils[3] = {1, 3, 5};
        int act_snake = 2;
        int pad2 = (K - 1) / 2;

        for (int idx = 0; idx < 3; ++idx) {
            std::string si = std::to_string(idx);
            int dil = dils[idx];
            int pad1 = (K * dil - dil) / 2;

            op_gemv(wptr_s(prefix + ".adain1." + si + ".fc.weight"), s,
                    wptr_s(prefix + ".adain1." + si + ".fc.bias"), style_proj_buf, 2 * C, 128);
            CUdeviceptr a1 = wptr_s(prefix + ".alpha1." + si);
            void* args1[] = { &cur, &style_proj_buf, &a1, &xt1, &C, &L, &act_snake };
            cu.cuLaunchKernel(k_adain_fused, (unsigned)C, 1, 1, 256, 1, 1, 0, stream, args1, nullptr);

            op_conv1d(xt1, wptr_s(prefix + ".convs1." + si + ".weight"),
                      wptr_s(prefix + ".convs1." + si + ".bias"), xt2,
                      C, C, L, K, 1, pad1, dil, 0);

            op_gemv(wptr_s(prefix + ".adain2." + si + ".fc.weight"), s,
                    wptr_s(prefix + ".adain2." + si + ".fc.bias"), style_proj_buf, 2 * C, 128);
            CUdeviceptr a2 = wptr_s(prefix + ".alpha2." + si);
            void* args2[] = { &xt2, &style_proj_buf, &a2, &xt2, &C, &L, &act_snake };
            cu.cuLaunchKernel(k_adain_fused, (unsigned)C, 1, 1, 256, 1, 1, 0, stream, args2, nullptr);

            op_conv1d(xt2, wptr_s(prefix + ".convs2." + si + ".weight"),
                      wptr_s(prefix + ".convs2." + si + ".bias"), cur,
                      C, C, L, K, 1, pad2, 1, 1);
        }
    }

    inline float rand_u01() {
        uint64_t x = rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state = x;
        return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    }

    inline float rand_normal() {
        float u1 = std::max(1e-7f, rand_u01());
        float u2 = rand_u01();
        return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
    }

    void run_sinegen_cpu(const float* f0_in, int L_f0, float* out_har_src) {
        const int U = 300;
        const int L_audio = L_f0 * U;
        const int H = 9;
        const float sr = 24000.0f;
        const float sine_amp = 0.1f;
        const float noise_std = 0.003f;
        const float voiced_th = 10.0f;
        const double TWO_PI = 6.283185307179586476925286766559;

        std::vector<double> phase_down((size_t)L_f0 * H);
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int i = 0; i < L_f0; ++i) {
                double r = fmod((double)f0_in[i] * (double)(h + 1) / (double)sr, 1.0);
                if (r < 0.0) r += 1.0;
                acc += r;
                phase_down[(size_t)i * H + h] = acc * TWO_PI * (double)U;
            }
        }

        const double inv_U = 1.0 / (double)U;
        for (int t = 0; t < L_audio; ++t) {
            int f0_idx = t / U;
            float uv = (f0_in[f0_idx] > voiced_th) ? 1.0f : 0.0f;
            float n_amp = deterministic ? 0.0f : (uv * noise_std + (1.0f - uv) * (sine_amp / 3.0f));

            double src = ((double)t + 0.5) * inv_U - 0.5;
            int i0, i1;
            double frac;
            if (src <= 0.0) {
                i0 = 0; i1 = 0; frac = 0.0;
            } else if (src >= (double)(L_f0 - 1)) {
                i0 = L_f0 - 1; i1 = L_f0 - 1; frac = 0.0;
            } else {
                i0 = (int)src;
                i1 = i0 + 1;
                frac = src - (double)i0;
            }

            float merged = h_msrc_b;
            const double* p0 = &phase_down[(size_t)i0 * H];
            const double* p1 = &phase_down[(size_t)i1 * H];
            for (int h = 0; h < H; ++h) {
                double ph = p0[h] + frac * (p1[h] - p0[h]);
                float ph_f = (float)fmod(ph, TWO_PI);
                float sw = sinf(ph_f) * sine_amp * uv;
                if (!deterministic) sw += n_amp * rand_normal();
                merged = fmaf(h_msrc_w[h], sw, merged);
            }
            out_har_src[t] = tanhf(merged);
        }
    }

    int init(const char* weights_path, const char* voices_path, int max_tok, int max_fr) {
        clear_last_error();
        if (!weights_path || !voices_path) {
            set_last_error("weights_path and voices_path must be non-NULL");
            return -1;
        }
        max_tokens = std::max(64, std::min(512, max_tok));
        max_frames = std::max(64, std::min(600, max_fr));
        max_audio = max_frames * 600;
        max_stft = max_audio / 5 + 1;

        if (!cu.load()) return -1;
        CU_CHECK(cu.cuInit(0));
        CU_CHECK(cu.cuDeviceGet(&dev, 0));
        CU_CHECK(cu.cuCtxCreate(&ctx, 0, dev));
        CU_CHECK(cu.cuStreamCreate(&stream, 0));
        CU_CHECK(cu.cuModuleLoadData(&mod, kokoro_cuda_module_data));

        auto get_fn = [&](CUfunction& fn, const char* name) -> int {
            CUresult r = cu.cuModuleGetFunction(&fn, mod, name);
            if (r != 0) {
                set_last_error("Missing kernel '%s' (CUDA error %d)", name, r);
                return -1;
            }
            return 0;
        };
        if (get_fn(k_gemm_nn, "wmma_gemm_nn_f16_f32") ||
            get_fn(k_gemm_nt, "wmma_gemm_nt_f16_f32") ||
            get_fn(k_gemv, "gemv_f16_f32") ||
            get_fn(k_f32_to_f16, "f32_to_f16") ||
            get_fn(k_f16_to_f32, "f16_to_f32") ||
            get_fn(k_copy_slice_f16, "copy_slice_f32_to_f16") ||
            get_fn(k_transpose, "transpose_2d_f32") ||
            get_fn(k_gather_cols, "gather_cols_f32") ||
            get_fn(k_gather_rows, "gather_rows_f32") ||
            get_fn(k_concat_style, "concat_style_rows_f32") ||
            get_fn(k_albert_embed, "albert_embed_f16_f32") ||
            get_fn(k_embed_t, "embed_transposed_f16_f32") ||
            get_fn(k_ln_rows, "layernorm_rows_f32") ||
            get_fn(k_adaln_rows, "adalayernorm_rows_f32") ||
            get_fn(k_ln_cols_lrelu, "layernorm_cols_lrelu_f32") ||
            get_fn(k_adain_fused, "adain1d_fused_f32") ||
            get_fn(k_gelu_new, "gelu_new_inplace_f32") ||
            get_fn(k_lrelu, "leaky_relu_f32") ||
            get_fn(k_add_scaled, "add_scaled_f32") ||
            get_fn(k_scale, "scale_inplace_f32") ||
            get_fn(k_albert_attn, "albert_attention_f32") ||
            get_fn(k_bilstm, "bilstm_recurrence_h256") ||
            get_fn(k_im2col, "im2col_1d_f32_to_f16") ||
            get_fn(k_conv1d_f32, "conv1d_direct_f32") ||
            get_fn(k_col2im, "col2im_1d_tiled_f32") ||
            get_fn(k_dw_pool, "depthwise_pool_up2x_f32") ||
            get_fn(k_up2x, "upsample_nearest2x_f32") ||
            get_fn(k_refpad, "reflection_pad_left1_f32") ||
            get_fn(k_stft, "stft_20pt_hop5_f32") ||
            get_fn(k_post_istft, "post_istft_20pt_hop5_f32")) {
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }

        // Load weights file via mmap, copy data region to single GPU buffer, then unmap.
        int wfd = open(weights_path, O_RDONLY);
        if (wfd < 0) {
            set_last_error("Cannot open weights file: %s", weights_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        struct stat wst;
        if (fstat(wfd, &wst) != 0 || wst.st_size < (off_t)sizeof(WeightHeader)) {
            close(wfd);
            set_last_error("Invalid or truncated weights file: %s", weights_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        size_t fsz = (size_t)wst.st_size;
        void* wmap = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, wfd, 0);
        close(wfd);
        if (wmap == MAP_FAILED) {
            set_last_error("mmap failed for weights file: %s", weights_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }

        const WeightHeader* hdr = (const WeightHeader*)wmap;
        if (memcmp(hdr->magic, "KOKORO87", 8) != 0) {
            munmap(wmap, fsz);
            set_last_error("Invalid weights magic in %s (expected KOKORO87)", weights_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        size_t data_start = align256(sizeof(WeightHeader) + (size_t)hdr->num_tensors * sizeof(WeightEntry));
        if (data_start >= fsz) {
            munmap(wmap, fsz);
            set_last_error("Corrupted weights table in %s", weights_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        const WeightEntry* entries = (const WeightEntry*)((const uint8_t*)wmap + sizeof(WeightHeader));
        weights_bytes = fsz - data_start;

        if (cu.cuMemAlloc(&d_weights, weights_bytes) != 0 ||
            cu.cuMemcpyHtoDAsync(d_weights, (const uint8_t*)wmap + data_start, weights_bytes, stream) != 0 ||
            cu.cuStreamSynchronize(stream) != 0) {
            munmap(wmap, fsz);
            set_last_error("Failed to upload weights (%zu bytes) to GPU", weights_bytes);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }

        for (uint32_t i = 0; i < hdr->num_tensors; ++i) {
            const WeightEntry& e = entries[i];
            if (e.offset < data_start || e.offset + e.nbytes > fsz) {
                munmap(wmap, fsz);
                set_last_error("Out-of-bounds tensor entry %u in %s", i, weights_path);
                cu.cuCtxPopCurrent(nullptr);
                return -1;
            }
            std::string name(e.name, strnlen(e.name, sizeof(e.name)));
            TensorRef tr;
            tr.ptr = d_weights + (e.offset - data_start);
            tr.dtype = e.dtype;
            tr.ndim = e.ndim;
            for (int d = 0; d < 4; ++d) tr.shape[d] = e.shape[d];
            tr.nbytes = e.nbytes;
            W[name] = tr;

            if (name == "decoder.generator.m_source.l_linear.weight" && e.nbytes >= 9 * sizeof(float)) {
                memcpy(h_msrc_w, (const uint8_t*)wmap + e.offset, 9 * sizeof(float));
            } else if (name == "decoder.generator.m_source.l_linear.bias" && e.nbytes >= sizeof(float)) {
                memcpy(&h_msrc_b, (const uint8_t*)wmap + e.offset, sizeof(float));
            }
        }
        munmap(wmap, fsz);

        // mmap voices_fp16.bin (stays paged on disk; only touched voice pages enter RSS)
        voices_fd = open(voices_path, O_RDONLY);
        if (voices_fd < 0) {
            set_last_error("Cannot open voices file: %s", voices_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        struct stat vst;
        if (fstat(voices_fd, &vst) != 0 || vst.st_size < (off_t)sizeof(VoicesHeader)) {
            set_last_error("Invalid or truncated voices file: %s", voices_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        voices_file_bytes = (size_t)vst.st_size;
        voices_map = mmap(nullptr, voices_file_bytes, PROT_READ, MAP_PRIVATE, voices_fd, 0);
        if (voices_map == MAP_FAILED) {
            voices_map = nullptr;
            set_last_error("mmap failed for voices file: %s", voices_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        const VoicesHeader* vhdr = (const VoicesHeader*)voices_map;
        if (memcmp(vhdr->magic, "KVOIC87", 7) != 0) {
            set_last_error("Invalid voices magic in %s (expected KVOIC87)", voices_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        num_speakers = vhdr->num_speakers;
        voices_max_len = vhdr->max_len;
        voices_style_dim = vhdr->style_dim;
        size_t expected_vbytes = sizeof(VoicesHeader) +
            (size_t)num_speakers * (size_t)voices_max_len * (size_t)voices_style_dim * sizeof(uint16_t);
        if (num_speakers == 0 || voices_max_len == 0 || voices_style_dim != 256 || voices_file_bytes < expected_vbytes) {
            set_last_error("Malformed voices header/payload in %s", voices_path);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }
        voices_fp16 = (const uint16_t*)((const uint8_t*)voices_map + sizeof(VoicesHeader));

        // Allocate single static reusable GPU scratchpad arena
        size_t big_sz   = align256((size_t)128 * max_stft * sizeof(float));
        size_t aux_each = align256(std::max<size_t>(4 * 1024 * 1024, (size_t)1090 * max_frames * sizeof(float)));
        size_t d_sz     = std::max(big_sz, 4 * aux_each);
        size_t xinf_sz  = align256((size_t)128 * max_stft * sizeof(uint16_t));
        size_t im2c_sz  = align256(3355443ULL * sizeof(uint16_t)); // 6.4 MiB
        size_t har_sz   = align256((size_t)22 * max_stft * sizeof(float));
        size_t small_sz = align256(1024ULL * 1024ULL);

        scratch_bytes = 3 * big_sz + d_sz + xinf_sz + im2c_sz + har_sz + small_sz;
        if (cu.cuMemAlloc(&d_arena, scratch_bytes) != 0) {
            set_last_error("Failed to allocate GPU scratchpad arena (%zu bytes)", scratch_bytes);
            cu.cuCtxPopCurrent(nullptr);
            return -1;
        }

        CUdeviceptr cur = d_arena;
        buf_a       = cur; cur += big_sz;
        buf_b       = cur; cur += big_sz;
        buf_c       = cur; cur += big_sz;
        buf_d       = cur; cur += d_sz;
        buf_xin_f16 = cur; cur += xinf_sz;
        buf_im2col  = cur; cur += im2c_sz;
        buf_har     = cur; cur += har_sz;
        buf_small   = cur; cur += small_sz;

        buf_aux1 = buf_d;
        buf_aux2 = buf_d + aux_each;
        buf_aux3 = buf_d + 2 * aux_each;
        buf_aux4 = buf_d + 3 * aux_each;

        CU_CHECK(cu.cuCtxPopCurrent(nullptr));
        return 0;
    }

    int synthesize(const int32_t* raw_tokens, int n_raw, int voice_idx, float speed,
                   float* out_pcm, int max_samples, double* out_gpu_ms) {
        clear_last_error();
        if (!out_pcm || max_samples <= 0) {
            set_last_error("out_pcm must be non-NULL and max_samples > 0");
            return -1;
        }
        if (n_raw < 0 || n_raw + 2 > max_tokens || (n_raw > 0 && !raw_tokens)) {
            set_last_error("n_raw=%d out of range (max %d)", n_raw, max_tokens - 2);
            return -1;
        }
        if (voice_idx < 0 || voice_idx >= (int)num_speakers) voice_idx = 0;
        if (speed <= 0.05f) speed = 1.0f;

        CtxScope ctx_guard(cu, ctx);
        if (!ctx_guard.active) {
            set_last_error("Failed to push CUDA context");
            return -1;
        }
        double t_start = now_ms();

        int N = n_raw + 2;
        std::vector<int32_t> ids(N, 0);
        for (int i = 0; i < n_raw; ++i) ids[i + 1] = raw_tokens[i];

        int style_idx = std::min(std::max(n_raw, 0), (int)voices_max_len - 1);
        const uint16_t* vptr = voices_fp16 + ((size_t)voice_idx * voices_max_len + style_idx) * voices_style_dim;
        float h_style[256];
        for (int i = 0; i < 256; ++i) h_style[i] = fp16_to_fp32(vptr[i]);

        CUdeviceptr d_ids        = buf_small;
        CUdeviceptr d_aln_idx    = d_ids + 4096;
        CUdeviceptr d_s_dec      = d_aln_idx + 4096;
        CUdeviceptr d_s_pro      = d_s_dec + 1024;
        CUdeviceptr d_style_proj = d_s_pro + 1024;
        CUdeviceptr d_F0_pred    = d_style_proj + 16384;
        CUdeviceptr d_N_pred     = d_F0_pred + 8192;
        CUdeviceptr d_F0_c       = d_N_pred + 8192;
        CUdeviceptr d_N_c        = d_F0_c + 8192;

        CU_CHECK(cu.cuMemcpyHtoDAsync(d_ids, ids.data(), (size_t)N * sizeof(int32_t), stream));
        CU_CHECK(cu.cuMemcpyHtoDAsync(d_s_dec, h_style, 128 * sizeof(float), stream));
        CU_CHECK(cu.cuMemcpyHtoDAsync(d_s_pro, h_style + 128, 128 * sizeof(float), stream));

        // ---- Stage A: ALBERT -> bert_dur [N, 768] -> bert_encoder -> [N, 512] ----
        {
            int D128 = 128, D768 = 768, D2048 = 2048, n_heads = 12, hd = 64;
            float eps12 = 1e-12f;
            CUdeviceptr we = wptr("bert.embeddings.word_embeddings.weight");
            CUdeviceptr pe = wptr("bert.embeddings.position_embeddings.weight");
            CUdeviceptr te = wptr("bert.embeddings.token_type_embeddings.weight");
            void* a_emb[] = { &d_ids, &we, &pe, &te, &buf_b, &N, &D128 };
            cu.cuLaunchKernel(k_albert_embed, divup(N * D128, 256), 1, 1, 256, 1, 1, 0, stream, a_emb, nullptr);

            CUdeviceptr null_p = 0;
            CUdeviceptr ln_w = wptr("bert.embeddings.LayerNorm.weight");
            CUdeviceptr ln_b = wptr("bert.embeddings.LayerNorm.bias");
            void* a_ln0[] = { &buf_b, &null_p, &ln_w, &ln_b, &buf_a, &N, &D128, &eps12 };
            cu.cuLaunchKernel(k_ln_rows, (unsigned)N, 1, 1, 128, 1, 1, 0, stream, a_ln0, nullptr);

            op_linear(buf_a, wptr("bert.encoder.embedding_hidden_mapping_in.weight"),
                      wptr("bert.encoder.embedding_hidden_mapping_in.bias"),
                      buf_aux1, buf_im2col, N, D768, D128);

            const std::string pfx = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
            CUdeviceptr w_q  = wptr_s(pfx + "attention.query.weight");
            CUdeviceptr b_q  = wptr_s(pfx + "attention.query.bias");
            CUdeviceptr w_k  = wptr_s(pfx + "attention.key.weight");
            CUdeviceptr b_k  = wptr_s(pfx + "attention.key.bias");
            CUdeviceptr w_v  = wptr_s(pfx + "attention.value.weight");
            CUdeviceptr b_v  = wptr_s(pfx + "attention.value.bias");
            CUdeviceptr w_d  = wptr_s(pfx + "attention.dense.weight");
            CUdeviceptr b_d  = wptr_s(pfx + "attention.dense.bias");
            CUdeviceptr alnw = wptr_s(pfx + "attention.LayerNorm.weight");
            CUdeviceptr alnb = wptr_s(pfx + "attention.LayerNorm.bias");
            CUdeviceptr w_f1 = wptr_s(pfx + "ffn.weight");
            CUdeviceptr b_f1 = wptr_s(pfx + "ffn.bias");
            CUdeviceptr w_f2 = wptr_s(pfx + "ffn_output.weight");
            CUdeviceptr b_f2 = wptr_s(pfx + "ffn_output.bias");
            CUdeviceptr flnw = wptr_s(pfx + "full_layer_layer_norm.weight");
            CUdeviceptr flnb = wptr_s(pfx + "full_layer_layer_norm.bias");

            for (int layer = 0; layer < 12; ++layer) {
                op_linear(buf_aux1, w_q, b_q, buf_aux2, buf_im2col, N, D768, D768);
                op_linear(buf_aux1, w_k, b_k, buf_aux3, buf_im2col, N, D768, D768);
                op_linear(buf_aux1, w_v, b_v, buf_aux4, buf_im2col, N, D768, D768);

                void* a_att[] = { &buf_aux2, &buf_aux3, &buf_aux4, &buf_a, &N, &n_heads, &hd };
                cu.cuLaunchKernel(k_albert_attn, 12, (unsigned)N, 1, 64, 1, 1, 0, stream, a_att, nullptr);

                op_linear(buf_a, w_d, b_d, buf_b, buf_im2col, N, D768, D768);
                void* a_ln1[] = { &buf_b, &buf_aux1, &alnw, &alnb, &buf_a, &N, &D768, &eps12 };
                cu.cuLaunchKernel(k_ln_rows, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, a_ln1, nullptr);

                op_linear(buf_a, w_f1, b_f1, buf_aux2, buf_im2col, N, D2048, D768);
                int n_ff = N * D2048;
                void* a_gelu[] = { &buf_aux2, &n_ff };
                cu.cuLaunchKernel(k_gelu_new, divup(n_ff, 256), 1, 1, 256, 1, 1, 0, stream, a_gelu, nullptr);

                op_linear(buf_aux2, w_f2, b_f2, buf_b, buf_im2col, N, D768, D2048);
                void* a_ln2[] = { &buf_b, &buf_a, &flnw, &flnb, &buf_aux1, &N, &D768, &eps12 };
                cu.cuLaunchKernel(k_ln_rows, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, a_ln2, nullptr);
            }
            dump_tensor("bert_dur", buf_aux1, (size_t)N * 768);

            op_linear(buf_aux1, wptr("bert_encoder.weight"), wptr("bert_encoder.bias"),
                      buf_a, buf_im2col, N, 512, 768);
        }

        // ---- Stage B: DurationEncoder -> d [N, 640] (in buf_aux1) + Duration Head ----
        {
            int D512 = 512, D128 = 128;
            float eps5 = 1e-5f;
            void* a_cat0[] = { &buf_a, &d_s_pro, &buf_aux1, &N, &D512, &D128 };
            cu.cuLaunchKernel(k_concat_style, divup(N * 640, 256), 1, 1, 256, 1, 1, 0, stream, a_cat0, nullptr);

            for (int k = 0; k < 3; ++k) {
                op_bilstm(buf_aux1, "predictor.text_encoder.lstms." + std::to_string(2 * k),
                          buf_a, buf_aux2, buf_aux3, N, 640);
                std::string an = "predictor.text_encoder.lstms." + std::to_string(2 * k + 1);
                op_gemv(wptr_s(an + ".fc.weight"), d_s_pro, wptr_s(an + ".fc.bias"), d_style_proj, 1024, 128);
                void* a_aln[] = { &buf_a, &d_style_proj, &buf_b, &N, &D512, &eps5 };
                cu.cuLaunchKernel(k_adaln_rows, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, a_aln, nullptr);
                void* a_cat[] = { &buf_b, &d_s_pro, &buf_aux1, &N, &D512, &D128 };
                cu.cuLaunchKernel(k_concat_style, divup(N * 640, 256), 1, 1, 256, 1, 1, 0, stream, a_cat, nullptr);
            }
            dump_tensor("d", buf_aux1, (size_t)N * 640);

            op_bilstm(buf_aux1, "predictor.lstm", buf_a, buf_aux2, buf_aux3, N, 640);
            op_linear(buf_a, wptr("predictor.duration_proj.linear_layer.weight"),
                      wptr("predictor.duration_proj.linear_layer.bias"),
                      buf_b, buf_im2col, N, 50, 512);
        }

        h_dur_logits.resize((size_t)N * 50);
        CU_CHECK(cu.cuMemcpyDtoHAsync(h_dur_logits.data(), buf_b, (size_t)N * 50 * sizeof(float), stream));
        CU_CHECK(cu.cuStreamSynchronize(stream));

        h_aln_idx.clear();
        for (int i = 0; i < N; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < 50; ++j) sum += 1.0f / (1.0f + expf(-h_dur_logits[i * 50 + j]));
            int d_i = std::max(1, (int)lrintf(sum / speed));
            for (int r = 0; r < d_i; ++r) h_aln_idx.push_back(i);
        }
        int T = (int)h_aln_idx.size();
        if (T > max_frames) {
            fprintf(stderr, "[kokoro_cuda] Clamping T=%d frames to max_frames=%d\n", T, max_frames);
            T = max_frames;
        }
        int T2 = 2 * T;
        int L_audio = T2 * 300;
        int L_stft = L_audio / 5 + 1;
        if (L_audio > max_samples) {
            set_last_error("Output %d samples exceeds caller max_samples %d", L_audio, max_samples);
            return -1;
        }
        CU_CHECK(cu.cuMemcpyHtoDAsync(d_aln_idx, h_aln_idx.data(), (size_t)T * sizeof(int32_t), stream));

        // ---- Stage C: ProsodyPredictor.F0Ntrain -> F0_pred [2T], N_pred [2T] ----
        {
            int D640 = 640;
            void* a_gr[] = { &buf_aux1, &d_aln_idx, &buf_aux2, &D640, &T };
            cu.cuLaunchKernel(k_gather_rows, divup(T * 640, 256), 1, 1, 256, 1, 1, 0, stream, a_gr, nullptr);

            op_bilstm(buf_aux2, "predictor.shared", buf_a, buf_aux3, buf_aux4, T, 640);
            op_transpose(buf_a, buf_aux1, T, 512);

            op_adain_resblk1d(buf_aux1, d_s_pro, "predictor.F0.0", buf_a,    buf_b, buf_c, d_style_proj, 512, 512, T,  false, false);
            op_adain_resblk1d(buf_a,    d_s_pro, "predictor.F0.1", buf_aux2, buf_b, buf_c, d_style_proj, 512, 256, T,  true,  true);
            op_adain_resblk1d(buf_aux2, d_s_pro, "predictor.F0.2", buf_a,    buf_b, buf_c, d_style_proj, 256, 256, T2, false, false);
            {
                int ci = 256, co = 1, k1 = 1, s1 = 1, p0 = 0;
                CUdeviceptr fw = wptr("predictor.F0_proj.weight"), fb = wptr("predictor.F0_proj.bias");
                void* a_p[] = { &buf_a, &fw, &fb, &d_F0_pred, &ci, &co, &T2, &T2, &k1, &s1, &p0 };
                cu.cuLaunchKernel(k_conv1d_f32, divup(T2, 256), 1, 1, 256, 1, 1, 0, stream, a_p, nullptr);
            }
            dump_tensor("F0_pred", d_F0_pred, (size_t)T2);

            op_adain_resblk1d(buf_aux1, d_s_pro, "predictor.N.0", buf_a,    buf_b, buf_c, d_style_proj, 512, 512, T,  false, false);
            op_adain_resblk1d(buf_a,    d_s_pro, "predictor.N.1", buf_aux2, buf_b, buf_c, d_style_proj, 512, 256, T,  true,  true);
            op_adain_resblk1d(buf_aux2, d_s_pro, "predictor.N.2", buf_a,    buf_b, buf_c, d_style_proj, 256, 256, T2, false, false);
            {
                int ci = 256, co = 1, k1 = 1, s1 = 1, p0 = 0;
                CUdeviceptr nw = wptr("predictor.N_proj.weight"), nb = wptr("predictor.N_proj.bias");
                void* a_p[] = { &buf_a, &nw, &nb, &d_N_pred, &ci, &co, &T2, &T2, &k1, &s1, &p0 };
                cu.cuLaunchKernel(k_conv1d_f32, divup(T2, 256), 1, 1, 256, 1, 1, 0, stream, a_p, nullptr);
            }
            dump_tensor("N_pred", d_N_pred, (size_t)T2);
        }

        h_f0.resize(T2);
        CU_CHECK(cu.cuMemcpyDtoHAsync(h_f0.data(), d_F0_pred, (size_t)T2 * sizeof(float), stream));

        // ---- Stage D: TextEncoder -> t_en [512, N] -> asr [512, T] (in buf_aux1) ----
        {
            int D512 = 512;
            float eps5 = 1e-5f, slope = 0.2f;
            CUdeviceptr tew = wptr("text_encoder.embedding.weight");
            CUdeviceptr cur_t = buf_a, nxt_t = buf_b;
            void* a_em[] = { &d_ids, &tew, &cur_t, &N, &D512 };
            cu.cuLaunchKernel(k_embed_t, divup(D512 * N, 256), 1, 1, 256, 1, 1, 0, stream, a_em, nullptr);

            for (int k = 0; k < 3; ++k) {
                std::string cp = "text_encoder.cnn." + std::to_string(k);
                op_conv1d(cur_t, wptr_s(cp + ".0.weight"), wptr_s(cp + ".0.bias"), nxt_t,
                          512, 512, N, 5, 1, 2, 1, 0);
                CUdeviceptr g = wptr_s(cp + ".1.gamma"), b = wptr_s(cp + ".1.beta");
                void* a_ln[] = { &nxt_t, &g, &b, &D512, &N, &eps5, &slope };
                cu.cuLaunchKernel(k_ln_cols_lrelu, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, a_ln, nullptr);
                std::swap(cur_t, nxt_t);
            }
            op_transpose(cur_t, nxt_t, 512, N);
            op_bilstm(nxt_t, "text_encoder.lstm", cur_t, buf_aux2, buf_aux3, N, 512);
            op_transpose(cur_t, nxt_t, N, 512);
            dump_tensor("t_en", nxt_t, (size_t)512 * N);

            void* a_gc[] = { &nxt_t, &d_aln_idx, &buf_aux1, &D512, &N, &T };
            cu.cuLaunchKernel(k_gather_cols, divup(512 * T, 256), 1, 1, 256, 1, 1, 0, stream, a_gc, nullptr);
            dump_tensor("asr", buf_aux1, (size_t)512 * T);
        }

        // ---- Stage E: Decoder Pre-Generator -> dec_x [512, 2T] ----
        {
            int c1 = 1, k3 = 3, s2 = 2, p1 = 1;
            CUdeviceptr f0w = wptr("decoder.F0_conv.weight"), f0b = wptr("decoder.F0_conv.bias");
            void* a_f0c[] = { &d_F0_pred, &f0w, &f0b, &d_F0_c, &c1, &c1, &T2, &T, &k3, &s2, &p1 };
            cu.cuLaunchKernel(k_conv1d_f32, divup(T, 256), 1, 1, 256, 1, 1, 0, stream, a_f0c, nullptr);

            CUdeviceptr nw = wptr("decoder.N_conv.weight"), nb = wptr("decoder.N_conv.bias");
            void* a_nc[] = { &d_N_pred, &nw, &nb, &d_N_c, &c1, &c1, &T2, &T, &k3, &s2, &p1 };
            cu.cuLaunchKernel(k_conv1d_f32, divup(T, 256), 1, 1, 256, 1, 1, 0, stream, a_nc, nullptr);

            op_conv1d(buf_aux1, wptr("decoder.asr_res.0.weight"), wptr("decoder.asr_res.0.bias"), buf_aux2,
                      512, 64, T, 1, 1, 0, 1, 0);

            size_t t_bytes = (size_t)T * sizeof(float);
            cu.cuMemcpyDtoDAsync(buf_aux3, buf_aux1, 512 * t_bytes, stream);
            cu.cuMemcpyDtoDAsync(buf_aux3 + 512 * t_bytes, d_F0_c, t_bytes, stream);
            cu.cuMemcpyDtoDAsync(buf_aux3 + 513 * t_bytes, d_N_c, t_bytes, stream);

            op_adain_resblk1d(buf_aux3, d_s_dec, "decoder.encode", buf_aux4, buf_a, buf_b, d_style_proj, 514, 1024, T, false, true);

            for (int b = 0; b < 3; ++b) {
                cu.cuMemcpyDtoDAsync(buf_aux3, buf_aux4, 1024 * t_bytes, stream);
                cu.cuMemcpyDtoDAsync(buf_aux3 + 1024 * t_bytes, buf_aux2, 64 * t_bytes, stream);
                cu.cuMemcpyDtoDAsync(buf_aux3 + 1088 * t_bytes, d_F0_c, t_bytes, stream);
                cu.cuMemcpyDtoDAsync(buf_aux3 + 1089 * t_bytes, d_N_c, t_bytes, stream);
                op_adain_resblk1d(buf_aux3, d_s_dec, "decoder.decode." + std::to_string(b),
                                  buf_aux4, buf_a, buf_b, d_style_proj, 1090, 1024, T, false, true);
            }

            cu.cuMemcpyDtoDAsync(buf_aux3, buf_aux4, 1024 * t_bytes, stream);
            cu.cuMemcpyDtoDAsync(buf_aux3 + 1024 * t_bytes, buf_aux2, 64 * t_bytes, stream);
            cu.cuMemcpyDtoDAsync(buf_aux3 + 1088 * t_bytes, d_F0_c, t_bytes, stream);
            cu.cuMemcpyDtoDAsync(buf_aux3 + 1089 * t_bytes, d_N_c, t_bytes, stream);
            op_adain_resblk1d(buf_aux3, d_s_dec, "decoder.decode.3",
                              buf_c, buf_a, buf_b, d_style_proj, 1090, 512, T, true, true);
            dump_tensor("dec_x", buf_c, (size_t)512 * T2);
        }

        // ---- Stage F: SourceModuleHnNSF + GPU 20-pt STFT -> buf_har [22, L_stft] ----
        CU_CHECK(cu.cuStreamSynchronize(stream));
        h_har_src.resize(L_audio);
        run_sinegen_cpu(h_f0.data(), T2, h_har_src.data());

        CU_CHECK(cu.cuMemcpyHtoDAsync(buf_a, h_har_src.data(), (size_t)L_audio * sizeof(float), stream));
        {
            void* a_stft[] = { &buf_a, &buf_har, &L_audio, &L_stft };
            cu.cuLaunchKernel(k_stft, divup(L_stft, 256), 1, 1, 256, 1, 1, 0, stream, a_stft, nullptr);
        }
        dump_tensor("har", buf_har, (size_t)22 * L_stft);

        // ---- Stage G: Generator (i=0: 512->256, 2T->20T; i=1: 256->128, 20T->120T+1) ----
        size_t big_floats = (size_t)128 * max_stft;
        const int res_ks[3] = {3, 7, 11};
        float slope01 = 0.1f, one = 1.0f, inv3 = 1.0f / 3.0f;

        // ---- i = 0 ----
        {
            int L0 = 20 * T;
            int n_in = 512 * T2;
            void* a_lr[] = { &buf_c, &buf_d, &n_in, &slope01 };
            cu.cuLaunchKernel(k_lrelu, divup(n_in, 256), 1, 1, 256, 1, 1, 0, stream, a_lr, nullptr);

            op_conv_transpose1d(buf_d, wptr("decoder.generator.ups.0.weight"),
                                wptr("decoder.generator.ups.0.bias"), buf_a,
                                buf_c, big_floats, 512, 256, T2, 20, 10, 5);

            op_conv1d(buf_har, wptr("decoder.generator.noise_convs.0.weight"),
                      wptr("decoder.generator.noise_convs.0.bias"), buf_b,
                      22, 256, L_stft, 12, 6, 3, 1, 0);
            op_gen_resblock(buf_b, buf_c, buf_d, d_s_dec, d_style_proj, "decoder.generator.noise_res.0", 256, L0, 7);

            int n0 = 256 * L0;
            void* a_add[] = { &buf_a, &buf_b, &buf_a, &n0, &one };
            cu.cuLaunchKernel(k_add_scaled, divup(n0, 256), 1, 1, 256, 1, 1, 0, stream, a_add, nullptr);
            op_f32_to_f16(buf_a, buf_xin_f16, n0);

            for (int j = 0; j < 3; ++j) {
                if (j > 0) op_f16_to_f32(buf_xin_f16, buf_a, n0);
                op_gen_resblock(buf_a, buf_b, buf_c, d_s_dec, d_style_proj,
                                "decoder.generator.resblocks." + std::to_string(j), 256, L0, res_ks[j]);
                if (j == 0) {
                    cu.cuMemcpyDtoDAsync(buf_d, buf_a, (size_t)n0 * sizeof(float), stream);
                } else {
                    void* a_acc[] = { &buf_d, &buf_a, &buf_d, &n0, &one };
                    cu.cuLaunchKernel(k_add_scaled, divup(n0, 256), 1, 1, 256, 1, 1, 0, stream, a_acc, nullptr);
                }
            }
            void* a_sc[] = { &buf_d, &n0, &inv3 };
            cu.cuLaunchKernel(k_scale, divup(n0, 256), 1, 1, 256, 1, 1, 0, stream, a_sc, nullptr);
        }

        // ---- i = 1 ----
        {
            int L0 = 20 * T;
            int L1_raw = 120 * T;
            int L1 = L_stft;
            int n_in = 256 * L0;
            void* a_lr[] = { &buf_d, &buf_a, &n_in, &slope01 };
            cu.cuLaunchKernel(k_lrelu, divup(n_in, 256), 1, 1, 256, 1, 1, 0, stream, a_lr, nullptr);

            op_conv_transpose1d(buf_a, wptr("decoder.generator.ups.1.weight"),
                                wptr("decoder.generator.ups.1.bias"), buf_b,
                                buf_c, big_floats, 256, 128, L0, 12, 6, 3);

            int C128 = 128;
            void* a_rp[] = { &buf_b, &buf_a, &C128, &L1_raw };
            cu.cuLaunchKernel(k_refpad, divup(128 * L1, 256), 1, 1, 256, 1, 1, 0, stream, a_rp, nullptr);

            op_conv1d(buf_har, wptr("decoder.generator.noise_convs.1.weight"),
                      wptr("decoder.generator.noise_convs.1.bias"), buf_b,
                      22, 128, L1, 1, 1, 0, 1, 0);
            op_gen_resblock(buf_b, buf_c, buf_d, d_s_dec, d_style_proj, "decoder.generator.noise_res.1", 128, L1, 11);

            int n1 = 128 * L1;
            void* a_add[] = { &buf_a, &buf_b, &buf_a, &n1, &one };
            cu.cuLaunchKernel(k_add_scaled, divup(n1, 256), 1, 1, 256, 1, 1, 0, stream, a_add, nullptr);
            op_f32_to_f16(buf_a, buf_xin_f16, n1);

            for (int j = 0; j < 3; ++j) {
                if (j > 0) op_f16_to_f32(buf_xin_f16, buf_a, n1);
                op_gen_resblock(buf_a, buf_b, buf_c, d_s_dec, d_style_proj,
                                "decoder.generator.resblocks." + std::to_string(3 + j), 128, L1, res_ks[j]);
                if (j == 0) {
                    cu.cuMemcpyDtoDAsync(buf_d, buf_a, (size_t)n1 * sizeof(float), stream);
                } else {
                    void* a_acc[] = { &buf_d, &buf_a, &buf_d, &n1, &one };
                    cu.cuLaunchKernel(k_add_scaled, divup(n1, 256), 1, 1, 256, 1, 1, 0, stream, a_acc, nullptr);
                }
            }
            void* a_sc[] = { &buf_d, &n1, &inv3 };
            cu.cuLaunchKernel(k_scale, divup(n1, 256), 1, 1, 256, 1, 1, 0, stream, a_sc, nullptr);
        }

        // ---- Stage H: LeakyReLU(0.01) -> conv_post(128->22, k=7, p=3) -> 20-pt iSTFT ----
        {
            int n1 = 128 * L_stft;
            float slope001 = 0.01f;
            void* a_lr[] = { &buf_d, &buf_a, &n1, &slope001 };
            cu.cuLaunchKernel(k_lrelu, divup(n1, 256), 1, 1, 256, 1, 1, 0, stream, a_lr, nullptr);

            op_conv1d(buf_a, wptr("decoder.generator.conv_post.weight"),
                      wptr("decoder.generator.conv_post.bias"), buf_b,
                      128, 22, L_stft, 7, 1, 3, 1, 0);
            dump_tensor("conv_post", buf_b, (size_t)22 * L_stft);

            void* a_istft[] = { &buf_b, &buf_a, &L_audio, &L_stft };
            cu.cuLaunchKernel(k_post_istft, divup(L_audio, 256), 1, 1, 256, 1, 1, 0, stream, a_istft, nullptr);
            dump_tensor("wav", buf_a, (size_t)L_audio);
        }

        CU_CHECK(cu.cuMemcpyDtoHAsync(out_pcm, buf_a, (size_t)L_audio * sizeof(float), stream));
        CU_CHECK(cu.cuStreamSynchronize(stream));

        double elapsed = now_ms() - t_start;
        if (out_gpu_ms) *out_gpu_ms = elapsed;
        return L_audio;
    }

    ~kokoro_engine() {
        if (ctx) {
            cu.cuCtxPushCurrent(ctx);
            if (d_arena) cu.cuMemFree(d_arena);
            if (d_weights) cu.cuMemFree(d_weights);
            if (mod) cu.cuModuleUnload(mod);
            if (stream) cu.cuStreamDestroy(stream);
            cu.cuCtxDestroy(ctx);
        }
        if (voices_map && voices_map != MAP_FAILED) munmap(voices_map, voices_file_bytes);
        if (voices_fd >= 0) close(voices_fd);
        if (cu.lib) dlclose(cu.lib);
    }
};

// ============================================================================
// Public C ABI
// ============================================================================
extern "C" {

kokoro_engine_t* kokoro_create(const char* weights_path, const char* voices_path,
                               int max_tokens, int max_frames) {
    kokoro_engine_t* eng = new kokoro_engine();
    if (eng->init(weights_path, voices_path, max_tokens, max_frames) != 0) {
        delete eng;
        return nullptr;
    }
    return eng;
}

int kokoro_synthesize(kokoro_engine_t* handle, const int32_t* token_ids, int n_tokens,
                      int voice_idx, float speed, float* out_pcm, int max_samples,
                      double* out_gpu_ms) {
    if (!handle) {
        set_last_error("kokoro_synthesize called with NULL handle");
        return -1;
    }
    return handle->synthesize(token_ids, n_tokens, voice_idx, speed, out_pcm, max_samples, out_gpu_ms);
}

void kokoro_get_mem_info(const kokoro_engine_t* handle, size_t* out_weights_bytes,
                         size_t* out_scratch_bytes) {
    if (!handle) return;
    if (out_weights_bytes) *out_weights_bytes = handle->weights_bytes;
    if (out_scratch_bytes) *out_scratch_bytes = handle->scratch_bytes;
}

int kokoro_get_num_voices(const kokoro_engine_t* handle) {
    return handle ? (int)handle->num_speakers : 0;
}

int kokoro_get_max_samples(const kokoro_engine_t* handle) {
    return handle ? handle->max_audio : 0;
}

void kokoro_set_deterministic(kokoro_engine_t* handle, int deterministic) {
    if (!handle) return;
    handle->deterministic = deterministic ? 1 : 0;
}

void kokoro_set_debug_dump_dir(kokoro_engine_t* handle, const char* dir) {
    if (!handle) return;
    handle->debug_dump_dir = dir ? std::string(dir) : std::string();
}

void kokoro_destroy(kokoro_engine_t* handle) {
    delete handle;
}

const char* kokoro_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
