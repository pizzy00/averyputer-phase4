#include "avery_cartridge_cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace avery {

static inline bool ck_cuda(cudaError_t err) {
    return err == cudaSuccess;
}

static inline bool ck_blas(cublasStatus_t st) {
    return st == CUBLAS_STATUS_SUCCESS;
}

template <typename T>
static bool alloc_copy(T ** d_dst, const T * h_src, size_t n) {
    if (!ck_cuda(cudaMalloc(d_dst, n * sizeof(T)))) return false;
    return ck_cuda(cudaMemcpy(*d_dst, h_src, n * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
static void safe_free(T * & ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

// One block per token row: computes x15 = RMSNorm(h15), x19 = RMSNorm(h19), u_raw = g*x15 + (1-g)*x19
__global__ void k_rms_fuse(
    const float * __restrict__ h15,
    const float * __restrict__ h19,
    const float * __restrict__ w15,
    const float * __restrict__ w19,
    const float * __restrict__ gate,
    float * __restrict__ x15_out,
    float * __restrict__ x19_out,
    float * __restrict__ uraw_out,
    uint32_t d_model) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float * r15 = h15 + static_cast<size_t>(tok) * d_model;
    const float * r19 = h19 + static_cast<size_t>(tok) * d_model;

    __shared__ double sm15[256];
    __shared__ double sm19[256];
    double s15 = 0.0;
    double s19 = 0.0;
    for (uint32_t i = tid; i < d_model; i += blockDim.x) {
        double a = static_cast<double>(r15[i]);
        double b = static_cast<double>(r19[i]);
        s15 += a * a;
        s19 += b * b;
    }
    sm15[tid] = s15;
    sm19[tid] = s19;
    __syncthreads();
    for (uint32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm15[tid] += sm15[tid + stride];
            sm19[tid] += sm19[tid + stride];
        }
        __syncthreads();
    }
    const float inv15 = rsqrtf(static_cast<float>(sm15[0] / d_model) + 1e-6f);
    const float inv19 = rsqrtf(static_cast<float>(sm19[0] / d_model) + 1e-6f);

    float * o15 = x15_out + static_cast<size_t>(tok) * d_model;
    float * o19 = x19_out + static_cast<size_t>(tok) * d_model;
    float * ou = uraw_out + static_cast<size_t>(tok) * d_model;
    for (uint32_t i = tid; i < d_model; i += blockDim.x) {
        float v15 = r15[i] * inv15 * w15[i];
        float v19 = r19[i] * inv19 * w19[i];
        float g = gate[i];
        o15[i] = v15;
        o19[i] = v19;
        ou[i] = g * v15 + (1.0f - g) * v19;
    }
}

__global__ void k_add_bias(float * __restrict__ y, const float * __restrict__ b, size_t n_tokens, uint32_t d_q) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = n_tokens * d_q;
    if (idx < total) {
        y[idx] += b[idx % d_q];
    }
}

__global__ void k_router_eval(
    const float * __restrict__ h15_last,
    const float * __restrict__ h19_last,
    const float * __restrict__ rw15,
    const float * __restrict__ rw19,
    const float * __restrict__ fc1_w,
    const float * __restrict__ fc1_b,
    const float * __restrict__ fc2_w,
    const float * __restrict__ fc2_b,
    float * __restrict__ out_score,
    uint32_t d_model,
    uint32_t rh) {
    const uint32_t tid = threadIdx.x;
    __shared__ double sm15[256];
    __shared__ double sm19[256];
    __shared__ float inv15, inv19;
    __shared__ float hid[64];

    double s15 = 0.0, s19 = 0.0;
    for (uint32_t i = tid; i < d_model; i += blockDim.x) {
        double a = static_cast<double>(h15_last[i]);
        double b = static_cast<double>(h19_last[i]);
        s15 += a * a;
        s19 += b * b;
    }
    sm15[tid] = s15;
    sm19[tid] = s19;
    __syncthreads();
    for (uint32_t stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm15[tid] += sm15[tid + stride];
            sm19[tid] += sm19[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        inv15 = rsqrtf(static_cast<float>(sm15[0] / d_model) + 1e-6f);
        inv19 = rsqrtf(static_cast<float>(sm19[0] / d_model) + 1e-6f);
    }
    __syncthreads();

    for (uint32_t o = tid; o < rh; o += blockDim.x) {
        const float * wo = fc1_w + static_cast<size_t>(o) * (2 * d_model);
        float acc = fc1_b[o];
        for (uint32_t i = 0; i < d_model; ++i) {
            acc += wo[i] * (h15_last[i] * inv15 * rw15[i]);
        }
        for (uint32_t i = 0; i < d_model; ++i) {
            acc += wo[d_model + i] * (h19_last[i] * inv19 * rw19[i]);
        }
        hid[o] = acc > 0.0f ? acc : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float sc = fc2_b[0];
        for (uint32_t o = 0; o < rh; ++o) sc += fc2_w[o] * hid[o];
        out_score[0] = sc;
    }
}

__global__ void k_ortho_inject_last_row(
    float * __restrict__ h_row,
    const float * __restrict__ write_act_w,
    float write_alpha_softplus,
    int action_idx,
    const float * __restrict__ v_clean,
    int add_fa,
    float fa_alpha,
    uint32_t d_model) {
    const uint32_t tid = threadIdx.x;
    __shared__ double sm_h[256];
    __shared__ double sm_dot[256];

    if (action_idx >= 0) {
        double ss = 0.0;
        for (uint32_t d = tid; d < d_model; d += blockDim.x) {
            double v = static_cast<double>(h_row[d]);
            ss += v * v;
        }
        sm_h[tid] = ss;
        __syncthreads();
        for (uint32_t stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sm_h[tid] += sm_h[tid + stride];
            __syncthreads();
        }
        const float inv_h = 1.0f / fmaxf(sqrtf(static_cast<float>(sm_h[0])), 1e-6f);

        double dt = 0.0;
        for (uint32_t d = tid; d < d_model; d += blockDim.x) {
            float raw = write_act_w[static_cast<size_t>(d) * 4 + action_idx];
            dt += static_cast<double>(raw) * static_cast<double>(h_row[d] * inv_h);
        }
        sm_dot[tid] = dt;
        __syncthreads();
        for (uint32_t stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sm_dot[tid] += sm_dot[tid + stride];
            __syncthreads();
        }
        const float dot_val = static_cast<float>(sm_dot[0]);

        for (uint32_t d = tid; d < d_model; d += blockDim.x) {
            float raw = write_act_w[static_cast<size_t>(d) * 4 + action_idx];
            float hh = h_row[d] * inv_h;
            float delta = (raw - dot_val * hh) * write_alpha_softplus;
            if (add_fa) delta += fa_alpha * v_clean[d];
            h_row[d] += delta;
        }
    } else if (add_fa) {
        for (uint32_t d = tid; d < d_model; d += blockDim.x) {
            h_row[d] += fa_alpha * v_clean[d];
        }
    }
}

// AVP3: Apply live low-rank weight patch DeltaW = scale * U^T V (zero drift on dims 0..circ_mask_dims-1)
__global__ void k_apply_lowrank_patch(
    const float * __restrict__ x_in,
    float * __restrict__ h_out,
    const float * __restrict__ U_rows,
    const float * __restrict__ V_rows,
    uint32_t rank,
    float scale,
    uint32_t d_model,
    uint32_t circ_mask_dims) {
    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float * xr = x_in + static_cast<size_t>(tok) * d_model;
    float * hr = h_out + static_cast<size_t>(tok) * d_model;

    __shared__ double sm[256];
    __shared__ float coeffs[kMaxEditRank];

    for (uint32_t r = 0; r < rank; ++r) {
        const float * vr = V_rows + static_cast<size_t>(r) * d_model;
        double acc = 0.0;
        for (uint32_t d = tid; d < d_model; d += blockDim.x) {
            acc += static_cast<double>(xr[d]) * static_cast<double>(vr[d]);
        }
        sm[tid] = acc;
        __syncthreads();
        for (uint32_t stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) sm[tid] += sm[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            coeffs[r] = static_cast<float>(sm[0]) * scale;
        }
        __syncthreads();
    }

    for (uint32_t d = tid; d < d_model; d += blockDim.x) {
        if (d < circ_mask_dims) continue;
        float delta = 0.0f;
        for (uint32_t r = 0; r < rank; ++r) {
            delta += coeffs[r] * U_rows[static_cast<size_t>(r) * d_model + d];
        }
        hr[d] += delta;
    }
}

// AVP3: Inject decoded 2560D Plato's Key vector (mode 0 = replace last row, 1 = add delta; dims 0..circ_mask_dims-1 untouched)
__global__ void k_inject_plato_vec(
    float * __restrict__ h_tensor,
    const float * __restrict__ p_vec,
    size_t n_tokens,
    uint32_t mode,
    float alpha,
    uint32_t d_model,
    uint32_t circ_mask_dims,
    int all_tokens,
    int tok_offset) {
    int target_tok = static_cast<int>(n_tokens) + tok_offset;
    if (target_tok < 0) target_tok = 0;
    if (target_tok >= static_cast<int>(n_tokens)) target_tok = static_cast<int>(n_tokens) - 1;
    const uint32_t tok = all_tokens ? blockIdx.x : static_cast<uint32_t>(target_tok);
    const uint32_t tid = threadIdx.x;
    float * hr = h_tensor + static_cast<size_t>(tok) * d_model;
    for (uint32_t d = tid; d < d_model; d += blockDim.x) {
        if (mode == 1 && d < circ_mask_dims) continue;
        if (mode == 0) {
            hr[d] = (1.0f - alpha) * hr[d] + alpha * p_vec[d];
        } else {
            hr[d] += alpha * p_vec[d];
        }
    }
}

AveryCudaContext::AveryCudaContext() = default;

AveryCudaContext::~AveryCudaContext() {
    free_all();
}

void AveryCudaContext::free_all() {
    safe_free(d_norm15_w_); safe_free(d_norm19_w_); safe_free(d_fuse_gate_);
    safe_free(d_proj_fused_w_); safe_free(d_proj_fused_b_);
    safe_free(d_proj_15_w_); safe_free(d_proj_15_b_);
    safe_free(d_proj_19_w_); safe_free(d_proj_19_b_);
    safe_free(d_write_act_w_);
    safe_free(d_r_norm15_w_); safe_free(d_r_norm19_w_);
    safe_free(d_r_fc1_w_); safe_free(d_r_fc1_b_);
    safe_free(d_r_fc2_w_); safe_free(d_r_fc2_b_);
    safe_free(d_v_clean_);
    safe_free(d_h15_); safe_free(d_h19_);
    safe_free(d_x15_); safe_free(d_x19_); safe_free(d_uraw_);
    safe_free(d_u_); safe_free(d_u15_); safe_free(d_u19_);
    safe_free(d_router_out_);
    for (int s = 0; s < kNumPatchSlots; ++s) {
        safe_free(d_slot_U_[s]);
        safe_free(d_slot_V_[s]);
        safe_free(d_slot_x_[s]);
        safe_free(d_plato_vec_[s]);
        slot_rank_[s] = 0;
        slot_x_cap_[s] = 0;
        slot_x_tokens_[s] = 0;
    }
    slots_ready_ = false;
    if (cublas_handle_) {
        cublasDestroy(reinterpret_cast<cublasHandle_t>(cublas_handle_));
        cublas_handle_ = nullptr;
    }
    ready_ = false;
    cap_tokens_ = 0;
    l15_tokens_ = 0;
    l19_tokens_ = 0;
}

bool AveryCudaContext::init_weights(
    uint32_t d_model,
    uint32_t d_q,
    uint32_t router_hidden,
    const float * norm15_w,
    const float * norm19_w,
    const float * fuse_alpha,
    const float * proj_fused_w, const float * proj_fused_b,
    const float * proj_15_w,    const float * proj_15_b,
    const float * proj_19_w,    const float * proj_19_b,
    const float * write_act_w,  float write_alpha,
    const float * r_norm15_w,   const float * r_norm19_w,
    const float * r_fc1_w,      const float * r_fc1_b,
    const float * r_fc2_w,      const float * r_fc2_b,
    const float * v_clean) {
    free_all();
    int dev_count = 0;
    if (!ck_cuda(cudaGetDeviceCount(&dev_count)) || dev_count <= 0) {
        return false;
    }
    cublasHandle_t handle = nullptr;
    if (!ck_blas(cublasCreate(&handle))) {
        return false;
    }
    cublas_handle_ = reinterpret_cast<void *>(handle);

    d_model_ = d_model;
    d_q_ = d_q;
    rh_ = router_hidden;
    write_alpha_ = write_alpha > 20.0f ? write_alpha : std::log1p(std::exp(write_alpha));

    std::vector<float> gate(d_model);
    for (uint32_t i = 0; i < d_model; ++i) {
        float x = fuse_alpha[i];
        gate[i] = x >= 0.0f ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x)));
    }

    bool ok =
        alloc_copy(&d_norm15_w_, norm15_w, d_model) &&
        alloc_copy(&d_norm19_w_, norm19_w, d_model) &&
        alloc_copy(&d_fuse_gate_, gate.data(), d_model) &&
        alloc_copy(&d_proj_fused_w_, proj_fused_w, static_cast<size_t>(d_q) * d_model) &&
        alloc_copy(&d_proj_fused_b_, proj_fused_b, d_q) &&
        alloc_copy(&d_proj_15_w_, proj_15_w, static_cast<size_t>(d_q) * d_model) &&
        alloc_copy(&d_proj_15_b_, proj_15_b, d_q) &&
        alloc_copy(&d_proj_19_w_, proj_19_w, static_cast<size_t>(d_q) * d_model) &&
        alloc_copy(&d_proj_19_b_, proj_19_b, d_q) &&
        alloc_copy(&d_write_act_w_, write_act_w, static_cast<size_t>(d_model) * 4) &&
        alloc_copy(&d_r_norm15_w_, r_norm15_w, d_model) &&
        alloc_copy(&d_r_norm19_w_, r_norm19_w, d_model) &&
        alloc_copy(&d_r_fc1_w_, r_fc1_w, static_cast<size_t>(router_hidden) * 2 * d_model) &&
        alloc_copy(&d_r_fc1_b_, r_fc1_b, router_hidden) &&
        alloc_copy(&d_r_fc2_w_, r_fc2_w, router_hidden) &&
        alloc_copy(&d_r_fc2_b_, r_fc2_b, 1) &&
        alloc_copy(&d_v_clean_, v_clean, d_model) &&
        ck_cuda(cudaMalloc(&d_router_out_, sizeof(float))) &&
        ensure_cache_cap(512);

    if (!ok) {
        free_all();
        return false;
    }
    ready_ = true;
    return true;
}

bool AveryCudaContext::ensure_cache_cap(size_t need_tokens) {
    if (need_tokens <= cap_tokens_) return true;
    size_t new_cap = std::max(need_tokens, std::max<size_t>(512, cap_tokens_ * 2));

    float * new_h15 = nullptr, * new_h19 = nullptr;
    if (!ck_cuda(cudaMalloc(&new_h15, new_cap * d_model_ * sizeof(float)))) return false;
    if (!ck_cuda(cudaMalloc(&new_h19, new_cap * d_model_ * sizeof(float)))) { cudaFree(new_h15); return false; }

    if (l15_tokens_ > 0 && d_h15_) {
        cudaMemcpy(new_h15, d_h15_, l15_tokens_ * d_model_ * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    if (l19_tokens_ > 0 && d_h19_) {
        cudaMemcpy(new_h19, d_h19_, l19_tokens_ * d_model_ * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    safe_free(d_h15_); safe_free(d_h19_);
    d_h15_ = new_h15;
    d_h19_ = new_h19;

    safe_free(d_x15_); safe_free(d_x19_); safe_free(d_uraw_);
    safe_free(d_u_); safe_free(d_u15_); safe_free(d_u19_);
    bool ok =
        ck_cuda(cudaMalloc(&d_x15_, new_cap * d_model_ * sizeof(float))) &&
        ck_cuda(cudaMalloc(&d_x19_, new_cap * d_model_ * sizeof(float))) &&
        ck_cuda(cudaMalloc(&d_uraw_, new_cap * d_model_ * sizeof(float))) &&
        ck_cuda(cudaMalloc(&d_u_, new_cap * d_q_ * sizeof(float))) &&
        ck_cuda(cudaMalloc(&d_u15_, new_cap * d_q_ * sizeof(float))) &&
        ck_cuda(cudaMalloc(&d_u19_, new_cap * d_q_ * sizeof(float)));
    if (!ok) return false;
    cap_tokens_ = new_cap;
    return true;
}

void AveryCudaContext::clear_caches() {
    l15_tokens_ = 0;
    l19_tokens_ = 0;
    for (int s = 0; s < kNumPatchSlots; ++s) slot_x_tokens_[s] = 0;
}

bool AveryCudaContext::append_l15_chunk(const float * d_ptr, size_t n_tokens, bool reset) {
    if (!ready_) return false;
    size_t target = reset ? n_tokens : (l15_tokens_ + n_tokens);
    if (!ensure_cache_cap(target)) return false;
    if (reset) {
        l15_tokens_ = 0;
        l19_tokens_ = 0;
    }
    if (!ck_cuda(cudaMemcpy(d_h15_ + l15_tokens_ * d_model_, d_ptr, n_tokens * d_model_ * sizeof(float), cudaMemcpyDeviceToDevice))) {
        return false;
    }
    l15_tokens_ += n_tokens;
    return true;
}

bool AveryCudaContext::append_l19_chunk(const float * d_ptr, size_t n_tokens, bool reset) {
    if (!ready_) return false;
    size_t target = reset ? n_tokens : (l19_tokens_ + n_tokens);
    if (!ensure_cache_cap(target)) return false;
    if (reset) l19_tokens_ = 0;
    if (!ck_cuda(cudaMemcpy(d_h19_ + l19_tokens_ * d_model_, d_ptr, n_tokens * d_model_ * sizeof(float), cudaMemcpyDeviceToDevice))) {
        return false;
    }
    l19_tokens_ += n_tokens;
    return true;
}

bool AveryCudaContext::eval_router_gpu(float * out_score) {
    if (!ready_ || l15_tokens_ == 0 || l19_tokens_ == 0) return false;
    const float * h15_last = d_h15_ + (l15_tokens_ - 1) * d_model_;
    const float * h19_last = d_h19_ + (l19_tokens_ - 1) * d_model_;
    k_router_eval<<<1, 256>>>(
        h15_last, h19_last, d_r_norm15_w_, d_r_norm19_w_,
        d_r_fc1_w_, d_r_fc1_b_, d_r_fc2_w_, d_r_fc2_b_,
        d_router_out_, d_model_, rh_);
    return ck_cuda(cudaMemcpy(out_score, d_router_out_, sizeof(float), cudaMemcpyDeviceToHost));
}

bool AveryCudaContext::project_seq_to_host(float * h_u_out, float * h_u15_out, float * h_u19_out, size_t seq_len) {
    if (!ready_ || seq_len == 0) return false;
    k_rms_fuse<<<static_cast<unsigned int>(seq_len), 256>>>(
        d_h15_, d_h19_, d_norm15_w_, d_norm19_w_, d_fuse_gate_,
        d_x15_, d_x19_, d_uraw_, d_model_);

    auto handle = reinterpret_cast<cublasHandle_t>(cublas_handle_);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int Q = static_cast<int>(d_q_);
    const int S = static_cast<int>(seq_len);
    const int D = static_cast<int>(d_model_);

    if (!ck_blas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, Q, S, D, &alpha, d_proj_fused_w_, D, d_uraw_, D, &beta, d_u_, Q))) return false;
    if (!ck_blas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, Q, S, D, &alpha, d_proj_15_w_,    D, d_x15_,  D, &beta, d_u15_, Q))) return false;
    if (!ck_blas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, Q, S, D, &alpha, d_proj_19_w_,    D, d_x19_,  D, &beta, d_u19_, Q))) return false;

    size_t total = seq_len * d_q_;
    int blocks = static_cast<int>((total + 255) / 256);
    k_add_bias<<<blocks, 256>>>(d_u_, d_proj_fused_b_, seq_len, d_q_);
    k_add_bias<<<blocks, 256>>>(d_u15_, d_proj_15_b_, seq_len, d_q_);
    k_add_bias<<<blocks, 256>>>(d_u19_, d_proj_19_b_, seq_len, d_q_);

    size_t bytes = total * sizeof(float);
    return ck_cuda(cudaMemcpy(h_u_out, d_u_, bytes, cudaMemcpyDeviceToHost)) &&
           ck_cuda(cudaMemcpy(h_u15_out, d_u15_, bytes, cudaMemcpyDeviceToHost)) &&
           ck_cuda(cudaMemcpy(h_u19_out, d_u19_, bytes, cudaMemcpyDeviceToHost));
}

bool AveryCudaContext::inject_last_row_gpu(
    float * d_l19_tensor,
    size_t n_tokens,
    int action_idx,
    bool add_flashalign,
    float fa_alpha) {
    if (!ready_ || n_tokens == 0) return false;
    float * row = d_l19_tensor + (n_tokens - 1) * d_model_;
    k_ortho_inject_last_row<<<1, 256>>>(
        row, d_write_act_w_, write_alpha_, action_idx,
        d_v_clean_, add_flashalign ? 1 : 0, fa_alpha, d_model_);
    return ck_cuda(cudaDeviceSynchronize());
}

bool AveryCudaContext::init_patch_slots(uint32_t max_rank, uint32_t circ_mask_dims) {
    if (!ready_) return false;
    max_rank_ = std::min(max_rank, kMaxEditRank);
    circ_mask_dims_ = circ_mask_dims;
    for (int s = 0; s < kNumPatchSlots; ++s) {
        safe_free(d_slot_U_[s]);
        safe_free(d_slot_V_[s]);
        safe_free(d_plato_vec_[s]);
        bool ok =
            ck_cuda(cudaMalloc(&d_slot_U_[s], static_cast<size_t>(max_rank_) * d_model_ * sizeof(float))) &&
            ck_cuda(cudaMalloc(&d_slot_V_[s], static_cast<size_t>(max_rank_) * d_model_ * sizeof(float))) &&
            ck_cuda(cudaMalloc(&d_plato_vec_[s], static_cast<size_t>(d_model_) * sizeof(float))) &&
            ensure_slot_x_cap(s, 512);
        if (!ok) return false;
        slot_rank_[s] = 0;
        slot_scale_[s] = 1.0f;
        slot_x_tokens_[s] = 0;
    }
    slots_ready_ = true;
    return true;
}

bool AveryCudaContext::ensure_slot_x_cap(int slot, size_t need_tokens) {
    if (slot < 0 || slot >= kNumPatchSlots) return false;
    if (need_tokens <= slot_x_cap_[slot]) return true;
    size_t new_cap = std::max(need_tokens, std::max<size_t>(512, slot_x_cap_[slot] * 2));
    safe_free(d_slot_x_[slot]);
    if (!ck_cuda(cudaMalloc(&d_slot_x_[slot], new_cap * d_model_ * sizeof(float)))) {
        slot_x_cap_[slot] = 0;
        return false;
    }
    slot_x_cap_[slot] = new_cap;
    return true;
}

bool AveryCudaContext::upload_patch_slot(int slot, uint32_t rank, const float * h_U, const float * h_V, float scale) {
    if (!slots_ready_ || slot < 0 || slot >= kNumPatchSlots || rank > max_rank_) return false;
    if (rank > 0) {
        size_t bytes = static_cast<size_t>(rank) * d_model_ * sizeof(float);
        if (!ck_cuda(cudaMemcpy(d_slot_U_[slot], h_U, bytes, cudaMemcpyHostToDevice))) return false;
        if (!ck_cuda(cudaMemcpy(d_slot_V_[slot], h_V, bytes, cudaMemcpyHostToDevice))) return false;
    }
    slot_rank_[slot] = rank;
    slot_scale_[slot] = scale;
    return true;
}

bool AveryCudaContext::capture_slot_x_gpu(int slot, const float * d_ptr, size_t n_tokens) {
    if (!slots_ready_ || slot < 0 || slot >= kNumPatchSlots || n_tokens == 0) return false;
    if (!ensure_slot_x_cap(slot, n_tokens)) return false;
    if (!ck_cuda(cudaMemcpy(d_slot_x_[slot], d_ptr, n_tokens * d_model_ * sizeof(float), cudaMemcpyDeviceToDevice))) {
        return false;
    }
    slot_x_tokens_[slot] = n_tokens;
    return true;
}

bool AveryCudaContext::apply_lowrank_patch_gpu(int slot, float * d_post_ffn, size_t n_tokens) {
    if (!slots_ready_ || slot < 0 || slot >= kNumPatchSlots) return false;
    if (slot_rank_[slot] == 0 || n_tokens == 0 || slot_x_tokens_[slot] != n_tokens) return true;
    k_apply_lowrank_patch<<<static_cast<unsigned int>(n_tokens), 256>>>(
        d_slot_x_[slot], d_post_ffn, d_slot_U_[slot], d_slot_V_[slot],
        slot_rank_[slot], slot_scale_[slot], d_model_, circ_mask_dims_);
    return ck_cuda(cudaDeviceSynchronize());
}

bool AveryCudaContext::upload_plato_vec(int slot, const float * h_vec) {
    if (!slots_ready_ || slot < 0 || slot >= kNumPatchSlots) return false;
    return ck_cuda(cudaMemcpy(d_plato_vec_[slot], h_vec, static_cast<size_t>(d_model_) * sizeof(float), cudaMemcpyHostToDevice));
}

bool AveryCudaContext::inject_plato_vec_gpu(
    int slot,
    float * d_tensor,
    size_t n_tokens,
    uint32_t mode,
    float alpha,
    bool all_tokens,
    int tok_offset) {
    if (!slots_ready_ || slot < 0 || slot >= kNumPatchSlots || n_tokens == 0) return false;
    unsigned int blocks = all_tokens ? static_cast<unsigned int>(n_tokens) : 1U;
    k_inject_plato_vec<<<blocks, 256>>>(
        d_tensor, d_plato_vec_[slot], n_tokens, mode, alpha, d_model_, circ_mask_dims_, all_tokens ? 1 : 0, tok_offset);
    return ck_cuda(cudaDeviceSynchronize());
}

bool AveryCudaContext::copy_rows_to_host(const float * d_ptr, size_t start_row, size_t n_rows, float * h_out) {
    if (!ready_ || n_rows == 0) return false;
    const float * src = d_ptr + start_row * d_model_;
    return ck_cuda(cudaMemcpy(h_out, src, n_rows * d_model_ * sizeof(float), cudaMemcpyDeviceToHost));
}

bool AveryCudaContext::copy_slot_x_rows_to_host(int slot, size_t start_row, size_t n_rows, float * h_out) {
    if (!slots_ready_ || slot < 0 || slot >= kNumPatchSlots || n_rows == 0) return false;
    if (start_row + n_rows > slot_x_tokens_[slot]) return false;
    const float * src = d_slot_x_[slot] + start_row * d_model_;
    return ck_cuda(cudaMemcpy(h_out, src, n_rows * d_model_ * sizeof(float), cudaMemcpyDeviceToHost));
}

void AveryCudaContext::sync() {
    cudaDeviceSynchronize();
}

} // namespace avery
