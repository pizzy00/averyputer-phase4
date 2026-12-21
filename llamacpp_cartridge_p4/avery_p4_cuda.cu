#include "avery_p4_ext.h"

#ifdef AVERY_WITH_CUDA
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>

namespace avery {

__global__ static void kernel_drive_cos_scan(
    const float * __restrict__ kent_db,
    const float * __restrict__ kint_db,
    const uint8_t * __restrict__ alive,
    const float * __restrict__ q_ent,
    const float * __restrict__ q_int,
    float * __restrict__ out_se,
    float * __restrict__ out_si,
    uint32_t n_slots,
    uint32_t D) {
    uint32_t idx = blockIdx.x;
    if (idx >= n_slots) return;
    if (!alive[idx]) {
        if (threadIdx.x == 0) {
            out_se[idx] = -2.0f;
            out_si[idx] = -2.0f;
        }
        return;
    }
    const float * ke = kent_db + static_cast<size_t>(idx) * D;
    const float * ki = kint_db + static_cast<size_t>(idx) * D;
    float acc_e = 0.0f;
    float acc_i = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        acc_e += ke[d] * q_ent[d];
        acc_i += ki[d] * q_int[d];
    }
    // Warp + block reduction
    __shared__ float se_sm[256];
    __shared__ float si_sm[256];
    se_sm[threadIdx.x] = acc_e;
    si_sm[threadIdx.x] = acc_i;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            se_sm[threadIdx.x] += se_sm[threadIdx.x + s];
            si_sm[threadIdx.x] += si_sm[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_se[idx] = se_sm[0];
        out_si[idx] = si_sm[0];
    }
}

__global__ static void kernel_add_row_masked(
    float * __restrict__ row,
    const float * __restrict__ delta,
    uint32_t D,
    uint32_t mask_dims) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= mask_dims && d < D) {
        row[d] += delta[d];
    }
}

__global__ static void kernel_sbg_add_seq(
    float * __restrict__ s_db,
    const float * __restrict__ seq,
    uint32_t n_tok,
    uint32_t D) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= D || j >= D) return;
    float acc = 0.0f;
    for (uint32_t t = 0; t < n_tok; ++t) {
        const float * u = seq + static_cast<size_t>(t) * D;
        acc += u[i] * u[j];
    }
    s_db[static_cast<size_t>(i) * D + j] += acc;
}

__global__ static void kernel_sbg_quad_form(
    const float * __restrict__ s_prior,
    const float * __restrict__ s_db,
    const float * __restrict__ seq,
    float inv_m,
    float * __restrict__ out_d,
    uint32_t n_tok,
    uint32_t D) {
    uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const float * u = seq + static_cast<size_t>(t) * D;
    uint32_t row_chunk = (D + gridDim.x - 1) / gridDim.x;
    uint32_t i_start = blockIdx.x * row_chunk;
    uint32_t i_end = i_start + row_chunk;
    if (i_end > D) i_end = D;

    float local = 0.0f;
    for (uint32_t i = i_start; i < i_end; ++i) {
        const float * pr = s_prior + static_cast<size_t>(i) * D;
        const float * dr = s_db + static_cast<size_t>(i) * D;
        float ui = u[i];
        float acc = 0.0f;
        for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
            acc += (pr[j] + dr[j] * inv_m) * u[j];
        }
        local += ui * acc;
    }

    __shared__ float sm[256];
    sm[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&out_d[t], sm[0]);
    }
}

AveryP4Cuda::AveryP4Cuda() = default;
AveryP4Cuda::~AveryP4Cuda() { free_all(); }

void AveryP4Cuda::free_all() {
    if (d_kent_)  { cudaFree(d_kent_);  d_kent_ = nullptr; }
    if (d_kint_)  { cudaFree(d_kint_);  d_kint_ = nullptr; }
    if (d_alive_) { cudaFree(d_alive_); d_alive_ = nullptr; }
    if (d_qent_)  { cudaFree(d_qent_);  d_qent_ = nullptr; }
    if (d_qint_)  { cudaFree(d_qint_);  d_qint_ = nullptr; }
    if (d_sent_)  { cudaFree(d_sent_);  d_sent_ = nullptr; }
    if (d_sint_)  { cudaFree(d_sint_);  d_sint_ = nullptr; }
    if (d_sbg_)   { cudaFree(d_sbg_);   d_sbg_ = nullptr; }
    if (d_sdb_)   { cudaFree(d_sdb_);   d_sdb_ = nullptr; }
    if (d_seq_)   { cudaFree(d_seq_);   d_seq_ = nullptr; }
    if (d_dt_)    { cudaFree(d_dt_);    d_dt_ = nullptr; }
    if (d_h23_)   { cudaFree(d_h23_);   d_h23_ = nullptr; }
    d_h23_cap_ = 0;
    d_h23_len_ = 0;
    ready_ = false;
}

bool AveryP4Cuda::init(uint32_t d_model, uint32_t max_slots, uint32_t, uint32_t, uint32_t) {
    free_all();
    d_model_ = d_model;
    max_slots_ = max_slots;
    size_t db_bytes = static_cast<size_t>(max_slots) * d_model * sizeof(float);
    size_t mat_bytes = static_cast<size_t>(d_model) * d_model * sizeof(float);
    if (cudaMalloc(&d_kent_, db_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&d_kint_, db_bytes) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_alive_, max_slots) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_qent_, d_model * sizeof(float)) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_qint_, d_model * sizeof(float)) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_sent_, max_slots * sizeof(float)) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_sint_, max_slots * sizeof(float)) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_sbg_, mat_bytes) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_sdb_, mat_bytes) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_seq_, max_seq_tok_ * d_model * sizeof(float)) != cudaSuccess) { free_all(); return false; }
    if (cudaMalloc(&d_dt_, max_seq_tok_ * sizeof(float)) != cudaSuccess) { free_all(); return false; }
    cudaMemset(d_alive_, 0, max_slots);
    cudaMemset(d_sbg_, 0, mat_bytes);
    cudaMemset(d_sdb_, 0, mat_bytes);
    ready_ = true;
    return true;
}

bool AveryP4Cuda::upload_drive_slot(uint32_t slot_idx, const float * h_kent, const float * h_kint, uint8_t alive) {
    if (!ready_ || slot_idx >= max_slots_) return false;
    size_t off = static_cast<size_t>(slot_idx) * d_model_;
    cudaMemcpy(d_kent_ + off, h_kent, d_model_ * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kint_ + off, h_kint, d_model_ * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alive_ + slot_idx, &alive, 1, cudaMemcpyHostToDevice);
    return true;
}

bool AveryP4Cuda::set_slot_alive(uint32_t slot_idx, uint8_t alive) {
    if (!ready_ || slot_idx >= max_slots_) return false;
    cudaMemcpy(d_alive_ + slot_idx, &alive, 1, cudaMemcpyHostToDevice);
    return true;
}

bool AveryP4Cuda::clear_drive_slots() {
    if (!ready_) return false;
    cudaMemset(d_alive_, 0, max_slots_);
    return true;
}

bool AveryP4Cuda::scan_drive_gpu(
    const float * h_qent,
    const float * h_qint,
    uint32_t n_slots,
    float tau_ent,
    float tau_int,
    int32_t * out_best_id,
    float * out_sim_ent,
    float * out_sim_int) {
    if (!ready_ || n_slots == 0) {
        *out_best_id = -1;
        *out_sim_ent = 0.0f;
        *out_sim_int = 0.0f;
        return true;
    }
    if (n_slots > max_slots_) n_slots = max_slots_;
    cudaMemcpy(d_qent_, h_qent, d_model_ * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qint_, h_qint, d_model_ * sizeof(float), cudaMemcpyHostToDevice);
    kernel_drive_cos_scan<<<n_slots, 256>>>(
        d_kent_, d_kint_, d_alive_, d_qent_, d_qint_, d_sent_, d_sint_, n_slots, d_model_);
    // Pull compact [n_slots] float scores (only 4 KB for 1,000 slots!)
    float h_se[4096];
    float h_si[4096];
    cudaMemcpy(h_se, d_sent_, n_slots * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_si, d_sint_, n_slots * sizeof(float), cudaMemcpyDeviceToHost);

    int32_t best = -1;
    float best_sc = -1e9f;
    float max_e = -2.0f;
    float max_i = -2.0f;
    for (uint32_t i = 0; i < n_slots; ++i) {
        if (h_se[i] > max_e) { max_e = h_se[i]; max_i = h_si[i]; }
        if (h_se[i] >= tau_ent && h_si[i] >= tau_int) {
            float sc = 0.55f * h_se[i] + 0.45f * h_si[i];
            if (sc > best_sc) {
                best_sc = sc;
                best = static_cast<int32_t>(i);
                max_e = h_se[i];
                max_i = h_si[i];
            }
        }
    }
    *out_best_id = best;
    *out_sim_ent = (best >= 0) ? h_se[best] : max_e;
    *out_sim_int = (best >= 0) ? h_si[best] : max_i;
    return true;
}

bool AveryP4Cuda::copy_dev_to_host(const float * d_ptr, size_t offset_elems, size_t count, float * h_out) {
    return cudaMemcpy(h_out, d_ptr + offset_elems, count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool AveryP4Cuda::copy_host_to_dev(float * d_ptr, size_t offset_elems, size_t count, const float * h_in) {
    return cudaMemcpy(d_ptr + offset_elems, h_in, count * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool AveryP4Cuda::save_h23_d2d(const float * d_src, size_t count_elems) {
    if (!ready_ || count_elems == 0) return false;
    if (count_elems > d_h23_cap_) {
        if (d_h23_) { cudaFree(d_h23_); d_h23_ = nullptr; }
        size_t new_cap = count_elems + static_cast<size_t>(d_model_) * 32;
        if (cudaMalloc(&d_h23_, new_cap * sizeof(float)) != cudaSuccess) {
            d_h23_cap_ = 0;
            d_h23_len_ = 0;
            return false;
        }
        d_h23_cap_ = new_cap;
    }
    if (cudaMemcpy(d_h23_, d_src, count_elems * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
        d_h23_len_ = 0;
        return false;
    }
    d_h23_len_ = count_elems;
    return true;
}

bool AveryP4Cuda::restore_h23_d2d(float * d_dst, size_t count_elems) {
    if (!ready_ || !d_h23_ || d_h23_len_ != count_elems) return false;
    return cudaMemcpy(d_dst, d_h23_, count_elems * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess;
}

bool AveryP4Cuda::add_row_host_to_dev(float * d_ptr, size_t row_idx, uint32_t d_model, uint32_t circ_mask_dims, const float * h_delta) {
    cudaMemcpy(d_qent_, h_delta, d_model * sizeof(float), cudaMemcpyHostToDevice);
    uint32_t blocks = (d_model + 255) / 256;
    kernel_add_row_masked<<<blocks, 256>>>(d_ptr + row_idx * d_model, d_qent_, d_model, circ_mask_dims);
    return true;
}

bool AveryP4Cuda::upload_s_prior(const float * h_sprior) {
    if (!ready_ || !d_sbg_) return false;
    size_t mat_bytes = static_cast<size_t>(d_model_) * d_model_ * sizeof(float);
    return cudaMemcpy(d_sbg_, h_sprior, mat_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool AveryP4Cuda::sbg_clear_sdb() {
    if (!ready_ || !d_sdb_) return false;
    size_t mat_bytes = static_cast<size_t>(d_model_) * d_model_ * sizeof(float);
    return cudaMemset(d_sdb_, 0, mat_bytes) == cudaSuccess;
}

bool AveryP4Cuda::sbg_add_seq_gpu(const float * h_seq, size_t n_tok) {
    if (!ready_ || !d_sdb_ || n_tok == 0) return false;
    dim3 block(16, 16);
    dim3 grid((d_model_ + 15) / 16, (d_model_ + 15) / 16);
    size_t off = 0;
    while (off < n_tok) {
        size_t chunk = n_tok - off;
        if (chunk > max_seq_tok_) chunk = max_seq_tok_;
        cudaMemcpy(d_seq_, h_seq + off * d_model_, chunk * d_model_ * sizeof(float), cudaMemcpyHostToDevice);
        kernel_sbg_add_seq<<<grid, block>>>(d_sdb_, d_seq_, static_cast<uint32_t>(chunk), d_model_);
        off += chunk;
    }
    return true;
}

bool AveryP4Cuda::sbg_quad_form_gpu(const float * h_seq, size_t n_tok, float inv_m, float * h_out_d) {
    if (!ready_ || !d_sbg_ || !d_sdb_ || n_tok == 0) return false;
    size_t off = 0;
    while (off < n_tok) {
        size_t chunk = n_tok - off;
        if (chunk > max_seq_tok_) chunk = max_seq_tok_;
        cudaMemcpy(d_seq_, h_seq + off * d_model_, chunk * d_model_ * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_dt_, 0, chunk * sizeof(float));
        dim3 grid(32, static_cast<uint32_t>(chunk));
        kernel_sbg_quad_form<<<grid, 256>>>(d_sbg_, d_sdb_, d_seq_, inv_m, d_dt_, static_cast<uint32_t>(chunk), d_model_);
        cudaMemcpy(h_out_d + off, d_dt_, chunk * sizeof(float), cudaMemcpyDeviceToHost);
        off += chunk;
    }
    return true;
}

bool AveryP4Cuda::sbg_download_sdb_f32(float * h_out) {
    if (!ready_ || !d_sdb_) return false;
    size_t mat_bytes = static_cast<size_t>(d_model_) * d_model_ * sizeof(float);
    return cudaMemcpy(h_out, d_sdb_, mat_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool AveryP4Cuda::sbg_upload_sdb_f32(const float * h_in) {
    if (!ready_ || !d_sdb_) return false;
    size_t mat_bytes = static_cast<size_t>(d_model_) * d_model_ * sizeof(float);
    return cudaMemcpy(d_sdb_, h_in, mat_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

void AveryP4Cuda::sync() {
    cudaDeviceSynchronize();
}

} // namespace avery
#endif
