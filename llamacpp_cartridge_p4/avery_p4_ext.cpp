#include "avery_p4_ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace avery {

static float p4_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t mant = (h & 0x03FFu);
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

static bool p4_read_exact(const uint8_t * & ptr, const uint8_t * end, void * dst, size_t n) {
    if (static_cast<size_t>(end - ptr) < n) return false;
    std::memcpy(dst, ptr, n);
    ptr += n;
    return true;
}

static bool p4_read_f32(const uint8_t * & ptr, const uint8_t * end, std::vector<float> & v, size_t n) {
    v.resize(n);
    return p4_read_exact(ptr, end, v.data(), n * sizeof(float));
}

static bool p4_read_f16(const uint8_t * & ptr, const uint8_t * end, std::vector<float> & v, size_t n) {
    if (static_cast<size_t>(end - ptr) < n * 2) return false;
    v.resize(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, ptr + i * 2, 2);
        v[i] = p4_fp16_to_fp32(h);
    }
    ptr += n * 2;
    return true;
}

AveryP4Extension::AveryP4Extension() = default;
AveryP4Extension::~AveryP4Extension() = default;

float AveryP4Extension::sigmoid(float x) {
    if (x >= 0.0f) { float e = std::exp(-x); return 1.0f / (1.0f + e); }
    float e = std::exp(x); return e / (1.0f + e);
}

float AveryP4Extension::silu(float x) {
    return x * sigmoid(x);
}

float AveryP4Extension::rms_val(const float * x, uint32_t d) {
    double s = 0.0;
    for (uint32_t i = 0; i < d; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    return 1.0f / std::sqrt(static_cast<float>(s / d) + 1e-6f);
}

void AveryP4Extension::rms_norm(const float * x, const float * w, float * out, uint32_t d) {
    float r = rms_val(x, d);
    for (uint32_t i = 0; i < d; ++i) out[i] = x[i] * r * w[i];
}

void AveryP4Extension::l2_norm(float * x, uint32_t d) {
    double s = 0.0;
    for (uint32_t i = 0; i < d; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    float inv = 1.0f / std::max(std::sqrt(static_cast<float>(s)), 1e-8f);
    for (uint32_t i = 0; i < d; ++i) x[i] *= inv;
}

float AveryP4Extension::cosine_f32(const float * a, const float * b, uint32_t d) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(dot / std::max(std::sqrt(na * nb), 1e-12));
}

void AveryP4Extension::matvec_f32(const float * W, const float * b, const float * x, float * out, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = b ? static_cast<double>(b[r]) : 0.0;
        const float * wr = W + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        out[r] = static_cast<float>(acc);
    }
}

bool AveryP4Extension::load_from_buffer(const uint8_t * & ptr, const uint8_t * end, uint32_t d_model, uint32_t circ_mask_dims, std::string * err) {
    d_model_ = d_model;
    circ_mask_dims_ = circ_mask_dims;
    Avp4Header h;
    bool ok =
        p4_read_exact(ptr, end, &h.loop_start, 4) &&
        p4_read_exact(ptr, end, &h.loop_end_excl, 4) &&
        p4_read_exact(ptr, end, &h.k_max, 4) &&
        p4_read_exact(ptr, end, &h.bridge_rank, 4) &&
        p4_read_exact(ptr, end, &h.router_hidden, 4) &&
        p4_read_exact(ptr, end, &h.cpu_window_w, 4) &&
        p4_read_exact(ptr, end, &h.cpu_n_ops, 4) &&
        p4_read_exact(ptr, end, &h.drive_max_slots, 4) &&
        p4_read_exact(ptr, end, &h.n_loop_heads, 4) &&
        p4_read_exact(ptr, end, &h.d_loop_head, 4) &&
        p4_read_exact(ptr, end, &h.drive_layer_mode, 4) &&
        p4_read_exact(ptr, end, &h.drive_prior_rank, 4) &&
        p4_read_exact(ptr, end, &h.drive_p_pow, 4) &&
        p4_read_exact(ptr, end, &h.drive_tau_ent, 4) &&
        p4_read_exact(ptr, end, &h.drive_tau_int, 4) &&
        p4_read_exact(ptr, end, &h.loop_thresh, 4) &&
        p4_read_exact(ptr, end, &h.cpu_thresh, 4) &&
        p4_read_exact(ptr, end, &h.delim_thresh, 4);
    if (!ok) {
        if (err) *err = "AVP4 header truncated";
        return false;
    }

    const uint32_t D = d_model;
    const uint32_t DA = h.n_loop_heads * h.d_loop_head;
    const uint32_t BR = h.bridge_rank;
    const uint32_t RH = h.router_hidden;
    const uint32_t KM = h.k_max;
    const uint32_t WZ = h.cpu_window_w * 64;
    const uint32_t NO = h.cpu_n_ops;
    const uint32_t PR = h.drive_prior_rank;

    // Section 1: Loop Adapter
    ok = ok && p4_read_f32(ptr, end, mem_norm_, D);
    ok = ok && p4_read_f16(ptr, end, W_k_, static_cast<size_t>(DA) * D);
    ok = ok && p4_read_f16(ptr, end, W_v_, static_cast<size_t>(DA) * D);
    ok = ok && p4_read_f32(ptr, end, attn_norm_, D);
    ok = ok && p4_read_f16(ptr, end, W_q_, static_cast<size_t>(DA) * D);
    ok = ok && p4_read_f16(ptr, end, W_o_, static_cast<size_t>(D) * DA);
    ok = ok && p4_read_f32(ptr, end, step_emb_, static_cast<size_t>(KM) * D);
    ok = ok && p4_read_f32(ptr, end, attn_scale_, KM);
    ok = ok && p4_read_f32(ptr, end, bridge_norm_, D);
    ok = ok && p4_read_f16(ptr, end, bridge_down_, static_cast<size_t>(BR) * D);
    ok = ok && p4_read_f16(ptr, end, bridge_up_, static_cast<size_t>(D) * BR);
    ok = ok && p4_read_f32(ptr, end, ffn_scale_, KM);
    ok = ok && p4_read_f32(ptr, end, lr_norm_, D);
    ok = ok && p4_read_f16(ptr, end, lr_fc1_w_, static_cast<size_t>(RH) * D);
    ok = ok && p4_read_f32(ptr, end, lr_fc1_b_, RH);
    ok = ok && p4_read_f32(ptr, end, lr_fc2_w_, RH);
    ok = ok && p4_read_f32(ptr, end, lr_fc2_b_, 1);

    // Section 2: Pure-Neural L15 Looping CPU
    std::vector<float> wa_tmp;
    ok = ok && p4_read_f32(ptr, end, c_reader_rms_, D);
    ok = ok && p4_read_f16(ptr, end, c_tok_w_, static_cast<size_t>(64) * D);
    ok = ok && p4_read_f32(ptr, end, c_tok_b_, 64);
    ok = ok && p4_read_f32(ptr, end, c_op1_w_, static_cast<size_t>(192) * WZ);
    ok = ok && p4_read_f32(ptr, end, c_op1_b_, 192);
    ok = ok && p4_read_f32(ptr, end, c_opln_w_, 192);
    ok = ok && p4_read_f32(ptr, end, c_opln_b_, 192);
    ok = ok && p4_read_f32(ptr, end, c_op2_w_, static_cast<size_t>(NO) * 192);
    ok = ok && p4_read_f32(ptr, end, c_op2_b_, NO);
    ok = ok && p4_read_f32(ptr, end, c_tgt_w_, WZ);
    ok = ok && p4_read_f32(ptr, end, c_tgt_b_, 1);
    ok = ok && p4_read_f16(ptr, end, c_dig1_w_, static_cast<size_t>(128) * D);
    ok = ok && p4_read_f32(ptr, end, c_dig1_b_, 128);
    ok = ok && p4_read_f32(ptr, end, c_digln_w_, 128);
    ok = ok && p4_read_f32(ptr, end, c_digln_b_, 128);
    ok = ok && p4_read_f32(ptr, end, c_dig2_w_, static_cast<size_t>(10) * 128);
    ok = ok && p4_read_f32(ptr, end, c_dig2_b_, 10);
    ok = ok && p4_read_f32(ptr, end, c_wd2_, static_cast<size_t>(D) * 3);
    ok = ok && p4_read_f32(ptr, end, c_wd1_, static_cast<size_t>(D) * 10);
    ok = ok && p4_read_f32(ptr, end, c_wd0_, static_cast<size_t>(D) * 10);
    ok = ok && p4_read_f32(ptr, end, wa_tmp, 1);
    if (ok && !wa_tmp.empty()) c_write_alpha_ = wa_tmp[0];
    ok = ok && p4_read_f32(ptr, end, dl_norm_, D);
    ok = ok && p4_read_f16(ptr, end, dl_w_, D);
    ok = ok && p4_read_f32(ptr, end, dl_b_, 1);
    ok = ok && p4_read_f32(ptr, end, cr_norm_, D);
    ok = ok && p4_read_f16(ptr, end, cr_fc1_w_, static_cast<size_t>(64) * D);
    ok = ok && p4_read_f32(ptr, end, cr_fc1_b_, 64);
    ok = ok && p4_read_f32(ptr, end, cr_fc2_w_, 64);
    ok = ok && p4_read_f32(ptr, end, cr_fc2_b_, 1);

    // Section 3: AveryFS S_prior top-64 basis
    ok = ok && p4_read_f16(ptr, end, v_prior_, static_cast<size_t>(PR) * D);
    ok = ok && p4_read_f32(ptr, end, eig_prior_, PR);

    if (!ok) {
        if (err) *err = "AVP4 payload truncated";
        return false;
    }

    hdr_ = h;
    // Build compact S_prior matrix [D*D] once? Wait: 2560*2560*4 = 25 MiB -> totally tiny on GB10/CPU!
    s_prior_mat_.assign(static_cast<size_t>(D) * D, 0.0f);
    for (uint32_t r = 0; r < PR; ++r) {
        float ev = eig_prior_[r];
        if (ev <= 0.0f) continue;
        const float * vr = v_prior_.data() + static_cast<size_t>(r) * D;
        for (uint32_t i = 0; i < D; ++i) {
            float evi = ev * vr[i];
            float * row = s_prior_mat_.data() + static_cast<size_t>(i) * D;
            for (uint32_t j = 0; j < D; ++j) row[j] += evi * vr[j];
        }
    }
    s_db_.assign(static_cast<size_t>(D) * D, 0.0f);
    n_s_db_ = 0;

#ifdef AVERY_WITH_CUDA
    cuda_ = std::make_unique<AveryP4Cuda>();
    if (!cuda_->init(D, h.drive_max_slots, DA, BR, KM)) {
        cuda_.reset();
    } else {
        cuda_->upload_s_prior(s_prior_mat_.data());
    }
#endif

    ready_ = true;
    return true;
}

float AveryP4Extension::eval_loop_router(const float * h_last) const {
    const uint32_t D = d_model_, RH = hdr_.router_hidden;
    std::vector<float> xn(D), h1(RH);
    rms_norm(h_last, lr_norm_.data(), xn.data(), D);
    matvec_f32(lr_fc1_w_.data(), lr_fc1_b_.data(), xn.data(), h1.data(), RH, D);
    double acc = lr_fc2_b_[0];
    for (uint32_t i = 0; i < RH; ++i) acc += static_cast<double>(lr_fc2_w_[i]) * silu(h1[i]);
    return sigmoid(static_cast<float>(acc));
}

void AveryP4Extension::eval_loop_bridge_pass(const float * delta, uint32_t k_idx, float * out_upd) const {
    const uint32_t D = d_model_, BR = hdr_.bridge_rank;
    uint32_t k = std::min(k_idx, hdr_.k_max - 1);
    std::vector<float> xn(D), hid(BR);
    rms_norm(delta, bridge_norm_.data(), xn.data(), D);
    matvec_f32(bridge_down_.data(), nullptr, xn.data(), hid.data(), BR, D);
    for (uint32_t i = 0; i < BR; ++i) hid[i] = silu(hid[i]);
    matvec_f32(bridge_up_.data(), nullptr, hid.data(), out_upd, D, BR);
    float sc = ffn_scale_[k];
    for (uint32_t i = 0; i < D; ++i) out_upd[i] *= sc;
}

void AveryP4Extension::eval_loop_mem_kv(const float * h_row, float * out_k, float * out_v) const {
    const uint32_t D = d_model_, DA = hdr_.n_loop_heads * hdr_.d_loop_head;
    std::vector<float> xn(D);
    rms_norm(h_row, mem_norm_.data(), xn.data(), D);
    matvec_f32(W_k_.data(), nullptr, xn.data(), out_k, DA, D);
    matvec_f32(W_v_.data(), nullptr, xn.data(), out_v, DA, D);
}

void AveryP4Extension::eval_loop_attn_row(
    const float * h_row,
    uint32_t k_idx,
    const float * K_mem,
    const float * V_mem,
    size_t mem_len,
    float * out_upd) const {
    const uint32_t D = d_model_, NH = hdr_.n_loop_heads, DH = hdr_.d_loop_head, DA = NH * DH;
    uint32_t k = std::min(k_idx, hdr_.k_max - 1);
    std::vector<float> shifted(D), xn(D), q(DA), ao(DA, 0.0f);
    const float * se = step_emb_.data() + static_cast<size_t>(k) * D;
    for (uint32_t i = 0; i < D; ++i) shifted[i] = h_row[i] + se[i];
    rms_norm(shifted.data(), attn_norm_.data(), xn.data(), D);
    matvec_f32(W_q_.data(), nullptr, xn.data(), q.data(), DA, D);
    float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(DH));
    std::vector<float> sc(mem_len);
    for (uint32_t h = 0; h < NH; ++h) {
        const float * qh = q.data() + h * DH;
        float mx = -1e9f;
        for (size_t t = 0; t < mem_len; ++t) {
            const float * kh = K_mem + t * DA + h * DH;
            float dot = 0.0f;
            for (uint32_t d = 0; d < DH; ++d) dot += qh[d] * kh[d];
            sc[t] = dot * inv_sqrt;
            if (sc[t] > mx) mx = sc[t];
        }
        float sum = 0.0f;
        for (size_t t = 0; t < mem_len; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
        float inv_s = 1.0f / std::max(sum, 1e-12f);
        float * aoh = ao.data() + h * DH;
        for (size_t t = 0; t < mem_len; ++t) {
            float wt = sc[t] * inv_s;
            const float * vh = V_mem + t * DA + h * DH;
            for (uint32_t d = 0; d < DH; ++d) aoh[d] += wt * vh[d];
        }
    }
    matvec_f32(W_o_.data(), nullptr, ao.data(), out_upd, D, DA);
    float asc = attn_scale_[k];
    for (uint32_t i = 0; i < D; ++i) out_upd[i] *= asc;
}

float AveryP4Extension::eval_delim_prob(const float * h_row) const {
    const uint32_t D = d_model_;
    std::vector<float> xn(D);
    rms_norm(h_row, dl_norm_.data(), xn.data(), D);
    double acc = dl_b_[0];
    for (uint32_t i = 0; i < D; ++i) acc += static_cast<double>(dl_w_[i]) * xn[i];
    return sigmoid(static_cast<float>(acc));
}

float AveryP4Extension::eval_cpu_router(const float * h_last) const {
    const uint32_t D = d_model_;
    std::vector<float> xn(D), h1(64);
    rms_norm(h_last, cr_norm_.data(), xn.data(), D);
    matvec_f32(cr_fc1_w_.data(), cr_fc1_b_.data(), xn.data(), h1.data(), 64, D);
    double acc = cr_fc2_b_[0];
    for (uint32_t i = 0; i < 64; ++i) acc += static_cast<double>(cr_fc2_w_[i]) * silu(h1[i]);
    return sigmoid(static_cast<float>(acc));
}

static void layer_norm_f32(float * x, const float * w, const float * b, uint32_t d) {
    double mean = 0.0;
    for (uint32_t i = 0; i < d; ++i) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (uint32_t i = 0; i < d; ++i) { double dv = x[i] - mean; var += dv * dv; }
    float inv = 1.0f / std::sqrt(static_cast<float>(var / d) + 1e-5f);
    for (uint32_t i = 0; i < d; ++i) x[i] = static_cast<float>((x[i] - mean) * inv) * w[i] + b[i];
}

int AveryP4Extension::run_fin256_vm(const std::vector<int> & ops, const std::vector<int> & vals, int target_pc, int max_cycles) {
    int r0 = 0, r1 = 0, r2 = 0, m0 = 0;
    int pc = 0;
    int n = static_cast<int>(ops.size());
    if (target_pc < 0 || target_pc >= n) target_pc = 0;
    for (int cyc = 0; cyc < max_cycles && pc >= 0 && pc < n; ++cyc) {
        int op = ops[pc];
        int v = vals[pc] & 255;
        switch (op) {
            case 0: pc++; break; // NOP
            case 1: r0 = v; pc++; break; // SET_R0
            case 2: r1 = v; pc++; break; // SET_R1
            case 3: r2 = v; pc++; break; // SET_R2
            case 4: m0 = r0; pc++; break; // STORE_M0_R0
            case 5: { int t = (r0 + r1) & 255; r0 = r1; r1 = t; pc++; break; } // FIB_STEP
            case 6: { if (r1 & 1) r0 = (r0 + m0) & 255; m0 = (m0 << 1) & 255; r1 >>= 1; pc++; break; } // MUL_STEP
            case 7: r0 = (r0 + r1) & 255; pc++; break; // ADD_R0_R1
            case 8: { r2 = std::max(r2 - 1, 0); pc = (r2 != 0) ? target_pc : (pc + 1); break; } // DEC_R2_JNZ
            case 9: return r0; // HALT
            default: pc++; break;
        }
    }
    return r0;
}

int AveryP4Extension::eval_cpu_program_from_h15(const float * h15_seq, size_t seq_len, int wire_shift, int * out_n_clauses) const {
    const uint32_t D = d_model_, W = hdr_.cpu_window_w, WZ = W * 64, NO = hdr_.cpu_n_ops;
    std::vector<size_t> pos;
    for (size_t t = 0; t < seq_len && pos.size() < 16; ++t) {
        if (eval_delim_prob(h15_seq + t * D) >= hdr_.delim_thresh) pos.push_back(t);
    }
    if (out_n_clauses) *out_n_clauses = static_cast<int>(pos.size());
    if (pos.empty()) return 0;

    std::vector<int> ops, vals;
    int best_tgt = 0;
    float best_tgt_lg = -1e9f;
    size_t C = pos.size();
    std::vector<float> xn(D), z(WZ), op_h(192), op_lg(NO), dh(128), dl(10);

    for (size_t ci = 0; ci < C; ++ci) {
        size_t p = pos[ci];
        std::fill(z.begin(), z.end(), 0.0f);
        int digits[3] = {0, 0, 0};
        for (uint32_t j = 0; j < W; ++j) {
            int ti = static_cast<int>(p) - static_cast<int>(W - 1 - j);
            if (ti < 0 || ti >= static_cast<int>(seq_len)) continue;
            rms_norm(h15_seq + static_cast<size_t>(ti) * D, c_reader_rms_.data(), xn.data(), D);
            matvec_f32(c_tok_w_.data(), c_tok_b_.data(), xn.data(), z.data() + j * 64, 64, D);
            if (j >= W - 4 && j <= W - 2) {
                int slot = static_cast<int>(j - (W - 4));
                matvec_f32(c_dig1_w_.data(), c_dig1_b_.data(), xn.data(), dh.data(), 128, D);
                for (int i = 0; i < 128; ++i) dh[i] = silu(dh[i]);
                layer_norm_f32(dh.data(), c_digln_w_.data(), c_digln_b_.data(), 128);
                matvec_f32(c_dig2_w_.data(), c_dig2_b_.data(), dh.data(), dl.data(), 10, 128);
                int lim = (slot == 0) ? 3 : 10;
                int bd = 0;
                for (int d = 1; d < lim; ++d) if (dl[d] > dl[bd]) bd = d;
                digits[slot] = bd;
            }
        }
        matvec_f32(c_op1_w_.data(), c_op1_b_.data(), z.data(), op_h.data(), 192, WZ);
        for (int i = 0; i < 192; ++i) op_h[i] = silu(op_h[i]);
        layer_norm_f32(op_h.data(), c_opln_w_.data(), c_opln_b_.data(), 192);
        matvec_f32(c_op2_w_.data(), c_op2_b_.data(), op_h.data(), op_lg.data(), NO, 192);
        int bop = 0;
        for (uint32_t o = 1; o < NO; ++o) if (op_lg[o] > op_lg[bop]) bop = static_cast<int>(o);
        ops.push_back(bop);
        int val = std::min(255, digits[0] * 100 + digits[1] * 10 + digits[2]);
        vals.push_back(val);

        if (C <= 2 || ci < C - 2) {
            double tl = c_tgt_b_[0];
            for (uint32_t i = 0; i < WZ; ++i) tl += static_cast<double>(c_tgt_w_[i]) * z[i];
            if (static_cast<float>(tl) > best_tgt_lg) { best_tgt_lg = static_cast<float>(tl); best_tgt = static_cast<int>(ci); }
        }
    }
    int r0 = run_fin256_vm(ops, vals, best_tgt, 128);
    return (r0 + wire_shift) & 255;
}

void AveryP4Extension::compute_cpu_digit_delta(int r_val, int digit_slot, const float * h_last, float * out_delta) const {
    const uint32_t D = d_model_;
    r_val &= 255;
    int dig = (digit_slot == 0) ? (r_val / 100) : ((digit_slot == 1) ? ((r_val / 10) % 10) : (r_val % 10));
    if (digit_slot == 0 && dig > 2) dig = 2;
    // In PyTorch Linear(in, out) weight is [out, in]; here c_wd* is [D, n_cls]
    const float * W = (digit_slot == 0) ? c_wd2_.data() : ((digit_slot == 1) ? c_wd1_.data() : c_wd0_.data());
    uint32_t n_cls = (digit_slot == 0) ? 3U : 10U;
    double hn = 0.0;
    for (uint32_t d = 0; d < D; ++d) hn += static_cast<double>(h_last[d]) * h_last[d];
    float inv_hn = 1.0f / std::max(std::sqrt(static_cast<float>(hn)), 1e-6f);
    double dot = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        float raw = W[static_cast<size_t>(d) * n_cls + dig];
        out_delta[d] = raw;
        dot += static_cast<double>(raw) * (h_last[d] * inv_hn);
    }
    float sp = std::log1p(std::exp(c_write_alpha_));
    for (uint32_t d = 0; d < D; ++d) {
        float perp = out_delta[d] - static_cast<float>(dot) * (h_last[d] * inv_hn);
        out_delta[d] = perp * sp;
    }
}

void AveryP4Extension::set_loop_config(const std::string & mode, int n_extra_loops, float thresh) {
    std::lock_guard<std::mutex> lk(mu_);
    loop_mode_ = mode;
    loop_k_ = std::max(0, std::min(static_cast<int>(hdr_.k_max), n_extra_loops));
    if (thresh >= 0.0f) hdr_.loop_thresh = thresh;
    reset_loop_kv();
}

void AveryP4Extension::set_cpu_config(bool enabled, int wire_shift, float thresh) {
    std::lock_guard<std::mutex> lk(mu_);
    cpu_enabled_ = enabled;
    cpu_wire_shift_ = wire_shift;
    if (thresh >= 0.0f) hdr_.cpu_thresh = thresh;
    cpu_active_ = false;
}

void AveryP4Extension::set_drive_thresholds(float tau_ent, float tau_int, float p_pow) {
    std::lock_guard<std::mutex> lk(mu_);
    hdr_.drive_tau_ent = tau_ent;
    hdr_.drive_tau_int = tau_int;
    if (p_pow > 0.0f) hdr_.drive_p_pow = p_pow;
}

void AveryP4Extension::set_drive_fsm_guard(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    drive_fsm_guard_ = enabled;
}

void AveryP4Extension::reset_loop_kv() {
    loop_k_mem_.clear();
    loop_v_mem_.clear();
    loop_mem_len_ = 0;
    loop_active_ = false;
}

void AveryP4Extension::compute_query_kent_from_buffers(std::vector<float> & out_kent) const {
    const uint32_t D = d_model_;
    size_t T = std::min(emb_len_, l2_len_);
    out_kent.assign(D, 0.0f);
    if (T == 0) return;
    size_t s_i = (T > 10) ? 4 : 0;
    size_t e_i = (T > 10) ? (T - 5) : T;
    size_t n_int = (e_i > s_i) ? (e_i - s_i) : 0;
    if (n_int == 0) return;
    float inv_m = (n_s_db_ > 0) ? (1.0f / static_cast<float>(n_s_db_)) : 0.0f;

    std::vector<float> u_seq(n_int * D);
    for (size_t k = 0; k < n_int; ++k) {
        size_t t = s_i + k;
        const float * er = emb_buf_.data() + t * D;
        const float * lr = l2_buf_.data() + t * D;
        double ne = 0.0, nl = 0.0;
        for (uint32_t d = 0; d < D; ++d) { ne += er[d] * er[d]; nl += lr[d] * lr[d]; }
        float ie = 1.0f / std::max(std::sqrt(static_cast<float>(ne)), 1e-8f);
        float il = 1.0f / std::max(std::sqrt(static_cast<float>(nl)), 1e-8f);
        float * u = u_seq.data() + k * D;
        double nu = 0.0;
        for (uint32_t d = 0; d < D; ++d) { u[d] = er[d] * ie + lr[d] * il; nu += u[d] * u[d]; }
        float iu = 1.0f / std::max(std::sqrt(static_cast<float>(nu)), 1e-8f);
        for (uint32_t d = 0; d < D; ++d) u[d] *= iu;
    }

    std::vector<float> d_vals(n_int, 0.0f);
    bool did_gpu = false;
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) {
        did_gpu = cuda_->sbg_quad_form_gpu(u_seq.data(), n_int, inv_m, d_vals.data());
    }
#endif
    if (!did_gpu) {
        // Fast rank-64 CPU fallback for S_prior (avoids 2560x2560 loop when CUDA is disabled)
        const uint32_t PR = hdr_.drive_prior_rank;
        for (size_t k = 0; k < n_int; ++k) {
            const float * u = u_seq.data() + k * D;
            double dt = 0.0;
            for (uint32_t r = 0; r < PR; ++r) {
                float ev = eig_prior_[r];
                if (ev <= 0.0f) continue;
                const float * vr = v_prior_.data() + static_cast<size_t>(r) * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(vr[d]) * u[d];
                dt += static_cast<double>(ev) * dot * dot;
            }
            d_vals[k] = static_cast<float>(dt);
        }
    }

    for (size_t k = 0; k < n_int; ++k) {
        const float * u = u_seq.data() + k * D;
        float w = std::pow(1.0f / (std::max(d_vals[k], 0.0f) + 0.005f), hdr_.drive_p_pow);
        for (uint32_t d = 0; d < D; ++d) out_kent[d] += w * u[d];
    }
    l2_norm(out_kent.data(), D);
}

void AveryP4Extension::add_seq_to_s_db(const std::vector<float> & seq_normed) {
    const uint32_t D = d_model_;
    size_t T = seq_normed.size() / D;
    if (T == 0) return;
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) {
        cuda_->sbg_add_seq_gpu(seq_normed.data(), T);
        n_s_db_++;
        return;
    }
#endif
    for (size_t t = 0; t < T; ++t) {
        const float * u = seq_normed.data() + t * D;
        for (uint32_t i = 0; i < D; ++i) {
            float ui = u[i];
            float * row = s_db_.data() + static_cast<size_t>(i) * D;
            for (uint32_t j = 0; j < D; ++j) row[j] += ui * u[j];
        }
    }
    n_s_db_++;
}

void AveryP4Extension::drive_write_begin(const std::string & label) {
    std::lock_guard<std::mutex> lk(mu_);
    cap_label_ = label;
    cap_role_.clear();
    cap_ready_ = false;
    wr_teacher_h_.clear();
    wr_student_h_.clear();
    wr_student_x_.clear();
    wr_teacher_k_ = 0;
    wr_student_k_ = 0;
    wr_key_ready_ = false;
    last_drive_status_ = "write_begin";
}

bool AveryP4Extension::drive_arm_capture(const std::string & role) {
    std::lock_guard<std::mutex> lk(mu_);
    if (role != "bare_key" && role != "teacher_append" && role != "student_append") return false;
    cap_role_ = role;
    cap_ready_ = false;
    return true;
}

bool AveryP4Extension::drive_flush_capture() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cap_ready_ || cap_role_.empty()) {
        last_drive_status_ = cap_diag_.empty() ? "flush_empty" : cap_diag_;
        cap_diag_.clear();
        return false;
    }
    if (cap_role_ == "bare_key") {
        wr_kent_ = drive_pending_kent_;
        wr_kint_ = drive_pending_kint_;
        wr_seq_ = drive_pending_seq_;
        wr_key_ready_ = !wr_kent_.empty() && !wr_kint_.empty();
        last_drive_status_ = wr_key_ready_ ? "bare_key_captured" : "bare_key_empty";
    } else if (cap_role_ == "teacher_append") {
        wr_teacher_h_.insert(wr_teacher_h_.end(), cap_h_last_.begin(), cap_h_last_.end());
        wr_teacher_k_++;
        last_drive_status_ = "teacher_appended";
    } else if (cap_role_ == "student_append") {
        wr_student_h_.insert(wr_student_h_.end(), cap_h_last_.begin(), cap_h_last_.end());
        wr_student_x_.insert(wr_student_x_.end(), cap_x_last_.begin(), cap_x_last_.end());
        wr_student_k_++;
        last_drive_status_ = "student_appended";
    }
    cap_role_.clear();
    cap_ready_ = false;
    return true;
}

bool AveryP4Extension::drive_write_commit(bool fsm_blocked, uint32_t * out_id, std::string * out_status) {
    std::lock_guard<std::mutex> lk(mu_);
    auto t0 = std::chrono::steady_clock::now();
    if (drive_fsm_guard_ && fsm_blocked) {
        n_drive_blocked_++;
        last_drive_status_ = "blocked_by_fsm";
        if (out_status) *out_status = last_drive_status_;
        return false;
    }
    if (!wr_key_ready_ || wr_teacher_k_ == 0 || wr_teacher_k_ != wr_student_k_) {
        last_drive_status_ = "capture_mismatch";
        if (out_status) *out_status = last_drive_status_;
        return false;
    }
    if (drive_slots_.size() >= hdr_.drive_max_slots) {
        last_drive_status_ = "drive_full";
        if (out_status) *out_status = last_drive_status_;
        return false;
    }

    const uint32_t D = d_model_;
    DriveSlotMeta sm;
    sm.alive = true;
    sm.id = static_cast<uint32_t>(drive_slots_.size());
    sm.label = cap_label_;
    sm.k_steps = wr_teacher_k_;
    sm.k_ent = std::move(wr_kent_);
    sm.k_int = std::move(wr_kint_);
    sm.x_steps = std::move(wr_student_x_);
    sm.dH_steps.resize(static_cast<size_t>(wr_teacher_k_) * D);
    for (uint32_t k = 0; k < wr_teacher_k_; ++k) {
        for (uint32_t d = 0; d < D; ++d) {
            sm.dH_steps[static_cast<size_t>(k) * D + d] = (d < circ_mask_dims_) ? 0.0f : (wr_teacher_h_[static_cast<size_t>(k) * D + d] - wr_student_h_[static_cast<size_t>(k) * D + d]);
        }
    }
    // Update online S_db on GPU (< 0.1 ms) for ALL stored facts across all 10 domains!
    if (!wr_seq_.empty()) {
        add_seq_to_s_db(wr_seq_);
    }

    uint32_t id = sm.id;
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) {
        cuda_->upload_drive_slot(id, sm.k_ent.data(), sm.k_int.data(), 1);
    }
#endif
    drive_slots_.push_back(std::move(sm));
    n_drive_alive_++;
    n_drive_writes_++;
    last_write_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    last_drive_status_ = "committed";
    if (out_id) *out_id = id;
    if (out_status) *out_status = last_drive_status_;
    return true;
}

bool AveryP4Extension::drive_delete_by_id(uint32_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (id >= drive_slots_.size() || !drive_slots_[id].alive) return false;
    drive_slots_[id].alive = false;
    drive_slots_[id].dH_steps.clear();
    drive_slots_[id].x_steps.clear();
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) cuda_->set_slot_alive(id, 0);
#endif
    if (n_drive_alive_ > 0) n_drive_alive_--;
    n_drive_deletes_++;
    last_drive_status_ = "deleted";
    return true;
}

bool AveryP4Extension::drive_delete_by_label(const std::string & label) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & s : drive_slots_) {
        if (s.alive && s.label == label) {
            s.alive = false;
            s.dH_steps.clear();
            s.x_steps.clear();
#ifdef AVERY_WITH_CUDA
            if (cuda_ && cuda_->is_ready()) cuda_->set_slot_alive(s.id, 0);
#endif
            if (n_drive_alive_ > 0) n_drive_alive_--;
            n_drive_deletes_++;
            last_drive_status_ = "deleted";
            return true;
        }
    }
    return false;
}

void AveryP4Extension::drive_clear() {
    std::lock_guard<std::mutex> lk(mu_);
    drive_slots_.clear();
    std::fill(s_db_.begin(), s_db_.end(), 0.0f);
    n_s_db_ = 0;
    n_drive_alive_ = 0;
    drive_active_id_ = -1;
    drive_decode_step_ = 0;
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) {
        cuda_->clear_drive_slots();
        cuda_->sbg_clear_sdb();
    }
#endif
    last_drive_status_ = "cleared";
}

bool AveryP4Extension::drive_save_avm(const std::string & path, std::string * err) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) { if (err) *err = "Cannot open file for write"; return false; }
    const char magic[4] = {'A', 'V', 'M', '1'};
    uint32_t ver = 1, D = d_model_, n_tot = static_cast<uint32_t>(drive_slots_.size());
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char *>(&ver), 4);
    ofs.write(reinterpret_cast<const char *>(&D), 4);
    ofs.write(reinterpret_cast<const char *>(&n_tot), 4);
    for (const auto & s : drive_slots_) {
        uint8_t al = s.alive ? 1 : 0;
        uint32_t ll = static_cast<uint32_t>(s.label.size());
        ofs.write(reinterpret_cast<const char *>(&al), 1);
        ofs.write(reinterpret_cast<const char *>(&s.id), 4);
        ofs.write(reinterpret_cast<const char *>(&ll), 4);
        if (ll > 0) ofs.write(s.label.data(), ll);
        ofs.write(reinterpret_cast<const char *>(&s.k_steps), 4);
        if (al) {
            ofs.write(reinterpret_cast<const char *>(s.k_ent.data()), D * sizeof(float));
            ofs.write(reinterpret_cast<const char *>(s.k_int.data()), D * sizeof(float));
            ofs.write(reinterpret_cast<const char *>(s.x_steps.data()), static_cast<size_t>(s.k_steps) * D * sizeof(float));
            ofs.write(reinterpret_cast<const char *>(s.dH_steps.data()), static_cast<size_t>(s.k_steps) * D * sizeof(float));
        }
    }
    // Optional trailing S_db snapshot (keeps AVM1 exact across save -> clear -> load)
    ofs.write(reinterpret_cast<const char *>(&n_s_db_), 4);
    if (n_s_db_ > 0) {
        std::vector<float> tmp;
        const float * src = s_db_.data();
#ifdef AVERY_WITH_CUDA
        if (cuda_ && cuda_->is_ready()) {
            tmp.resize(static_cast<size_t>(D) * D);
            if (cuda_->sbg_download_sdb_f32(tmp.data())) src = tmp.data();
        }
#endif
        ofs.write(reinterpret_cast<const char *>(src), static_cast<size_t>(D) * D * sizeof(float));
    }
    return ofs.good();
}

bool AveryP4Extension::drive_load_avm(const std::string & path, std::string * err) {
    std::lock_guard<std::mutex> lk(mu_);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { if (err) *err = "Cannot open file for read"; return false; }
    char magic[4] = {0};
    uint32_t ver = 0, D = 0, n_tot = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char *>(&ver), 4);
    ifs.read(reinterpret_cast<char *>(&D), 4);
    ifs.read(reinterpret_cast<char *>(&n_tot), 4);
    if (std::memcmp(magic, "AVM1", 4) != 0 || ver != 1 || D != d_model_) {
        if (err) *err = "Invalid AVM1 header";
        return false;
    }
    drive_slots_.clear();
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) {
        cuda_->clear_drive_slots();
        cuda_->sbg_clear_sdb();
    }
#endif
    std::fill(s_db_.begin(), s_db_.end(), 0.0f);
    n_s_db_ = 0;
    n_drive_alive_ = 0;
    for (uint32_t i = 0; i < n_tot; ++i) {
        DriveSlotMeta s;
        uint8_t al = 0;
        uint32_t ll = 0;
        ifs.read(reinterpret_cast<char *>(&al), 1);
        ifs.read(reinterpret_cast<char *>(&s.id), 4);
        ifs.read(reinterpret_cast<char *>(&ll), 4);
        s.alive = (al != 0);
        if (ll > 0) { s.label.resize(ll); ifs.read(&s.label[0], ll); }
        ifs.read(reinterpret_cast<char *>(&s.k_steps), 4);
        if (s.alive) {
            s.k_ent.resize(D); s.k_int.resize(D);
            s.x_steps.resize(static_cast<size_t>(s.k_steps) * D);
            s.dH_steps.resize(static_cast<size_t>(s.k_steps) * D);
            ifs.read(reinterpret_cast<char *>(s.k_ent.data()), D * sizeof(float));
            ifs.read(reinterpret_cast<char *>(s.k_int.data()), D * sizeof(float));
            ifs.read(reinterpret_cast<char *>(s.x_steps.data()), static_cast<size_t>(s.k_steps) * D * sizeof(float));
            ifs.read(reinterpret_cast<char *>(s.dH_steps.data()), static_cast<size_t>(s.k_steps) * D * sizeof(float));
#ifdef AVERY_WITH_CUDA
            if (cuda_ && cuda_->is_ready()) cuda_->upload_drive_slot(i, s.k_ent.data(), s.k_int.data(), 1);
#endif
            n_drive_alive_++;
        }
        drive_slots_.push_back(std::move(s));
    }
    bool ok = ifs.good();
    uint32_t saved_n_sdb = 0;
    if (ok && ifs.read(reinterpret_cast<char *>(&saved_n_sdb), 4)) {
        n_s_db_ = saved_n_sdb;
        if (n_s_db_ > 0) {
            s_db_.resize(static_cast<size_t>(D) * D);
            if (ifs.read(reinterpret_cast<char *>(s_db_.data()), static_cast<size_t>(D) * D * sizeof(float))) {
#ifdef AVERY_WITH_CUDA
                if (cuda_ && cuda_->is_ready()) cuda_->sbg_upload_sdb_f32(s_db_.data());
#endif
            } else {
                ok = false;
            }
        }
    }
    last_drive_status_ = "loaded_avm";
    return ok;
}

bool AveryP4Extension::drive_add_direct_test(const std::string & label, const float * k_ent, const float * k_int, const float * x0, const float * dH0) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t D = d_model_;
    DriveSlotMeta sm;
    sm.alive = true; sm.id = static_cast<uint32_t>(drive_slots_.size()); sm.label = label; sm.k_steps = 1;
    sm.k_ent.assign(k_ent, k_ent + D); sm.k_int.assign(k_int, k_int + D);
    sm.x_steps.assign(x0, x0 + D); sm.dH_steps.assign(dH0, dH0 + D);
    for (uint32_t d = 0; d < circ_mask_dims_; ++d) sm.dH_steps[d] = 0.0f;
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) cuda_->upload_drive_slot(sm.id, sm.k_ent.data(), sm.k_int.data(), 1);
#endif
    drive_slots_.push_back(std::move(sm));
    n_drive_alive_++;
    return true;
}

bool AveryP4Extension::drive_query_direct_test(const float * q_ent, const float * q_int, int32_t * out_id, float * out_se, float * out_si) {
    std::lock_guard<std::mutex> lk(mu_);
#ifdef AVERY_WITH_CUDA
    if (cuda_ && cuda_->is_ready()) {
        return cuda_->scan_drive_gpu(q_ent, q_int, static_cast<uint32_t>(drive_slots_.size()), hdr_.drive_tau_ent, hdr_.drive_tau_int, out_id, out_se, out_si);
    }
#endif
    *out_id = -1;
    return false;
}

bool AveryP4Extension::needs_tensor_name(const char * name) const {
    if (!ready_ || !name) return false;
    if (std::strcmp(name, "model.input_embed") == 0) return true;
    if (std::strcmp(name, "l_out-2") == 0) return true;
    if (cpu_enabled_ && std::strcmp(name, "l_out-15") == 0) return true;
    if (std::strcmp(name, "l_out-23") == 0) return true;
    if (std::strncmp(name, "loop_pre-", 9) == 0) return (loop_mode_ != "off" && loop_k_ > 0);
    if (std::strncmp(name, "loop_post-", 10) == 0) return true;
    if (std::strcmp(name, "attn_post_norm-31") == 0) return true;
    if (std::strcmp(name, "l_out-31") == 0) return true;
    return false;
}

void AveryP4Extension::on_tensor_gpu(const char * name, float * d_ptr, size_t n_tokens, bool fsm_blocked, bool is_host) {
#ifdef AVERY_WITH_CUDA
    std::lock_guard<std::mutex> lk(mu_);
    if (!ready_ || !cuda_ || !cuda_->is_ready() || n_tokens == 0) return;
    const uint32_t D = d_model_;

    // 1. model.input_embed & l_out-2 capture for AveryFS S_bg entity key (supports host OR GPU buffer!)
    if (std::strcmp(name, "model.input_embed") == 0) {
        cur_ubatch_tokens_ = n_tokens;
        if (n_tokens >= 12) {
            emb_buf_.resize(n_tokens * D);
            if (is_host) std::memcpy(emb_buf_.data(), d_ptr, n_tokens * D * sizeof(float));
            else cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, emb_buf_.data());
            emb_len_ = n_tokens;
            drive_active_id_ = -1;
            drive_decode_step_ = 0;
        } else if (n_tokens > 1 && emb_len_ >= 12) {
            size_t old = emb_len_;
            emb_buf_.resize((old + n_tokens) * D);
            if (is_host) std::memcpy(emb_buf_.data() + old * D, d_ptr, n_tokens * D * sizeof(float));
            else cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, emb_buf_.data() + old * D);
            emb_len_ = old + n_tokens;
        }
        return;
    }
    if (std::strcmp(name, "l_out-2") == 0) {
        if (n_tokens >= 12) {
            l2_buf_.resize(n_tokens * D);
            if (is_host) std::memcpy(l2_buf_.data(), d_ptr, n_tokens * D * sizeof(float));
            else cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, l2_buf_.data());
            l2_len_ = n_tokens;
        } else if (n_tokens > 1 && l2_len_ >= 12) {
            size_t old = l2_len_;
            l2_buf_.resize((old + n_tokens) * D);
            if (is_host) std::memcpy(l2_buf_.data() + old * D, d_ptr, n_tokens * D * sizeof(float));
            else cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, l2_buf_.data() + old * D);
            l2_len_ = old + n_tokens;
        }
        return;
    }
    if (is_host) {
        if (std::strcmp(name, "attn_post_norm-31") == 0) {
            cur_x31_last_.resize(D);
            std::memcpy(cur_x31_last_.data(), d_ptr + (n_tokens - 1) * D, D * sizeof(float));
        }
        return;
    }

    // 2. Pure-Neural L15 Looping CPU
    if (cpu_enabled_ && std::strcmp(name, "l_out-15") == 0) {
        if (n_tokens >= 12) {
            cpu_h15_buf_.resize(n_tokens * D);
            cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, cpu_h15_buf_.data());
            cpu_h15_len_ = n_tokens;
            cpu_active_ = false;
            cpu_decode_step_ = 0;
        } else if (n_tokens > 1 && cpu_h15_len_ >= 12) {
            size_t old = cpu_h15_len_;
            cpu_h15_buf_.resize((old + n_tokens) * D);
            cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, cpu_h15_buf_.data() + old * D);
            cpu_h15_len_ = old + n_tokens;
            if (!fsm_blocked) {
                const float * h_last = cpu_h15_buf_.data() + (cpu_h15_len_ - 1) * D;
                float cp = eval_cpu_router(h_last);
                last_cpu_prob_ = cp;
                if (cp >= hdr_.cpu_thresh) {
                    int nc = 0;
                    cpu_r0_val_ = eval_cpu_program_from_h15(cpu_h15_buf_.data(), cpu_h15_len_, cpu_wire_shift_, &nc);
                    last_cpu_clauses_ = nc;
                    cpu_active_ = true;
                    cpu_decode_step_ = 1;
                    n_cpu_triggered_++;
                    std::vector<float> delta(D);
                    compute_cpu_digit_delta(cpu_r0_val_, 0, h_last, delta.data());
                    cuda_->add_row_host_to_dev(d_ptr, n_tokens - 1, D, 0, delta.data());
                }
            }
        } else if (n_tokens == 1 && cpu_active_ && cpu_decode_step_ <= 2) {
            std::vector<float> h_last(D), delta(D);
            cuda_->copy_dev_to_host(d_ptr, 0, D, h_last.data());
            compute_cpu_digit_delta(cpu_r0_val_, cpu_decode_step_, h_last.data(), delta.data());
            cuda_->add_row_host_to_dev(d_ptr, 0, D, 0, delta.data());
            cpu_decode_step_++;
            if (cpu_decode_step_ > 2) cpu_active_ = false;
        }
        return;
    }

    // 3. Adaptive Looped Transformer (L23 + loop_pre / loop_post)
    if (std::strcmp(name, "l_out-23") == 0) {
        if (loop_mode_ == "off" || loop_k_ <= 0) {
            loop_active_ = false;
            cuda_->save_h23_d2d(d_ptr, n_tokens * D);
            return;
        }
        std::vector<float> h_cur(n_tokens * D);
        cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, h_cur.data());
        loop_saved_h23_ = h_cur;
        cuda_->save_h23_d2d(d_ptr, n_tokens * D);
        if (n_tokens >= 12) {
            reset_loop_kv();
        }
        if (n_tokens > 1) {
            // Decide on Chunk 2 (or single-shot prefill) using router on last token
            if (loop_mode_ == "fixed") {
                loop_active_ = true;
                last_loop_prob_ = 1.0f;
            } else {
                float lp = eval_loop_router(h_cur.data() + (n_tokens - 1) * D);
                last_loop_prob_ = lp;
                loop_active_ = (lp >= hdr_.loop_thresh);
            }
            if (loop_active_) n_loop_triggered_++; else n_loop_bypassed_++;
        }
        // Always populate causal K/V memory across prompt chunks so Chunk 2 sees Chunk 1 even if Chunk 1 router stayed off.
        const uint32_t DA = hdr_.n_loop_heads * hdr_.d_loop_head;
        size_t base = loop_mem_len_;
        loop_k_mem_.resize((base + n_tokens) * DA);
        loop_v_mem_.resize((base + n_tokens) * DA);
        for (size_t t = 0; t < n_tokens; ++t) {
            eval_loop_mem_kv(h_cur.data() + t * D,
                             loop_k_mem_.data() + (base + t) * DA,
                             loop_v_mem_.data() + (base + t) * DA);
        }
        loop_mem_len_ = base + n_tokens;
        return;
    }
    if (std::strncmp(name, "loop_pre-", 9) == 0 && loop_mode_ != "off" && loop_k_ > 0) {
        int lk = std::atoi(name + 9);
        if (!loop_active_ || lk >= loop_k_) return;
        std::vector<float> h_in(n_tokens * D), upd(D);
        cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, h_in.data());
        size_t start_mem = (loop_mem_len_ >= n_tokens) ? (loop_mem_len_ - n_tokens) : 0;
        for (size_t t = 0; t < n_tokens; ++t) {
            eval_loop_attn_row(h_in.data() + t * D, static_cast<uint32_t>(lk),
                               loop_k_mem_.data(), loop_v_mem_.data(), start_mem + t + 1, upd.data());
            for (uint32_t d = 0; d < D; ++d) h_in[t * D + d] += upd[d];
        }
        loop_saved_mid_ = h_in;
        cuda_->copy_host_to_dev(d_ptr, 0, n_tokens * D, h_in.data());
        return;
    }
    if (std::strncmp(name, "loop_post-", 10) == 0) {
        int lk = std::atoi(name + 10);
        if (loop_mode_ == "off" || loop_k_ <= 0 || !loop_active_ || lk >= loop_k_) {
            // Bit-exact 0.0 drift bypass via fast GPU D2D copy!
            if (!cuda_->restore_h23_d2d(d_ptr, n_tokens * D) && loop_saved_h23_.size() == n_tokens * D) {
                cuda_->copy_host_to_dev(d_ptr, 0, n_tokens * D, loop_saved_h23_.data());
            }
            return;
        }
        std::vector<float> h_blk(n_tokens * D), delta(D), upd(D);
        cuda_->copy_dev_to_host(d_ptr, 0, n_tokens * D, h_blk.data());
        for (size_t t = 0; t < n_tokens; ++t) {
            for (uint32_t d = 0; d < D; ++d) delta[d] = h_blk[t * D + d] - loop_saved_mid_[t * D + d];
            eval_loop_bridge_pass(delta.data(), static_cast<uint32_t>(lk), upd.data());
            for (uint32_t d = 0; d < D; ++d) h_blk[t * D + d] = loop_saved_mid_[t * D + d] + upd[d];
        }
        cuda_->copy_host_to_dev(d_ptr, 0, n_tokens * D, h_blk.data());
        return;
    }

    // 4. AveryFS 1,000+-slot Neural Drive (attn_post_norm-31 + l_out-31)
    if (std::strcmp(name, "attn_post_norm-31") == 0) {
        cur_x31_last_.resize(D);
        cuda_->copy_dev_to_host(d_ptr, (n_tokens - 1) * D, D, cur_x31_last_.data());
        return;
    }
    if (std::strcmp(name, "l_out-31") == 0) {
        // Capture path (bare_key / teacher_append / student_append)
        if (!cap_role_.empty()) {
            cap_h_last_.resize(D);
            cuda_->copy_dev_to_host(d_ptr, (n_tokens - 1) * D, D, cap_h_last_.data());
            if (cap_role_ == "bare_key") {
                if (cur_x31_last_.empty()) {
                    cap_diag_ = "bare_no_x31";
                } else if (emb_len_ < 4) {
                    cap_diag_ = "bare_no_emb";
                } else if (l2_len_ < 4) {
                    cap_diag_ = "bare_no_l2";
                } else {
                    compute_query_kent_from_buffers(drive_pending_kent_);
                    drive_pending_kint_ = cur_x31_last_;
                    l2_norm(drive_pending_kint_.data(), D);
                    // Save interior tokens for online S_db update on GPU (ALL 1,000 facts!)
                    size_t T = std::min(emb_len_, l2_len_);
                    size_t si = (T > 10) ? 4 : 0, ei = (T > 10) ? (T - 5) : T;
                    drive_pending_seq_.assign((ei - si) * D, 0.0f);
                    for (size_t t = si; t < ei; ++t) {
                        const float * er = emb_buf_.data() + t * D;
                        const float * lr = l2_buf_.data() + t * D;
                        double ne = 0.0, nl = 0.0;
                        for (uint32_t d = 0; d < D; ++d) { ne += er[d] * er[d]; nl += lr[d] * lr[d]; }
                        float ie = 1.0f / std::max(std::sqrt(static_cast<float>(ne)), 1e-8f);
                        float il = 1.0f / std::max(std::sqrt(static_cast<float>(nl)), 1e-8f);
                        float * dst = drive_pending_seq_.data() + (t - si) * D;
                        for (uint32_t d = 0; d < D; ++d) dst[d] = er[d] * ie + lr[d] * il;
                        l2_norm(dst, D);
                    }
                    cap_diag_.clear();
                    cap_ready_ = true;
                }
            } else if (cap_role_ == "teacher_append") {
                cap_ready_ = true;
            } else if (cap_role_ == "student_append" && !cur_x31_last_.empty()) {
                cap_x_last_ = cur_x31_last_;
                cap_ready_ = true;
            }
            return;
        }

        // Lookup & multi-token injection path (skip when drive empty)
        if (drive_slots_.empty()) return;
        if (cur_ubatch_tokens_ > 1 && emb_len_ >= 12 && l2_len_ >= 12) {
            // Prefill ubatch finished (l_out-31 may have n_tokens==4, 1, or full chunk): inject at last row (n_tokens - 1)!
            auto t0 = std::chrono::steady_clock::now();
            std::vector<float> q_ent, q_int = cur_x31_last_;
            compute_query_kent_from_buffers(q_ent);
            l2_norm(q_int.data(), D);
            int32_t best = -1;
            float se = 0.0f, si = 0.0f;
            cuda_->scan_drive_gpu(q_ent.data(), q_int.data(), static_cast<uint32_t>(drive_slots_.size()),
                                  hdr_.drive_tau_ent, hdr_.drive_tau_int, &best, &se, &si);
            last_lookup_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            last_match_id_ = best;
            last_sim_ent_ = se;
            last_sim_int_ = si;
            if (best >= 0) {
                if (drive_fsm_guard_ && fsm_blocked) {
                    n_drive_fsm_suppressed_++;
                    drive_active_id_ = -1;
                    drive_decode_step_ = 0;
                } else {
                    const auto & sm = drive_slots_[best];
                    if (sm.alive && sm.k_steps > 0) {
                        cuda_->add_row_host_to_dev(d_ptr, n_tokens - 1, D, circ_mask_dims_, sm.dH_steps.data());
                        n_drive_hits_++;
                        drive_active_id_ = best;
                        drive_decode_step_ = 1;
                    }
                }
            } else {
                drive_active_id_ = -1;
                drive_decode_step_ = 0;
            }
            return;
        }
        if (n_tokens == 1 && cur_ubatch_tokens_ == 1 && drive_active_id_ >= 0) {
            if (drive_fsm_guard_ && fsm_blocked) {
                n_drive_fsm_suppressed_++;
                drive_active_id_ = -1;
                return;
            }
            const auto & sm = drive_slots_[drive_active_id_];
            if (sm.alive && drive_decode_step_ < sm.k_steps) {
                float xc = cosine_f32(cur_x31_last_.data(), sm.x_steps.data() + static_cast<size_t>(drive_decode_step_) * D, D);
                if (xc >= 0.70f) {
                    cuda_->add_row_host_to_dev(d_ptr, 0, D, circ_mask_dims_, sm.dH_steps.data() + static_cast<size_t>(drive_decode_step_) * D);
                }
                drive_decode_step_++;
                if (drive_decode_step_ >= sm.k_steps) drive_active_id_ = -1;
            } else {
                drive_active_id_ = -1;
            }
        }
    }
#else
    (void)name; (void)d_ptr; (void)n_tokens; (void)fsm_blocked;
#endif
}

std::string AveryP4Extension::drive_stats_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << "{"
        << "\"n_entries\":" << n_drive_alive_ << ","
        << "\"total_slots_used\":" << drive_slots_.size() << ","
        << "\"capacity\":" << hdr_.drive_max_slots << ","
        << "\"tau_ent\":" << hdr_.drive_tau_ent << ","
        << "\"tau_int\":" << hdr_.drive_tau_int << ","
        << "\"p_pow\":" << hdr_.drive_p_pow << ","
        << "\"fsm_guard\":" << (drive_fsm_guard_ ? "true" : "false") << ","
        << "\"last_match_id\":" << last_match_id_ << ","
        << "\"last_sim_ent\":" << last_sim_ent_ << ","
        << "\"last_sim_int\":" << last_sim_int_ << ","
        << "\"last_lookup_us\":" << last_lookup_us_ << ","
        << "\"last_write_us\":" << last_write_us_ << ","
        << "\"n_hits\":" << n_drive_hits_ << ","
        << "\"n_writes\":" << n_drive_writes_ << ","
        << "\"n_deletes\":" << n_drive_deletes_ << ","
        << "\"n_fsm_suppressed\":" << n_drive_fsm_suppressed_ << ","
        << "\"n_blocked_by_fsm\":" << n_drive_blocked_ << ","
        << "\"last_status\":\"" << last_drive_status_ << "\""
        << "}";
    return oss.str();
}

std::string AveryP4Extension::status_fields_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << "\"p4_ready\":" << (ready_ ? "true" : "false") << ","
        << "\"loop_mode\":\"" << loop_mode_ << "\","
        << "\"loop_k\":" << loop_k_ << ","
        << "\"last_loop_prob\":" << last_loop_prob_ << ","
        << "\"n_loop_triggered\":" << n_loop_triggered_ << ","
        << "\"n_loop_bypassed\":" << n_loop_bypassed_ << ","
        << "\"cpu_enabled\":" << (cpu_enabled_ ? "true" : "false") << ","
        << "\"cpu_wire_shift\":" << cpu_wire_shift_ << ","
        << "\"last_cpu_prob\":" << last_cpu_prob_ << ","
        << "\"last_cpu_clauses\":" << last_cpu_clauses_ << ","
        << "\"n_cpu_triggered\":" << n_cpu_triggered_ << ","
        << "\"drive_alive\":" << n_drive_alive_ << ","
        << "\"drive_capacity\":" << hdr_.drive_max_slots << ","
        << "\"drive_hits\":" << n_drive_hits_ << ","
        << "\"drive_fsm_suppressed\":" << n_drive_fsm_suppressed_ << ","
        << "\"drive_blocked\":" << n_drive_blocked_ << ","
        << "\"drive_last_lookup_us\":" << last_lookup_us_ << ","
        << "\"drive_last_write_us\":" << last_write_us_ << ","
        << "\"drive_last_status\":\"" << last_drive_status_ << "\"";
    return oss.str();
}

} // namespace avery
