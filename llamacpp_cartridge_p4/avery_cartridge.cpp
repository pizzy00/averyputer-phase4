#include "avery_cartridge.h"

#ifdef AVERY_WITH_CUDA
#include "avery_cartridge_cuda.h"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

#ifdef AVERY_WITH_GGML
#include "ggml.h"
#include "ggml-backend.h"
#endif

namespace avery {

static const int kWires1[4][4] = {
    {0, 1, 2, 3},
    {4, 5, 6, 7},
    {0, 1, 6, 7},
    {2, 3, 4, 5},
};

static const int kWires2[4][4] = {
    {8, 9, 10, 11},
    {8, 9, 10, 11},
    {8, 9, 10, 11},
    {8, 9, 10, 11},
};

static const int kW6_1[4][6] = {
    {0, 1, 2, 3, 8, 9},
    {4, 5, 6, 7, 8, 9},
    {0, 1, 6, 7, 8, 9},
    {2, 3, 4, 5, 8, 9},
};

static const int kW6_2[6] = {10, 11, 12, 13, 8, 9};
static const char * kActions[4] = {"EVAC", "HEAL", "FIGHT", "LOOT"};

AveryCartridgeEngine::AveryCartridgeEngine() {
    patch_slots_[0].layer_idx = 6;
    patch_slots_[1].layer_idx = 20;
    patch_slots_[2].layer_idx = 31;
}

AveryCartridgeEngine::~AveryCartridgeEngine() = default;

int AveryCartridgeEngine::layer_to_slot(uint32_t layer_idx) {
    if (layer_idx == 6) return 0;
    if (layer_idx == 20) return 1;
    if (layer_idx == 31) return 2;
    return -1;
}

uint32_t AveryCartridgeEngine::slot_to_layer(int slot) {
    if (slot == 0) return 6;
    if (slot == 1) return 20;
    if (slot == 2) return 31;
    return 0;
}

bool AveryCartridgeEngine::has_cuda() const {
#ifdef AVERY_WITH_CUDA
    return cuda_ctx_ != nullptr && cuda_ctx_->is_ready();
#else
    return false;
#endif
}

bool AveryCartridgeEngine::is_fsm_blocking_edits() const {
    return fsm_guard_enabled_ && fsm_mode_ && fsm_state_ != 0;
}

float AveryCartridgeEngine::fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static std::string fnv1a_64_hex(const std::vector<uint8_t> & data) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : data) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

static bool read_exact(const uint8_t * & ptr, const uint8_t * end, void * dst, size_t nbytes) {
    if (static_cast<size_t>(end - ptr) < nbytes) return false;
    std::memcpy(dst, ptr, nbytes);
    ptr += nbytes;
    return true;
}

static bool read_vec(const uint8_t * & ptr, const uint8_t * end, std::vector<float> & v, size_t count) {
    v.resize(count);
    return read_exact(ptr, end, v.data(), count * sizeof(float));
}

static bool read_vec_f16(const uint8_t * & ptr, const uint8_t * end, std::vector<float> & v, size_t count, float (*conv)(uint16_t)) {
    std::vector<uint16_t> tmp(count);
    if (!read_exact(ptr, end, tmp.data(), count * sizeof(uint16_t))) return false;
    v.resize(count);
    for (size_t i = 0; i < count; ++i) v[i] = conv(tmp[i]);
    return true;
}

float AveryCartridgeEngine::sigmoid(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

float AveryCartridgeEngine::silu(float x) { return x * sigmoid(x); }
float AveryCartridgeEngine::softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void AveryCartridgeEngine::rms_norm(const float * x, const float * w, float * out, uint32_t d) {
    double ss = 0.0;
    for (uint32_t i = 0; i < d; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / d) + 1e-6f);
    for (uint32_t i = 0; i < d; ++i) out[i] = x[i] * inv_rms * w[i];
}

void AveryCartridgeEngine::l2_norm(const float * x, float * out, uint32_t d) {
    double ss = 0.0;
    for (uint32_t i = 0; i < d; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    float inv = 1.0f / std::max(std::sqrt(static_cast<float>(ss)), 1e-6f);
    for (uint32_t i = 0; i < d; ++i) out[i] = x[i] * inv;
}

void AveryCartridgeEngine::linear_bias(
    const float * x, const float * w, const float * b, float * out, uint32_t in_d, uint32_t out_d) {
    for (uint32_t o = 0; o < out_d; ++o) {
        const float * wo = w + static_cast<size_t>(o) * in_d;
        float acc = b[o];
        for (uint32_t i = 0; i < in_d; ++i) acc += wo[i] * x[i];
        out[o] = acc;
    }
}

void AveryCartridgeEngine::linear_nobias(
    const float * x, const float * w, float * out, uint32_t in_d, uint32_t out_d) {
    for (uint32_t o = 0; o < out_d; ++o) {
        const float * wo = w + static_cast<size_t>(o) * in_d;
        float acc = 0.0f;
        for (uint32_t i = 0; i < in_d; ++i) acc += wo[i] * x[i];
        out[o] = acc;
    }
}

bool AveryCartridgeEngine::solve_linear_system_double(
    size_t n, std::vector<double> & A, std::vector<double> & B, size_t rhs_cols) {
    for (size_t i = 0; i < n; ++i) {
        size_t piv = i;
        double best = std::fabs(A[i * n + i]);
        for (size_t r = i + 1; r < n; ++r) {
            double v = std::fabs(A[r * n + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != i) {
            for (size_t c = i; c < n; ++c) std::swap(A[i * n + c], A[piv * n + c]);
            for (size_t c = 0; c < rhs_cols; ++c) std::swap(B[i * rhs_cols + c], B[piv * rhs_cols + c]);
        }
        double inv = 1.0 / A[i * n + i];
        for (size_t c = i; c < n; ++c) A[i * n + c] *= inv;
        for (size_t c = 0; c < rhs_cols; ++c) B[i * rhs_cols + c] *= inv;
        for (size_t r = 0; r < n; ++r) {
            if (r == i) continue;
            double f = A[r * n + i];
            if (f == 0.0) continue;
            for (size_t c = i; c < n; ++c) A[r * n + c] -= f * A[i * n + c];
            for (size_t c = 0; c < rhs_cols; ++c) B[r * rhs_cols + c] -= f * B[i * rhs_cols + c];
        }
    }
    return true;
}

float AveryCartridgeEngine::compute_patch_frob_norm(
    uint32_t rank, uint32_t d_model, const std::vector<float> & U, const std::vector<float> & V) {
    if (rank == 0) return 0.0f;
    std::vector<double> G_u(rank * rank, 0.0), G_v(rank * rank, 0.0);
    for (uint32_t i = 0; i < rank; ++i) {
        for (uint32_t j = i; j < rank; ++j) {
            double su = 0.0, sv = 0.0;
            const float * ui = U.data() + static_cast<size_t>(i) * d_model;
            const float * uj = U.data() + static_cast<size_t>(j) * d_model;
            const float * vi = V.data() + static_cast<size_t>(i) * d_model;
            const float * vj = V.data() + static_cast<size_t>(j) * d_model;
            for (uint32_t d = 0; d < d_model; ++d) {
                su += static_cast<double>(ui[d]) * static_cast<double>(uj[d]);
                sv += static_cast<double>(vi[d]) * static_cast<double>(vj[d]);
            }
            G_u[i * rank + j] = G_u[j * rank + i] = su;
            G_v[i * rank + j] = G_v[j * rank + i] = sv;
        }
    }
    double trace = 0.0;
    for (size_t k = 0; k < G_u.size(); ++k) trace += G_u[k] * G_v[k];
    return static_cast<float>(std::sqrt(std::max(0.0, trace)));
}

void AveryCartridgeEngine::unpack_active_luts(float l1[4][16], float l2[4][16]) const {
    for (int i = 0; i < 64; ++i) {
        l1[i / 16][i % 16] = ((active_bs_[i / 8] >> (i % 8)) & 1) ? 1.0f : 0.0f;
    }
    for (int i = 0; i < 64; ++i) {
        int k = 64 + i;
        l2[i / 16][i % 16] = ((active_bs_[k / 8] >> (k % 8)) & 1) ? 1.0f : 0.0f;
    }
}

void AveryCartridgeEngine::unpack_active_fsm(float l1[4][64], float l2[6][64]) const {
    for (int i = 0; i < 256; ++i) {
        l1[i / 64][i % 64] = ((active_fsm_[i / 8] >> (i % 8)) & 1) ? 1.0f : 0.0f;
    }
    for (int i = 0; i < 384; ++i) {
        int k = 256 + i;
        l2[i / 64][i % 64] = ((active_fsm_[k / 8] >> (k % 8)) & 1) ? 1.0f : 0.0f;
    }
}

void AveryCartridgeEngine::eval_lut_stage(
    const float * wire_probs, const int wire_idx[4][4], const float luts[4][16], float out[4]) {
    for (int lut = 0; lut < 4; ++lut) {
        float sel[4];
        for (int p = 0; p < 4; ++p) sel[p] = wire_probs[wire_idx[lut][p]];
        float sum = 0.0f;
        for (int a = 0; a < 16; ++a) {
            float ap = 1.0f;
            for (int p = 0; p < 4; ++p) ap *= ((a >> p) & 1) ? sel[p] : (1.0f - sel[p]);
            sum += ap * luts[lut][a];
        }
        out[lut] = sum;
    }
}

void AveryCartridgeEngine::eval_lut6_stage(
    const float * wire_probs, const int wire_idx[6], const float * lut64, float * out_val) {
    float sel[6];
    for (int p = 0; p < 6; ++p) sel[p] = wire_probs[wire_idx[p]];
    float sum = 0.0f;
    for (int a = 0; a < 64; ++a) {
        float ap = 1.0f;
        for (int p = 0; p < 6; ++p) ap *= ((a >> p) & 1) ? sel[p] : (1.0f - sel[p]);
        sum += ap * lut64[a];
    }
    *out_val = sum;
}

void AveryCartridgeEngine::eval_fsm_6lut(
    const float flag_probs[8],
    uint32_t cur_state,
    float out_action_probs[4],
    float out_q_next[2],
    float * out_s2_sum) const {
    float l1[4][64], l2[6][64];
    unpack_active_fsm(l1, l2);
    float ext[14];
    for (int i = 0; i < 8; ++i) ext[i] = flag_probs[i];
    ext[8] = static_cast<float>(cur_state & 1);
    ext[9] = static_cast<float>((cur_state >> 1) & 1);

    for (int li = 0; li < 4; ++li) eval_lut6_stage(ext, kW6_1[li], l1[li], &ext[10 + li]);
    float s2[6];
    for (int li = 0; li < 6; ++li) eval_lut6_stage(ext, kW6_2, l2[li], &s2[li]);
    float sum = s2[0] + s2[1] + s2[2] + s2[3];
    if (out_s2_sum) *out_s2_sum = sum;
    float inv = 1.0f / std::max(sum, 1e-6f);
    for (int c = 0; c < 4; ++c) out_action_probs[c] = s2[c] * inv;
    out_q_next[0] = s2[4];
    out_q_next[1] = s2[5];
}

bool AveryCartridgeEngine::load_avp(const std::string & path, std::string * err) {
    std::lock_guard<std::mutex> lock(mu_);
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "failed to open AVP file: " + path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 76) {
        if (err) *err = "AVP file too small";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), sz)) {
        if (err) *err = "failed to read AVP file";
        return false;
    }

    const uint8_t * ptr = buf.data();
    const uint8_t * end = buf.data() + buf.size();
    char magic[4] = {0};
    if (!read_exact(ptr, end, magic, 4)) {
        if (err) *err = "truncated magic";
        return false;
    }
    bool is_v1 = (std::memcmp(magic, "AVP1", 4) == 0);
    bool is_v2 = (std::memcmp(magic, "AVP2", 4) == 0);
    bool is_v3 = (std::memcmp(magic, "AVP3", 4) == 0);
    bool is_v4 = (std::memcmp(magic, "AVP4", 4) == 0);
    if (!is_v1 && !is_v2 && !is_v3 && !is_v4) {
        if (err) *err = "bad AVP magic (expected AVP1, AVP2, AVP3, or AVP4)";
        return false;
    }

    CartridgeHeader h;
    bool hdr_ok =
        read_exact(ptr, end, &h.version, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.d_model, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.d_q, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.n_heads, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.n_flags, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.layer_read, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.layer_write, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.router_hidden, sizeof(uint32_t)) &&
        read_exact(ptr, end, &h.n_bitstreams, sizeof(uint32_t));
    if (hdr_ok && (is_v2 || is_v3 || is_v4)) {
        hdr_ok = read_exact(ptr, end, &h.n_fsms, sizeof(uint32_t));
    }
    hdr_ok = hdr_ok &&
        read_exact(ptr, end, h.abstain_cfg, sizeof(h.abstain_cfg)) &&
        read_exact(ptr, end, h.router_thresh, sizeof(h.router_thresh)) &&
        read_exact(ptr, end, &h.flashalign_alpha, sizeof(float)) &&
        read_exact(ptr, end, &h.circ_mask_dims, sizeof(uint32_t));
    if (!hdr_ok || h.n_flags != 8 || (h.d_q % h.n_heads) != 0) {
        if (err) *err = "unsupported or truncated AVP header";
        return false;
    }

    library_.clear();
    for (uint32_t i = 0; i < h.n_bitstreams; ++i) {
        char name_buf[33] = {0};
        BitstreamEntry e;
        if (!read_exact(ptr, end, name_buf, 32) || !read_exact(ptr, end, e.bytes, 16)) {
            if (err) *err = "truncated 4-LUT bitstream table";
            return false;
        }
        e.name = std::string(name_buf);
        library_.push_back(e);
    }

    fsm_library_.clear();
    for (uint32_t i = 0; i < h.n_fsms; ++i) {
        char name_buf[33] = {0};
        FsmEntry e;
        if (!read_exact(ptr, end, name_buf, 32) || !read_exact(ptr, end, e.bytes, 80)) {
            if (err) *err = "truncated 6-LUT FSM table";
            return false;
        }
        e.name = std::string(name_buf);
        fsm_library_.push_back(e);
    }

    const size_t D = h.d_model, Q = h.d_q, F = h.n_flags, RH = h.router_hidden;
    bool ok =
        read_vec(ptr, end, norm15_w_, D) &&
        read_vec(ptr, end, norm19_w_, D) &&
        read_vec(ptr, end, fuse_alpha_, D) &&
        read_vec(ptr, end, proj_fused_w_, Q * D) && read_vec(ptr, end, proj_fused_b_, Q) &&
        read_vec(ptr, end, proj_15_w_, Q * D) && read_vec(ptr, end, proj_15_b_, Q) &&
        read_vec(ptr, end, proj_19_w_, Q * D) && read_vec(ptr, end, proj_19_b_, Q) &&
        read_vec(ptr, end, q_proj_w_, Q * Q) &&
        read_vec(ptr, end, k_proj_w_, Q * Q) &&
        read_vec(ptr, end, v_proj_w_, Q * Q) &&
        read_vec(ptr, end, flag_queries_, F * Q) &&
        read_vec(ptr, end, u_null_, Q) &&
        read_vec(ptr, end, fused_w_, F * Q) && read_vec(ptr, end, fused_b_, F) &&
        read_exact(ptr, end, &fused_scale_, sizeof(float)) &&
        read_vec(ptr, end, head_15_w_, F * Q) && read_vec(ptr, end, head_15_b_, F) &&
        read_vec(ptr, end, head_19_w_, F * Q) && read_vec(ptr, end, head_19_b_, F) &&
        read_exact(ptr, end, &probe_scale_, sizeof(float)) &&
        read_vec(ptr, end, flag_mlp_w0_, 64 * Q) && read_vec(ptr, end, flag_mlp_b0_, 64) &&
        read_vec(ptr, end, flag_mlp_w1_, 64) && read_vec(ptr, end, flag_mlp_b1_, 1) &&
        read_vec(ptr, end, write_act_w_, D * 4) &&
        read_exact(ptr, end, &write_alpha_, sizeof(float)) &&
        read_vec(ptr, end, r_norm15_w_, D) && read_vec(ptr, end, r_norm19_w_, D) &&
        read_vec(ptr, end, r_fc1_w_, RH * (2 * D)) && read_vec(ptr, end, r_fc1_b_, RH) &&
        read_vec(ptr, end, r_fc2_w_, RH) && read_vec(ptr, end, r_fc2_b_, 1) &&
        read_vec(ptr, end, v_clean_, D) &&
        read_vec(ptr, end, w_latch_, 8 * 8 * 8);

    if (!ok) {
        if (err) *err = "AVP base tensor payload size mismatch";
        return false;
    }

    plato_ready_ = false;
    plato_packets_.clear();
    if (is_v3 || is_v4) {
        bool p_ok =
            read_exact(ptr, end, &h.plato_dim, sizeof(uint32_t)) &&
            read_exact(ptr, end, &h.keep_rank, sizeof(uint32_t)) &&
            read_exact(ptr, end, &h.n_plato_packets, sizeof(uint32_t)) &&
            read_exact(ptr, end, &h.max_edit_rank, sizeof(uint32_t)) &&
            read_exact(ptr, end, &h.lam_keep_default, sizeof(float)) &&
            read_exact(ptr, end, &h.gamma_gram_default, sizeof(float)) &&
            read_exact(ptr, end, &h.max_patch_frob_norm, sizeof(float));
        if (!p_ok || h.plato_dim == 0 || h.keep_rank == 0) {
            if (err) *err = "AVP3 extension header truncated or invalid";
            return false;
        }
        const size_t PD = h.plato_dim, KR = h.keep_rank;
        p_ok =
            read_vec_f16(ptr, end, plato_dec_l10_, D * PD, fp16_to_fp32) &&
            read_vec(ptr, end, plato_mu_l10_, D) &&
            read_vec_f16(ptr, end, plato_dec_l20_, D * PD, fp16_to_fp32) &&
            read_vec(ptr, end, plato_mu_l20_, D) &&
            read_vec_f16(ptr, end, v_keep_[0], KR * D, fp16_to_fp32) &&
            read_vec(ptr, end, eig_keep_[0], KR) &&
            read_vec_f16(ptr, end, v_keep_[1], KR * D, fp16_to_fp32) &&
            read_vec(ptr, end, eig_keep_[1], KR) &&
            read_vec_f16(ptr, end, v_keep_[2], KR * D, fp16_to_fp32) &&
            read_vec(ptr, end, eig_keep_[2], KR);
        for (uint32_t i = 0; p_ok && i < h.n_plato_packets; ++i) {
            char nb[33] = {0};
            PlatoPacketEntry pe;
            p_ok =
                read_exact(ptr, end, nb, 32) &&
                read_exact(ptr, end, &pe.target_layer, sizeof(uint32_t)) &&
                read_exact(ptr, end, &pe.mode, sizeof(uint32_t)) &&
                read_exact(ptr, end, &pe.default_alpha, sizeof(float)) &&
                read_vec(ptr, end, pe.z512, PD);
            pe.name = std::string(nb);
            if (p_ok) plato_packets_.push_back(std::move(pe));
        }
        if (!p_ok) {
            if (err) *err = "AVP3 extension payload truncated";
            return false;
        }
        plato_ready_ = true;
        lam_keep_default_ = h.lam_keep_default;
        gamma_gram_default_ = h.gamma_gram_default;
        max_patch_frob_norm_ = h.max_patch_frob_norm;
    }

    p4_.reset();
    if (is_v4) {
        p4_ = std::make_unique<AveryP4Extension>();
        if (!p4_->load_from_buffer(ptr, end, D, h.circ_mask_dims, err)) {
            p4_.reset();
            return false;
        }
    }

    if (ptr != end) {
        if (err) *err = "AVP trailing bytes mismatch";
        return false;
    }

    hdr_ = h;
    avp_path_ = path;
    avp_digest_ = fnv1a_64_hex(buf);
    flashalign_alpha_ = h.flashalign_alpha;
    if (!library_.empty()) {
        active_bs_name_ = library_[0].name;
        std::memcpy(active_bs_, library_[0].bytes, 16);
    }
    if (!fsm_library_.empty()) {
        active_fsm_name_ = fsm_library_[0].name;
        std::memcpy(active_fsm_, fsm_library_[0].bytes, 80);
    }

    for (int s = 0; s < 3; ++s) {
        patch_slots_[s].rank = 0;
        patch_slots_[s].mem_rows = 0;
        patch_slots_[s].scale = 1.0f;
        patch_slots_[s].frob_norm = 0.0f;
        patch_slots_[s].U.clear();
        patch_slots_[s].V.clear();
        patch_slots_[s].X_mem.clear();
        patch_slots_[s].dH_mem.clear();
        patch_slots_[s].history.clear();
    }

#ifdef AVERY_WITH_CUDA
    cuda_ctx_ = std::make_unique<AveryCudaContext>();
    if (cuda_ctx_->init_weights(
            D, Q, RH,
            norm15_w_.data(), norm19_w_.data(), fuse_alpha_.data(),
            proj_fused_w_.data(), proj_fused_b_.data(),
            proj_15_w_.data(), proj_15_b_.data(),
            proj_19_w_.data(), proj_19_b_.data(),
            write_act_w_.data(), write_alpha_,
            r_norm15_w_.data(), r_norm19_w_.data(),
            r_fc1_w_.data(), r_fc1_b_.data(),
            r_fc2_w_.data(), r_fc2_b_.data(),
            v_clean_.data())) {
        if (plato_ready_) {
            cuda_ctx_->init_patch_slots(hdr_.max_edit_rank, hdr_.circ_mask_dims);
        }
        exec_backend_ = "cuda";
    } else {
        cuda_ctx_.reset();
        exec_backend_ = "cpu";
    }
#else
    exec_backend_ = "cpu";
#endif

    loaded_ = true;
    return true;
}

float AveryCartridgeEngine::eval_router(const float * h15_last, const float * h19_last) const {
    const uint32_t D = hdr_.d_model, RH = hdr_.router_hidden;
    std::vector<float> x(2 * D);
    rms_norm(h15_last, r_norm15_w_.data(), x.data(), D);
    rms_norm(h19_last, r_norm19_w_.data(), x.data() + D, D);
    std::vector<float> h(RH);
    linear_bias(x.data(), r_fc1_w_.data(), r_fc1_b_.data(), h.data(), 2 * D, RH);
    float out = r_fc2_b_[0];
    for (uint32_t i = 0; i < RH; ++i) out += r_fc2_w_[i] * (h[i] > 0.0f ? h[i] : 0.0f);
    return out;
}

void AveryCartridgeEngine::compute_delta_perp(uint32_t action, const float * h19_last, float * out_delta) const {
    const uint32_t D = hdr_.d_model;
    double ss = 0.0;
    for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(h19_last[d]) * static_cast<double>(h19_last[d]);
    float inv_h = 1.0f / std::max(std::sqrt(static_cast<float>(ss)), 1e-6f);
    double dot = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        dot += static_cast<double>(write_act_w_[static_cast<size_t>(d) * 4 + action]) * static_cast<double>(h19_last[d] * inv_h);
    }
    float scale = softplus(write_alpha_);
    for (uint32_t d = 0; d < D; ++d) {
        float raw = write_act_w_[static_cast<size_t>(d) * 4 + action];
        out_delta[d] = (raw - static_cast<float>(dot) * (h19_last[d] * inv_h)) * scale;
    }
}

EvalResult AveryCartridgeEngine::eval_from_projected(
    const float * u_seq, const float * u15_seq, const float * u19_seq,
    size_t seq_len, float router_score, bool is_fsm_mode, uint32_t cur_fsm_state) const {
    EvalResult res;
    res.router_score = router_score;
    res.routed = true;
    const uint32_t Q = hdr_.d_q, H = hdr_.n_heads, dh = Q / H, F = hdr_.n_flags;
    const size_t S = seq_len, S1 = S + 1;

    std::vector<float> u_all(S1 * Q), u15_all(S1 * Q), u19_all(S1 * Q);
    std::memcpy(u_all.data(), u_seq, S * Q * sizeof(float));
    std::memcpy(u15_all.data(), u15_seq, S * Q * sizeof(float));
    std::memcpy(u19_all.data(), u19_seq, S * Q * sizeof(float));
    std::memcpy(u_all.data() + S * Q, u_null_.data(), Q * sizeof(float));
    std::memcpy(u15_all.data() + S * Q, u_null_.data(), Q * sizeof(float));
    std::memcpy(u19_all.data() + S * Q, u_null_.data(), Q * sizeof(float));

    std::vector<float> q_mat(F * Q), k_mat(S1 * Q), v_mat(S1 * Q);
    for (uint32_t f = 0; f < F; ++f) linear_nobias(flag_queries_.data() + f * Q, q_proj_w_.data(), q_mat.data() + f * Q, Q, Q);
    for (size_t t = 0; t < S1; ++t) {
        linear_nobias(u_all.data() + t * Q, k_proj_w_.data(), k_mat.data() + t * Q, Q, Q);
        linear_nobias(u_all.data() + t * Q, v_proj_w_.data(), v_mat.data() + t * Q, Q, Q);
    }

    std::vector<float> ctx(F * Q, 0.0f), attn_mean(F * S1, 0.0f), scores(S1);
    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
    const float inv_H = 1.0f / static_cast<float>(H);
    for (uint32_t h = 0; h < H; ++h) {
        uint32_t off = h * dh;
        for (uint32_t f = 0; f < F; ++f) {
            const float * qh = q_mat.data() + f * Q + off;
            float max_s = -1e30f;
            for (size_t t = 0; t < S1; ++t) {
                const float * kh = k_mat.data() + t * Q + off;
                float acc = 0.0f;
                for (uint32_t d = 0; d < dh; ++d) acc += qh[d] * kh[d];
                scores[t] = acc * inv_sqrt_dh;
                if (scores[t] > max_s) max_s = scores[t];
            }
            float denom = 0.0f;
            for (size_t t = 0; t < S1; ++t) { scores[t] = std::exp(scores[t] - max_s); denom += scores[t]; }
            float inv_d = 1.0f / std::max(denom, 1e-12f);
            float * ch = ctx.data() + f * Q + off;
            for (size_t t = 0; t < S1; ++t) {
                float w = scores[t] * inv_d;
                attn_mean[f * S1 + t] += w * inv_H;
                const float * vh = v_mat.data() + t * Q + off;
                for (uint32_t d = 0; d < dh; ++d) ch[d] += w * vh[d];
            }
        }
    }

    std::vector<float> ctx_n(Q), w_n(Q), ctx15(Q), ctx19(Q), mlp_h(64);
    float min_pres = 1.0f, max_dis = 0.0f;
    float temp_cal = std::max(hdr_.abstain_cfg[0], 0.1f);
    for (uint32_t f = 0; f < F; ++f) {
        float null_m = std::max(0.0f, std::min(1.0f, attn_mean[f * S1 + S]));
        float pres = std::max(1e-6f, std::min(1.0f - 1e-6f, 1.0f - null_m));
        res.presence[f] = pres;
        if (pres < min_pres) min_pres = pres;

        std::fill(ctx15.begin(), ctx15.end(), 0.0f);
        std::fill(ctx19.begin(), ctx19.end(), 0.0f);
        for (size_t t = 0; t < S1; ++t) {
            float w = attn_mean[f * S1 + t];
            const float * a15 = u15_all.data() + t * Q;
            const float * a19 = u19_all.data() + t * Q;
            for (uint32_t d = 0; d < Q; ++d) { ctx15[d] += w * a15[d]; ctx19[d] += w * a19[d]; }
        }
        l2_norm(ctx.data() + f * Q, ctx_n.data(), Q);
        l2_norm(fused_w_.data() + f * Q, w_n.data(), Q);
        float dot_c = 0.0f;
        for (uint32_t d = 0; d < Q; ++d) dot_c += ctx_n[d] * w_n[d];
        float z_cos = fused_scale_ * dot_c + fused_b_[f];
        linear_bias(ctx_n.data(), flag_mlp_w0_.data(), flag_mlp_b0_.data(), mlp_h.data(), Q, 64);
        float z_mlp = flag_mlp_b1_[0];
        for (uint32_t i = 0; i < 64; ++i) z_mlp += flag_mlp_w1_[i] * silu(mlp_h[i]);
        res.flag_probs[f] = sigmoid((z_cos + z_mlp) / temp_cal);

        l2_norm(ctx15.data(), ctx_n.data(), Q);
        l2_norm(head_15_w_.data() + f * Q, w_n.data(), Q);
        float dot15 = 0.0f;
        for (uint32_t d = 0; d < Q; ++d) dot15 += ctx_n[d] * w_n[d];
        float p15 = sigmoid(probe_scale_ * dot15 + head_15_b_[f]);

        l2_norm(ctx19.data(), ctx_n.data(), Q);
        l2_norm(head_19_w_.data() + f * Q, w_n.data(), Q);
        float dot19 = 0.0f;
        for (uint32_t d = 0; d < Q; ++d) dot19 += ctx_n[d] * w_n[d];
        float p19 = sigmoid(probe_scale_ * dot19 + head_19_b_[f]);

        float dis = std::fabs(p15 - p19);
        if (dis > max_dis) max_dis = dis;
    }

    res.min_presence = min_pres;
    res.disagree = max_dis;
    float s2_sum = 0.0f;
    if (is_fsm_mode) {
        eval_fsm_6lut(res.flag_probs, cur_fsm_state, res.action_probs, res.q_next_probs, &s2_sum);
        uint32_t q0n = res.q_next_probs[0] >= 0.5f ? 1U : 0U;
        uint32_t q1n = res.q_next_probs[1] >= 0.5f ? 1U : 0U;
        res.next_fsm_state = q0n | (q1n << 1);
    } else {
        float l1[4][16], l2[4][16], s1[4], mid[12], s2_raw[4];
        unpack_active_luts(l1, l2);
        eval_lut_stage(res.flag_probs, kWires1, l1, s1);
        for (int i = 0; i < 8; ++i) mid[i] = res.flag_probs[i];
        for (int i = 0; i < 4; ++i) mid[8 + i] = s1[i];
        eval_lut_stage(mid, kWires2, l2, s2_raw);
        s2_sum = s2_raw[0] + s2_raw[1] + s2_raw[2] + s2_raw[3];
        float inv = 1.0f / std::max(s2_sum, 1e-6f);
        for (int c = 0; c < 4; ++c) res.action_probs[c] = s2_raw[c] * inv;
        res.next_fsm_state = cur_fsm_state;
    }

    int best = 0;
    float top1 = -1.0f, top2 = -1.0f;
    for (int c = 0; c < 4; ++c) {
        if (res.action_probs[c] > top1) { top2 = top1; top1 = res.action_probs[c]; best = c; }
        else if (res.action_probs[c] > top2) { top2 = res.action_probs[c]; }
    }
    res.pred_action = static_cast<uint32_t>(best);
    res.top1_prob = top1;
    res.margin = top1 - top2;
    res.abstain =
        (s2_sum < 0.25f) ||
        (top1 < hdr_.abstain_cfg[1]) ||
        (res.margin < hdr_.abstain_cfg[2]) ||
        (min_pres < hdr_.abstain_cfg[3]) ||
        (max_dis > hdr_.abstain_cfg[4]);
    return res;
}

EvalResult AveryCartridgeEngine::eval_fpga(
    const float * h15_seq, const float * h19_seq, size_t seq_len, bool check_router) const {
    const uint32_t D = hdr_.d_model, Q = hdr_.d_q;
    float r_score = eval_router(h15_seq + (seq_len - 1) * D, h19_seq + (seq_len - 1) * D);
    if (check_router && r_score <= hdr_.router_thresh[1]) {
        EvalResult bypass;
        bypass.router_score = r_score;
        bypass.routed = false;
        return bypass;
    }
    std::vector<float> gate(D), u_seq(seq_len * Q), u15_seq(seq_len * Q), u19_seq(seq_len * Q);
    for (uint32_t d = 0; d < D; ++d) gate[d] = sigmoid(fuse_alpha_[d]);
    std::vector<float> x15(D), x19(D), uraw(D);
    for (size_t t = 0; t < seq_len; ++t) {
        rms_norm(h15_seq + t * D, norm15_w_.data(), x15.data(), D);
        rms_norm(h19_seq + t * D, norm19_w_.data(), x19.data(), D);
        for (uint32_t d = 0; d < D; ++d) uraw[d] = gate[d] * x15[d] + (1.0f - gate[d]) * x19[d];
        linear_bias(uraw.data(), proj_fused_w_.data(), proj_fused_b_.data(), u_seq.data() + t * Q, D, Q);
        linear_bias(x15.data(), proj_15_w_.data(), proj_15_b_.data(), u15_seq.data() + t * Q, D, Q);
        linear_bias(x19.data(), proj_19_w_.data(), proj_19_b_.data(), u19_seq.data() + t * Q, D, Q);
    }
    EvalResult res = eval_from_projected(u_seq.data(), u15_seq.data(), u19_seq.data(), seq_len, r_score, fsm_mode_, fsm_state_);
    res.delta_perp.resize(D);
    compute_delta_perp(res.pred_action, h19_seq + (seq_len - 1) * D, res.delta_perp.data());
    return res;
}

EvalResult AveryCartridgeEngine::eval_fpga_cuda_test(
    const float * h15_seq, const float * h19_seq, size_t seq_len, bool is_fsm_mode, uint32_t cur_fsm_state) {
#ifdef AVERY_WITH_CUDA
    const uint32_t D = hdr_.d_model, Q = hdr_.d_q;
    float * d15 = nullptr, * d19 = nullptr;
    size_t bytes = seq_len * D * sizeof(float);
    cudaMalloc(&d15, bytes);
    cudaMalloc(&d19, bytes);
    cudaMemcpy(d15, h15_seq, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d19, h19_seq, bytes, cudaMemcpyHostToDevice);

    cuda_ctx_->append_l15_chunk(d15, seq_len, true);
    cuda_ctx_->append_l19_chunk(d19, seq_len, true);
    float r_score = 0.0f;
    cuda_ctx_->eval_router_gpu(&r_score);
    std::vector<float> u(seq_len * Q), u15(seq_len * Q), u19(seq_len * Q);
    cuda_ctx_->project_seq_to_host(u.data(), u15.data(), u19.data(), seq_len);
    EvalResult res = eval_from_projected(u.data(), u15.data(), u19.data(), seq_len, r_score, is_fsm_mode, cur_fsm_state);

    std::vector<float> before_last(h19_seq + (seq_len - 1) * D, h19_seq + seq_len * D);
    cuda_ctx_->inject_last_row_gpu(d19, seq_len, static_cast<int>(res.pred_action), false, 0.0f);
    std::vector<float> after_last(D);
    cudaMemcpy(after_last.data(), d19 + (seq_len - 1) * D, D * sizeof(float), cudaMemcpyDeviceToHost);
    res.delta_perp.resize(D);
    for (uint32_t d = 0; d < D; ++d) res.delta_perp[d] = after_last[d] - before_last[d];

    cudaFree(d15);
    cudaFree(d19);
    return res;
#else
    (void) is_fsm_mode; (void) cur_fsm_state;
    return eval_fpga(h15_seq, h19_seq, seq_len, false);
#endif
}

// ---------- AVP3 Plato's Key & Woodbury Null-Space Self-Edit ----------

bool AveryCartridgeEngine::decode_plato_z(
    uint32_t layer_idx, const float * z512, uint32_t mode, std::vector<float> & out_vec) const {
    if (!plato_ready_ || z512 == nullptr) return false;
    const uint32_t D = hdr_.d_model, PD = hdr_.plato_dim;
    const std::vector<float> * dec = nullptr;
    const std::vector<float> * mu = nullptr;
    if (layer_idx == 6) { dec = &plato_dec_l10_; mu = &plato_mu_l10_; }
    else if (layer_idx == 20) { dec = &plato_dec_l20_; mu = &plato_mu_l20_; }
    else return false;

    out_vec.assign(D, 0.0f);
    for (uint32_t d = 0; d < D; ++d) {
        if (mode == 1 && d < hdr_.circ_mask_dims) {
            out_vec[d] = 0.0f; // strict circuit non-interference mask for Layer 20 persona delta
            continue;
        }
        double acc = (mode == 0) ? static_cast<double>((*mu)[d]) : 0.0;
        const float * row = dec->data() + static_cast<size_t>(d) * PD;
        for (uint32_t k = 0; k < PD; ++k) acc += static_cast<double>(row[k]) * static_cast<double>(z512[k]);
        out_vec[d] = static_cast<float>(acc);
    }
    return true;
}

bool AveryCartridgeEngine::woodbury_apply(
    int slot, const float * x_rows, size_t k_rows, float lam, std::vector<float> & z_out) const {
    if (!plato_ready_ || slot < 0 || slot >= 3 || lam <= 0.0f) return false;
    const uint32_t D = hdr_.d_model, KR = hdr_.keep_rank;
    const auto & Vk = v_keep_[slot];
    const auto & ek = eig_keep_[slot];
    z_out.assign(k_rows * D, 0.0f);
    std::vector<double> coef(KR);
    for (size_t r = 0; r < k_rows; ++r) {
        const float * xr = x_rows + r * D;
        float * zr = z_out.data() + r * D;
        for (uint32_t i = 0; i < KR; ++i) {
            const float * vi = Vk.data() + static_cast<size_t>(i) * D;
            double dt = 0.0;
            for (uint32_t d = 0; d < D; ++d) dt += static_cast<double>(xr[d]) * static_cast<double>(vi[d]);
            double shrink = static_cast<double>(ek[i]) / (static_cast<double>(ek[i]) + static_cast<double>(lam));
            coef[i] = dt * shrink;
        }
        double inv_lam = 1.0 / static_cast<double>(lam);
        for (uint32_t d = 0; d < D; ++d) {
            double proj = 0.0;
            for (uint32_t i = 0; i < KR; ++i) proj += coef[i] * static_cast<double>(Vk[static_cast<size_t>(i) * D + d]);
            zr[d] = static_cast<float>((static_cast<double>(xr[d]) - proj) * inv_lam);
        }
    }
    return true;
}

bool AveryCartridgeEngine::sync_slot_to_cuda(int slot) {
#ifdef AVERY_WITH_CUDA
    if (cuda_ctx_ && cuda_ctx_->is_ready() && plato_ready_) {
        const auto & s = patch_slots_[slot];
        return cuda_ctx_->upload_patch_slot(slot, s.rank, s.U.data(), s.V.data(), s.scale);
    }
#else
    (void) slot;
#endif
    return true;
}

bool AveryCartridgeEngine::compile_rank_k_edit(
    int slot,
    const float * x_rows,
    const float * teacher_h,
    const float * student_h,
    size_t k_rows,
    float lam_keep,
    float gamma_gram,
    const std::string & label,
    std::string * status_out) {
    auto t0 = std::chrono::steady_clock::now();
    if (!plato_ready_ || slot < 0 || slot >= 3 || k_rows == 0 || k_rows > 16) {
        if (status_out) *status_out = "invalid_args";
        last_edit_status_ = "invalid_args";
        return false;
    }
    if (is_fsm_blocking_edits()) {
        n_edits_blocked_by_fsm_++;
        last_edit_status_ = "blocked_by_fsm";
        if (status_out) *status_out = last_edit_status_;
        return false;
    }
    auto & ps = patch_slots_[slot];
    if (ps.mem_rows + static_cast<uint32_t>(k_rows) > hdr_.max_edit_rank) {
        n_edits_rejected_norm_++;
        last_edit_status_ = "rejected_rank_cap";
        if (status_out) *status_out = last_edit_status_;
        return false;
    }

    const uint32_t D = hdr_.d_model;
    const size_t R_tot = static_cast<size_t>(ps.mem_rows) + k_rows;
    std::vector<float> X_all = ps.X_mem;
    std::vector<float> dH_all = ps.dH_mem;
    X_all.resize(R_tot * D);
    dH_all.resize(R_tot * D);
    std::memcpy(X_all.data() + static_cast<size_t>(ps.mem_rows) * D, x_rows, k_rows * D * sizeof(float));
    for (size_t i = 0; i < k_rows; ++i) {
        float * dr = dH_all.data() + (static_cast<size_t>(ps.mem_rows) + i) * D;
        for (uint32_t d = 0; d < D; ++d) {
            dr[d] = (d < hdr_.circ_mask_dims) ? 0.0f : (teacher_h[i * D + d] - student_h[i * D + d]);
        }
    }

    // Joint Woodbury Dual-Ridge solve across ALL stacked facts in slot (exact continual memory, zero clobber!)
    std::vector<float> Z;
    if (!woodbury_apply(slot, X_all.data(), R_tot, lam_keep, Z)) {
        last_edit_status_ = "woodbury_failed";
        if (status_out) *status_out = last_edit_status_;
        return false;
    }

    std::vector<double> G(R_tot * R_tot, 0.0);
    std::vector<double> B(R_tot * D, 0.0);
    for (size_t i = 0; i < R_tot; ++i) {
        for (size_t j = 0; j < R_tot; ++j) {
            double acc = (i == j) ? static_cast<double>(gamma_gram) : 0.0;
            const float * xi = X_all.data() + i * D;
            const float * zj = Z.data() + j * D;
            for (uint32_t d = 0; d < D; ++d) acc += static_cast<double>(xi[d]) * static_cast<double>(zj[d]);
            G[i * R_tot + j] = acc;
        }
        for (uint32_t d = 0; d < D; ++d) B[i * D + d] = static_cast<double>(Z[i * D + d]);
    }
    if (!solve_linear_system_double(R_tot, G, B, D)) {
        last_edit_status_ = "singular_gram";
        if (status_out) *status_out = last_edit_status_;
        return false;
    }

    std::vector<float> U_cand = dH_all;
    std::vector<float> V_cand(R_tot * D);
    for (size_t i = 0; i < R_tot; ++i) {
        float * vrow = V_cand.data() + i * D;
        for (uint32_t d = 0; d < D; ++d) vrow[d] = static_cast<float>(B[i * D + d]);
    }

    uint32_t new_rank = static_cast<uint32_t>(R_tot);
    float frob = compute_patch_frob_norm(new_rank, D, U_cand, V_cand);
    if (frob > max_patch_frob_norm_) {
        n_edits_rejected_norm_++;
        last_edit_status_ = "rejected_norm_cap";
        if (status_out) *status_out = last_edit_status_;
        return false;
    }

    // Commit snapshot + update GPU slot
    ps.history.push_back(PatchSnapshot{ps.rank, ps.U, ps.V, ps.X_mem, ps.dH_mem, ps.mem_rows, label});
    ps.rank = new_rank;
    ps.mem_rows = new_rank;
    ps.U = std::move(U_cand);
    ps.V = std::move(V_cand);
    ps.X_mem = std::move(X_all);
    ps.dH_mem = std::move(dH_all);
    ps.frob_norm = frob;
    sync_slot_to_cuda(slot);
    n_edits_committed_++;
    last_compile_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    last_edit_status_ = "committed";
    if (status_out) *status_out = last_edit_status_;
    return true;
}

bool AveryCartridgeEngine::apply_patch_cpu_test(int slot, const float * x_row, float * h_row) const {
    if (slot < 0 || slot >= 3) return false;
    const auto & ps = patch_slots_[slot];
    if (ps.rank == 0) return true;
    const uint32_t D = hdr_.d_model;
    std::vector<float> coeffs(ps.rank, 0.0f);
    for (uint32_t r = 0; r < ps.rank; ++r) {
        double acc = 0.0;
        const float * vr = ps.V.data() + static_cast<size_t>(r) * D;
        for (uint32_t d = 0; d < D; ++d) acc += static_cast<double>(x_row[d]) * static_cast<double>(vr[d]);
        coeffs[r] = static_cast<float>(acc) * ps.scale;
    }
    for (uint32_t d = hdr_.circ_mask_dims; d < D; ++d) {
        float delta = 0.0f;
        for (uint32_t r = 0; r < ps.rank; ++r) delta += coeffs[r] * ps.U[static_cast<size_t>(r) * D + d];
        h_row[d] += delta;
    }
    return true;
}

bool AveryCartridgeEngine::apply_patch_gpu_test(int slot, const float * x_row, float * h_row) {
#ifdef AVERY_WITH_CUDA
    if (!cuda_ctx_ || !cuda_ctx_->is_ready()) return apply_patch_cpu_test(slot, x_row, h_row);
    const uint32_t D = hdr_.d_model;
    float * dx = nullptr, * dh = nullptr;
    cudaMalloc(&dx, D * sizeof(float));
    cudaMalloc(&dh, D * sizeof(float));
    cudaMemcpy(dx, x_row, D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dh, h_row, D * sizeof(float), cudaMemcpyHostToDevice);
    cuda_ctx_->capture_slot_x_gpu(slot, dx, 1);
    cuda_ctx_->apply_lowrank_patch_gpu(slot, dh, 1);
    cudaMemcpy(h_row, dh, D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dh);
    return true;
#else
    return apply_patch_cpu_test(slot, x_row, h_row);
#endif
}

void AveryCartridgeEngine::capture_reset(uint32_t layer_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    cap_role_.clear();
    cap_slot_ = slot;
    cap_pending_ready_ = false;
    teacher_h_buf_.clear();
    student_x_buf_.clear();
    student_h_buf_.clear();
    teacher_k_rows_ = 0;
    student_k_rows_ = 0;
    teacher_slot_ = slot;
    last_edit_status_ = "capture_reset";
}

bool AveryCartridgeEngine::arm_capture(
    const std::string & role, uint32_t layer_idx, uint32_t n_steps, const std::string & label,
    float lam_override, float gam_override) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    if (!plato_ready_ || slot < 0) return false;
    if (role != "teacher_append" && role != "student_append" && role != "plato_key") return false;
    cap_role_ = role;
    cap_slot_ = slot;
    cap_pending_ready_ = false;
    cap_n_steps_ = std::max(1U, n_steps);
    cap_label_ = label;
    cap_lam_ = (lam_override > 0.0f) ? lam_override : lam_keep_default_;
    cap_gam_ = (gam_override > 0.0f) ? gam_override : gamma_gram_default_;
    return true;
}

bool AveryCartridgeEngine::flush_capture() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!cap_pending_ready_ || cap_role_.empty() || cap_slot_ < 0) {
        last_edit_status_ = "flush_empty";
        return false;
    }
    const uint32_t D = hdr_.d_model;
    if (cap_role_ == "teacher_append") {
        teacher_h_buf_.insert(teacher_h_buf_.end(), cap_pending_h_.begin(), cap_pending_h_.end());
        teacher_k_rows_++;
        teacher_slot_ = cap_slot_;
        last_edit_status_ = "teacher_appended";
    } else if (cap_role_ == "student_append") {
        if (cap_pending_x_.size() != D) { last_edit_status_ = "flush_missing_x"; return false; }
        student_h_buf_.insert(student_h_buf_.end(), cap_pending_h_.begin(), cap_pending_h_.end());
        student_x_buf_.insert(student_x_buf_.end(), cap_pending_x_.begin(), cap_pending_x_.end());
        student_k_rows_++;
        last_edit_status_ = "student_appended";
    } else if (cap_role_ == "plato_key") {
        if (cap_pending_x_.size() != D) { last_edit_status_ = "flush_missing_x"; return false; }
        plato_key_x_buf_[cap_slot_] = cap_pending_x_;
        plato_key_ready_[cap_slot_] = true;
        last_edit_status_ = "plato_key_captured";
    }
    cap_pending_ready_ = false;
    cap_role_.clear();
    return true;
}

bool AveryCartridgeEngine::commit_capture(
    uint32_t layer_idx, const std::string & label, float lam_override, float gam_override) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    if (!plato_ready_ || slot < 0) {
        last_edit_status_ = "invalid_slot";
        return false;
    }
    if (teacher_k_rows_ == 0 || teacher_k_rows_ != student_k_rows_ || teacher_slot_ != slot) {
        last_edit_status_ = "capture_mismatch";
        return false;
    }
    float lam = (lam_override > 0.0f) ? lam_override : lam_keep_default_;
    float gam = (gam_override > 0.0f) ? gam_override : gamma_gram_default_;
    bool ok = compile_rank_k_edit(
        slot, student_x_buf_.data(), teacher_h_buf_.data(), student_h_buf_.data(),
        teacher_k_rows_, lam, gam, label);
    return ok;
}

bool AveryCartridgeEngine::steer_plato_by_name(const std::string & name, float alpha_override, int tok_offset) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!plato_ready_) return false;
    for (const auto & p : plato_packets_) {
        if (p.name == name) {
            float alpha = (alpha_override >= 0.0f) ? alpha_override : p.default_alpha;
            int slot = layer_to_slot(p.target_layer);
            if (slot < 0) return false;
            std::vector<float> vec;
            if (!decode_plato_z(p.target_layer, p.z512.data(), p.mode, vec)) return false;
            plato_steer_active_ = true;
            plato_steer_slot_ = slot;
            plato_steer_layer_ = p.target_layer;
            plato_steer_mode_ = p.mode;
            plato_steer_alpha_ = alpha;
            plato_steer_tok_offset_ = tok_offset;
            plato_steer_name_ = p.name;
            plato_steer_vec_ = std::move(vec);
#ifdef AVERY_WITH_CUDA
            if (cuda_ctx_ && cuda_ctx_->is_ready()) cuda_ctx_->upload_plato_vec(slot, plato_steer_vec_.data());
#endif
            return true;
        }
    }
    return false;
}

bool AveryCartridgeEngine::steer_plato_raw(
    uint32_t layer_idx, uint32_t mode, const std::vector<float> & z512, float alpha, const std::string & label, int tok_offset) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    if (!plato_ready_ || slot < 0 || z512.size() != hdr_.plato_dim) return false;
    std::vector<float> vec;
    if (!decode_plato_z(layer_idx, z512.data(), mode, vec)) return false;
    plato_steer_active_ = true;
    plato_steer_slot_ = slot;
    plato_steer_layer_ = layer_idx;
    plato_steer_mode_ = mode;
    plato_steer_alpha_ = alpha;
    plato_steer_tok_offset_ = tok_offset;
    plato_steer_name_ = label;
    plato_steer_vec_ = std::move(vec);
#ifdef AVERY_WITH_CUDA
    if (cuda_ctx_ && cuda_ctx_->is_ready()) cuda_ctx_->upload_plato_vec(slot, plato_steer_vec_.data());
#endif
    return true;
}

void AveryCartridgeEngine::disarm_plato_steer() {
    std::lock_guard<std::mutex> lock(mu_);
    plato_steer_active_ = false;
    plato_steer_slot_ = -1;
    plato_steer_name_.clear();
}

bool AveryCartridgeEngine::compile_plato_to_weight_by_name(
    const std::string & name, float alpha_override, uint32_t layer_override) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!plato_ready_) return false;
    if (is_fsm_blocking_edits()) {
        n_edits_blocked_by_fsm_++;
        last_edit_status_ = "blocked_by_fsm";
        return false;
    }
    for (const auto & p : plato_packets_) {
        if (p.name == name) {
            uint32_t t_layer = (layer_override != 0) ? layer_override : p.target_layer;
            int slot = layer_to_slot(t_layer);
            if (slot < 0) return false;
            float alpha = (alpha_override >= 0.0f) ? alpha_override : p.default_alpha;
            std::vector<float> u_vec;
            if (!decode_plato_z(t_layer, p.z512.data(), 1, u_vec)) return false;
            // Rank-1 uniform-trigger persona weight patch: v = (1/sqrt(D)) * sign-balanced trigger across norm1
            const uint32_t D = hdr_.d_model;
            auto & ps = patch_slots_[slot];
            if (ps.rank + 1 > hdr_.max_edit_rank) {
                n_edits_rejected_norm_++;
                last_edit_status_ = "rejected_rank_cap";
                return false;
            }
            std::vector<float> U_cand = ps.U;
            std::vector<float> V_cand = ps.V;
            U_cand.resize((ps.rank + 1) * D);
            V_cand.resize((ps.rank + 1) * D);
            float * urow = U_cand.data() + static_cast<size_t>(ps.rank) * D;
            float * vrow = V_cand.data() + static_cast<size_t>(ps.rank) * D;
            if (plato_key_ready_[slot] && plato_key_x_buf_[slot].size() == D) {
                const float * xk = plato_key_x_buf_[slot].data();
                double xx = 1e-4;
                for (uint32_t d = 0; d < D; ++d) xx += static_cast<double>(xk[d]) * static_cast<double>(xk[d]);
                float inv_xx = 1.0f / static_cast<float>(xx);
                for (uint32_t d = 0; d < D; ++d) {
                    urow[d] = (d < hdr_.circ_mask_dims) ? 0.0f : (alpha * u_vec[d]);
                    vrow[d] = xk[d] * inv_xx;
                }
            } else {
                double norm_u2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) norm_u2 += static_cast<double>(u_vec[d]) * static_cast<double>(u_vec[d]);
                float inv_un = 1.0f / std::max(static_cast<float>(std::sqrt(norm_u2)), 1e-6f);
                for (uint32_t d = 0; d < D; ++d) {
                    urow[d] = (d < hdr_.circ_mask_dims) ? 0.0f : (alpha * u_vec[d]);
                    vrow[d] = u_vec[d] * inv_un;
                }
            }
            uint32_t nr = ps.rank + 1;
            float frob = compute_patch_frob_norm(nr, D, U_cand, V_cand);
            if (frob > max_patch_frob_norm_) {
                n_edits_rejected_norm_++;
                last_edit_status_ = "rejected_norm_cap";
                return false;
            }
            ps.history.push_back(PatchSnapshot{ps.rank, ps.U, ps.V, ps.X_mem, ps.dH_mem, ps.mem_rows, name});
            ps.rank = nr;
            ps.U = std::move(U_cand);
            ps.V = std::move(V_cand);
            ps.frob_norm = frob;
            sync_slot_to_cuda(slot);
            n_edits_committed_++;
            last_edit_status_ = "committed_plato_weight";
            return true;
        }
    }
    return false;
}

bool AveryCartridgeEngine::compile_plato_to_weight_raw(
    uint32_t layer_idx, const std::vector<float> & z512, float alpha, const std::string & label) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    if (!plato_ready_ || slot < 0 || z512.size() != hdr_.plato_dim) return false;
    if (is_fsm_blocking_edits()) {
        n_edits_blocked_by_fsm_++;
        last_edit_status_ = "blocked_by_fsm";
        return false;
    }
    std::vector<float> u_vec;
    if (!decode_plato_z(layer_idx, z512.data(), 1, u_vec)) return false;
    const uint32_t D = hdr_.d_model;
    auto & ps = patch_slots_[slot];
    if (ps.rank + 1 > hdr_.max_edit_rank) {
        n_edits_rejected_norm_++;
        last_edit_status_ = "rejected_rank_cap";
        return false;
    }
    std::vector<float> U_cand = ps.U;
    std::vector<float> V_cand = ps.V;
    U_cand.resize((ps.rank + 1) * D);
    V_cand.resize((ps.rank + 1) * D);
    float * urow = U_cand.data() + static_cast<size_t>(ps.rank) * D;
    float * vrow = V_cand.data() + static_cast<size_t>(ps.rank) * D;
    double norm_u2 = 0.0;
    for (uint32_t d = 0; d < D; ++d) norm_u2 += static_cast<double>(u_vec[d]) * static_cast<double>(u_vec[d]);
    float inv_un = 1.0f / std::max(static_cast<float>(std::sqrt(norm_u2)), 1e-6f);
    for (uint32_t d = 0; d < D; ++d) {
        urow[d] = (d < hdr_.circ_mask_dims) ? 0.0f : (alpha * u_vec[d]);
        vrow[d] = u_vec[d] * inv_un;
    }
    uint32_t nr = ps.rank + 1;
    float frob = compute_patch_frob_norm(nr, D, U_cand, V_cand);
    if (frob > max_patch_frob_norm_) {
        n_edits_rejected_norm_++;
        last_edit_status_ = "rejected_norm_cap";
        return false;
    }
    ps.history.push_back(PatchSnapshot{ps.rank, ps.U, ps.V, ps.X_mem, ps.dH_mem, ps.mem_rows, label});
    ps.rank = nr;
    ps.U = std::move(U_cand);
    ps.V = std::move(V_cand);
    ps.frob_norm = frob;
    sync_slot_to_cuda(slot);
    n_edits_committed_++;
    last_edit_status_ = "committed_plato_weight";
    return true;
}

bool AveryCartridgeEngine::rollback_weight_patch(uint32_t layer_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    if (slot < 0) return false;
    auto & ps = patch_slots_[slot];
    if (ps.history.empty()) return false;
    PatchSnapshot snap = std::move(ps.history.back());
    ps.history.pop_back();
    ps.rank = snap.rank;
    ps.U = std::move(snap.U);
    ps.V = std::move(snap.V);
    ps.X_mem = std::move(snap.X_mem);
    ps.dH_mem = std::move(snap.dH_mem);
    ps.mem_rows = snap.mem_rows;
    ps.frob_norm = compute_patch_frob_norm(ps.rank, hdr_.d_model, ps.U, ps.V);
    sync_slot_to_cuda(slot);
    n_rollbacks_++;
    last_edit_status_ = "rolled_back";
    return true;
}

bool AveryCartridgeEngine::clear_weight_patch(uint32_t layer_idx) {
    std::lock_guard<std::mutex> lock(mu_);
    auto clear_one = [&](int s) {
        patch_slots_[s].rank = 0;
        patch_slots_[s].mem_rows = 0;
        patch_slots_[s].frob_norm = 0.0f;
        patch_slots_[s].U.clear();
        patch_slots_[s].V.clear();
        patch_slots_[s].X_mem.clear();
        patch_slots_[s].dH_mem.clear();
        patch_slots_[s].history.clear();
        sync_slot_to_cuda(s);
    };
    if (layer_idx == 0) {
        for (int s = 0; s < 3; ++s) clear_one(s);
        n_rollbacks_++;
        last_edit_status_ = "cleared_all";
        return true;
    }
    int slot = layer_to_slot(layer_idx);
    if (slot < 0) return false;
    clear_one(slot);
    n_rollbacks_++;
    last_edit_status_ = "cleared";
    return true;
}

void AveryCartridgeEngine::set_patch_guard(bool fsm_guard_enabled, float max_frob_norm) {
    std::lock_guard<std::mutex> lock(mu_);
    fsm_guard_enabled_ = fsm_guard_enabled;
    if (max_frob_norm > 0.0f) max_patch_frob_norm_ = max_frob_norm;
}

void AveryCartridgeEngine::set_patch_scale(uint32_t layer_idx, float scale) {
    std::lock_guard<std::mutex> lock(mu_);
    int slot = layer_to_slot(layer_idx);
    if (slot < 0) return;
    patch_slots_[slot].scale = scale;
    sync_slot_to_cuda(slot);
}

// ---------- AVP1/AVP2 Runtime Controls ----------

void AveryCartridgeEngine::step_latch(int symbol) {
    if (symbol < 0 || symbol >= 8 || w_latch_.size() < 512) return;
    int prev = 0;
    for (int i = 1; i < 8; ++i) if (latch_state_[i] > latch_state_[prev]) prev = i;
    float beta = (symbol == 7) ? 0.0f : 1.0f;
    float nxt[8] = {0};
    for (int j = 0; j < 8; ++j) {
        float tr = 0.0f;
        for (int i = 0; i < 8; ++i) tr += latch_state_[i] * w_latch_[symbol * 64 + i * 8 + j];
        nxt[j] = (1.0f - beta) * latch_state_[j] + beta * tr;
    }
    std::memcpy(latch_state_, nxt, sizeof(latch_state_));
    int cur = 0;
    for (int i = 1; i < 8; ++i) if (latch_state_[i] > latch_state_[cur]) cur = i;
    if (cur != prev && symbol == 7) latch_reversals_++;
}

void AveryCartridgeEngine::reset_latch() {
    std::memset(latch_state_, 0, sizeof(latch_state_));
    latch_state_[0] = 1.0f;
    latch_reversals_ = 0;
}

bool AveryCartridgeEngine::swap_bitstream_by_name(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto & e : library_) {
        if (e.name == name) {
            active_bs_name_ = e.name;
            std::memcpy(active_bs_, e.bytes, 16);
            fsm_mode_ = false;
            n_bs_swaps_++;
            return true;
        }
    }
    return false;
}

bool AveryCartridgeEngine::swap_bitstream_hex(const std::string & hex32, const std::string & label) {
    if (hex32.size() != 32) return false;
    uint8_t parsed[16];
    for (int i = 0; i < 16; ++i) {
        unsigned int v = 0;
        if (std::sscanf(hex32.c_str() + 2 * i, "%02x", &v) != 1) return false;
        parsed[i] = static_cast<uint8_t>(v);
    }
    std::lock_guard<std::mutex> lock(mu_);
    std::memcpy(active_bs_, parsed, 16);
    active_bs_name_ = label;
    fsm_mode_ = false;
    n_bs_swaps_++;
    return true;
}

bool AveryCartridgeEngine::swap_fsm_by_name(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto & e : fsm_library_) {
        if (e.name == name) {
            active_fsm_name_ = e.name;
            std::memcpy(active_fsm_, e.bytes, 80);
            fsm_mode_ = true;
            fsm_state_ = 0;
            fsm_clear_streak_ = 0;
            fsm_lock_action_ = 0;
            n_fsm_swaps_++;
            return true;
        }
    }
    return false;
}

bool AveryCartridgeEngine::swap_fsm_hex(const std::string & hex160, const std::string & label) {
    if (hex160.size() != 160) return false;
    uint8_t parsed[80];
    for (int i = 0; i < 80; ++i) {
        unsigned int v = 0;
        if (std::sscanf(hex160.c_str() + 2 * i, "%02x", &v) != 1) return false;
        parsed[i] = static_cast<uint8_t>(v);
    }
    std::lock_guard<std::mutex> lock(mu_);
    std::memcpy(active_fsm_, parsed, 80);
    active_fsm_name_ = label;
    fsm_mode_ = true;
    fsm_state_ = 0;
    fsm_clear_streak_ = 0;
    fsm_lock_action_ = 0;
    n_fsm_swaps_++;
    return true;
}

bool AveryCartridgeEngine::set_chip_mode(const std::string & mode) {
    std::lock_guard<std::mutex> lock(mu_);
    if (mode == "4lut") { fsm_mode_ = false; return true; }
    if (mode == "6lut_fsm") {
        if (fsm_library_.empty() && active_fsm_name_.empty()) return false;
        fsm_mode_ = true;
        return true;
    }
    return false;
}

void AveryCartridgeEngine::set_fsm_state(uint32_t state_0_3) {
    std::lock_guard<std::mutex> lock(mu_);
    fsm_state_ = state_0_3 & 3U;
    fsm_clear_streak_ = 0;
    fsm_lock_action_ = (fsm_state_ == 1U) ? 2U : (fsm_state_ == 2U ? 0U : (fsm_state_ == 3U ? 1U : 0U));
}

void AveryCartridgeEngine::set_fsm_release_ticks(uint32_t ticks) {
    std::lock_guard<std::mutex> lock(mu_);
    fsm_release_ticks_ = std::max(1U, ticks);
    fsm_clear_streak_ = 0;
}

void AveryCartridgeEngine::reset_fsm_state() {
    std::lock_guard<std::mutex> lock(mu_);
    fsm_state_ = 0;
    fsm_clear_streak_ = 0;
    fsm_lock_action_ = 0;
    n_fsm_ticks_ = 0;
    n_fsm_transitions_ = 0;
}

void AveryCartridgeEngine::set_flashalign(bool armed, float alpha, int latch_step) {
    std::lock_guard<std::mutex> lock(mu_);
    flashalign_armed_ = armed;
    if (alpha >= 0.0f) flashalign_alpha_ = alpha;
    if (latch_step >= 0 && latch_step < 8) step_latch(latch_step);
}

void AveryCartridgeEngine::set_config(bool enabled, bool use_router, bool use_abstain) {
    std::lock_guard<std::mutex> lock(mu_);
    enabled_ = enabled;
    use_router_ = use_router;
    use_abstain_ = use_abstain;
}

std::string AveryCartridgeEngine::status_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream hex4, hex6;
    for (int i = 0; i < 16; ++i) hex4 << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(active_bs_[i]);
    for (int i = 0; i < 80; ++i) hex6 << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(active_fsm_[i]);
    int latch_idx = 0;
    for (int i = 1; i < 8; ++i) if (latch_state_[i] > latch_state_[latch_idx]) latch_idx = i;
    double mean_us = n_prefill_seen_ > 0 ? (total_hook_us_ / static_cast<double>(n_prefill_seen_)) : 0.0;

    std::ostringstream oss;
    oss << "{"
        << "\"loaded\":" << (loaded_ ? "true" : "false") << ","
        << "\"version\":" << hdr_.version << ","
        << "\"exec_backend\":\"" << exec_backend_ << "\","
        << "\"avp_digest\":\"" << avp_digest_ << "\","
        << "\"enabled\":" << (enabled_ ? "true" : "false") << ","
        << "\"use_router\":" << (use_router_ ? "true" : "false") << ","
        << "\"use_abstain\":" << (use_abstain_ ? "true" : "false") << ","
        << "\"chip_mode\":\"" << (fsm_mode_ ? "6lut_fsm" : "4lut") << "\","
        << "\"active_bitstream\":\"" << active_bs_name_ << "\","
        << "\"active_bitstream_hex\":\"" << hex4.str() << "\","
        << "\"active_fsm\":\"" << active_fsm_name_ << "\","
        << "\"active_fsm_hex\":\"" << hex6.str() << "\","
        << "\"fsm_state\":" << fsm_state_ << ","
        << "\"fsm_release_ticks\":" << fsm_release_ticks_ << ","
        << "\"fsm_clear_streak\":" << fsm_clear_streak_ << ","
        << "\"fsm_ticks\":" << n_fsm_ticks_ << ","
        << "\"fsm_transitions\":" << n_fsm_transitions_ << ","
        << "\"n_fsm_swaps\":" << n_fsm_swaps_ << ","
        << "\"flashalign_armed\":" << (flashalign_armed_ ? "true" : "false") << ","
        << "\"flashalign_alpha\":" << flashalign_alpha_ << ","
        << "\"circ_mask_dims\":" << hdr_.circ_mask_dims << ","
        << "\"latch_state_idx\":" << latch_idx << ","
        << "\"latch_reversals\":" << latch_reversals_ << ","
        << "\"n_prefill_seen\":" << n_prefill_seen_ << ","
        << "\"n_routed_fpga\":" << n_routed_fpga_ << ","
        << "\"n_bypassed_chat\":" << n_bypassed_chat_ << ","
        << "\"n_abstained\":" << n_abstained_ << ","
        << "\"n_injected\":" << n_injected_ << ","
        << "\"n_bs_swaps\":" << n_bs_swaps_ << ","
        << "\"n_fa_injects\":" << n_fa_injects_ << ","
        << "\"last_hook_us\":" << last_hook_us_ << ","
        << "\"mean_hook_us\":" << mean_us << ","
        << "\"last_action\":\"" << kActions[last_action_ < 4 ? last_action_ : 0] << "\","
        << "\"last_abstain\":" << (last_abstain_ ? "true" : "false") << ","
        << "\"last_routed\":" << (last_routed_ ? "true" : "false") << ","
        << "\"last_router_score\":" << last_router_score_ << ","
        << "\"last_min_presence\":" << last_min_pres_ << ","
        << "\"last_disagree\":" << last_disagree_ << ","
        << "\"plato_ready\":" << (plato_ready_ ? "true" : "false") << ","
        << "\"plato_dim\":" << hdr_.plato_dim << ","
        << "\"keep_rank\":" << hdr_.keep_rank << ","
        << "\"n_plato_packets\":" << plato_packets_.size() << ","
        << "\"fsm_guard_enabled\":" << (fsm_guard_enabled_ ? "true" : "false") << ","
        << "\"max_patch_frob_norm\":" << max_patch_frob_norm_ << ","
        << "\"patch_rank_l6\":" << patch_slots_[0].rank << ","
        << "\"patch_rank_l20\":" << patch_slots_[1].rank << ","
        << "\"patch_rank_l31\":" << patch_slots_[2].rank << ","
        << "\"patch_frob_l6\":" << patch_slots_[0].frob_norm << ","
        << "\"patch_frob_l20\":" << patch_slots_[1].frob_norm << ","
        << "\"patch_frob_l31\":" << patch_slots_[2].frob_norm << ","
        << "\"n_edits_committed\":" << n_edits_committed_ << ","
        << "\"n_edits_blocked_by_fsm\":" << n_edits_blocked_by_fsm_ << ","
        << "\"n_edits_rejected_norm\":" << n_edits_rejected_norm_ << ","
        << "\"n_rollbacks\":" << n_rollbacks_ << ","
        << "\"n_patch_suppressed\":" << n_patch_suppressed_ << ","
        << "\"last_compile_us\":" << last_compile_us_ << ","
        << "\"last_edit_status\":\"" << last_edit_status_ << "\","
        << "\"plato_steer_active\":" << (plato_steer_active_ ? "true" : "false") << ","
        << "\"plato_steer_name\":\"" << plato_steer_name_ << "\","
        << "\"plato_steer_layer\":" << plato_steer_layer_ << ","
        << "\"cap_role\":\"" << cap_role_ << "\","
        << "\"teacher_k_rows\":" << teacher_k_rows_ << ","
        << "\"student_k_rows\":" << student_k_rows_;
    if (p4_ && p4_->is_ready()) {
        oss << "," << p4_->status_fields_json();
    }
    oss << "}";
    return oss.str();
}

#ifdef AVERY_WITH_GGML
static bool tensor_is_layer(const ggml_tensor * t, const char * target) {
    return t != nullptr && t->name[0] != '\0' && std::strcmp(t->name, target) == 0;
}

static int parse_slot_tensor(const ggml_tensor * t, bool is_norm) {
    if (is_norm) {
        if (tensor_is_layer(t, "attn_post_norm-6")) return 0;
        if (tensor_is_layer(t, "attn_post_norm-20")) return 1;
        if (tensor_is_layer(t, "attn_post_norm-31")) return 2;
    } else {
        // build_cvec is a no-op when no control vector is loaded, so qwen35.cpp immediately renames post_ffn-L -> l_out-L!
        if (tensor_is_layer(t, "l_out-6")  || tensor_is_layer(t, "post_ffn-6"))  return 0;
        if (tensor_is_layer(t, "l_out-20") || tensor_is_layer(t, "post_ffn-20")) return 1;
        if (tensor_is_layer(t, "l_out-31") || tensor_is_layer(t, "post_ffn-31")) return 2;
    }
    return -1;
}

bool AveryCartridgeEngine::needs_tensor(const ggml_tensor * t) const {
    if (!loaded_) return false;
    if (p4_ && p4_->is_ready() && t != nullptr && t->name[0] != '\0' && p4_->needs_tensor_name(t->name)) {
        return true;
    }
    if (plato_ready_) {
        int s_norm = parse_slot_tensor(t, true);
        if (s_norm >= 0) {
            return patch_slots_[s_norm].rank > 0 ||
                   (cap_slot_ == s_norm && (cap_role_ == "student_append" || cap_role_ == "plato_key"));
        }
        int s_ffn = parse_slot_tensor(t, false);
        if (s_ffn >= 0) {
            return patch_slots_[s_ffn].rank > 0 ||
                   (plato_steer_active_ && plato_steer_slot_ == s_ffn) ||
                   (!cap_role_.empty() && cap_slot_ == s_ffn);
        }
    }
    if (!enabled_ && !flashalign_armed_) return false;
    if (tensor_is_layer(t, "l_out-19")) return true;
    if (enabled_ && tensor_is_layer(t, "l_out-15")) return true;
    return false;
}

static bool read_tensor_f32(const ggml_tensor * t, std::vector<float> & out, size_t n_elem) {
    out.resize(n_elem);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n_elem * sizeof(float));
        return true;
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n_elem);
        ggml_backend_tensor_get(t, tmp.data(), 0, n_elem * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), out.data(), static_cast<int64_t>(n_elem));
        return true;
    }
    return false;
}

static bool write_last_row(ggml_tensor * t, const float * row_f32, size_t n_tokens, uint32_t d_model) {
    size_t offset_elem = (n_tokens - 1) * d_model;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, row_f32, offset_elem * sizeof(float), d_model * sizeof(float));
        return true;
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(d_model);
        ggml_fp32_to_fp16_row(row_f32, tmp.data(), static_cast<int64_t>(d_model));
        ggml_backend_tensor_set(t, tmp.data(), offset_elem * sizeof(ggml_fp16_t), d_model * sizeof(ggml_fp16_t));
        return true;
    }
    return false;
}

void AveryCartridgeEngine::on_tensor_eval(ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!loaded_) return;

    const uint32_t D = hdr_.d_model;
    if (static_cast<uint32_t>(t->ne[0]) != D) return;
    const size_t n_tokens = static_cast<size_t>(t->ne[1]);
    if (n_tokens == 0) return;

#ifdef AVERY_WITH_CUDA
    const bool use_gpu = cuda_ctx_ && cuda_ctx_->is_ready() &&
                         t->type == GGML_TYPE_F32 &&
                         t->buffer != nullptr &&
                         !ggml_backend_buffer_is_host(t->buffer) &&
                         t->data != nullptr;
    const bool is_host_buf = (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer));
    if (p4_ && p4_->is_ready() && t->type == GGML_TYPE_F32 && t->data != nullptr &&
        t->name[0] != '\0' && p4_->needs_tensor_name(t->name)) {
        if (!is_host_buf && cuda_ctx_ && cuda_ctx_->is_ready()) {
            cuda_ctx_->sync();
        }
        p4_->on_tensor_gpu(t->name, reinterpret_cast<float *>(t->data), n_tokens, is_fsm_blocking_edits(), is_host_buf);
    }
    if (use_gpu && plato_ready_) {
        float * d_ptr = reinterpret_cast<float *>(t->data);
        int s_norm = parse_slot_tensor(t, true);
        if (s_norm >= 0) {
            cuda_ctx_->sync();
            cuda_ctx_->capture_slot_x_gpu(s_norm, d_ptr, n_tokens);
            return;
        }
        int s_ffn = parse_slot_tensor(t, false);
        if (s_ffn >= 0) {
            cuda_ctx_->sync();
            const bool blocked = is_fsm_blocking_edits();

            // 1. Last-write-wins prefill capture (handles multi-ubatch splits like Qwen3.5's trailing 4-tok <think> suffix!)
            bool skip_patch_for_teacher = false;
            if (!cap_role_.empty() && cap_slot_ == s_ffn) {
                const size_t last_row = n_tokens - 1;
                if (cap_role_ == "teacher_append") {
                    cap_pending_h_.resize(D);
                    if (cuda_ctx_->copy_rows_to_host(d_ptr, last_row, 1, cap_pending_h_.data())) {
                        cap_pending_ready_ = true;
                    }
                    skip_patch_for_teacher = true;
                } else if (cap_role_ == "student_append" || cap_role_ == "plato_key") {
                    cap_pending_h_.resize(D);
                    cap_pending_x_.resize(D);
                    bool ok_h = cuda_ctx_->copy_rows_to_host(d_ptr, last_row, 1, cap_pending_h_.data());
                    bool ok_x = cuda_ctx_->copy_slot_x_rows_to_host(s_ffn, last_row, 1, cap_pending_x_.data());
                    if (ok_h && ok_x) cap_pending_ready_ = true;
                }
            }

            // 2. Apply live low-rank weight patch (skip during teacher capture; suppress when 80B FSM is locked!)
            if (!skip_patch_for_teacher && patch_slots_[s_ffn].rank > 0) {
                if (blocked) {
                    n_patch_suppressed_++;
                } else {
                    cuda_ctx_->apply_lowrank_patch_gpu(s_ffn, d_ptr, n_tokens);
                }
            }

            // 3. Apply live Plato's Key activation steering (unless gated by 80B FSM!)
            if (plato_steer_active_ && plato_steer_slot_ == s_ffn) {
                if (blocked) {
                    n_patch_suppressed_++;
                } else if (plato_steer_mode_ == 0) {
                    if (n_tokens > 1) {
                        cuda_ctx_->inject_plato_vec_gpu(s_ffn, d_ptr, n_tokens, 0, plato_steer_alpha_, false, plato_steer_tok_offset_);
                    }
                } else {
                    cuda_ctx_->inject_plato_vec_gpu(s_ffn, d_ptr, n_tokens, 1, plato_steer_alpha_, true, -1);
                }
            }
            return;
        }
    }
#endif

    if (!enabled_ && !flashalign_armed_) return;

#ifdef AVERY_WITH_CUDA
    if (use_gpu) {
        float * d_ptr = reinterpret_cast<float *>(t->data);
        cuda_ctx_->sync();

        if (tensor_is_layer(t, "l_out-15")) {
            if (enabled_ && n_tokens > 1) {
                if (n_tokens >= 12) {
                    cuda_ctx_->append_l15_chunk(d_ptr, n_tokens, true);
                } else if (cuda_ctx_->l15_tokens() >= 12 && cuda_ctx_->l15_tokens() == cuda_ctx_->l19_tokens()) {
                    cuda_ctx_->append_l15_chunk(d_ptr, n_tokens, false);
                }
            }
            return;
        }
        if (!tensor_is_layer(t, "l_out-19")) return;

        if (n_tokens == 1) {
            cuda_ctx_->clear_caches();
            if (flashalign_armed_) {
                cuda_ctx_->inject_last_row_gpu(d_ptr, 1, -1, true, flashalign_alpha_);
                n_fa_injects_++;
            }
            return;
        }

        auto t0 = std::chrono::steady_clock::now();
        if (n_tokens >= 12) {
            if (enabled_ && cuda_ctx_->l15_tokens() == n_tokens) {
                cuda_ctx_->append_l19_chunk(d_ptr, n_tokens, true);
            }
            return;
        }

        int act_to_inject = -1;
        if (enabled_ && cuda_ctx_->l15_tokens() >= 12 && cuda_ctx_->l19_tokens() >= 12 &&
            (cuda_ctx_->l19_tokens() + n_tokens) == cuda_ctx_->l15_tokens()) {
            cuda_ctx_->append_l19_chunk(d_ptr, n_tokens, false);
            size_t S = cuda_ctx_->l19_tokens();
            float r_score = 0.0f;
            cuda_ctx_->eval_router_gpu(&r_score);
            last_router_score_ = r_score;
            n_prefill_seen_++;
            bool routed = (!use_router_) || (r_score > hdr_.router_thresh[1]);
            last_routed_ = routed;

            if (!routed) {
                n_bypassed_chat_++;
                last_abstain_ = false;
            } else {
                const uint32_t Q = hdr_.d_q;
                std::vector<float> u(S * Q), u15(S * Q), u19(S * Q);
                if (cuda_ctx_->project_seq_to_host(u.data(), u15.data(), u19.data(), S)) {
                    EvalResult er = eval_from_projected(u.data(), u15.data(), u19.data(), S, r_score, fsm_mode_, fsm_state_);
                    n_routed_fpga_++;
                    last_min_pres_ = er.min_presence;
                    last_disagree_ = er.disagree;
                    last_abstain_ = er.abstain;

                    if (use_abstain_ && er.abstain) {
                        n_abstained_++;
                        if (fsm_mode_) fsm_clear_streak_ = 0;
                    } else {
                        uint32_t chosen_action = er.pred_action;
                        bool hold_abstain = false;
                        if (fsm_mode_) {
                            const float unlock_min_pres = std::max(hdr_.abstain_cfg[3], 0.75f);
                            if (fsm_state_ != 0 && er.next_fsm_state == 0) {
                                if (use_abstain_ && er.min_presence < unlock_min_pres) {
                                    n_abstained_++;
                                    fsm_clear_streak_ = 0;
                                    last_abstain_ = true;
                                    hold_abstain = true;
                                } else {
                                    n_fsm_ticks_++;
                                    fsm_clear_streak_++;
                                    if (fsm_clear_streak_ < fsm_release_ticks_) {
                                        chosen_action = fsm_lock_action_;
                                    } else {
                                        fsm_clear_streak_ = 0;
                                        fsm_state_ = 0;
                                        n_fsm_transitions_++;
                                    }
                                }
                            } else {
                                fsm_clear_streak_ = 0;
                                n_fsm_ticks_++;
                                if (er.next_fsm_state != fsm_state_) n_fsm_transitions_++;
                                fsm_state_ = er.next_fsm_state;
                                if (fsm_state_ != 0) fsm_lock_action_ = er.pred_action;
                            }
                        }
                        if (!hold_abstain) {
                            last_action_ = chosen_action;
                            act_to_inject = static_cast<int>(chosen_action);
                            n_injected_++;
                        }
                    }
                }
            }
            cuda_ctx_->clear_caches();
        }

        if (act_to_inject >= 0 || flashalign_armed_) {
            cuda_ctx_->inject_last_row_gpu(d_ptr, n_tokens, act_to_inject, flashalign_armed_, flashalign_alpha_);
            if (flashalign_armed_) n_fa_injects_++;
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        last_hook_us_ = us;
        total_hook_us_ += us;
        return;
    }
#endif

    // CPU fallback path (AVP1/AVP2)
    if (tensor_is_layer(t, "l_out-15")) {
        if (enabled_ && n_tokens > 1) {
            std::vector<float> tmp;
            if (read_tensor_f32(t, tmp, n_tokens * D)) {
                if (n_tokens >= 12) {
                    h15_cache_ = std::move(tmp);
                    h15_cache_tokens_ = n_tokens;
                    h19_cache_.clear();
                    h19_cache_tokens_ = 0;
                } else if (h15_cache_tokens_ >= 12 && h15_cache_tokens_ == h19_cache_tokens_) {
                    h15_cache_.insert(h15_cache_.end(), tmp.begin(), tmp.end());
                    h15_cache_tokens_ += n_tokens;
                }
            }
        }
        return;
    }
    if (!tensor_is_layer(t, "l_out-19")) return;

    if (n_tokens == 1) {
        h15_cache_.clear(); h15_cache_tokens_ = 0;
        h19_cache_.clear(); h19_cache_tokens_ = 0;
        if (flashalign_armed_) {
            std::vector<float> row;
            if (read_tensor_f32(t, row, D)) {
                for (uint32_t d = 0; d < D; ++d) row[d] += flashalign_alpha_ * v_clean_[d];
                write_last_row(t, row.data(), 1, D);
                n_fa_injects_++;
            }
        }
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> h19_chunk;
    if (!read_tensor_f32(t, h19_chunk, n_tokens * D)) return;

    if (n_tokens >= 12) {
        if (enabled_ && h15_cache_tokens_ == n_tokens) {
            h19_cache_ = std::move(h19_chunk);
            h19_cache_tokens_ = n_tokens;
        }
        return;
    }

    bool modified = false;
    std::vector<float> h19_last(h19_chunk.data() + (n_tokens - 1) * D, h19_chunk.data() + n_tokens * D);
    if (enabled_ && h15_cache_tokens_ >= 12 && h19_cache_tokens_ >= 12 &&
        (h19_cache_tokens_ + n_tokens) == h15_cache_tokens_) {
        h19_cache_.insert(h19_cache_.end(), h19_chunk.begin(), h19_chunk.end());
        h19_cache_tokens_ += n_tokens;
        n_prefill_seen_++;
        EvalResult er = eval_fpga(h15_cache_.data(), h19_cache_.data(), h19_cache_tokens_, use_router_);
        last_router_score_ = er.router_score;
        last_routed_ = er.routed;
        if (!er.routed) {
            n_bypassed_chat_++;
            last_abstain_ = false;
        } else {
            n_routed_fpga_++;
            last_min_pres_ = er.min_presence;
            last_disagree_ = er.disagree;
            last_abstain_ = er.abstain;
            if (use_abstain_ && er.abstain) {
                n_abstained_++;
                if (fsm_mode_) fsm_clear_streak_ = 0;
            } else {
                uint32_t chosen_action = er.pred_action;
                bool hold_abstain = false;
                if (fsm_mode_) {
                    const float unlock_min_pres = std::max(hdr_.abstain_cfg[3], 0.75f);
                    if (fsm_state_ != 0 && er.next_fsm_state == 0) {
                        if (use_abstain_ && er.min_presence < unlock_min_pres) {
                            n_abstained_++;
                            fsm_clear_streak_ = 0;
                            last_abstain_ = true;
                            hold_abstain = true;
                        } else {
                            n_fsm_ticks_++;
                            fsm_clear_streak_++;
                            if (fsm_clear_streak_ < fsm_release_ticks_) chosen_action = fsm_lock_action_;
                            else { fsm_clear_streak_ = 0; fsm_state_ = 0; n_fsm_transitions_++; }
                        }
                    } else {
                        fsm_clear_streak_ = 0;
                        n_fsm_ticks_++;
                        if (er.next_fsm_state != fsm_state_) n_fsm_transitions_++;
                        fsm_state_ = er.next_fsm_state;
                        if (fsm_state_ != 0) fsm_lock_action_ = er.pred_action;
                    }
                }
                if (!hold_abstain) {
                    last_action_ = chosen_action;
                    if (chosen_action != er.pred_action) {
                        compute_delta_perp(chosen_action, h19_cache_.data() + (h19_cache_tokens_ - 1) * D, er.delta_perp.data());
                    }
                    for (uint32_t d = 0; d < D; ++d) h19_last[d] += er.delta_perp[d];
                    n_injected_++;
                    modified = true;
                }
            }
        }
        h15_cache_.clear(); h15_cache_tokens_ = 0;
        h19_cache_.clear(); h19_cache_tokens_ = 0;
    }

    if (flashalign_armed_) {
        for (uint32_t d = 0; d < D; ++d) h19_last[d] += flashalign_alpha_ * v_clean_[d];
        n_fa_injects_++;
        modified = true;
    }
    if (modified) write_last_row(t, h19_last.data(), n_tokens, D);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    last_hook_us_ = us;
    total_hook_us_ += us;
}

bool AveryCartridgeEngine::cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    if (user_data == nullptr || t == nullptr) return false;
    auto * eng = static_cast<AveryCartridgeEngine *>(user_data);
    if (ask) return eng->needs_tensor(t);
    eng->on_tensor_eval(t);
    return true;
}
#else
bool AveryCartridgeEngine::needs_tensor(const ggml_tensor *) const { return false; }
void AveryCartridgeEngine::on_tensor_eval(ggml_tensor *) {}
bool AveryCartridgeEngine::cb_eval(ggml_tensor *, bool, void *) { return false; }
#endif

} // namespace avery
