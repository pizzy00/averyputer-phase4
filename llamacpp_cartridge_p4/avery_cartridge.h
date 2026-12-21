#pragma once

#include "avery_p4_ext.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct ggml_tensor;

namespace avery {

class AveryCudaContext;

struct BitstreamEntry {
    std::string name;
    uint8_t bytes[16];
};

struct FsmEntry {
    std::string name;
    uint8_t bytes[80];
};

struct PlatoPacketEntry {
    std::string name;
    uint32_t target_layer = 10; // 10 or 20
    uint32_t mode = 0;          // 0 = concept replace, 1 = persona delta
    float default_alpha = 1.0f;
    std::vector<float> z512;    // [plato_dim]
};

struct PatchSnapshot {
    uint32_t rank = 0;
    std::vector<float> U;     // [rank, d_model]
    std::vector<float> V;     // [rank, d_model]
    std::vector<float> X_mem; // [mem_rows, d_model]
    std::vector<float> dH_mem;// [mem_rows, d_model]
    uint32_t mem_rows = 0;
    std::string label;
};

struct LivePatchSlot {
    int layer_idx = 31;
    uint32_t rank = 0;
    uint32_t mem_rows = 0;
    float scale = 1.0f;
    float frob_norm = 0.0f;
    std::vector<float> U;     // [rank, d_model] (dims 0..circ_mask_dims-1 guaranteed 0.0)
    std::vector<float> V;     // [rank, d_model]
    std::vector<float> X_mem; // [mem_rows, d_model] (exact base-model Dual-Ridge keys)
    std::vector<float> dH_mem;// [mem_rows, d_model] (exact base-model residual targets, 0..255 masked)
    std::vector<PatchSnapshot> history;
};

struct EvalResult {
    float router_score = 0.0f;
    bool routed = false;
    float flag_probs[8] = {0};
    float presence[8] = {0};
    float action_probs[4] = {0};
    float q_next_probs[2] = {0};
    float min_presence = 0.0f;
    float disagree = 0.0f;
    float top1_prob = 0.0f;
    float margin = 0.0f;
    uint32_t pred_action = 0;
    uint32_t next_fsm_state = 0;
    bool abstain = false;
    std::vector<float> delta_perp;
};

struct CartridgeHeader {
    uint32_t version = 0;
    uint32_t d_model = 0;
    uint32_t d_q = 0;
    uint32_t n_heads = 0;
    uint32_t n_flags = 0;
    uint32_t layer_read = 0;
    uint32_t layer_write = 0;
    uint32_t router_hidden = 0;
    uint32_t n_bitstreams = 0;
    uint32_t n_fsms = 0;
    float abstain_cfg[5] = {1.0f, 0.80f, 0.25f, 0.50f, 0.45f};
    float router_thresh[2] = {0.0f, 0.0f};
    float flashalign_alpha = 2.5f;
    uint32_t circ_mask_dims = 256;
    // AVP3 fields
    uint32_t plato_dim = 0;
    uint32_t keep_rank = 0;
    uint32_t n_plato_packets = 0;
    uint32_t max_edit_rank = 64;
    float lam_keep_default = 2.0f;
    float gamma_gram_default = 1.0f;
    float max_patch_frob_norm = 50.0f;
};

class AveryCartridgeEngine {
public:
    AveryCartridgeEngine();
    ~AveryCartridgeEngine();

    bool load_avp(const std::string & path, std::string * err = nullptr);

    // Pure math API (CPU & CUDA parity tests + cb_eval)
    float eval_router(const float * h15_last, const float * h19_last) const;
    EvalResult eval_fpga(
        const float * h15_seq,
        const float * h19_seq,
        size_t seq_len,
        bool check_router = false) const;
    EvalResult eval_from_projected(
        const float * u_seq,
        const float * u15_seq,
        const float * u19_seq,
        size_t seq_len,
        float router_score,
        bool is_fsm_mode,
        uint32_t cur_fsm_state) const;
    EvalResult eval_fpga_cuda_test(
        const float * h15_seq,
        const float * h19_seq,
        size_t seq_len,
        bool is_fsm_mode = false,
        uint32_t cur_fsm_state = 0);
    void eval_fsm_6lut(
        const float flag_probs[8],
        uint32_t cur_state,
        float out_action_probs[4],
        float out_q_next[2],
        float * out_s2_sum = nullptr) const;

    // AVP3 pure math API (CPU & CUDA parity tests + runtime compiler)
    bool decode_plato_z(uint32_t layer_idx, const float * z512, uint32_t mode, std::vector<float> & out_vec) const;
    bool woodbury_apply(int slot, const float * x_rows, size_t k_rows, float lam, std::vector<float> & z_out) const;
    bool compile_rank_k_edit(
        int slot,
        const float * x_rows,
        const float * teacher_h,
        const float * student_h,
        size_t k_rows,
        float lam_keep,
        float gamma_gram,
        const std::string & label,
        std::string * status_out = nullptr);
    bool apply_patch_cpu_test(int slot, const float * x_row, float * h_row) const;
    bool apply_patch_gpu_test(int slot, const float * x_row, float * h_row);

    void compute_delta_perp(uint32_t action, const float * h19_last, float * out_delta) const;
    void step_latch(int symbol);
    void reset_latch();

    // Hot-swap & runtime configuration (thread-safe)
    bool swap_bitstream_by_name(const std::string & name);
    bool swap_bitstream_hex(const std::string & hex32, const std::string & label = "CUSTOM_HEX");
    bool swap_fsm_by_name(const std::string & name);
    bool swap_fsm_hex(const std::string & hex160, const std::string & label = "CUSTOM_FSM_HEX");
    bool set_chip_mode(const std::string & mode);
    void set_fsm_state(uint32_t state_0_3);
    void set_fsm_release_ticks(uint32_t ticks);
    void reset_fsm_state();
    void set_flashalign(bool armed, float alpha = -1.0f, int latch_step = -1);
    void set_config(bool enabled, bool use_router, bool use_abstain);

    // AVP3 Plato's Key & Live Self-Edit Controls (thread-safe)
    void capture_reset(uint32_t layer_idx);
    bool arm_capture(const std::string & role, uint32_t layer_idx, uint32_t n_steps, const std::string & label, float lam_override = -1.0f, float gam_override = -1.0f);
    bool flush_capture();
    bool commit_capture(uint32_t layer_idx, const std::string & label, float lam_override = -1.0f, float gam_override = -1.0f);
    bool steer_plato_by_name(const std::string & name, float alpha_override = -1.0f, int tok_offset = -1);
    bool steer_plato_raw(uint32_t layer_idx, uint32_t mode, const std::vector<float> & z512, float alpha, const std::string & label, int tok_offset = -1);
    void disarm_plato_steer();
    bool compile_plato_to_weight_by_name(const std::string & name, float alpha_override = -1.0f, uint32_t layer_override = 0);
    bool compile_plato_to_weight_raw(uint32_t layer_idx, const std::vector<float> & z512, float alpha, const std::string & label);
    bool rollback_weight_patch(uint32_t layer_idx);
    bool clear_weight_patch(uint32_t layer_idx); // 0 = clear all slots
    void set_patch_guard(bool fsm_guard_enabled, float max_frob_norm = -1.0f);
    void set_patch_scale(uint32_t layer_idx, float scale);

    bool needs_tensor(const ggml_tensor * t) const;
    void on_tensor_eval(ggml_tensor * t);

    std::string status_json() const;
    const CartridgeHeader & header() const { return hdr_; }
    const std::string & avp_sha256_short() const { return avp_digest_; }
    bool has_cuda() const;
    bool has_plato() const { return plato_ready_; }
    bool has_p4() const { return p4_ != nullptr && p4_->is_ready(); }
    AveryP4Extension * p4() { return p4_.get(); }
    const AveryP4Extension * p4() const { return p4_.get(); }
    bool is_fsm_locked_public() const { std::lock_guard<std::mutex> lock(mu_); return is_fsm_blocking_edits(); }

    static bool cb_eval(ggml_tensor * t, bool ask, void * user_data);

private:
    static int layer_to_slot(uint32_t layer_idx);
    static uint32_t slot_to_layer(int slot);
    static float fp16_to_fp32(uint16_t h);
    static float sigmoid(float x);
    static float silu(float x);
    static float softplus(float x);
    static void rms_norm(const float * x, const float * w, float * out, uint32_t d);
    static void l2_norm(const float * x, float * out, uint32_t d);
    static void linear_bias(
        const float * x, const float * w, const float * b, float * out, uint32_t in_d, uint32_t out_d);
    static void linear_nobias(
        const float * x, const float * w, float * out, uint32_t in_d, uint32_t out_d);
    static void eval_lut_stage(
        const float * wire_probs, const int wire_idx[4][4], const float luts[4][16], float out[4]);
    static void eval_lut6_stage(
        const float * wire_probs, const int wire_idx[6], const float * lut64, float * out_val);
    static bool solve_linear_system_double(size_t n, std::vector<double> & A, std::vector<double> & B, size_t rhs_cols);
    static float compute_patch_frob_norm(uint32_t rank, uint32_t d_model, const std::vector<float> & U, const std::vector<float> & V);
    void unpack_active_luts(float l1[4][16], float l2[4][16]) const;
    void unpack_active_fsm(float l1[4][64], float l2[6][64]) const;
    bool sync_slot_to_cuda(int slot);
    bool is_fsm_blocking_edits() const;

    CartridgeHeader hdr_;
    std::string avp_path_;
    std::string avp_digest_;
    bool loaded_ = false;
    bool plato_ready_ = false;

    std::vector<BitstreamEntry> library_;
    std::string active_bs_name_;
    uint8_t active_bs_[16] = {0};

    std::vector<FsmEntry> fsm_library_;
    std::string active_fsm_name_;
    uint8_t active_fsm_[80] = {0};

    // Runtime switches
    bool enabled_ = true;
    bool use_router_ = true;
    bool use_abstain_ = true;
    bool fsm_mode_ = false;
    uint32_t fsm_state_ = 0;
    uint32_t fsm_release_ticks_ = 2;
    uint32_t fsm_clear_streak_ = 0;
    uint32_t fsm_lock_action_ = 0;
    bool flashalign_armed_ = false;
    float flashalign_alpha_ = 2.5f;
    float latch_state_[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int latch_reversals_ = 0;
    std::string exec_backend_ = "cpu";

    // Telemetry counters (AVP1/AVP2)
    uint64_t n_prefill_seen_ = 0;
    uint64_t n_routed_fpga_ = 0;
    uint64_t n_bypassed_chat_ = 0;
    uint64_t n_abstained_ = 0;
    uint64_t n_injected_ = 0;
    uint64_t n_bs_swaps_ = 0;
    uint64_t n_fsm_swaps_ = 0;
    uint64_t n_fsm_ticks_ = 0;
    uint64_t n_fsm_transitions_ = 0;
    uint64_t n_fa_injects_ = 0;
    double last_hook_us_ = 0.0;
    double total_hook_us_ = 0.0;
    uint32_t last_action_ = 0;
    bool last_abstain_ = false;
    bool last_routed_ = false;
    float last_router_score_ = 0.0f;
    float last_min_pres_ = 0.0f;
    float last_disagree_ = 0.0f;

    // AVP3 Plato's Key & Live Self-Edit state
    std::vector<float> plato_dec_l10_, plato_mu_l10_;
    std::vector<float> plato_dec_l20_, plato_mu_l20_;
    std::vector<float> v_keep_[3], eig_keep_[3]; // 0->L10, 1->L20, 2->L31
    std::vector<PlatoPacketEntry> plato_packets_;

    LivePatchSlot patch_slots_[3]; // 0->L10, 1->L20, 2->L31
    bool fsm_guard_enabled_ = true;
    float max_patch_frob_norm_ = 50.0f;
    float lam_keep_default_ = 2.0f;
    float gamma_gram_default_ = 1.0f;

    // Live Plato's Key activation steering state
    bool plato_steer_active_ = false;
    int plato_steer_slot_ = -1;
    uint32_t plato_steer_layer_ = 0;
    uint32_t plato_steer_mode_ = 0;
    float plato_steer_alpha_ = 1.0f;
    int plato_steer_tok_offset_ = -1;
    std::string plato_steer_name_;
    std::vector<float> plato_steer_vec_;

    // Teacher/Student capture arming state (1-row-per-prefix append flow works even on trimmed L31!)
    std::string cap_role_; // "", "teacher_append", "student_append", "plato_key"
    int cap_slot_ = -1;
    uint32_t cap_n_steps_ = 1;
    std::string cap_label_;
    float cap_lam_ = 2.0f;
    float cap_gam_ = 1.0f;
    std::vector<float> teacher_h_buf_;
    std::vector<float> student_x_buf_;
    std::vector<float> student_h_buf_;
    std::vector<float> cap_pending_h_;
    std::vector<float> cap_pending_x_;
    bool cap_pending_ready_ = false;
    size_t teacher_k_rows_ = 0;
    size_t student_k_rows_ = 0;
    int teacher_slot_ = -1;
    std::vector<float> plato_key_x_buf_[3];
    bool plato_key_ready_[3] = {false, false, false};

    // AVP3 telemetry
    uint64_t n_edits_committed_ = 0;
    uint64_t n_edits_blocked_by_fsm_ = 0;
    uint64_t n_edits_rejected_norm_ = 0;
    uint64_t n_rollbacks_ = 0;
    uint64_t n_patch_suppressed_ = 0;
    double last_compile_us_ = 0.0;
    std::string last_edit_status_ = "idle";

    // FPGA F32 weights
    std::vector<float> norm15_w_, norm19_w_, fuse_alpha_;
    std::vector<float> proj_fused_w_, proj_fused_b_;
    std::vector<float> proj_15_w_, proj_15_b_;
    std::vector<float> proj_19_w_, proj_19_b_;
    std::vector<float> q_proj_w_, k_proj_w_, v_proj_w_;
    std::vector<float> flag_queries_, u_null_;
    std::vector<float> fused_w_, fused_b_;
    float fused_scale_ = 8.0f;
    std::vector<float> head_15_w_, head_15_b_;
    std::vector<float> head_19_w_, head_19_b_;
    float probe_scale_ = 8.0f;
    std::vector<float> flag_mlp_w0_, flag_mlp_b0_, flag_mlp_w1_, flag_mlp_b1_;
    std::vector<float> write_act_w_;
    float write_alpha_ = 0.55f;

    // Router F32 weights
    std::vector<float> r_norm15_w_, r_norm19_w_;
    std::vector<float> r_fc1_w_, r_fc1_b_, r_fc2_w_, r_fc2_b_;

    // Scoped FlashAlign tone vector + DeltaNet hysteresis latch
    std::vector<float> v_clean_;
    std::vector<float> w_latch_;

    // CPU fallback caches
    std::vector<float> h15_cache_;
    size_t h15_cache_tokens_ = 0;
    std::vector<float> h19_cache_;
    size_t h19_cache_tokens_ = 0;

    std::unique_ptr<AveryCudaContext> cuda_ctx_;
    std::unique_ptr<AveryP4Extension> p4_;
    mutable std::mutex mu_;
};

} // namespace avery
