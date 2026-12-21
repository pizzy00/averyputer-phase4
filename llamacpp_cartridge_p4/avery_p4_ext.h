#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace avery {

struct Avp4Header {
    uint32_t loop_start = 16;
    uint32_t loop_end_excl = 24;
    uint32_t k_max = 3;
    uint32_t bridge_rank = 256;
    uint32_t router_hidden = 64;
    uint32_t cpu_window_w = 8;
    uint32_t cpu_n_ops = 10;
    uint32_t drive_max_slots = 4096;
    uint32_t n_loop_heads = 4;
    uint32_t d_loop_head = 64;
    uint32_t drive_layer_mode = 3; // 0=embed, 1=L1, 2=L2, 3=embed+L2
    uint32_t drive_prior_rank = 64;
    float drive_p_pow = 3.0f;
    float drive_tau_ent = 0.9f;
    float drive_tau_int = 0.8f;
    float loop_thresh = 0.5f;
    float cpu_thresh = 0.5f;
    float delim_thresh = 0.7f;
};

struct DriveSlotMeta {
    bool alive = false;
    uint32_t id = 0;
    std::string label;
    uint32_t k_steps = 0;
    std::vector<float> k_ent;  // [D]
    std::vector<float> k_int;  // [D]
    std::vector<float> x_steps;// [k_steps, D]
    std::vector<float> dH_steps;// [k_steps, D] (dims 0..255 masked 0.0)
};

// CUDA backend declarations (implemented in avery_p4_cuda.cu)
class AveryP4Cuda {
public:
    AveryP4Cuda();
    ~AveryP4Cuda();

    bool init(uint32_t d_model, uint32_t max_slots, uint32_t d_attn, uint32_t bridge_rank, uint32_t k_max);
    void free_all();
    bool is_ready() const { return ready_; }

    bool upload_drive_slot(uint32_t slot_idx, const float * h_kent, const float * h_kint, uint8_t alive);
    bool clear_drive_slots();
    bool set_slot_alive(uint32_t slot_idx, uint8_t alive);
    bool scan_drive_gpu(
        const float * h_qent,
        const float * h_qint,
        uint32_t n_slots,
        float tau_ent,
        float tau_int,
        int32_t * out_best_id,
        float * out_sim_ent,
        float * out_sim_int);
    bool copy_dev_to_host(const float * d_ptr, size_t offset_elems, size_t count, float * h_out);
    bool add_row_host_to_dev(float * d_ptr, size_t row_idx, uint32_t d_model, uint32_t circ_mask_dims, const float * h_delta);
    bool copy_host_to_dev(float * d_ptr, size_t offset_elems, size_t count, const float * h_in);
    bool save_h23_d2d(const float * d_src, size_t count_elems);
    bool restore_h23_d2d(float * d_dst, size_t count_elems);
    bool upload_s_prior(const float * h_sprior);
    bool sbg_clear_sdb();
    bool sbg_add_seq_gpu(const float * h_seq, size_t n_tok);
    bool sbg_quad_form_gpu(const float * h_seq, size_t n_tok, float inv_m, float * h_out_d);
    bool sbg_download_sdb_f32(float * h_out);
    bool sbg_upload_sdb_f32(const float * h_in);
    void sync();

private:
    bool ready_ = false;
    uint32_t d_model_ = 0;
    uint32_t max_slots_ = 0;
    size_t max_seq_tok_ = 256;
    float * d_kent_ = nullptr;   // [max_slots, D]
    float * d_kint_ = nullptr;   // [max_slots, D]
    uint8_t * d_alive_ = nullptr;// [max_slots]
    float * d_qent_ = nullptr;   // [D]
    float * d_qint_ = nullptr;   // [D]
    float * d_sent_ = nullptr;   // [max_slots]
    float * d_sint_ = nullptr;   // [max_slots]
    float * d_sbg_ = nullptr;    // [D, D] S_prior
    float * d_sdb_ = nullptr;    // [D, D] sum u_t u_t^T across all stored facts
    float * d_seq_ = nullptr;    // [max_seq_tok_, D] scratch sequence buffer
    float * d_dt_ = nullptr;     // [max_seq_tok_] quadratic form output scratch
    float * d_h23_ = nullptr;    // [d_h23_cap_] D2D bypass buffer for L23->loop_post
    size_t d_h23_cap_ = 0;
    size_t d_h23_len_ = 0;
};

class AveryP4Extension {
public:
    AveryP4Extension();
    ~AveryP4Extension();

    bool load_from_buffer(const uint8_t * & ptr, const uint8_t * end, uint32_t d_model, uint32_t circ_mask_dims, std::string * err);
    bool is_ready() const { return ready_; }
    const Avp4Header & header() const { return hdr_; }

    // Pure math API (used by runtime + PAR4 parity test!)
    float eval_loop_router(const float * h_last) const;
    void eval_loop_bridge_pass(const float * delta, uint32_t k_idx, float * out_upd) const;
    void eval_loop_mem_kv(const float * h_row, float * out_k, float * out_v) const;
    void eval_loop_attn_row(
        const float * h_row,
        uint32_t k_idx,
        const float * K_mem,
        const float * V_mem,
        size_t mem_len,
        float * out_upd) const;

    float eval_delim_prob(const float * h_row) const;
    float eval_cpu_router(const float * h_last) const;
    int eval_cpu_program_from_h15(const float * h15_seq, size_t seq_len, int wire_shift, int * out_n_clauses = nullptr) const;
    void compute_cpu_digit_delta(int r_val, int digit_slot, const float * h_last, float * out_delta) const;

    // Runtime configuration controls
    void set_loop_config(const std::string & mode, int n_extra_loops, float thresh = -1.0f);
    void set_cpu_config(bool enabled, int wire_shift, float thresh = -1.0f);
    void set_drive_thresholds(float tau_ent, float tau_int, float p_pow = -1.0f);
    void set_drive_fsm_guard(bool enabled);

    // AveryFS Drive live HTTP API
    void drive_write_begin(const std::string & label);
    bool drive_arm_capture(const std::string & role); // "bare_key" | "teacher_append" | "student_append"
    bool drive_flush_capture();
    bool drive_write_commit(bool fsm_blocked, uint32_t * out_id = nullptr, std::string * out_status = nullptr);
    bool drive_delete_by_id(uint32_t id);
    bool drive_delete_by_label(const std::string & label);
    void drive_clear();
    bool drive_save_avm(const std::string & path, std::string * err = nullptr) const;
    bool drive_load_avm(const std::string & path, std::string * err = nullptr);
    std::string drive_stats_json() const;

    // Tensor hook entry points (called from AveryCartridgeEngine::needs_tensor / on_tensor_eval)
    bool needs_tensor_name(const char * name) const;
    void on_tensor_gpu(const char * name, float * ptr, size_t n_tokens, bool fsm_blocked, bool is_host = false);

    // Direct parity helpers for test_avery_p4_parity
    bool drive_add_direct_test(const std::string & label, const float * k_ent, const float * k_int, const float * x0, const float * dH0);
    bool drive_query_direct_test(const float * q_ent, const float * q_int, int32_t * out_id, float * out_se, float * out_si);

    std::string status_fields_json() const;

private:
    void compute_query_kent_from_buffers(std::vector<float> & out_kent) const;
    void rebuild_s_bg_from_prior_and_db();
    void add_seq_to_s_db(const std::vector<float> & seq_normed);
    void reset_loop_kv();

    static float rms_val(const float * x, uint32_t d);
    static void rms_norm(const float * x, const float * w, float * out, uint32_t d);
    static float sigmoid(float x);
    static float silu(float x);
    static void matvec_f32(const float * W, const float * b, const float * x, float * out, uint32_t rows, uint32_t cols);
    static void l2_norm(float * x, uint32_t d);
    static float cosine_f32(const float * a, const float * b, uint32_t d);
    static int run_fin256_vm(
        const std::vector<int> & ops,
        const std::vector<int> & vals,
        int target_pc,
        int max_cycles = 128);

    mutable std::mutex mu_;
    bool ready_ = false;
    uint32_t d_model_ = 0;
    uint32_t circ_mask_dims_ = 256;
    Avp4Header hdr_;

    // Section 1: Loop Adapter weights
    std::vector<float> mem_norm_, W_k_, W_v_, attn_norm_, W_q_, W_o_;
    std::vector<float> step_emb_, attn_scale_;
    std::vector<float> bridge_norm_, bridge_down_, bridge_up_, ffn_scale_;
    std::vector<float> lr_norm_, lr_fc1_w_, lr_fc1_b_, lr_fc2_w_, lr_fc2_b_;

    // Section 2: Pure-Neural L15 Looping CPU weights
    std::vector<float> c_reader_rms_, c_tok_w_, c_tok_b_;
    std::vector<float> c_op1_w_, c_op1_b_, c_opln_w_, c_opln_b_, c_op2_w_, c_op2_b_;
    std::vector<float> c_tgt_w_, c_tgt_b_;
    std::vector<float> c_dig1_w_, c_dig1_b_, c_digln_w_, c_digln_b_, c_dig2_w_, c_dig2_b_;
    std::vector<float> c_wd2_, c_wd1_, c_wd0_;
    float c_write_alpha_ = 0.55f;
    std::vector<float> dl_norm_, dl_w_, dl_b_;
    std::vector<float> cr_norm_, cr_fc1_w_, cr_fc1_b_, cr_fc2_w_, cr_fc2_b_;

    // Section 3: AveryFS prior basis & online S_bg
    std::vector<float> v_prior_, eig_prior_;
    std::vector<float> s_db_; // [D*D] running sum (divide by n_s_db_)
    uint32_t n_s_db_ = 0;
    bool s_bg_dirty_ = true;
    std::vector<float> s_prior_mat_; // [D*D] precomputed from top-64 prior

    // Runtime state: Looped Transformer
    std::string loop_mode_ = "adaptive"; // "adaptive" | "fixed" | "off"
    int loop_k_ = 1;                     // default K=2 total (1 extra loop -> 2.13x word_prob, 1.82x multi_hop)
    bool loop_active_ = false;
    std::vector<float> loop_saved_h23_;  // [n_tok, D] when bypassing loop_pre/post for exact 0.0 drift
    std::vector<float> loop_saved_mid_;  // [n_tok, D] input to frozen L16..L23 FFNs
    std::vector<float> loop_k_mem_;      // [mem_len, D_ATTN]
    std::vector<float> loop_v_mem_;      // [mem_len, D_ATTN]
    size_t loop_mem_len_ = 0;
    uint64_t n_loop_triggered_ = 0;
    uint64_t n_loop_bypassed_ = 0;
    float last_loop_prob_ = 0.0f;

    // Runtime state: Pure-Neural L15 Looping CPU
    bool cpu_enabled_ = true;
    int cpu_wire_shift_ = 0;
    std::vector<float> cpu_h15_buf_; // accumulated prefill H_15
    size_t cpu_h15_len_ = 0;
    bool cpu_active_ = false;
    int cpu_r0_val_ = 0;
    int cpu_decode_step_ = 0;
    uint64_t n_cpu_triggered_ = 0;
    float last_cpu_prob_ = 0.0f;
    int last_cpu_clauses_ = 0;

    // Runtime state: AveryFS Neural Drive
    bool drive_fsm_guard_ = true;
    std::vector<DriveSlotMeta> drive_slots_;
    size_t cur_ubatch_tokens_ = 0;
    std::vector<float> emb_buf_;
    size_t emb_len_ = 0;
    std::vector<float> l2_buf_;
    size_t l2_len_ = 0;
    std::vector<float> cur_x31_last_;
    std::vector<float> cur_l31_last_;
    std::vector<float> drive_pending_kent_;
    std::vector<float> drive_pending_kint_;
    std::vector<float> drive_pending_seq_; // interior normalized embed+L2 tokens for S_db update
    std::string cap_role_;
    std::string cap_label_;
    bool cap_ready_ = false;
    std::string cap_diag_;
    std::vector<float> cap_h_last_, cap_x_last_;
    std::vector<float> wr_kent_, wr_kint_, wr_seq_;
    std::vector<float> wr_teacher_h_, wr_student_h_, wr_student_x_;
    uint32_t wr_teacher_k_ = 0, wr_student_k_ = 0;
    bool wr_key_ready_ = false;
    int32_t drive_active_id_ = -1;
    uint32_t drive_decode_step_ = 0;

    // Telemetry
    uint64_t n_drive_alive_ = 0;
    uint64_t n_drive_hits_ = 0;
    uint64_t n_drive_writes_ = 0;
    uint64_t n_drive_deletes_ = 0;
    uint64_t n_drive_fsm_suppressed_ = 0;
    uint64_t n_drive_blocked_ = 0;
    int32_t last_match_id_ = -1;
    float last_sim_ent_ = 0.0f;
    float last_sim_int_ = 0.0f;
    double last_lookup_us_ = 0.0;
    double last_write_us_ = 0.0;
    std::string last_drive_status_ = "idle";

    std::unique_ptr<AveryP4Cuda> cuda_;
};

} // namespace avery
