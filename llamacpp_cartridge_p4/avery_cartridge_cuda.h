#pragma once

#include <cstddef>
#include <cstdint>

namespace avery {

static constexpr int kNumPatchSlots = 3; // 0 -> L10, 1 -> L20, 2 -> L31
static constexpr uint32_t kMaxEditRank = 64;

class AveryCudaContext {
public:
    AveryCudaContext();
    ~AveryCudaContext();

    AveryCudaContext(const AveryCudaContext &) = delete;
    AveryCudaContext & operator=(const AveryCudaContext &) = delete;

    bool init_weights(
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
        const float * v_clean);

    bool is_ready() const { return ready_; }

    // AVP1/AVP2 FPGA + Router + FlashAlign operations
    bool append_l15_chunk(const float * d_ptr, size_t n_tokens, bool reset);
    bool append_l19_chunk(const float * d_ptr, size_t n_tokens, bool reset);
    void clear_caches();
    size_t l15_tokens() const { return l15_tokens_; }
    size_t l19_tokens() const { return l19_tokens_; }
    bool eval_router_gpu(float * out_score);
    bool project_seq_to_host(float * h_u_out, float * h_u15_out, float * h_u19_out, size_t seq_len);
    bool inject_last_row_gpu(
        float * d_l19_tensor,
        size_t n_tokens,
        int action_idx,
        bool add_flashalign,
        float fa_alpha);

    // AVP3: Live low-rank weight patch slots (slot 0->L10, 1->L20, 2->L31)
    bool init_patch_slots(uint32_t max_rank, uint32_t circ_mask_dims);
    bool upload_patch_slot(int slot, uint32_t rank, const float * h_U, const float * h_V, float scale);
    bool capture_slot_x_gpu(int slot, const float * d_ptr, size_t n_tokens);
    bool apply_lowrank_patch_gpu(int slot, float * d_post_ffn, size_t n_tokens);

    // AVP3: Live Plato's Key decoded vector injection (mode 0 = replace last row, 1 = add delta)
    bool upload_plato_vec(int slot, const float * h_vec);
    bool inject_plato_vec_gpu(
        int slot,
        float * d_tensor,
        size_t n_tokens,
        uint32_t mode,
        float alpha,
        bool all_tokens,
        int tok_offset = -1);

    // AVP3: Compact row copy helper for teacher/student Woodbury capture
    bool copy_rows_to_host(const float * d_ptr, size_t start_row, size_t n_rows, float * h_out);
    bool copy_slot_x_rows_to_host(int slot, size_t start_row, size_t n_rows, float * h_out);

    void sync();

private:
    bool ensure_cache_cap(size_t need_tokens);
    bool ensure_slot_x_cap(int slot, size_t need_tokens);
    void free_all();

    bool ready_ = false;
    uint32_t d_model_ = 0;
    uint32_t d_q_ = 0;
    uint32_t rh_ = 0;
    uint32_t max_rank_ = kMaxEditRank;
    uint32_t circ_mask_dims_ = 256;
    float write_alpha_ = 0.55f;
    size_t cap_tokens_ = 0;
    size_t l15_tokens_ = 0;
    size_t l19_tokens_ = 0;

    void * cublas_handle_ = nullptr;

    // Persistent AVP1/AVP2 GPU weights (~4.4 MiB)
    float * d_norm15_w_ = nullptr;
    float * d_norm19_w_ = nullptr;
    float * d_fuse_gate_ = nullptr;
    float * d_proj_fused_w_ = nullptr;
    float * d_proj_fused_b_ = nullptr;
    float * d_proj_15_w_ = nullptr;
    float * d_proj_15_b_ = nullptr;
    float * d_proj_19_w_ = nullptr;
    float * d_proj_19_b_ = nullptr;
    float * d_write_act_w_ = nullptr;
    float * d_r_norm15_w_ = nullptr;
    float * d_r_norm19_w_ = nullptr;
    float * d_r_fc1_w_ = nullptr;
    float * d_r_fc1_b_ = nullptr;
    float * d_r_fc2_w_ = nullptr;
    float * d_r_fc2_b_ = nullptr;
    float * d_v_clean_ = nullptr;

    // Reusable FPGA scratch buffers
    float * d_h15_ = nullptr;
    float * d_h19_ = nullptr;
    float * d_x15_ = nullptr;
    float * d_x19_ = nullptr;
    float * d_uraw_ = nullptr;
    float * d_u_ = nullptr;
    float * d_u15_ = nullptr;
    float * d_u19_ = nullptr;
    float * d_router_out_ = nullptr;

    // AVP3 live patch & Plato's Key buffers (3 slots: L10, L20, L31)
    bool slots_ready_ = false;
    uint32_t slot_rank_[kNumPatchSlots] = {0, 0, 0};
    float slot_scale_[kNumPatchSlots] = {1.0f, 1.0f, 1.0f};
    float * d_slot_U_[kNumPatchSlots] = {nullptr, nullptr, nullptr};
    float * d_slot_V_[kNumPatchSlots] = {nullptr, nullptr, nullptr};
    float * d_slot_x_[kNumPatchSlots] = {nullptr, nullptr, nullptr};
    size_t slot_x_cap_[kNumPatchSlots] = {0, 0, 0};
    size_t slot_x_tokens_[kNumPatchSlots] = {0, 0, 0};
    float * d_plato_vec_[kNumPatchSlots] = {nullptr, nullptr, nullptr};
};

} // namespace avery
