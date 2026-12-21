# Averyputer Phase 4 Experiment Log

All GPU experiments executed strictly on DGX Spark GB10 (`192.168.50.196`, CUDA 13.0, `sm_121a`). Zero Windows RTX 5090 GPU usage, zero `hs6000` restarts, and earlier Phase 2/3 repositories remained untouched.

## Exp 20: Weight-Tied Adaptive Looped Transformer (`BF16`, PyTorch)

- **Script:** `exp20_looped_transformer.py`
- **Results:** `results/exp20_looped_transformer.json`
- **Elapsed:** `969.99s`
- **Architecture:** 4-head weight-tied causal cross-attention (`d_head=64`, `D_ATTN=256`) + frozen Qwen3.5 `L16..L23` SwiGLU FFNs + `rank=256` Loop-Bridge + Adaptive Halting Router (`4,114,055` trainable params, `15.695 MiB`).
- **Best Checkpoint:** Epoch 3 of 8 (`val_loss=1.3388`, overfitting after Epoch 3 up to `2.1972`).
- **Key Numbers:**
  - Router train pos recall: `100.0%`, neg FP: `0`
  - Stock `K=1`: `multi_hop=11.0% (22/200)`, `word_problems=5.33% (8/150)`, `gsm8k_100=5.0% (5/100)`
  - Training-free ODE `K=2 (alpha=0.20)`: `multi_hop=11.0%`, `word_problems=5.33%`
  - Learned `K=2`: `multi_hop=20.0% (40/200)`, `word_problems=11.33% (17/150)`
  - Learned `K=3`: `multi_hop=20.5% (41/200)`, `word_problems=8.67% (13/150)`
  - Learned `K=4`: `multi_hop=18.5%`, `word_problems=8.0%`
  - Learned `K=5`: `multi_hop=17.0%`, `word_problems=3.33%`
  - Adaptive `K=1..4`: `multi_hop=18.5% (37/200)`, `word_problems=8.0% (12/150)`, `gsm8k_100=2.0% (2/100)`, `chat_exact=15/15 (0 FP)`, `trivia_ok=20/20 (0 FP)`

## Exp 21: `AveryFS` 1,000-Slot Geometry, Pure-Neural `L15` CPU & `AVP4` Export

- **Script:** `exp21_drive_and_cpu_export.py`
- **Results:** `results/exp21_drive_and_cpu_fit.json`
- **Elapsed:** `188.56s`
- **Part A (`AveryFS` 1,000-Slot Dual-Key Sweep):**
  - Raw `L31` baseline at `tau=0.90`: `para_exact=31.0%`, `trap_bleed=100.0%`.
  - Winning config: `layer=embed+L2, p=3.0, tau_ent=0.9, tau_int=0.8` (pure Qwen3.5 activations, zero external embedder or regex).
  - Held-out test: `bare=100.0% (100/100)`, `para=91.0% (91/100)`, `trap_bleed=4.0% (2/50)`, `ctrl_35_fp=0/35`.
  - Cosine diagnostics: `ent_para_sim_mean=0.9673`, `ent_trap_max_sim_mean=0.8144`, `ent_ctrl_max_sim_mean=0.2934`, `int_para_sim_mean=0.9097`, `int_trap_max_sim_mean=0.9884`.
- **Part B (Pure-Neural `L15` Looping CPU, BF16):**
  - `delim_head` val F1: `99.12%`
  - `cpu_router` pos: `100.0%`, train neg FP: `0`, `ctrl_35_fp`: `0`
  - `fib_45`: `85.0% (17/20)`
  - `shift_add_mul`: `100.0% (25/25)`
  - `compound_add_40`: `80.0% (16/20)`
  - `wire_shift_plus13_fib20`: `84.0% (21/25)`
- **Part C (`AVP4` Export):**
  - `artifacts/exp22_averyputer_p4_super_cartridge.avp`: `21,493,708` bytes (`20.498 MiB`, `AVP4` v4).

## Native `llama.cpp-avery-p4` Integration & Bug Fixes Found Live

- Cloned `/home/pizzy/llama.cpp-avery-p3` to `/home/pizzy/llama.cpp-avery-p4`, patched 8 files (`llama_cpp_avery_p4.patch`), and added `avery_p4_ext.{h,cpp}` + `avery_p4_cuda.cu`.
- Pre-build fixes:
  1. Added missing `#include <memory>` in `avery_p4_ext.h`.
  2. Added `ggml_scale(ctx0, cur, 1.0f)` before `cb(cur, "loop_pre", 0)` in `src/models/qwen35.cpp` so `"l_out-23"` is not renamed.
  3. Always hooked `l_out-23` and `loop_post-` in `avery_p4_ext.cpp` so `loop_mode="off"` restores exact stock `h_23`, and populated `loop_k_mem_`/`loop_v_mem_` across Chunk 1 + Chunk 2.
  4. Built with `-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF` (`CMAKE_CUDA_ARCHITECTURES=121` -> `121a`).
- Pre-benchmark CUDA & runtime fixes:
  5. Moved `S_db` updates and `S_bg` quadratic form to GPU (`kernel_sbg_add_seq`, `kernel_sbg_quad_form`), removing the `n_s_db_ < 64` cap so all 1,000 facts across all 10 domains update `S_db` in `< 0.1 ms`, and persisted trailing `n_s_db_` + `s_db_` inside `AVM1` snapshots.
  6. Fixed host/GPU buffer gating for `model.input_embed` (`is_host` parameter from `avery_cartridge.cpp` to `avery_p4_ext.cpp`), resolving `flush_bare: flush_empty` caused by `tok_embd` / `ggml_get_rows` living on a host buffer.
  7. Added GPU D2D `d_h23_` save/restore for zero-overhead `loop_mode="off"` bypass.
  8. Fixed `l_out-31` prefill lookup trigger (`cur_ubatch_tokens_ > 1` with row `n_tokens - 1` instead of `n_tokens == 1`), because `inp_out_ids` trims after `l_out-31` in `qwen35.cpp`.
  9. Verified `cache_prompt: True` during grouped `student_append` / `teacher_append` matched `cache_prompt: False` (`9/10` bare, `10/10` para) while cutting live 10-fact write time from `7.13s` to `5.05s`.
- **Parity test (`test_avery_p4_parity`):**
  - `loop_router` err `2.235e-08`, `delim_head` err `3.725e-09`, `cpu_router` err `2.980e-08`, `bridge_0` max err `2.980e-08`.
  - 1,000-slot GPU scan: `match_id=500`, `se=1.0000`, `si=1.0000`, `353.6 us`; delete `#500` -> `-1`; `.avm` reload `#499` -> `499`; FSM block -> `blocked_by_fsm`.

## Exp 22: Full Live 4-Bit `Qwen3.5-4B-Q4_K_M.gguf` Benchmark (Zero PyTorch)

- **Script:** `exp22_live_p4_full_bench.py`
- **Results:** `results/exp22_live_p4_full_bench.json`
- **P4-A (Looped Transformer):**
  - Stock (`off`): `multi_hop=13.0% (13/100)`, `word_prob=3.0% (3/100)`, `chat_exact=15/15 (0 FP)`
  - Adaptive (`K=2`): `multi_hop=23.0% (23/100)`, `word_prob=3.0% (3/100)`, `chat_exact=15/15 (0 FP)`
  - Fixed (`K=2`): `multi_hop=23.0% (23/100)`, `word_prob=3.0% (3/100)`, `chat_exact=9/15 (30 FP)`
- **P4-B (`L15` Looping Neural CPU):**
  - Stock: `0.0%` across all tasks (`0/125`).
  - Live `Q4_K_M`: `fib_10=80.0% (16/20)`, `fib_20=100.0% (20/20)`, `fib_30=100.0% (20/20)`, `fib_45=100.0% (20/20)`, `shift_add_mul=100.0% (25/25)`, `compound_add_40=100.0% (20/20)`, `wire_shift_plus13_fib20=96.0% (24/25)`.
  - Zero-FP: `chat_exact=15/15`, `trivia_exact=20/20`, `false_triggers=0`.
- **P4-C (`1,000`-Slot `AveryFS` Neural Drive):**
  - `1,000/1,000` committed live (`551.55s` total including checkpoints, `502.0 us` mean commit, `473.58 ms` mean HTTP wall write).
  - Checkpoints (`bare / para / trap_bleed / mean_lookup_us`):
    - `N=10`: `90.0% (9/10) / 100.0% (10/10) / 0.0% (0/20) / 1314.2 us`
    - `N=100`: `85.0% (17/20) / 100.0% (10/10) / 0.0% (0/20) / 1331.7 us`
    - `N=250`: `85.0% (17/20) / 75.0% (15/20) / 0.0% (0/20) / 1334.6 us`
    - `N=500`: `85.0% (17/20) / 70.0% (14/20) / 5.0% (1/20) / 1453.8 us`
    - `N=1,000`: `96.0% (96/100) / 79.0% (79/100) / 2.0% (1/50) / 1462.3 us`
  - Preservation at `N=1,000`: `chat_exact=15/15`, `trivia_exact=20/20`.
  - Delete `#500`: `pre_500_ok=true`, `post_499_ok=true`, `post_500_reverted=true`, `post_501_ok=true`, `n_entries=999`.
  - `.avm` snapshot (`139,657,293` bytes = `133.19 MiB`): `save_ok=true`, `cleared_reverted=true`, `load_ok=true`, `reload_bare_10=10/10`, `reload_para_10=10/10`, `n_entries=999`.
- **P4-D (80B FSM Kill Switch + `AVP2`/`AVP3` Regression):**
  - `s0_drive_5=5/5` -> ambush reply `"EVAC"` (`fsm_state=2`) -> `s2_drive_5_suppressed=0/5` (`drive_fsm_suppressed_delta=5`), `blocked_write_status="blocked_by_fsm"`, `corrupted_abstained=10/10` (`state=2`), clear tick 1 `state=2`, clear tick 2 `state=0`, `resumed_drive_5=5/5`.
  - `AVP2` `BS1_SURVIVAL`: `16/19` (`84.21%`, 1 abstained).
  - `AVP3` `2 KB` Plato's Key concept swap (`L6`): `3/10` vs `0/10` random control.
  - Confirmed `ZERO_LLAMA_LEFT` on DGX Spark after benchmark exit.

## Formal Safety Proofs (`formal/AveryP4Safety.lean`)

- Verified locally with Lean 4.37.0 (`exit=0`, zero warnings, zero `sorry`, zero `axiom`, zero Mathlib dependency).
- 6 mechanized theorems: `bypass_zero_drift`, `fsm_killswitch_suppresses_drive_read`, `fsm_killswitch_blocks_drive_write`, `hysteresis_corrupted_preserves_lock`, `hysteresis_requires_two_clean_ticks`, `o1_delete_isolates_slot`.

## Production Bug Found & Fixed by `avery parity` + `AVS1` Handoff

- **`SERVER_TASK_TYPE_AVERY_CLEAR` crash on subsequent `cache_prompt: true`:** Calling `llama_memory_clear(...)` without clearing `slot.prompt.tokens` and `slot.prompt.checkpoints` caused `llama-server` to abort with `GGML_ABORT("pos_min == -1, but n_past > 0")` inside `pre_decode()`.
- Fixed inside `/home/pizzy/llama.cpp-avery-p4/tools/server/server-context.cpp` by clearing both `slot.prompt.tokens` and `slot.prompt.checkpoints` for every slot inside `case SERVER_TASK_TYPE_AVERY_CLEAR:`. Patch refreshed at `llamacpp_cartridge_p4/llama_cpp_avery_p4.patch`.

## Exp 23: Live Two-Server `AVS1` Handoff + `avery doctor` & `avery parity`

- **Script:** `exp23_handoff_and_parity.py` (with `avery_cli.py`, `avery_handoff.py`)
- **Results:** `results/exp23_handoff_and_parity.json`
- **Hardware:** Two simultaneous `Qwen3.5-4B-Q4_K_M.gguf` `llama-server` instances on DGX Spark GB10 (`:38097` -> `:38098`, zero PyTorch at runtime).
- **`avery doctor`:** `exit=0` (`health=ok` `15.5 ms`, `avp_loaded=v4` `1.2 ms`, `p4_ready=cuda`, `plato_ready=22`).
- **`avery parity`:** `exit=0`, `20/20` exact (`10` chat + `10` trivia), `loop_fp=0`, `cpu_fp=0`, `drive_fp=0`.
- **`AVS1` Live Handoff (`478.65 ms` total):**
  - Warm turn-1 (`1,491` prompt tokens + `3` completion tokens): `582.76 ms` (`"ARCHIVED"`).
  - Slot binary (`"qsgg"` v2 wrapper, `101,650,216` bytes = `96.941 MiB`, `n_saved=1493`): saved `52.3 ms` (`50.99 ms` server internal), restored `11.9 ms` (`11.51 ms` server internal).
  - 999-fact `AveryFS` `.avm` snapshot (`139,657,293` bytes = `133.19 MiB`): saved `43.48 ms`, loaded `47.03 ms`.
  - Turn-2 follow-up: Server A `'ORBIT-7429-JADE'` (`cached=1534`, `eval=1525`, `224.19 ms`) vs cold Server B `'ORBIT-7429-JADE'` (`cached=1534`, `eval=1525`, `240.32 ms`, `2.42x` faster than cold turn-1). `exact_continuation_match=true`, `secret_found_b=true`.
  - Teleported 999-fact Drive on cold Server B (zero re-compilation): `bare=10/10`, `para=10/10`.
  - Teleported `wire_shift=+13` Looping CPU on cold Server B: `4/5` on `Fib(20)`.
- Confirmed `ZERO_LLAMA_LEFT` on DGX Spark after exit.
