# Averyputer Phase 4 (AVP4): Full-Stack Neural Computer Inside Frozen 4-Bit `llama.cpp`

Averyputer Phase 4 (`AVP4`) packages four live neural hardware pillars, a zero-dependency `avery` control-plane CLI, `AVS1` cross-server session handoff, and machine-checked Lean 4 safety proofs around **frozen 4-bit `Qwen3.5-4B-Q4_K_M.gguf`** running natively in `llama.cpp` CUDA (`sm_121a`, DGX Spark GB10) with **zero PyTorch at runtime**.

All Phase 4 runs preserve earlier `averyputer-phase2` and `averyputer-phase3` repositories unchanged.

## QuickStart (60 Seconds)

```bash
# 1. Install the zero-dependency `avery` CLI (Python 3.10+ stdlib only)
pip install -e .

# 2. Check server health & AVP4 readiness (exit 0 only when healthy)
avery doctor --url http://127.0.0.1:38097

# 3. Verify 100% bit-exact greedy parity on chat + trivia (0 false triggers)
avery parity --url http://127.0.0.1:38097

# 4. Write a new multi-word fact into the live 1,000-slot AveryFS Drive
avery drive --url http://127.0.0.1:38097 add \
  --label "demo_bunker" \
  --ctx "Fact: For Ironvault (kenshi bunker), the answer is Cobalt Gate 7. Question: What is the bunker code for Ironvault?" \
  --bare "Question: What is the bunker code for Ironvault?" \
  --ans "Cobalt Gate 7"

# 5. Teleport live KV + GatedDeltaNet + 999-fact Drive + AVP4 config to another server
avery handoff --src http://127.0.0.1:38097 --dst http://127.0.0.1:38098 --slot-dir /tmp/avp4_slots
```

## Architecture

```text
  your app / `avery` CLI
           |
           v
  llama-server (frozen Qwen3.5-4B-Q4_K_M.gguf, CUDA sm_121a, ZERO PyTorch)
           |
           +-- embed + L2 -------> [ Pillar 3: AveryFS 1,000-Slot Neural Drive ]
           |                         GPU S_bg entity keys + L31 intent keys
           |                         0.50 ms commit | 1.46 ms lookup | O(1) delete
           |
           +-- L15 --------------> [ Pillar 2: Pure-Neural Looping CPU (Fin 256) ]
           |                         10-op VM, delim_head (99.12% F1), live wire_shift
           |
           +-- L19 + 80B FSM ----> [ Pillar 4: Hardware Safety Kill Switch ]
           |                         16B FPGA + 80B hysteresis FSM + 2 KB Plato's Key
           |
           +-- L23 -> L16..L23 --> [ Pillar 1: Adaptive Looped Transformer (K=2) ]
           |                         Halting router + fast GPU D2D zero-drift bypass
           |
           +-- /slots + .avm ----> [ AVS1 Live Session Handoff ]
                                     KV + GatedDeltaNet + AveryFS + AVP4 config
```

## `avery` CLI Command Reference

| Command | What It Does |
| --- | --- |
| `avery status [--url URL] [--json]` | Inspect live AVP4 digest, loop, CPU, Drive, and FSM telemetry. |
| `avery doctor [--url URL]` | Readiness gate checking `/health`, `loaded`, `p4_ready`, `plato_ready`, and Drive capacity. |
| `avery parity [--url URL] [--n-chat 10] [--n-trivia 10]` | Compares Stock vs active AVP4 greedy replies and fails on the first divergence or false trigger. |
| `avery loop <adaptive\|fixed\|off> [--k 1]` | Live-configure the Adaptive Looped Transformer (`K=2` default). |
| `avery cpu <on\|off> [--wire-shift 0]` | Toggle the pure-neural `L15` looping CPU and live register offset. |
| `avery drive <stats\|add\|delete\|clear\|save\|load>` | Manage live facts and `.avm` binary snapshots on `AveryFS`. |
| `avery fsm <status\|arm\|reset> [--release-ticks 2]` | Inspect or arm the 80-byte hardware FSM kill switch. |
| `avery handoff --src URL --dst URL --slot-dir DIR` | Export and SHA-256-verify an `AVS1` bundle across live `llama-server` instances. |

## Headline Live Results (`Qwen3.5-4B-Q4_K_M.gguf`, Zero PyTorch at Runtime)

Sources: [`results/exp22_live_p4_full_bench.json`](results/exp22_live_p4_full_bench.json) and [`results/exp23_handoff_and_parity.json`](results/exp23_handoff_and_parity.json)

| Pillar | Benchmark | Stock `Q4_K_M` | AVP4 Live `Q4_K_M` | Side Effects / Latency |
| --- | --- | --- | --- | --- |
| CLI Parity Gate | `avery doctor` + `avery parity` | Baseline | **`20/20` exact** (`rc=0`) | `0` loop/CPU/Drive FP |
| P4-A Adaptive Loop (`K=2`) | Multi-hop register tracking (`n=100`) | `13.0%` (`13/100`) | **`23.0%`** (`23/100`, `+10.0 pp`, `1.77x`) | `15/15` exact chat, `0` FP |
| P4-A Fixed Loop (`K=2`) | Multi-hop register tracking (`n=100`) | `13.0%` (`13/100`) | `23.0%` (`23/100`) | `9/15` exact chat, `30` FP (router matters) |
| P4-B Looping Neural CPU | `Fib(10)` (`n=20`) | `0.0%` (`0/20`) | **`80.0%`** (`16/20`) | `0/35` FP on chat+trivia |
| P4-B Looping Neural CPU | `Fib(20)` / `Fib(30)` / `Fib(45)` (`n=20` each) | `0.0%` | **`100.0%`** (`20/20` each) | Zero token-ID peeking |
| P4-B Looping Neural CPU | Shift-add multiply (`n=25`) | `0.0%` (`0/25`) | **`100.0%`** (`25/25`) | Pure neural `L15` reader |
| P4-B Looping Neural CPU | Compound loop `N=40` (`n=20`) | `0.0%` (`0/20`) | **`100.0%`** (`20/20`) | Live in `Q4_K_M` |
| P4-B Looping Neural CPU | Live `wire_shift=+13` on `Fib(20)` (`n=25`) | `0.0%` | **`96.0%`** (`24/25`) | Hot-patched live via HTTP |
| P4-C `AveryFS` Drive (`N=1,000`) | Held-out bare fact recall (`n=100`) | `0%` (unseen synth) | **`96.0%`** (`96/100`) | `0.50 ms` commit, `1.46 ms` lookup |
| P4-C `AveryFS` Drive (`N=1,000`) | Held-out paraphrased recall (`n=100`) | `0%` | **`79.0%`** (`79/100`) | `15/15` exact chat, `20/20` trivia |
| P4-C `AveryFS` Drive (`N=1,000`) | Sibling trap bleed (`n=50`) | `100.0%` (raw `L31`) | **`2.0%`** (`1/50`) | `O(1)` delete `#500` clean |
| P4-D 80B FSM Kill Switch | Ambush -> lock -> unlock over `1,000` facts | No hardware gate | **`EVAC`, `0/5` leaked, `blocked_by_fsm`** | `10/10` corrupted abstained, `5/5` resumed after 2 clear ticks |
| P4-D `AVP2` / `AVP3` Checks | `BS1_SURVIVAL` prose / `2 KB` concept swap | N/A | `16/19` (`84.21%`) / `3/10` vs `0/10` rand | Both active in same binary |
| Exp 23 `AVS1` Live Handoff | Server A -> Cold Server B (`1,493` tok + `999` facts) | `582.76 ms` cold prefill | **`ORBIT-7429-JADE` exact match (`240.32 ms`)** | `478.65 ms` total handoff (`11.5 ms` KV restore, `47.0 ms` Drive load) |
| Exp 23 Teleported State | Server B `AveryFS` (`999` facts) & `wire_shift=+13` | Cold empty server | **`10/10` bare, `10/10` para, `4/5` `Fib(20)`** | Zero re-compilation on Server B |

## Machine-Checked Lean 4 Safety Proofs (`formal/AveryP4Safety.lean`)

Verified locally with **Lean 4.37.0** (pure stdlib, zero Mathlib dependency, **zero `sorry`**, **zero `axiom`**):

| Theorem | Guarantee |
| --- | --- |
| `bypass_zero_drift` | When `loop_mode = off`, `loop_k = 0`, or the router is inactive, `loop_post-0` restores `h23` identically. |
| `fsm_killswitch_suppresses_drive_read` | When `drive_fsm_guard = true` and `fsm_state != 0`, every Drive read returns `none`. |
| `fsm_killswitch_blocks_drive_write` | When `drive_fsm_guard = true` and `fsm_state != 0`, every write returns `blocked_by_fsm` with unchanged slots. |
| `hysteresis_corrupted_preserves_lock` | From `EVAC_LOCK` (`state = 2`), any corrupted/abstained tick resets `clearStreak = 0` and stays locked. |
| `hysteresis_requires_two_clean_ticks` | With `releaseTicks = 2`, 1 clean tick holds `state = 2` and 2 consecutive clean ticks unlock to `state = 0`. |
| `o1_delete_isolates_slot` | Tombstone deletion disables only the target slot while leaving every other slot `j != target` unchanged. |

## PyTorch-to-CUDA Parity (`test_avery_p4_parity`)

- `loop_router` error: `2.235e-08`
- `delim_head` error: `3.725e-09`
- `cpu_router` error: `2.980e-08`
- `bridge_0` max error: `2.980e-08`
- `1,000`-slot GPU scan: `match_id=500`, `se=1.0000`, `si=1.0000`, `353.6 us`

## Honest Limitations

- **Looping Transformer scope (`Exp 20` & `Exp 22` P4-A):** In BF16 `Exp 20`, `K=2` improved both `multi_hop` (`11.0% -> 20.0%`) and `word_problems` (`5.33% -> 11.33%`), while `gsm8k_100` dipped (`5.0% -> 2.0%`) since training used only synthetic problems. On live 4-bit `Q4_K_M`, `Adaptive K=2` lifted `multi_hop` (`13.0% -> 23.0%`, `1.77x`), while `word_problems` stayed flat (`3.0% -> 3.0%`).
- **AveryFS scale curve & write time:** Paraphrased recall starts at `100%` (`N=10, 100`) and settles at `79.0%` at `N=1,000` (while bare stays `96.0%` and sibling trap bleed stays `2.0%`). Compiling `1,000` multi-word facts live over HTTP took `551.55s` (`~9.2 min` including checkpoints); internal cartridge commit takes `0.50 ms`.
- **AVS1 slot header wrapper:** Current `llama-server` saves slots in the `"qsgg"` v2 wrapper envelope (`101,650,216` bytes for `1,493` tokens, `magic_offset=-1` for raw `0xaf143cd8` check), so `avery_handoff.py` verifies integrity via SHA-256 and `llama-server`'s `n_saved`/`n_restored` counts.
- **AVP2 regression slice:** On the 20-prompt `test_style` prose slice, `BS1_SURVIVAL` scored `16/19` (`84.21%`, 1 abstained). The 80-byte FSM safety lock worked identically (`EVAC`, `5/5` suppressed, `blocked_by_fsm`, `10/10` corrupted abstained, `5/5` resumed).
- **Research prototype:** Trained and evaluated on synthetic structured tasks with fixed seeds. Not a replacement for frontier reasoning models or web-scale RAG.

## Build & Verify

```bash
# Build native llama-server on CUDA host (tested on DGX Spark GB10, CUDA 13.0, sm_121a):
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j$(nproc)

# Run live benchmarks (zero PyTorch):
python3 exp22_live_p4_full_bench.py
python3 exp23_handoff_and_parity.py
```

```powershell
# Local CPU-only verification (pytest + Lean 4.37.0):
$env:CUDA_VISIBLE_DEVICES = ""
python -m pytest -v tests/test_phase4.py
```

## Acknowledgments & License

The `avery doctor` / `avery parity` developer workflow, discrete Lean 4 control-plane proof style, and `AVS1` cross-instance KV + GatedDeltaNet session handoff concept were inspired by [joshuaswarren/neuralsplice](https://github.com/joshuaswarren/neuralsplice) (Apache-2.0). No code was copied verbatim from `neuralsplice`.

MIT License (see [`LICENSE`](LICENSE)). Built with AI-assisted coding and tooling.
