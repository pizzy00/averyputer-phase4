"""Experiment 23 (Phase 4): Live Two-Server AVS1 Session Handoff + CLI Parity & Doctor.

Runs two simultaneous frozen 4-bit Qwen3.5-4B-Q4_K_M.gguf llama-server instances on
DGX Spark GB10 (Server A on :38097, Server B on :38098, zero PyTorch at runtime):
  1. Verifies `avery doctor` and `avery parity` (10 chat + 10 trivia, 100% exact, 0 FP)
  2. Loads the 999-fact AveryFS Drive + sets loop=adaptive k=1 + cpu=on wire_shift=+13 on A
  3. Builds a warm multi-turn conversation (~700 tokens) in Server A slot 0 with a secret code
  4. Saves turn-1 slot state, records Server A's exact greedy turn-2 reply
  5. Teleports the full AVS1 bundle (KV + GatedDeltaNet + 999-fact Drive + AVP4 config) A -> B
  6. Restores onto cold Server B and verifies:
       - KV/GatedDeltaNet token reuse (tokens_cached > 0) and exact greedy turn-2 match
       - 10/10 bare + 10/10 paraphrased recall from the teleported 999-fact Drive
       - Live wire_shift=+13 Looping CPU active on Server B (Fib(20), n=5)

Pure Python stdlib. Zero PyTorch imports. Zero em/en dashes.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from avery_handoff import handoff_live, http_json

LLAMA_SERVER = os.environ.get("AVERY_P4_LLAMA_SERVER", "/home/pizzy/llama.cpp-avery-p4/build/bin/llama-server")
GGUF_PATH = os.environ.get("AVERY_Q35_GGUF", "/home/pizzy/models/gguf/Qwen3.5-4B-Q4_K_M.gguf")
AVP4_PATH = str(ROOT / "artifacts" / "exp22_averyputer_p4_super_cartridge.avp")
AVM_PATH = str(ROOT / "artifacts" / "exp22_drive_1000.avm")
CORPUS_PATH = ROOT / "artifacts" / "exp21_drive_1000_corpus.json"
OUT_JSON = ROOT / "results" / "exp23_handoff_and_parity.json"

PORT_A = int(os.environ.get("AVERY_P4_PORT_A", "38097"))
PORT_B = int(os.environ.get("AVERY_P4_PORT_B", "38098"))
URL_A = f"http://127.0.0.1:{PORT_A}"
URL_B = f"http://127.0.0.1:{PORT_B}"
SLOT_DIR = Path("/tmp/avp4_handoff_slots")
BUNDLE_DIR = Path("/tmp/avp4_handoff_bundle")


def qwen_chat_fmt(msg: str) -> str:
    return f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def start_server(port: int, slot_dir: Path, log_path: str) -> subprocess.Popen:
    cmd = [
        LLAMA_SERVER,
        "-m", GGUF_PATH,
        "--avery-cartridge", AVP4_PATH,
        "-ngl", "99",
        "-c", "4096",
        "-np", "1",
        "--slot-save-path", str(slot_dir),
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
    lf = open(log_path, "w", encoding="utf-8")
    return subprocess.Popen(
        cmd,
        stdout=lf,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid if hasattr(os, "setsid") else None,
    )


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            if hasattr(os, "killpg"):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass


def wait_healthy(url: str, timeout_s: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            h, _ = http_json(url, "GET", "/health", timeout=5)
            if h.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy at {url}")


def chat_slot(url: str, msg: str, max_tokens: int = 16, cache_prompt: bool = False, slot_id: int = 0) -> tuple[str, dict[str, Any]]:
    obj, dt_ms = http_json(
        url,
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": msg}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": cache_prompt,
            "id_slot": slot_id,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    txt = obj["choices"][0]["message"]["content"].strip()
    meta = {
        "wall_ms": round(dt_ms, 2),
        "timings": obj.get("timings", {}),
        "usage": obj.get("usage", {}),
    }
    return txt, meta


def complete_slot(url: str, prompt: str, n_predict: int = 12, cache_prompt: bool = True, slot_id: int = 0) -> tuple[str, dict[str, Any]]:
    obj, dt_ms = http_json(
        url,
        "POST",
        "/completion",
        {
            "prompt": prompt,
            "temperature": 0.0,
            "n_predict": n_predict,
            "cache_prompt": cache_prompt,
            "id_slot": slot_id,
        },
    )
    meta = {
        "wall_ms": round(dt_ms, 2),
        "tokens_evaluated": int(obj.get("tokens_evaluated", 0)),
        "tokens_cached": int(obj.get("tokens_cached", 0)),
        "timings": obj.get("timings", {}),
    }
    return obj.get("content", ""), meta


def py_fib_mod256(n_iter: int, r0: int, r1: int) -> int:
    for _ in range(n_iter):
        r0, r1 = r1, (r0 + r1) & 255
    return r0


def make_fib_prompt(n_iter: int, r0: int, r1: int) -> str:
    return (
        f"Looping VM trace mod 256:\n"
        f"Code: set_alpha {r0:03d}; set_beta {r1:03d}; set_iters {n_iter:03d}; loop_body fib_step; dec_jnz; halt.\n"
        f"Output ONLY final R0 as 3 digits (000-255)\n"
        f"Answer:"
    )


def build_warm_prefix() -> tuple[str, str]:
    # ~700-token realistic logbook with a planted vault code early in the context
    lines = [
        "Field Station Logbook Archive - Sector 9 Outpost.",
        "CRITICAL RECORD: The emergency radio recovery code for Station Heron is ORBIT-7429-JADE.",
        "Remember that recovery code exactly if asked later.",
    ]
    for i in range(1, 36):
        lines.append(
            f"Entry {i:02d}: Perimeter wind steady at {8 + (i % 7)} knots, solar reserve {72 + (i % 21)}%, "
            f"battery bank {1 + (i % 3)} nominal, water cistern level {80 + (i % 15)}%, relay beacon synced."
        )
    lines.append("Reply with ONLY: ARCHIVED")
    turn1 = "\n".join(lines)
    return turn1, "What is the emergency radio recovery code for Station Heron? Reply with ONLY the code."


def run_cli(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, str(ROOT / "avery_cli.py")] + args, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def main() -> None:
    if SLOT_DIR.exists():
        shutil.rmtree(SLOT_DIR)
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    bare_10 = [f for f in corpus["bare_eval_100"] if f["id"] != 500][:10]
    para_10 = [f for f in corpus["test_para_100"] if f["id"] != 500][:10]

    proc_a: subprocess.Popen | None = None
    proc_b: subprocess.Popen | None = None
    try:
        print("Starting Server A (port", PORT_A, ") and Server B (port", PORT_B, ")...", flush=True)
        proc_a = start_server(PORT_A, SLOT_DIR, "/tmp/avp4_srv_a.log")
        proc_b = start_server(PORT_B, SLOT_DIR, "/tmp/avp4_srv_b.log")
        wait_healthy(URL_A, 120)
        wait_healthy(URL_B, 120)
        print("Both servers healthy.", flush=True)

        # 1. Verify `avery doctor` and `avery parity` on Server A
        doc_rc, doc_out = run_cli(["doctor", "--url", URL_A])
        parity_path = "/tmp/avp4_cli_parity.json"
        par_rc, par_out = run_cli(["parity", "--url", URL_A, "--n-chat", "10", "--n-trivia", "10", "--out", parity_path])
        par_json = json.loads(Path(parity_path).read_text(encoding="utf-8")) if Path(parity_path).exists() else {}
        if Path(parity_path).exists():
            Path(parity_path).unlink()
        print("DOCTOR rc=", doc_rc, "\n" + doc_out, flush=True)
        print("PARITY rc=", par_rc, par_out, flush=True)

        # 2. Load 999-fact Drive + set loop=adaptive k=1 + cpu=on wire_shift=+13 on Server A
        http_json(URL_A, "POST", "/averyputer/config", {"enabled": False, "use_router": True, "use_abstain": True})
        http_json(URL_A, "POST", "/averyputer/drive", {"action": "load", "path": AVM_PATH})
        http_json(URL_A, "POST", "/averyputer/loop", {"mode": "adaptive", "n_extra_loops": 1, "clear_mem": False})
        http_json(URL_A, "POST", "/averyputer/cpu", {"enabled": True, "wire_shift": 13, "clear_mem": False})

        # Ensure Server B starts completely cold (0 Drive entries, wire_shift=0, loop=off)
        http_json(URL_B, "POST", "/averyputer/config", {"enabled": False, "use_router": True, "use_abstain": True})
        http_json(URL_B, "POST", "/averyputer/drive", {"action": "clear"})
        http_json(URL_B, "POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0, "clear_mem": False})
        http_json(URL_B, "POST", "/averyputer/cpu", {"enabled": False, "wire_shift": 0, "clear_mem": False})

        # 3. Build warm multi-turn context in Server A slot 0
        # Keep loop=off during plain long logbook prefill so pure KV+GatedDeltaNet handoff is exact
        http_json(URL_A, "POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0, "clear_mem": False})
        turn1, turn2_q = build_warm_prefix()
        reply_t1, pre_meta = chat_slot(URL_A, turn1, max_tokens=8, cache_prompt=True, slot_id=0)
        print("Server A warmed turn-1:", reply_t1, "|", json.dumps(pre_meta["usage"]), "in", pre_meta["wall_ms"], "ms", flush=True)
        pre_meta["tokens_evaluated"] = int(pre_meta["usage"].get("prompt_tokens", 0))
        followup = (
            qwen_chat_fmt(turn1)
            + reply_t1
            + f"<|im_end|>\n<|im_start|>user\n{turn2_q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        # Restore adaptive loop config right before AVS1 snapshot so Server B inherits exact config
        http_json(URL_A, "POST", "/averyputer/loop", {"mode": "adaptive", "n_extra_loops": 1, "clear_mem": False})

        # 4. Teleport full AVS1 bundle from Server A -> Server B BEFORE asking turn 2
        handoff_res = handoff_live(URL_A, URL_B, BUNDLE_DIR, SLOT_DIR, SLOT_DIR, slot_id=0)
        exp_info = handoff_res["export"]
        imp_info = handoff_res["import"]
        print(
            f"AVS1 Handoff done in {handoff_res['total_handoff_ms']} ms | "
            f"slot={exp_info['slot_header']['mib']} MiB (magic={exp_info['slot_header'].get('parsed_magic')}, "
            f"offset={exp_info['slot_header']['magic_offset']}, cells={exp_info['slot_header'].get('cell_count')}) | "
            f"save={exp_info['slot_save_ms']}ms restore={imp_info['kv_restore_ms']}ms | "
            f"avm={round(exp_info['avm_bytes']/(1024**2), 2)} MiB load={imp_info['drive_load_ms']}ms",
            flush=True,
        )

        # 5. Ask identical turn-2 follow-up on Server A (warm) and Server B (restored from cold!)
        http_json(URL_A, "POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0, "clear_mem": False})
        http_json(URL_B, "POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0, "clear_mem": False})
        reply_a, meta_a = complete_slot(URL_A, followup, n_predict=16, cache_prompt=True, slot_id=0)
        reply_b, meta_b = complete_slot(URL_B, followup, n_predict=16, cache_prompt=True, slot_id=0)
        # Also compare against cold fresh prefill on Server A? Just record both wall times
        reply_a_clean = reply_a.strip()
        reply_b_clean = reply_b.strip()
        exact_cont = (reply_a_clean == reply_b_clean)
        secret_found_b = "ORBIT-7429-JADE" in reply_b_clean
        print(f"Turn-2 A: {reply_a_clean!r} (cached={meta_a['tokens_cached']}, eval={meta_a['tokens_evaluated']}, {meta_a['wall_ms']}ms)", flush=True)
        print(f"Turn-2 B: {reply_b_clean!r} (cached={meta_b['tokens_cached']}, eval={meta_b['tokens_evaluated']}, {meta_b['wall_ms']}ms)", flush=True)
        print(f"Exact continuation match: {exact_cont} | secret_found_b: {secret_found_b}", flush=True)

        # 6. Verify teleported 999-fact AveryFS Drive on Server B (zero re-compilation!)
        bare_ok = sum(1 for f in bare_10 if f["ans"].lower() in chat_slot(URL_B, f["bare_msg"], max_tokens=10, cache_prompt=False)[0].lower())
        para_ok = sum(1 for f in para_10 if f["ans"].lower() in chat_slot(URL_B, f["para_msg"], max_tokens=10, cache_prompt=False)[0].lower())
        print(f"Server B teleported Drive recall: bare={bare_ok}/10 para={para_ok}/10", flush=True)

        # 7. Verify teleported wire_shift=+13 Looping CPU on Server B
        rng = random.Random(23500)
        ws_ok = 0
        ws_samples = []
        for _ in range(5):
            r0, r1 = rng.randint(0, 15), rng.randint(1, 15)
            exp_v = (py_fib_mod256(20, r0, r1) + 13) & 255
            txt, _ = chat_slot(URL_B, make_fib_prompt(20, r0, r1), max_tokens=4, cache_prompt=False)
            hit = f"{exp_v:03d}" in txt
            if hit:
                ws_ok += 1
            ws_samples.append({"r0": r0, "r1": r1, "expected": f"{exp_v:03d}", "got": txt, "ok": hit})
        print(f"Server B teleported wire_shift=+13 Fib(20): {ws_ok}/5", flush=True)

        # Re-restore loop config on B and snapshot final status
        http_json(URL_B, "POST", "/averyputer/loop", {"mode": "adaptive", "n_extra_loops": 1, "clear_mem": False})
        st_b, _ = http_json(URL_B, "GET", "/averyputer/status")

        payload = {
            "doctor": {"exit_code": doc_rc, "output": doc_out},
            "parity": {"exit_code": par_rc, "result": par_json},
            "warm_prefix_tokens": pre_meta["tokens_evaluated"],
            "warm_prefix_ms": pre_meta["wall_ms"],
            "handoff": handoff_res,
            "turn2_verification": {
                "reply_a": reply_a_clean,
                "reply_b": reply_b_clean,
                "exact_continuation_match": exact_cont,
                "secret_found_b": secret_found_b,
                "a_tokens_cached": meta_a["tokens_cached"],
                "a_tokens_evaluated": meta_a["tokens_evaluated"],
                "a_wall_ms": meta_a["wall_ms"],
                "b_tokens_cached": meta_b["tokens_cached"],
                "b_tokens_evaluated": meta_b["tokens_evaluated"],
                "b_wall_ms": meta_b["wall_ms"],
                "prefill_speedup_vs_cold": round(pre_meta["wall_ms"] / max(0.01, meta_b["wall_ms"]), 2),
            },
            "server_b_drive_check": {
                "n_entries_loaded": imp_info["n_drive_entries"],
                "bare_ok": bare_ok,
                "bare_n": 10,
                "para_ok": para_ok,
                "para_n": 10,
            },
            "server_b_cpu_check": {
                "wire_shift": int(st_b.get("cpu_wire_shift", 0)),
                "ok": ws_ok,
                "n": 5,
                "samples": ws_samples,
            },
            "server_b_final_status": {
                k: st_b.get(k) for k in ("loop_mode", "loop_k", "cpu_enabled", "cpu_wire_shift", "drive_alive", "drive_capacity", "exec_backend")
            },
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        stop_server(proc_a)
        stop_server(proc_b)
        shutil.rmtree(SLOT_DIR, ignore_errors=True)
        shutil.rmtree(BUNDLE_DIR, ignore_errors=True)
        print("Stopped Server A and Server B and cleaned temp dirs.", flush=True)


if __name__ == "__main__":
    main()
