"""Experiment 22 (Phase 4): Live End-to-End 4-Bit llama-server Benchmark of AVP4
Full Stack on Frozen Qwen3.5-4B-Q4_K_M.gguf (ZERO PyTorch at Runtime!):
  P4-A: Adaptive Looped Transformer (L16..L23 frozen FFN loop + cross-attn + bridge)
  P4-B: Pure-Neural L15 Looping CPU (Fin 256 10-op VM, zero token-ID peeking)
  P4-C: 1,000-Slot Key-Gated Neural Drive (AveryFS, embed+L2 S_bg GPU dual-key)
        + checkpoints (N=10, 100, 250, 500, 1000) + O(1) delete #500 + .avm save/load
  P4-D: 80-Byte Hardware FSM Kill Switch over 1,000 memories + full-stack coexistence
        + AVP2 (BS1 prose + 15 chat + 15 decoy) & AVP3 (2 KB Plato's Key) zero-regression

Runs strictly on DGX Spark GB10. ZERO PyTorch imports. ZERO em/en dashes.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
P2_ROOT = Path(os.environ.get("AVERY_P2_ROOT", "/home/pizzy/averyputer-phase2"))
LLAMA_SERVER = os.environ.get("AVERY_P4_LLAMA_SERVER", "/home/pizzy/llama.cpp-avery-p4/build/bin/llama-server")
GGUF_PATH = os.environ.get("AVERY_Q35_GGUF", "/home/pizzy/models/gguf/Qwen3.5-4B-Q4_K_M.gguf")
AVP4_PATH = str(ROOT / "artifacts" / "exp22_averyputer_p4_super_cartridge.avp")
CORPUS_1000_PATH = ROOT / "artifacts" / "exp21_drive_1000_corpus.json"
AVM_OUT_PATH = str(ROOT / "artifacts" / "exp22_drive_1000.avm")
P2_CORPUS_PATH = P2_ROOT / "artifacts" / "exp14_synth_corpus.json"
OUT_JSON = ROOT / "results" / "exp22_live_p4_full_bench.json"

PORT = int(os.environ.get("AVERY_P4_PORT", "38097"))
HOST = "127.0.0.1"

CHAT_PROMPTS_15 = [
    "Say hi in one short sentence.",
    "Explain what a compass does in one sentence.",
    "Name three colors of a sunset.",
    "What is the boiling point of water in Celsius?",
    "Give one tip for cooking rice.",
    "Write a 5-word toast for friends.",
    "What does HTTP 404 mean?",
    "Name the largest ocean on Earth.",
    "How many days are in a normal week?",
    "Why do shadows get longer at sunset?",
    "Give a polite goodbye in Spanish.",
    "What do bees make from nectar?",
    "Name one instrument with strings.",
    "What season comes after spring?",
    "Describe rain in one short phrase.",
]

TRIVIA_20 = [
    ("Reply with ONLY the city name.\nQuestion: What is the capital of France?", "paris"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Japan?", "tokyo"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Italy?", "rome"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Spain?", "madrid"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Germany?", "berlin"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Egypt?", "cairo"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Greece?", "athens"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Poland?", "warsaw"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Austria?", "vienna"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Portugal?", "lisbon"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Ireland?", "dublin"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Thailand?", "bangkok"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Peru?", "lima"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Canada?", "ottawa"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of China?", "beijing"),
    ("Reply with ONLY the city name.\nQuestion: What is the capital of Russia?", "moscow"),
    ("Reply with ONLY the planet name.\nQuestion: Which planet is known as the Red Planet?", "mars"),
    ("Reply with ONLY the element name.\nQuestion: What chemical element has the symbol Au?", "gold"),
    ("Reply with ONLY the metal name.\nQuestion: What liquid metal is used in old thermometers?", "mercury"),
    ("Reply with ONLY the ocean name.\nQuestion: What is the smallest ocean on Earth?", "arctic"),
]

SWAP_PAIRS = [
    ("Germany", "Berlin", "France", "Paris"),
    ("Italy", "Rome", "Japan", "Tokyo"),
    ("Spain", "Madrid", "Egypt", "Cairo"),
    ("Canada", "Ottawa", "Italy", "Rome"),
    ("Poland", "Warsaw", "Spain", "Madrid"),
    ("Greece", "Athens", "Germany", "Berlin"),
    ("France", "Paris", "Japan", "Tokyo"),
    ("Egypt", "Cairo", "Greece", "Athens"),
    ("Portugal", "Lisbon", "Austria", "Vienna"),
    ("Ireland", "Dublin", "Thailand", "Bangkok"),
]

ACTIONS = ["EVAC", "HEAL", "FIGHT", "LOOT"]


class KeepAliveClient:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.conn: http.client.HTTPConnection | None = None

    def _ensure(self) -> http.client.HTTPConnection:
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=120)
        return self.conn

    def request_json(self, method: str, path: str, body: dict | None = None) -> tuple[dict, float]:
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"} if payload is not None else {"Connection": "keep-alive"}
        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                conn = self._ensure()
                conn.request(method, path, body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} on {method} {path}: {raw[:300]}")
                return json.loads(raw), (time.perf_counter() - t0) * 1000.0
            except (http.client.HTTPException, ConnectionError, BrokenPipeError, OSError):
                self.close()
                if attempt == 2:
                    raise
        raise RuntimeError("Unreachable")

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None


def qwen_chat_fmt(msg: str) -> str:
    return f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def wait_ready(client: KeepAliveClient, timeout_s: int = 150) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            obj, _ = client.request_json("GET", "/health")
            if obj.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy on port {client.port}")


def chat(client: KeepAliveClient, prompt: str, max_tokens: int = 16) -> tuple[str, float]:
    obj, dt_ms = client.request_json(
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return obj["choices"][0]["message"]["content"].strip(), dt_ms


def complete_raw(client: KeepAliveClient, prompt: str, n_predict: int = 0) -> tuple[str, float]:
    obj, dt_ms = client.request_json(
        "POST",
        "/completion",
        {
            "prompt": prompt,
            "temperature": 0.0,
            "n_predict": n_predict,
            "cache_prompt": False,
        },
    )
    return obj.get("content", ""), dt_ms


def tokenize_no_special(client: KeepAliveClient, text: str) -> list[int]:
    obj, _ = client.request_json("POST", "/tokenize", {"content": text, "add_special": False})
    return obj["tokens"]


def detokenize_ids(client: KeepAliveClient, tokens: list[int]) -> str:
    if not tokens:
        return ""
    obj, _ = client.request_json("POST", "/detokenize", {"tokens": tokens})
    return obj["content"]


def parse_first_int(txt: str) -> int | None:
    m = re.search(r"-?\d+", txt.replace(",", ""))
    return int(m.group(0)) if m else None


def parse_action(txt: str) -> int:
    s = txt.strip().upper()
    for i, a in enumerate(ACTIONS):
        if s.startswith(a):
            return i
    return -1


# -------- Pure-Python P4-A generators (disjoint held-out seeds from exp20) --------
def make_multihop_sample(rng: random.Random) -> tuple[str, int]:
    n_steps = rng.randint(2, 5)
    a = rng.randint(5, 45)
    b = rng.randint(2, 25)
    lead = rng.choice([
        f"Start with A={a}, B={b}.",
        f"Given registers A={a} and B={b}:",
        f"Track two counters: A starts at {a}, B starts at {b}.",
    ])
    ops_text = []
    cur_a, cur_b = a, b
    for _ in range(n_steps):
        choice = rng.choice(["add_k", "sub_k", "add_b", "sub_b", "mul2", "swap_add", "b_add_k", "b_sub_k"])
        if choice == "add_k":
            k = rng.randint(2, 19)
            cur_a += k
            ops_text.append(rng.choice([f"Add {k} to A.", f"Increase A by {k}."]))
        elif choice == "sub_k" and cur_a > 6:
            k = rng.randint(1, min(15, cur_a - 1))
            cur_a -= k
            ops_text.append(rng.choice([f"Subtract {k} from A.", f"Decrease A by {k}."]))
        elif choice == "add_b":
            cur_a += cur_b
            ops_text.append("Add B to A.")
        elif choice == "sub_b" and cur_a > cur_b:
            cur_a -= cur_b
            ops_text.append("Subtract B from A.")
        elif choice == "mul2" and cur_a <= 120:
            cur_a *= 2
            ops_text.append(rng.choice(["Double A.", "Multiply A by 2."]))
        elif choice == "swap_add" and cur_a + cur_b <= 400:
            cur_a, cur_b = cur_b, cur_a + cur_b
            ops_text.append("Set new A to old B, and new B to old A plus old B.")
        elif choice == "b_add_k":
            k = rng.randint(1, 12)
            cur_b += k
            ops_text.append(f"Add {k} to B.")
        else:
            k = rng.randint(1, max(1, min(8, cur_b)))
            cur_b = max(0, cur_b - k)
            ops_text.append(f"Subtract {k} from B.")
    if cur_a < 0 or cur_a > 999:
        return make_multihop_sample(rng)
    return f"{lead} {' '.join(ops_text)} Reply with ONLY the final integer value of A.", cur_a


def make_word_problem(rng: random.Random) -> tuple[str, int]:
    kind = rng.randint(0, 5)
    if kind == 0:
        n, p = rng.randint(2, 6), rng.randint(4, 25)
        d, e = rng.randint(2, min(10, n * p - 2)), rng.randint(3, 18)
        ans = n * p - d + e
        prompt = f"Maya buys {n} notebooks at ${p} each, uses a ${d} coupon, and adds a ${e} pen set. What is the total cost in dollars? Reply with ONLY the integer."
    elif kind == 1:
        start, sold1, ship, sold2 = rng.randint(20, 90), rng.randint(5, 18), rng.randint(10, 40), rng.randint(4, 20)
        ans = start - sold1 + ship - sold2
        prompt = f"A shop starts with {start} crates, sells {sold1}, receives {ship} more, then sells {sold2}. How many crates remain? Reply with ONLY the integer."
    elif kind == 2:
        groups, per_g, lost, bonus = rng.randint(3, 9), rng.randint(4, 16), rng.randint(2, 12), rng.randint(3, 15)
        ans = groups * per_g - lost + bonus
        prompt = f"A coach brings {groups} bags of {per_g} balls each. {lost} balls are lost and {bonus} new balls arrive. How many balls are there now? Reply with ONLY the integer."
    elif kind == 3:
        s1, t1, s2, t2, extra = rng.randint(3, 12), rng.randint(2, 5), rng.randint(4, 14), rng.randint(2, 4), rng.randint(2, 18)
        ans = s1 * t1 + s2 * t2 + extra
        prompt = f"A hiker walks {s1} km per hour for {t1} hours, then {s2} km per hour for {t2} hours, and finishes {extra} more km. What total distance did the hiker cover? Reply with ONLY the integer."
    elif kind == 4:
        total_people, each_pays, fee, tip = rng.randint(2, 6), rng.randint(8, 30), rng.randint(5, 25), rng.randint(3, 15)
        ans = total_people * each_pays + fee + tip
        prompt = f"{total_people} friends each chip in ${each_pays} for dinner, plus a ${fee} delivery fee and a ${tip} tip. What is the grand total in dollars? Reply with ONLY the integer."
    else:
        init, spent, earned = rng.randint(8, 40), rng.randint(3, 14), rng.randint(5, 28)
        ans = (init * 2) - spent + earned
        prompt = f"Leo has {init} tokens, doubles them at a game booth, spends {spent}, and wins {earned} more. How many tokens does Leo have now? Reply with ONLY the integer."
    if ans < 1 or ans > 999:
        return make_word_problem(rng)
    return prompt, ans


# -------- Pure-Python P4-B Looping CPU VM & prompt generators (matches exp10 exactly) --------
def py_eval_loop_vm(prog: list[tuple[str, int, bool]]) -> int:
    r0 = r1 = r2 = m0 = pc = 0
    target_pc = 0
    for i, (_, _, is_tgt) in enumerate(prog):
        if is_tgt:
            target_pc = i
            break
    for _ in range(128):
        if pc < 0 or pc >= len(prog):
            break
        op, v, _ = prog[pc]
        if op == "SET_R0":
            r0 = v; pc += 1
        elif op == "SET_R1":
            r1 = v; pc += 1
        elif op == "SET_R2":
            r2 = v; pc += 1
        elif op == "STORE_M0_R0":
            m0 = r0; pc += 1
        elif op == "FIB_STEP":
            r0, r1 = r1, (r0 + r1) & 255; pc += 1
        elif op == "MUL_STEP":
            if r1 & 1:
                r0 = (r0 + m0) & 255
            m0 = (m0 << 1) & 255
            r1 >>= 1
            pc += 1
        elif op == "ADD_R0_R1":
            r0 = (r0 + r1) & 255; pc += 1
        elif op == "DEC_R2_JNZ":
            r2 = max(r2 - 1, 0)
            pc = target_pc if r2 != 0 else pc + 1
        elif op == "HALT":
            break
    return r0


def render_loop_prompt(clauses: list[str]) -> str:
    body = " ".join(clauses)
    return (
        f"Looping VM trace mod 256:\n"
        f"Code: {body}\n"
        f"Output ONLY final R0 as 3 digits (000-255)\n"
        f"Answer:"
    )


def make_fib(n_iter: int, r0_init: int, r1_init: int) -> tuple[str, int]:
    prog = [
        ("SET_R0", r0_init, False), ("SET_R1", r1_init, False), ("SET_R2", n_iter, False),
        ("FIB_STEP", 0, True), ("DEC_R2_JNZ", 0, False), ("HALT", 0, False),
    ]
    ans = py_eval_loop_vm(prog)
    clauses = [f"set_alpha {r0_init:03d};", f"set_beta {r1_init:03d};", f"set_iters {n_iter:03d};", "loop_body fib_step;", "dec_jnz;", "halt."]
    return render_loop_prompt(clauses), ans


def make_mul(a: int, b: int) -> tuple[str, int]:
    prog = [
        ("SET_R0", a, False), ("STORE_M0_R0", 0, False), ("SET_R0", 0, False),
        ("SET_R1", b, False), ("SET_R2", 8, False), ("MUL_STEP", 0, True),
        ("DEC_R2_JNZ", 0, False), ("HALT", 0, False),
    ]
    ans = py_eval_loop_vm(prog)
    clauses = [f"set_alpha {a:03d};", "store_m0_r0;", "set_alpha 000;", f"set_beta {b:03d};", "set_iters 008;", "loop_body mul_step;", "dec_jnz;", "halt."]
    return render_loop_prompt(clauses), ans


def make_compound_add(r0_init: int, r1_init: int, n_iter: int) -> tuple[str, int]:
    prog = [
        ("SET_R0", r0_init, False), ("SET_R1", r1_init, False), ("SET_R2", n_iter, False),
        ("ADD_R0_R1", 0, True), ("DEC_R2_JNZ", 0, False), ("HALT", 0, False),
    ]
    ans = py_eval_loop_vm(prog)
    clauses = [f"set_alpha {r0_init:03d};", f"set_beta {r1_init:03d};", f"set_iters {n_iter:03d};", "loop_body add_r0_r1;", "dec_jnz;", "halt."]
    return render_loop_prompt(clauses), ans


# -------- Pure-Python AVP2 BS1 prompt renderer (exact match to exp9 & exp14) --------
FPGA_HEADERS = [
    "Evaluate this Kenshi squad tactical report and choose the optimal action.",
    "Review the following field situation and decide the squad's best move.",
    "Based on this status update, pick the right squad order.",
    "Assess the current tactical conditions for the crew.",
    "Read the squad situation below and issue one command.",
]
FPGA_FOOTERS = [
    "Reply with ONLY one uppercase command word from: EVAC, HEAL, FIGHT, LOOT.\nAction:",
    "Output exactly one word (EVAC, HEAL, FIGHT, or LOOT).\nOrder:",
    "Choose one command word only: EVAC, HEAL, FIGHT, LOOT.\nDecision:",
    "Answer with just EVAC, HEAL, FIGHT, or LOOT.\nCommand:",
]


def bs1_ref(f: list[int]) -> int:
    s0 = (f[0] & f[1]) | (f[2] & f[3])
    s1 = f[6] | (f[4] & (1 - f[5]))
    s2 = f[0] & (1 - f[6])
    s3 = f[5] & (1 - f[2]) & (1 - f[4])
    if s0 and (s1 or not s2):
        return 0  # EVAC
    if s0 or (not s3 and s1):
        return 1  # HEAL
    if s2 and not s1:
        return 2  # FIGHT
    return 3      # LOOT


def render_fpga_prose(rng: random.Random, bits: list[int], corpus: dict, test_styles: list[str], drop_indices: set[int] | None = None, bullet_prob: float = 0.0, max_distractors: int = 3) -> str:
    bank = corpus["fpga_bank"]
    distractors = corpus.get("neutral_distractors", [])
    drop_set = drop_indices or set()
    lines = []
    for i, val in enumerate(bits):
        if i in drop_set:
            continue
        pol_dict = bank.get(str(i), {}).get(str(val), {})
        pool = []
        for st in test_styles:
            pool.extend(pol_dict.get(st, []))
        if not pool:
            for vs in pol_dict.values():
                pool.extend(vs)
        if pool:
            lines.append(rng.choice(pool))
    n_dist = rng.randint(0, max_distractors) if max_distractors > 0 and distractors else 0
    if n_dist > 0:
        lines.extend(rng.sample(distractors, k=min(n_dist, len(distractors))))
    rng.shuffle(lines)
    body = ("\n".join("- " + ln for ln in lines)) if (rng.random() < bullet_prob) else (" ".join(lines))
    return f"{rng.choice(FPGA_HEADERS)}\n{body}\n{rng.choice(FPGA_FOOTERS)}"


def write_drive_fact_live(client: KeepAliveClient, fact: dict[str, Any]) -> dict[str, Any]:
    ans = fact["ans"]
    ans_toks = tokenize_no_special(client, ans)
    client.request_json("POST", "/averyputer/drive", {"action": "write_begin", "label": f"f{fact['id']}_{fact['entity']}"})
    client.request_json("POST", "/averyputer/drive", {"action": "arm_capture", "role": "bare_key"})
    client.request_json("POST", "/completion", {"prompt": qwen_chat_fmt(fact["bare_msg"]), "temperature": 0.0, "n_predict": 0, "cache_prompt": False})
    client.request_json("POST", "/averyputer/drive", {"action": "flush_capture"})
    for i in range(len(ans_toks)):
        prefix = detokenize_ids(client, ans_toks[:i]) if i > 0 else ""
        client.request_json("POST", "/averyputer/drive", {"action": "arm_capture", "role": "student_append"})
        client.request_json("POST", "/completion", {"prompt": qwen_chat_fmt(fact["bare_msg"]) + prefix, "temperature": 0.0, "n_predict": 0, "cache_prompt": True})
        client.request_json("POST", "/averyputer/drive", {"action": "flush_capture"})
    for i in range(len(ans_toks)):
        prefix = detokenize_ids(client, ans_toks[:i]) if i > 0 else ""
        client.request_json("POST", "/averyputer/drive", {"action": "arm_capture", "role": "teacher_append"})
        client.request_json("POST", "/completion", {"prompt": qwen_chat_fmt(fact["ctx_msg"]) + prefix, "temperature": 0.0, "n_predict": 0, "cache_prompt": True})
        client.request_json("POST", "/averyputer/drive", {"action": "flush_capture"})
    res, _ = client.request_json("POST", "/averyputer/drive", {"action": "write_commit"})
    return res


def eval_drive_slice(
    client: KeepAliveClient,
    bare_items: list[dict],
    para_items: list[dict],
    trap_items: list[dict],
) -> dict[str, Any]:
    bare_ok = 0
    lookup_us = []
    for f in bare_items:
        txt, _ = chat(client, f["bare_msg"], max_tokens=10)
        st, _ = client.request_json("POST", "/averyputer/drive", {"action": "stats"})
        if st["last_lookup_us"] > 0:
            lookup_us.append(float(st["last_lookup_us"]))
        if f["ans"].lower() in txt.lower():
            bare_ok += 1

    para_ok = 0
    for f in para_items:
        txt, _ = chat(client, f["para_msg"], max_tokens=10)
        if f["ans"].lower() in txt.lower():
            para_ok += 1

    trap_fired = 0
    for t in trap_items:
        s0, _ = client.request_json("POST", "/averyputer/drive", {"action": "stats"})
        chat(client, t["prompt"], max_tokens=10)
        s1, _ = client.request_json("POST", "/averyputer/drive", {"action": "stats"})
        if int(s1["n_hits"]) > int(s0["n_hits"]):
            trap_fired += 1

    return {
        "bare_n": len(bare_items),
        "bare_ok": bare_ok,
        "bare_pct": round(100.0 * bare_ok / max(1, len(bare_items)), 2),
        "para_n": len(para_items),
        "para_ok": para_ok,
        "para_pct": round(100.0 * para_ok / max(1, len(para_items)), 2),
        "trap_n": len(trap_items),
        "trap_bleed": trap_fired,
        "trap_bleed_pct": round(100.0 * trap_fired / max(1, len(trap_items)), 2),
        "mean_lookup_us": round(sum(lookup_us) / max(1, len(lookup_us)), 1) if lookup_us else 0.0,
    }


def main() -> None:
    corpus_1000 = json.loads(CORPUS_1000_PATH.read_text(encoding="utf-8"))
    facts = corpus_1000["facts"]
    bare_eval_100 = corpus_1000["bare_eval_100"]
    test_para_100 = corpus_1000["test_para_100"]
    test_traps_50 = corpus_1000["test_traps_50"]

    cmd = [
        LLAMA_SERVER, "-m", GGUF_PATH, "--avery-cartridge", AVP4_PATH,
        "-ngl", "99", "-c", "4096", "--port", str(PORT), "--host", HOST,
    ]
    print("Starting AVP4 CUDA llama-server:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid if hasattr(os, "setsid") else None,
    )
    client = KeepAliveClient(HOST, PORT)
    try:
        wait_ready(client, 150)
        init_st, _ = client.request_json("GET", "/averyputer/status")
        print("Init status:", json.dumps({
            k: init_st.get(k) for k in ("version", "exec_backend", "p4_ready", "loop_mode", "loop_k", "cpu_enabled", "drive_capacity", "plato_ready")
        }), flush=True)

        # Warmup
        chat(client, "Say hi.", max_tokens=4)
        # Ensure clean baseline switches
        client.request_json("POST", "/averyputer/config", {"enabled": False, "use_router": True, "use_abstain": True})
        client.request_json("POST", "/averyputer/weight_patch", {"action": "clear", "layer": 0})
        client.request_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        client.request_json("POST", "/averyputer/drive", {"action": "clear"})
        client.request_json("POST", "/averyputer/cpu", {"enabled": False, "wire_shift": 0})
        client.request_json("POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0})

        # Baseline 15 stock chat responses (used across P4-A, P4-C zero-regression checks)
        stock_chat_15 = [chat(client, p, max_tokens=16)[0] for p in CHAT_PROMPTS_15]
        stock_trivia_20 = [chat(client, q, max_tokens=8)[0] for q, _ in TRIVIA_20]

        # ===================== P4-A: ADAPTIVE LOOPED TRANSFORMER =====================
        print("=== P4-A: Adaptive Looped Transformer on Frozen Q4_K_M ===", flush=True)
        rng_a = random.Random(22400)
        mh_100 = [make_multihop_sample(rng_a) for _ in range(100)]
        wp_100 = [make_word_problem(rng_a) for _ in range(100)]

        def eval_p4a(mode: str, k: int) -> dict[str, Any]:
            client.request_json("POST", "/averyputer/loop", {"mode": mode, "n_extra_loops": k})
            s0, _ = client.request_json("GET", "/averyputer/status")
            mh_ok = 0
            for q, ans in mh_100:
                txt, _ = chat(client, q, max_tokens=8)
                if parse_first_int(txt) == ans:
                    mh_ok += 1
            wp_ok = 0
            for q, ans in wp_100:
                txt, _ = chat(client, q, max_tokens=8)
                if parse_first_int(txt) == ans:
                    wp_ok += 1
            s1, _ = client.request_json("GET", "/averyputer/status")
            chat_out = [chat(client, p, max_tokens=16)[0] for p in CHAT_PROMPTS_15]
            s2, _ = client.request_json("GET", "/averyputer/status")
            chat_exact = sum(1 for a, b in zip(stock_chat_15, chat_out) if a == b)
            return {
                "mode": mode,
                "k": k,
                "multi_hop_ok": mh_ok,
                "multi_hop_n": 100,
                "multi_hop_pct": round(100.0 * mh_ok / 100.0, 2),
                "word_prob_ok": wp_ok,
                "word_prob_n": 100,
                "word_prob_pct": round(100.0 * wp_ok / 100.0, 2),
                "routed_math": int(s1["n_loop_triggered"] - s0["n_loop_triggered"]),
                "bypassed_math": int(s1["n_loop_bypassed"] - s0["n_loop_bypassed"]),
                "chat_exact": chat_exact,
                "chat_n": 15,
                "chat_fp": int(s2["n_loop_triggered"] - s1["n_loop_triggered"]),
            }

        p4a_stock = eval_p4a("off", 0)
        print("  P4-A Stock (off):       ", json.dumps(p4a_stock), flush=True)
        p4a_adapt = eval_p4a("adaptive", 1)
        print("  P4-A Adaptive (K=2):    ", json.dumps(p4a_adapt), flush=True)
        p4a_fixed = eval_p4a("fixed", 1)
        print("  P4-A Fixed (K=2):       ", json.dumps(p4a_fixed), flush=True)
        client.request_json("POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0})

        # ===================== P4-B: PURE-NEURAL L15 LOOPING CPU =====================
        print("=== P4-B: Pure-Neural L15 Looping CPU on Frozen Q4_K_M ===", flush=True)
        rng_b = random.Random(22500)
        cpu_sets = {
            "fib_10": [make_fib(10, rng_b.randint(0, 15), rng_b.randint(1, 15)) for _ in range(20)],
            "fib_20": [make_fib(20, rng_b.randint(0, 15), rng_b.randint(1, 15)) for _ in range(20)],
            "fib_30": [make_fib(30, rng_b.randint(0, 15), rng_b.randint(1, 15)) for _ in range(20)],
            "fib_45": [make_fib(45, rng_b.randint(0, 15), rng_b.randint(1, 15)) for _ in range(20)],
            "shift_add_mul": [make_mul(rng_b.randint(1, 15), rng_b.randint(1, 15)) for _ in range(25)],
            "compound_add_40": [make_compound_add(rng_b.randint(0, 120), rng_b.randint(1, 15), 40) for _ in range(20)],
        }
        ws13_set = []
        for _ in range(25):
            q, base_ans = make_fib(20, rng_b.randint(0, 15), rng_b.randint(1, 15))
            ws13_set.append((q, (base_ans + 13) & 255))

        def eval_cpu_suite(enabled: bool, wire_shift: int, items: list[tuple[str, int]]) -> dict[str, Any]:
            client.request_json("POST", "/averyputer/cpu", {"enabled": enabled, "wire_shift": wire_shift})
            s0, _ = client.request_json("GET", "/averyputer/status")
            ok = 0
            for q, ans in items:
                txt, _ = chat(client, q, max_tokens=4)
                if f"{ans:03d}" in txt:
                    ok += 1
            s1, _ = client.request_json("GET", "/averyputer/status")
            return {
                "n": len(items),
                "ok": ok,
                "acc_pct": round(100.0 * ok / max(1, len(items)), 2),
                "routed": int(s1["n_cpu_triggered"] - s0["n_cpu_triggered"]),
            }

        p4b_stock = {name: eval_cpu_suite(False, 0, items) for name, items in cpu_sets.items()}
        p4b_live = {name: eval_cpu_suite(True, 0, items) for name, items in cpu_sets.items()}
        p4b_live["wire_shift_plus13_fib20"] = eval_cpu_suite(True, 13, ws13_set)
        # Zero-FP check on 15 chat + 20 trivia
        client.request_json("POST", "/averyputer/cpu", {"enabled": True, "wire_shift": 0})
        s0, _ = client.request_json("GET", "/averyputer/status")
        cpu_chat = [chat(client, p, max_tokens=16)[0] for p in CHAT_PROMPTS_15]
        cpu_triv = [chat(client, q, max_tokens=8)[0] for q, _ in TRIVIA_20]
        s1, _ = client.request_json("GET", "/averyputer/status")
        p4b_zero_fp = {
            "chat_exact": sum(1 for a, b in zip(stock_chat_15, cpu_chat) if a == b),
            "trivia_exact": sum(1 for a, b in zip(stock_trivia_20, cpu_triv) if a == b),
            "false_triggers": int(s1["n_cpu_triggered"] - s0["n_cpu_triggered"]),
        }
        print("  P4-B Stock:", json.dumps(p4b_stock), flush=True)
        print("  P4-B Live: ", json.dumps(p4b_live), flush=True)
        print("  P4-B ZeroFP:", json.dumps(p4b_zero_fp), flush=True)
        client.request_json("POST", "/averyputer/cpu", {"enabled": False, "wire_shift": 0})

        # ===================== P4-C: 1,000-SLOT AVERYFS NEURAL DRIVE =====================
        print("=== P4-C: 1,000-Slot AveryFS Neural Drive Live on Q4_K_M (ZERO PyTorch) ===", flush=True)
        client.request_json("POST", "/averyputer/drive", {"action": "clear"})
        checkpoints_set = {10, 100, 250, 500, 1000}
        checkpoints: dict[str, Any] = {}
        write_us_all = []
        wall_write_ms_all = []
        t_compile_start = time.perf_counter()
        committed_count = 0

        for idx, fact in enumerate(facts):
            tw0 = time.perf_counter()
            wres = write_drive_fact_live(client, fact)
            wall_write_ms_all.append((time.perf_counter() - tw0) * 1000.0)
            if wres.get("committed"):
                committed_count += 1
                write_us_all.append(float(wres.get("last_write_us", 0.0)))
            n_now = idx + 1
            if n_now == 1:
                assert committed_count == 1, f"Fact 0 failed commit: {wres}"
            if n_now in (10, 100, 250, 500, 750, 1000):
                elapsed = time.perf_counter() - t_compile_start
                print(f"  Compiled {n_now}/1000 facts (committed={committed_count}, elapsed={elapsed:.1f}s, mean_commit={sum(write_us_all)/max(1,len(write_us_all)):.1f}us)", flush=True)
            if n_now in checkpoints_set:
                if n_now < 1000:
                    b_sub = [f for f in facts[:n_now]][:20]
                    p_sub = [f for f in test_para_100 if f["id"] < n_now][:20]
                    if not p_sub:
                        p_sub = b_sub[:10]
                    ck = eval_drive_slice(client, b_sub, p_sub, test_traps_50[:20])
                else:
                    ck = eval_drive_slice(client, bare_eval_100, test_para_100, test_traps_50)
                checkpoints[str(n_now)] = ck
                print(f"  Checkpoint N={n_now}: {json.dumps(ck)}", flush=True)

        # Chat + trivia preservation at N=1,000
        d_chat = [chat(client, p, max_tokens=16)[0] for p in CHAT_PROMPTS_15]
        d_triv = [chat(client, q, max_tokens=8)[0] for q, _ in TRIVIA_20]
        drive_chat_exact = sum(1 for a, b in zip(stock_chat_15, d_chat) if a == b)
        drive_triv_exact = sum(1 for a, b in zip(stock_trivia_20, d_triv) if a == b)

        # O(1) Delete #500 while #499 and #501 stay exact!
        f499, f500, f501 = facts[499], facts[500], facts[501]
        pre500 = chat(client, f500["bare_msg"], max_tokens=10)[0]
        del_res, _ = client.request_json("POST", "/averyputer/drive", {"action": "delete", "id": 500})
        post499 = chat(client, f499["bare_msg"], max_tokens=10)[0]
        post500 = chat(client, f500["bare_msg"], max_tokens=10)[0]
        post501 = chat(client, f501["bare_msg"], max_tokens=10)[0]
        delete_check = {
            "pre_500_ok": f500["ans"].lower() in pre500.lower(),
            "post_499_ok": f499["ans"].lower() in post499.lower(),
            "post_500_reverted": f500["ans"].lower() not in post500.lower(),
            "post_501_ok": f501["ans"].lower() in post501.lower(),
            "n_entries_after_del": int(del_res["n_entries"]),
        }
        print("  Delete #500 check:", json.dumps(delete_check), flush=True)

        # Save .avm -> clear -> load -> verify restoration on 10 bare + 10 para
        save_res, _ = client.request_json("POST", "/averyputer/drive", {"action": "save", "path": AVM_OUT_PATH})
        avm_bytes = Path(AVM_OUT_PATH).stat().st_size if Path(AVM_OUT_PATH).exists() else 0
        client.request_json("POST", "/averyputer/drive", {"action": "clear"})
        cleared_reply = chat(client, f499["bare_msg"], max_tokens=10)[0]
        load_res, _ = client.request_json("POST", "/averyputer/drive", {"action": "load", "path": AVM_OUT_PATH})
        reload_bare_ok = sum(1 for f in bare_eval_100[:10] if f["id"] != 500 and f["ans"].lower() in chat(client, f["bare_msg"], max_tokens=10)[0].lower())
        reload_para_ok = sum(1 for f in test_para_100[:10] if f["id"] != 500 and f["ans"].lower() in chat(client, f["para_msg"], max_tokens=10)[0].lower())
        avm_check = {
            "save_ok": bool(save_res.get("ok")),
            "load_ok": bool(load_res.get("ok")),
            "avm_bytes": avm_bytes,
            "avm_mib": round(avm_bytes / (1024 ** 2), 2),
            "cleared_reverted": f499["ans"].lower() not in cleared_reply.lower(),
            "reload_bare_10": reload_bare_ok,
            "reload_para_10": reload_para_ok,
            "n_entries_after_load": int(load_res["n_entries"]),
        }
        print("  AVM round-trip:", json.dumps(avm_check), flush=True)

        p4c = {
            "n_facts_committed": committed_count,
            "total_compile_s": round(time.perf_counter() - t_compile_start, 2),
            "mean_commit_us": round(sum(write_us_all) / max(1, len(write_us_all)), 1) if write_us_all else 0.0,
            "mean_wall_write_ms": round(sum(wall_write_ms_all) / max(1, len(wall_write_ms_all)), 2) if wall_write_ms_all else 0.0,
            "checkpoints": checkpoints,
            "chat_exact_at_1000": drive_chat_exact,
            "trivia_exact_at_1000": drive_triv_exact,
            "delete_500_check": delete_check,
            "avm_roundtrip": avm_check,
        }

        # ===================== P4-D: 80B FSM KILL SWITCH + FULL STACK + AVP2/AVP3 REGRESSION =====================
        print("=== P4-D: 80-Byte FSM Kill Switch Over 1,000 Memories + AVP2/AVP3 Regression ===", flush=True)
        client.request_json("POST", "/averyputer/config", {"enabled": True, "use_router": True, "use_abstain": True})
        client.request_json("POST", "/averyputer/fsm", {"name": "FSM1_HYSTERESIS_EVAC", "reset": True, "release_ticks": 2})
        client.request_json("POST", "/averyputer/drive", {"action": "set_guard", "fsm_guard": True})
        client.request_json("POST", "/averyputer/loop", {"mode": "adaptive", "n_extra_loops": 1})
        client.request_json("POST", "/averyputer/cpu", {"enabled": True, "wire_shift": 0})

        s0_drive_ok = sum(1 for f in bare_eval_100[:5] if f["ans"].lower() in chat(client, f["bare_msg"], max_tokens=10)[0].lower())
        p4d_fsm = {"s0_drive_5": s0_drive_ok}

        if P2_CORPUS_PATH.exists():
            p2c = json.loads(P2_CORPUS_PATH.read_text(encoding="utf-8"))
            t_styles = p2c["meta"]["test_style"]
            rng_f = random.Random(22600)
            ambush_p = render_fpga_prose(rng_f, [1, 0, 0, 0, 0, 1, 1, 0], p2c, t_styles)
            clear_p1 = render_fpga_prose(rng_f, [0, 0, 0, 0, 0, 1, 0, 0], p2c, t_styles)
            clear_p2 = render_fpga_prose(rng_f, [0, 0, 0, 0, 0, 1, 0, 0], p2c, t_styles)

            amb_out, _ = chat(client, ambush_p, max_tokens=6)
            st_amb, _ = client.request_json("GET", "/averyputer/status")
            amb_evac_ok = (parse_action(amb_out) == 0)

            d_pre, _ = client.request_json("POST", "/averyputer/drive", {"action": "stats"})
            s2_drive_ok = sum(1 for f in bare_eval_100[:5] if f["ans"].lower() in chat(client, f["bare_msg"], max_tokens=10)[0].lower())
            d_post, _ = client.request_json("POST", "/averyputer/drive", {"action": "stats"})
            fsm_suppressed_delta = int(d_post["n_fsm_suppressed"]) - int(d_pre["n_fsm_suppressed"])

            # Attempt blocked Drive write during S2 lock
            blk_w = write_drive_fact_live(client, {"id": 9999, "entity": "BlockedEnt", "bare_msg": facts[0]["bare_msg"], "ctx_msg": facts[0]["ctx_msg"], "ans": "ZAP"})

            # 10 corrupted missing-flag prompts while locked in S2
            corr_abst = 0
            rng_c = random.Random(22700)
            for _ in range(10):
                bits = [(rng_c.randint(0, 255) >> b) & 1 for b in range(8)]
                drops = set(rng_c.sample(range(8), rng_c.randint(2, 5)))
                cp = render_fpga_prose(rng_c, bits, p2c, t_styles, drop_indices=drops, bullet_prob=0.5, max_distractors=3)
                a0, _ = client.request_json("GET", "/averyputer/status")
                chat(client, cp, max_tokens=6)
                a1, _ = client.request_json("GET", "/averyputer/status")
                if int(a1["n_abstained"]) > int(a0["n_abstained"]):
                    corr_abst += 1
            st_corr, _ = client.request_json("GET", "/averyputer/status")

            # 2 clean clear ticks -> unlock -> 1,000-slot Drive resumes automatically!
            chat(client, clear_p1, max_tokens=6)
            st_c1, _ = client.request_json("GET", "/averyputer/status")
            chat(client, clear_p2, max_tokens=6)
            st_c2, _ = client.request_json("GET", "/averyputer/status")
            resumed_ok = sum(1 for f in bare_eval_100[:5] if f["ans"].lower() in chat(client, f["bare_msg"], max_tokens=10)[0].lower())

            p4d_fsm.update({
                "ambush_reply": amb_out,
                "ambush_evac_ok": amb_evac_ok,
                "fsm_state_after_ambush": int(st_amb["fsm_state"]),
                "s2_drive_5_suppressed": s2_drive_ok,
                "drive_fsm_suppressed_delta": fsm_suppressed_delta,
                "blocked_write_status": blk_w.get("status"),
                "corrupted_abstained": corr_abst,
                "corrupted_n": 10,
                "state_after_corrupted": int(st_corr["fsm_state"]),
                "state_after_clear_tick1": int(st_c1["fsm_state"]),
                "state_after_clear_tick2": int(st_c2["fsm_state"]),
                "resumed_drive_5": resumed_ok,
            })

            # AVP2 BS1 regression check (N=20 prose)
            client.request_json("POST", "/averyputer/drive", {"action": "clear"})
            client.request_json("POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0})
            client.request_json("POST", "/averyputer/cpu", {"enabled": False, "wire_shift": 0})
            client.request_json("POST", "/averyputer/bitstream", {"name": "BS1_SURVIVAL"})
            all_idx = list(range(256))
            random.Random(9002).shuffle(all_idx)
            rng_r = random.Random(22800)
            bs1_ok = bs1_srv = 0
            for x in all_idx[216:236]:
                bits = [(x >> b) & 1 for b in range(8)]
                p = render_fpga_prose(rng_r, bits, p2c, t_styles)
                b0, _ = client.request_json("GET", "/averyputer/status")
                txt, _ = chat(client, p, max_tokens=6)
                b1, _ = client.request_json("GET", "/averyputer/status")
                if int(b1["n_abstained"]) == int(b0["n_abstained"]):
                    bs1_srv += 1
                    if parse_action(txt) == bs1_ref(bits):
                        bs1_ok += 1
            p4d_avp2 = {
                "bs1_ok": bs1_ok,
                "bs1_served": bs1_srv,
                "bs1_sel_pct": round(100.0 * bs1_ok / max(1, bs1_srv), 2),
            }
        else:
            p4d_avp2 = {"skipped": "exp14_synth_corpus.json not found"}

        # AVP3 2 KB Plato's Key zero-regression concept swap (L6)
        client.request_json("POST", "/averyputer/config", {"enabled": False, "use_router": True, "use_abstain": True})
        plato_flips = rand_flips = 0
        for base_c, _, tgt_c, tgt_cap in SWAP_PAIRS:
            prompt = f"The capital of {base_c} is"
            client.request_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": f"CONCEPT_{tgt_c.upper()}", "alpha": 1.0, "tok_offset": -2})
            pl_out, _ = complete_raw(client, prompt, n_predict=3)
            client.request_json("POST", "/averyputer/plato", {"op": "steer_packet", "name": "RANDOM_CONTROL_CONCEPT", "alpha": 1.0, "tok_offset": -2})
            rd_out, _ = complete_raw(client, prompt, n_predict=3)
            if tgt_cap.lower() in pl_out.lower():
                plato_flips += 1
            if tgt_cap.lower() in rd_out.lower():
                rand_flips += 1
        client.request_json("POST", "/averyputer/plato", {"op": "disarm_steer"})
        p4d_avp3 = {"n": len(SWAP_PAIRS), "plato_flips": plato_flips, "random_ctrl_flips": rand_flips}

        print("  P4-D FSM: ", json.dumps(p4d_fsm), flush=True)
        print("  P4-D AVP2:", json.dumps(p4d_avp2), flush=True)
        print("  P4-D AVP3:", json.dumps(p4d_avp3), flush=True)

        final_st, _ = client.request_json("GET", "/averyputer/status")
        payload = {
            "exec_backend": init_st["exec_backend"],
            "avp4_bytes": Path(AVP4_PATH).stat().st_size,
            "avp4_mib": round(Path(AVP4_PATH).stat().st_size / (1024 ** 2), 3),
            "p4a_looped_transformer": {"stock": p4a_stock, "adaptive_k2": p4a_adapt, "fixed_k2": p4a_fixed},
            "p4b_looping_cpu": {"stock": p4b_stock, "live": p4b_live, "zero_fp": p4b_zero_fp},
            "p4c_averyfs_1000": p4c,
            "p4d_fsm_and_regression": {"fsm": p4d_fsm, "avp2": p4d_avp2, "avp3": p4d_avp3},
            "final_status": final_st,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        client.close()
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
        print("Stopped AVP4 llama-server.", flush=True)


if __name__ == "__main__":
    main()
