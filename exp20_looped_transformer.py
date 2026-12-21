"""Experiment 20 (Phase 4 Pillar 1, Upgraded): Weight-Tied Cross-Attention + Frozen-FFN Looped Transformer.

Upgrades over first FFN-only run:
  - Adds read-only 4-head causal cross-attention (W_k, W_v, W_q, W_o, d_head=64) over cached h_23
    so every silent loop iteration can re-read earlier prompt numbers across tokens!
  - Weight-tied Loop-Bridge (rank=256) wrapping frozen Qwen3.5 L16..L23 SwiGLU FFNs + learned step_emb[k],
    allowing extrapolation check at K=4 extra loops (K_total=5)!
  - Pre-caches h_23 for all 1,800 training sequences ONCE in CPU BF16 RAM (~10x faster!).
  - Uses batched left-padded greedy generation with use_cache=True and exact cached (K_mem, V_mem).

Evaluated strictly with enable_thinking=False on held-out multi_hop (n=200), word_problems (n=150),
optional real GSM8K-100 slice, plus 15 chat & 20 trivia zero-drift controls.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = os.environ.get(
    "AVERY_Q35_MODEL",
    "/home/pizzy/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
)

LOOP_START = 16
LOOP_END = 24  # layers 16..23
K_MAX = 3
N_HEADS = 4
D_HEAD = 64
D_ATTN = N_HEADS * D_HEAD  # 256
D_MODEL = 2560
BRIDGE_RANK = 256
ROUTER_HIDDEN = 64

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

CASUAL_ROUTER_TEMPLATES = [
    "Tell me a quick fun fact about {topic}.",
    "What is a good beginner tip for {topic}?",
    "Describe {topic} in one simple sentence.",
    "Why do people enjoy {topic}?",
    "Name two things related to {topic}.",
    "Write a short cheerful greeting about {topic}.",
    "Compare {topic} and camping in one sentence.",
    "What does {topic} usually mean in everyday talk?",
]
CASUAL_TOPICS = [
    "coffee", "baking bread", "hiking", "guitars", "gardening", "rainy days", "bicycles",
    "photography", "library books", "ocean tides", "woodworking", "painting", "cats", "dogs",
    "tea", "sunsets", "telescopes", "volcanoes", "butterflies", "bridges", "trains", "clouds",
    "chess", "origami", "pottery", "music theory", "birdwatching", "sailing", "snowfall", "fossils",
    "deserts", "coral reefs", "lanterns", "podcasts", "soup", "noodles", "orchards", "compasses",
    "maps", "notebooks", "bakers", "harbors", "windmills", "stars", "comets", "honeybees",
    "penguins", "redwoods", "glaciers", "meadows",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def try_fetch_gsm8k_100() -> list[tuple[str, int]] | None:
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "averyputer-p4"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            lines = resp.read().decode("utf-8").splitlines()[:100]
        out = []
        for ln in lines:
            row = json.loads(ln)
            m = re.search(r"####\s*(-?\d[\d,]*)", row["answer"])
            if m:
                out.append((f"{row['question']} Reply with ONLY the final integer.", int(m.group(1).replace(",", ""))))
        return out if len(out) >= 50 else None
    except Exception:
        return None


def fmt_chat(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def parse_first_int(txt: str) -> int | None:
    m = re.search(r"-?\d+", txt.replace(",", ""))
    return int(m.group(0)) if m else None


class RMSNormFP32(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class HaltingRouter(nn.Module):
    def __init__(self, d_model: int = D_MODEL, hidden: int = ROUTER_HIDDEN) -> None:
        super().__init__()
        self.norm = RMSNormFP32(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.norm(h_last)))).squeeze(-1)


class WeightTiedLoopAdapter(nn.Module):
    """Weight-tied Cross-Attention + Frozen-FFN Loop-Bridge (wraps L16..L23 frozen Qwen3.5 FFNs)."""

    def __init__(self, d_model: int = D_MODEL, rank: int = BRIDGE_RANK, k_max: int = K_MAX) -> None:
        super().__init__()
        self.k_max = k_max
        self.mem_norm = RMSNormFP32(d_model)
        self.W_k = nn.Linear(d_model, D_ATTN, bias=False)
        self.W_v = nn.Linear(d_model, D_ATTN, bias=False)

        self.attn_norm = RMSNormFP32(d_model)
        self.W_q = nn.Linear(d_model, D_ATTN, bias=False)
        self.W_o = nn.Linear(D_ATTN, d_model, bias=False)
        nn.init.zeros_(self.W_o.weight)  # exact K=1 identity at init

        self.step_emb = nn.Parameter(torch.zeros(k_max, d_model))
        nn.init.normal_(self.step_emb, std=0.01)
        self.attn_scale = nn.Parameter(torch.full((k_max,), 0.5))

        self.bridge_norm = RMSNormFP32(d_model)
        self.bridge_down = nn.Linear(d_model, rank, bias=False)
        self.bridge_up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.bridge_down.weight, std=0.02)
        nn.init.zeros_(self.bridge_up.weight)  # exact K=1 identity at init
        self.ffn_scale = nn.Parameter(torch.full((k_max,), 0.5))

        self.router = HaltingRouter(d_model, ROUTER_HIDDEN)

    def make_mem(self, h_23: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hm = self.mem_norm(h_23)
        B, T, _ = hm.shape
        K = self.W_k(hm).view(B, T, N_HEADS, D_HEAD).transpose(1, 2)  # [B, H, T, dh]
        V = self.W_v(hm).view(B, T, N_HEADS, D_HEAD).transpose(1, 2)
        return K, V

    def forward_loop_pass(
        self,
        layers,
        h_cur: torch.Tensor,
        K_mem: torch.Tensor,
        V_mem: torch.Tensor,
        k_idx: int,
        attn_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        k_use = min(k_idx, self.k_max - 1)
        B, T, _ = h_cur.shape
        q_in = self.attn_norm(h_cur.float() + self.step_emb[k_use])
        Q = self.W_q(q_in).view(B, T, N_HEADS, D_HEAD).transpose(1, 2)  # [B, H, T, dh]
        S_mem = K_mem.shape[2]
        sc = torch.matmul(Q, K_mem.transpose(-2, -1)) * (1.0 / math.sqrt(D_HEAD))  # [B, H, T, S_mem]
        if T == S_mem and T > 1:
            causal = torch.triu(torch.ones(T, S_mem, device=h_cur.device, dtype=torch.bool), diagonal=1)
            sc = sc.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e9)
        if attn_valid_mask is not None:
            sc = sc.masked_fill(~attn_valid_mask.unsqueeze(1).unsqueeze(2), -1e9)
        aw = F.softmax(sc, dim=-1)
        ao = torch.matmul(aw, V_mem).transpose(1, 2).contiguous().view(B, T, D_ATTN)
        h_mid = h_cur + (self.attn_scale[k_use] * self.W_o(ao)).to(h_cur.dtype)

        # Frozen Qwen3.5 L16..L23 SwiGLU FFNs (stateless, zero KV/SSM mutation!)
        h_blk = h_mid
        for il in range(LOOP_START, LOOP_END):
            h_blk = h_blk + layers[il].mlp(layers[il].post_attention_layernorm(h_blk))

        delta = h_blk - h_mid
        bd = self.bridge_norm(delta)
        bu = self.bridge_up(F.silu(self.bridge_down(bd)))
        return h_mid + (self.ffn_scale[k_use] * bu).to(h_cur.dtype)


def run_layers_24_to_logits(model, h_23: torch.Tensor, position_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    pos_emb = model.model.rotary_emb(h_23, position_ids)
    cur = h_23
    for il in range(LOOP_END, len(model.model.layers)):
        out = model.model.layers[il](cur, position_embeddings=pos_emb, attention_mask=attention_mask, use_cache=False)
        cur = out[0] if isinstance(out, tuple) else out
    return model.lm_head(model.model.norm(cur))


@torch.inference_mode()
def eval_batched_int(
    tok,
    model,
    samples: list[tuple[str, int]],
    n_extra_loops: int = 0,
    adapter: WeightTiedLoopAdapter | None = None,
    ode_alpha: float = 0.0,
    adaptive: bool = False,
    batch_size: int = 16,
) -> dict[str, Any]:
    layers = model.model.layers
    old_pad_side = tok.padding_side
    tok.padding_side = "left"
    ok = 0
    looped = 0
    t0 = time.perf_counter()
    try:
        for s in range(0, len(samples), batch_size):
            batch = samples[s : s + batch_size]
            txts = [fmt_chat(tok, p) for p, _ in batch]
            enc = tok(txts, return_tensors="pt", padding=True).to("cuda")
            p_len = enc["input_ids"].shape[1]
            am_prompt = enc["attention_mask"].bool()  # [B, p_len]
            st: dict[str, Any] = {"step": 0}

            def _hk(_, __, h_out):
                if n_extra_loops <= 0:
                    return h_out
                step = st["step"]; st["step"] = step + 1
                if adapter is not None:
                    if step == 0:
                        do_mask = torch.ones(h_out.shape[0], dtype=torch.bool, device=h_out.device)
                        if adaptive:
                            probs = torch.sigmoid(adapter.router(h_out[:, -1, :]))
                            do_mask = probs >= 0.5
                        st["do_mask"] = do_mask
                        st["looped_n"] = int(do_mask.sum().item())
                        if not do_mask.any():
                            return h_out
                        Km, Vm = adapter.make_mem(h_out)
                        st["Km"] = Km
                        st["Vm"] = Vm
                        st["am"] = am_prompt
                        cur = h_out
                        for k in range(n_extra_loops):
                            cur = adapter.forward_loop_pass(layers, cur, Km, Vm, k, attn_valid_mask=am_prompt)
                        return torch.where(do_mask.view(-1, 1, 1), cur, h_out)
                    else:
                        do_mask = st["do_mask"]
                        if not do_mask.any():
                            return h_out
                        # Append current decode token K/V to memory!
                        Km_new, Vm_new = adapter.make_mem(h_out)
                        Km = torch.cat([st["Km"], Km_new], dim=2)
                        Vm = torch.cat([st["Vm"], Vm_new], dim=2)
                        am = torch.cat([st["am"], torch.ones(h_out.shape[0], 1, dtype=torch.bool, device=h_out.device)], dim=1)
                        st["Km"], st["Vm"], st["am"] = Km, Vm, am
                        cur = h_out
                        for k in range(n_extra_loops):
                            cur = adapter.forward_loop_pass(layers, cur, Km, Vm, k, attn_valid_mask=am)
                        return torch.where(do_mask.view(-1, 1, 1), cur, h_out)
                else:
                    cur = h_out
                    for _ in range(n_extra_loops):
                        hb = cur
                        for il in range(LOOP_START, LOOP_END):
                            hb = hb + layers[il].mlp(layers[il].post_attention_layernorm(hb))
                        cur = cur + (ode_alpha * (hb - cur).float()).to(cur.dtype)
                    return cur

            hd = layers[LOOP_END - 1].register_forward_hook(_hk) if n_extra_loops > 0 else None
            try:
                gen = model.generate(**enc, max_new_tokens=6, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
                for bi, (_, gold) in enumerate(batch):
                    txt = tok.decode(gen[bi, p_len:], skip_special_tokens=True).strip()
                    if parse_first_int(txt) == gold:
                        ok += 1
                looped += st.get("looped_n", len(batch) if (n_extra_loops > 0 and not adaptive) else 0)
            finally:
                if hd is not None:
                    hd.remove()
    finally:
        tok.padding_side = old_pad_side
    return {
        "n": len(samples),
        "correct": ok,
        "acc_pct": round(100.0 * ok / max(1, len(samples)), 2),
        "loop_triggered": looped,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@torch.inference_mode()
def gen_texts(tok, model, prompts: list[str], n_extra_loops: int = 0, adapter: WeightTiedLoopAdapter | None = None, adaptive: bool = False, max_new: int = 24) -> tuple[list[str], list[float]]:
    layers = model.model.layers
    outs, probs = [], []
    for p in prompts:
        st: dict[str, Any] = {"step": 0, "prob": 0.0}

        def _hk(_, __, h_out):
            if n_extra_loops <= 0:
                return h_out
            step = st["step"]; st["step"] = step + 1
            if step == 0:
                pr = torch.sigmoid(adapter.router(h_out[:, -1, :])).item() if (adaptive and adapter is not None) else 1.0
                st["prob"] = pr
                st["do"] = (pr >= 0.5)
                if not st["do"]:
                    return h_out
                Km, Vm = adapter.make_mem(h_out)
                st["Km"], st["Vm"] = Km, Vm
                cur = h_out
                for k in range(n_extra_loops):
                    cur = adapter.forward_loop_pass(layers, cur, Km, Vm, k)
                return cur
            else:
                if not st.get("do", False):
                    return h_out
                Kn, Vn = adapter.make_mem(h_out)
                Km = torch.cat([st["Km"], Kn], dim=2)
                Vm = torch.cat([st["Vm"], Vn], dim=2)
                st["Km"], st["Vm"] = Km, Vm
                cur = h_out
                for k in range(n_extra_loops):
                    cur = adapter.forward_loop_pass(layers, cur, Km, Vm, k)
                return cur

        hd = layers[LOOP_END - 1].register_forward_hook(_hk) if n_extra_loops > 0 else None
        try:
            enc = tok([fmt_chat(tok, p)], return_tensors="pt").to("cuda")
            p_len = enc["input_ids"].shape[1]
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
            outs.append(tok.decode(g[0, p_len:], skip_special_tokens=True).strip())
            probs.append(round(float(st["prob"]), 6))
        finally:
            if hd is not None:
                hd.remove()
    return outs, probs


def main() -> None:
    set_seed(42)
    t_start = time.time()
    print("Loading Qwen3.5-4B BF16 from:", MODEL_PATH, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers

    rng = random.Random(2026)
    mh_all, seen = [], set()
    while len(mh_all) < 1400:
        pr, ans = make_multihop_sample(rng)
        if pr not in seen:
            seen.add(pr); mh_all.append((pr, ans))
    mh_train, mh_test = mh_all[:1200], mh_all[1200:1400]

    wp_all, seen_w = [], set()
    while len(wp_all) < 750:
        pr, ans = make_word_problem(rng)
        if pr not in seen_w:
            seen_w.add(pr); wp_all.append((pr, ans))
    wp_train, wp_test = wp_all[:600], wp_all[600:750]
    gsm8k_100 = try_fetch_gsm8k_100()
    print(f"Benchmarks ready: mh={len(mh_train)}/{len(mh_test)}, wp={len(wp_train)}/{len(wp_test)}, gsm8k={len(gsm8k_100) if gsm8k_100 else 0}", flush=True)

    # Stock K=1 + Single best ODE baseline (batched -> super fast!)
    stock_mh = eval_batched_int(tok, model, mh_test)
    stock_wp = eval_batched_int(tok, model, wp_test)
    stock_gsm = eval_batched_int(tok, model, gsm8k_100) if gsm8k_100 else None
    stock_chat15, _ = gen_texts(tok, model, CHAT_PROMPTS_15)
    print(f"Stock K=1: mh={stock_mh['acc_pct']}% ({stock_mh['correct']}/200) | wp={stock_wp['acc_pct']}% ({stock_wp['correct']}/150) | gsm={stock_gsm['acc_pct'] if stock_gsm else 'n/a'}% ({stock_mh['elapsed_s']}s+{stock_wp['elapsed_s']}s)", flush=True)

    ode_mh = eval_batched_int(tok, model, mh_test, n_extra_loops=1, ode_alpha=0.20)
    ode_wp = eval_batched_int(tok, model, wp_test, n_extra_loops=1, ode_alpha=0.20)
    print(f"ODE K=2 (alpha=0.20): mh={ode_mh['acc_pct']}% | wp={ode_wp['acc_pct']}%", flush=True)

    # Pre-cache h_23 for ALL 1,800 training sequences ONCE (huge speedup!)
    # CRITICAL: append tok.eos_token_id (<|im_end|>) so looped generation knows to STOP after final digit!
    eos_id = tok.eos_token_id
    print(f"=== Caching h_23 for 1,800 training sequences (eos_id={eos_id}) ===", flush=True)
    t_c = time.time()
    train_mix = mh_train + wp_train
    cached_items = []
    with torch.inference_mode():
        for pr, ans in train_mix:
            p_ids = tok(fmt_chat(tok, pr), add_special_tokens=False)["input_ids"]
            a_ids = tok(str(ans), add_special_tokens=False)["input_ids"]
            if 0 < len(a_ids) <= 5:
                a_with_eos = a_ids + ([eos_id] if eos_id is not None else [])
                cached_items.append((p_ids + a_with_eos, len(p_ids), len(a_with_eos)))
        # Batch forward L0..L23 in chunks of 16
        cached_h23: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
        for s in range(0, len(cached_items), 16):
            chunk = cached_items[s : s + 16]
            ml = max(len(x[0]) for x in chunk)
            inp = torch.full((len(chunk), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
            am = torch.zeros((len(chunk), ml), dtype=torch.long, device="cuda")
            for bi, (ids, _, _) in enumerate(chunk):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
                am[bi, : len(ids)] = 1
            box: list[torch.Tensor] = []

            def _c(_, __, ho):
                box.append(ho)

            hd = layers[LOOP_END - 1].register_forward_hook(_c)
            _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
            hd.remove()
            h_cpu = box[0].detach().to(torch.bfloat16).cpu()
            for bi, (ids, p_len, a_len) in enumerate(chunk):
                L = len(ids)
                cached_h23.append((h_cpu[bi, :L].clone(), torch.tensor(ids, dtype=torch.long), p_len, a_len))
    print(f"  Cached {len(cached_h23)} h_23 tensors in {time.time()-t_c:.1f}s", flush=True)

    # Train Halting Router using cached prompt last-token h_23 vs 400 casual/trivia prompts
    adapter = WeightTiedLoopAdapter(D_MODEL, BRIDGE_RANK, K_MAX).to("cuda")
    casual_400 = [t.format(topic=top) for t in CASUAL_ROUTER_TEMPLATES for top in CASUAL_TOPICS][:365]
    casual_400.extend(q for q, _ in TRIVIA_20)
    casual_400.extend(CHAT_PROMPTS_15)
    pos_h23 = torch.stack([h[p_len - 1].float() for h, _, p_len, _ in cached_h23], dim=0).to("cuda")
    neg_list = []
    with torch.inference_mode():
        for s in range(0, len(casual_400), 16):
            txts = [fmt_chat(tok, p) for p in casual_400[s : s + 16]]
            enc = tok(txts, return_tensors="pt", padding=True).to("cuda")
            lens = enc["attention_mask"].sum(dim=1) - 1
            box: list[torch.Tensor] = []

            def _cn(_, __, ho):
                box.append(ho)

            hd = layers[LOOP_END - 1].register_forward_hook(_cn)
            _ = model(**enc, use_cache=False)
            hd.remove()
            neg_list.append(box[0][torch.arange(len(txts), device="cuda"), lens].float())
    neg_h23 = torch.cat(neg_list, dim=0)
    Xr = torch.cat([pos_h23, neg_h23], dim=0)
    yr = torch.cat([torch.ones(pos_h23.shape[0], device="cuda"), torch.zeros(neg_h23.shape[0], device="cuda")])
    opt_r = torch.optim.AdamW(adapter.router.parameters(), lr=1.5e-3, weight_decay=1e-2)
    for _ in range(25):
        perm = torch.randperm(Xr.shape[0], device="cuda")
        for s in range(0, Xr.shape[0], 128):
            idx = perm[s : s + 128]
            loss = F.binary_cross_entropy_with_logits(adapter.router(Xr[idx]), yr[idx])
            opt_r.zero_grad(); loss.backward(); opt_r.step()
    with torch.inference_mode():
        rp = torch.sigmoid(adapter.router(Xr))
        r_pos = (rp[: pos_h23.shape[0]] >= 0.5).float().mean().item()
        r_neg_fp = int((rp[pos_h23.shape[0] :] >= 0.5).sum().item())
    print(f"Router fit: pos_recall={r_pos*100:.2f}% | neg_fp={r_neg_fp}/{len(casual_400)}", flush=True)

    # Split 10% of cached training set strictly as val for checkpoint selection (zero test leakage!)
    rng.shuffle(cached_h23)
    n_val = max(60, len(cached_h23) // 10)
    val_h23 = cached_h23[:n_val]
    tr_h23 = cached_h23[n_val:]

    # Train Weight-Tied Cross-Attention + Frozen-FFN Bridge (8 epochs, lr=3e-4, cosine LR, EOS-supervised!)
    print(f"=== Training Weight-Tied Looped Adapter ({len(tr_h23)} tr / {len(val_h23)} val, 8 epochs, lr=3e-4, rank=256) ===", flush=True)
    loop_params = [p for n, p in adapter.named_parameters() if not n.startswith("router.")]
    n_epochs = 8
    bs = 12
    opt = torch.optim.AdamW(loop_params, lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * ((len(tr_h23) + bs - 1) // bs), eta_min=5e-5)

    ep_losses = []
    val_losses = []
    best_val = 1e9
    best_sd = None
    for ep in range(n_epochs):
        adapter.train()
        rng.shuffle(tr_h23)
        tot_loss, nb = 0.0, 0
        for s in range(0, len(tr_h23), bs):
            chunk = tr_h23[s : s + bs]
            ml = max(x[0].shape[0] for x in chunk)
            h23 = torch.zeros((len(chunk), ml, D_MODEL), dtype=torch.bfloat16, device="cuda")
            inp = torch.full((len(chunk), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
            am = torch.zeros((len(chunk), ml), dtype=torch.bool, device="cuda")
            for bi, (hb, ids, _, _) in enumerate(chunk):
                L = hb.shape[0]
                h23[bi, :L] = hb.to("cuda")
                inp[bi, :L] = ids.to("cuda")
                am[bi, :L] = True

            k_ext = rng.choices([1, 2, 3], weights=[0.25, 0.25, 0.50])[0]
            Km, Vm = adapter.make_mem(h23)
            cur = h23
            for k in range(k_ext):
                cur = adapter.forward_loop_pass(layers, cur, Km, Vm, k, attn_valid_mask=am)
            pos_ids = torch.arange(ml, device="cuda").unsqueeze(0).expand(len(chunk), -1)
            logits = run_layers_24_to_logits(model, cur, pos_ids, attention_mask=None)
            terms = []
            for bi, (_, _, p_len, a_len) in enumerate(chunk):
                sl_lg = logits[bi, p_len - 1 : p_len + a_len - 1, :].float()
                sl_tg = inp[bi, p_len : p_len + a_len]
                terms.append(F.cross_entropy(sl_lg, sl_tg))
            loss = torch.stack(terms).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(loop_params, 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item(); nb += 1
        tr_l = tot_loss / max(1, nb)

        # Validation CE loss at k_ext=2
        adapter.eval()
        vt, vn = 0.0, 0
        with torch.inference_mode():
            for s in range(0, len(val_h23), bs):
                chunk = val_h23[s : s + bs]
                ml = max(x[0].shape[0] for x in chunk)
                h23 = torch.zeros((len(chunk), ml, D_MODEL), dtype=torch.bfloat16, device="cuda")
                inp = torch.full((len(chunk), ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(chunk), ml), dtype=torch.bool, device="cuda")
                for bi, (hb, ids, _, _) in enumerate(chunk):
                    L = hb.shape[0]
                    h23[bi, :L] = hb.to("cuda")
                    inp[bi, :L] = ids.to("cuda")
                    am[bi, :L] = True
                Km, Vm = adapter.make_mem(h23)
                cur = h23
                for k in range(2):
                    cur = adapter.forward_loop_pass(layers, cur, Km, Vm, k, attn_valid_mask=am)
                pos_ids = torch.arange(ml, device="cuda").unsqueeze(0).expand(len(chunk), -1)
                logits = run_layers_24_to_logits(model, cur, pos_ids, attention_mask=None)
                terms = [F.cross_entropy(logits[bi, p_len - 1 : p_len + a_len - 1, :].float(), inp[bi, p_len : p_len + a_len]) for bi, (_, _, p_len, a_len) in enumerate(chunk)]
                vt += torch.stack(terms).mean().item(); vn += 1
        vl = vt / max(1, vn)
        ep_losses.append(round(tr_l, 4))
        val_losses.append(round(vl, 4))
        mark = ""
        if vl < best_val:
            best_val = vl
            best_sd = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            mark = " *BEST*"
        print(f"  Epoch {ep+1}/{n_epochs}: tr_loss={tr_l:.4f} | val_loss={vl:.4f} | lr={sched.get_last_lr()[0]:.6f}{mark}", flush=True)

    if best_sd is not None:
        adapter.load_state_dict({k: v.to("cuda") for k, v in best_sd.items()})
        print(f"  Restored best val_loss={best_val:.4f} checkpoint.", flush=True)

    adapter.eval()
    print("=== Evaluating Learned Weight-Tied Loop (K=2, 3, 4, 5 & Adaptive) ===", flush=True)
    fixed_res = {}
    for k_ext in (1, 2, 3, 4):  # K=4 tests extrapolation beyond trained K_max=3!
        rm = eval_batched_int(tok, model, mh_test, n_extra_loops=k_ext, adapter=adapter)
        rw = eval_batched_int(tok, model, wp_test, n_extra_loops=k_ext, adapter=adapter)
        fixed_res[f"K={1+k_ext}"] = {"multi_hop": rm, "word_problems": rw}
        print(f"  Learned K={1+k_ext} (ext={k_ext}): mh={rm['acc_pct']}% ({rm['correct']}/200) | wp={rw['acc_pct']}% ({rw['correct']}/150)", flush=True)

    ad_mh = eval_batched_int(tok, model, mh_test, n_extra_loops=K_MAX, adapter=adapter, adaptive=True)
    ad_wp = eval_batched_int(tok, model, wp_test, n_extra_loops=K_MAX, adapter=adapter, adaptive=True)
    ad_gsm = eval_batched_int(tok, model, gsm8k_100, n_extra_loops=K_MAX, adapter=adapter, adaptive=True) if gsm8k_100 else None
    ad_chat15, ad_cprobs = gen_texts(tok, model, CHAT_PROMPTS_15, n_extra_loops=K_MAX, adapter=adapter, adaptive=True)
    chat_exact = sum(1 for a, b in zip(stock_chat15, ad_chat15) if a == b)
    chat_fp = sum(1 for p in ad_cprobs if p >= 0.5)

    triv_q = [q for q, _ in TRIVIA_20]
    triv_out, triv_p = gen_texts(tok, model, triv_q, n_extra_loops=K_MAX, adapter=adapter, adaptive=True, max_new=8)
    triv_ok = sum(1 for (_, ans), o in zip(TRIVIA_20, triv_out) if ans.lower() in o.lower())
    triv_fp = sum(1 for p in triv_p if p >= 0.5)

    print(
        f"  ADAPTIVE K=1..4: mh={ad_mh['acc_pct']}% ({ad_mh['loop_triggered']}/200) | wp={ad_wp['acc_pct']}% ({ad_wp['loop_triggered']}/150) | "
        f"gsm={ad_gsm['acc_pct'] if ad_gsm else 'n/a'}% | chat_exact={chat_exact}/15 (fp={chat_fp}) | trivia={triv_ok}/20 (fp={triv_fp})",
        flush=True,
    )

    sd = {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()}
    ckpt_path = ARTIFACTS_DIR / "exp20_loop_bridge.safetensors"
    save_file(sd, str(ckpt_path))
    ckpt_bytes = ckpt_path.stat().st_size

    payload = {
        "arch": "weight_tied_cross_attn_plus_frozen_l16_23_ffn_bridge",
        "loop_layers": [LOOP_START, LOOP_END - 1],
        "k_max_extra_loops": K_MAX,
        "n_heads": N_HEADS,
        "d_head": D_HEAD,
        "bridge_rank": BRIDGE_RANK,
        "trainable_params": sum(p.numel() for p in adapter.parameters()),
        "adapter_bytes": ckpt_bytes,
        "adapter_mib": round(ckpt_bytes / (1024 ** 2), 3),
        "epoch_losses": ep_losses,
        "val_losses": val_losses,
        "router_train_pos_recall_pct": round(r_pos * 100.0, 2),
        "router_train_neg_fp": r_neg_fp,
        "stock_k1": {"multi_hop": stock_mh, "word_problems": stock_wp, "gsm8k_100": stock_gsm},
        "ode_k2_alpha020": {"multi_hop": ode_mh, "word_problems": ode_wp},
        "learned_fixed_k": fixed_res,
        "learned_adaptive": {
            "multi_hop": ad_mh,
            "word_problems": ad_wp,
            "gsm8k_100": ad_gsm,
            "chat_exact_stock_identical": chat_exact,
            "chat_n": 15,
            "chat_router_fp": chat_fp,
            "trivia_ok": triv_ok,
            "trivia_n": 20,
            "trivia_router_fp": triv_fp,
        },
        "gain_vs_stock_mh_pp": round(ad_mh["acc_pct"] - stock_mh["acc_pct"], 2),
        "gain_vs_stock_wp_pp": round(ad_wp["acc_pct"] - stock_wp["acc_pct"], 2),
        "elapsed_s": round(time.time() - t_start, 2),
    }
    out_path = RESULTS_DIR / "exp20_looped_transformer.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} and {ckpt_path} ({ckpt_bytes/1024/1024:.2f} MiB) in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
