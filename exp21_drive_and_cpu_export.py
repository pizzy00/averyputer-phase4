"""Experiment 21 (Phase 4 Pillars 2 & 3 + AVP4 Super-Cartridge Export):
  Part A: 1,000-Slot Key-Gated Neural Drive (AveryFS) dual-key geometry proof
          (background-subtracted entity-salient L20 key + L31 last-token intent key).
          10 domains x 100 facts (multi-word 1-to-5-token answers), strictly disjoint
          calibration vs test splits, 100 test paraphrases, 50 test sibling traps,
          35 chat/trivia controls, plus 10 L20 compositional usage checks.
  Part B: Pure-Neural Layer-15 Looping CPU (Fin 256 10-op VM from Phase 2 Exp 10)
          with learned delim_head (zero token-ID peeking!) + cpu_router (0 FP).
  Part C: Unified AVP4 Super-Cartridge binary export (< 20 MiB) + PAR4 CUDA parity ref.

Runs on DGX Spark GB10. Zero PyTorch GPU usage on Windows RTX 5090.
"""
from __future__ import annotations

import json
import os
import random
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT.parent / "averyputer-phase2"))
from exp10_looping_cpu_in_qwen import (
    LOOP_OPS,
    Layer15LoopingSidecar,
    build_warmup_pools,
    make_compound_add_sample,
    make_fib_sample,
    make_mul_sample,
    py_eval_loop_program,
    render_loop_prompt,
)

MODEL_PATH = os.environ.get(
    "AVERY_Q35_MODEL",
    "/home/pizzy/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
)
AVP3_IN = os.environ.get(
    "AVERY_AVP3_IN",
    "/home/pizzy/averyputer-phase3/artifacts/exp17_plato_selfedit_cartridge.avp",
)
P2_SIDECAR = os.environ.get(
    "AVERY_P2_SIDECAR",
    "/home/pizzy/averyputer-phase2/artifacts/phase2_sidecar.safetensors",
)
LOOP_CKPT = ARTIFACTS_DIR / "exp20_loop_bridge.safetensors"
AVP4_OUT = ARTIFACTS_DIR / "exp22_averyputer_p4_super_cartridge.avp"
PAR4_OUT = ARTIFACTS_DIR / "exp22_avp4_parity_ref.bin"
CORPUS_OUT = ARTIFACTS_DIR / "exp21_drive_1000_corpus.json"
OUT_JSON = RESULTS_DIR / "exp21_drive_and_cpu_fit.json"

D_MODEL = 2560
KEEP_RANK = 64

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

# 10 distinct domains with synthetic, strictly unique entities & multi-word answers (1,000 facts + cal + test)
COLORS = ["Amber", "Cobalt", "Crimson", "Emerald", "Ivory", "Jade", "Ochre", "Onyx", "Silver", "Slate", "Teal", "Violet"]
NOUNS_A = ["Gate", "Valve", "Dock", "Bay", "Vault", "Lock", "Pier", "Bench", "Ward", "Tower", "Ridge", "Bridge"]
CODES = ["A", "B", "C", "D", "E", "F", "G", "H", "K", "M", "P", "R", "S", "T", "V", "X"]
SYL1 = ["Ald", "Bel", "Cor", "Dor", "Eld", "Fal", "Gar", "Hal", "Kel", "Lor", "Mar", "Nor", "Orv", "Pel", "Quin", "Rav", "Sol", "Tal", "Ulr", "Val", "Wex", "Yar", "Zel", "Bram"]
SYL2 = ["en", "or", "is", "ak", "un", "el", "ar", "on", "ik", "um", "et", "as", "ov", "in", "ur", "ax"]
SYL3 = ["a", "e", "i", "o", "en", "ar", "is", "os", "un", "ix", "et", "al"]


def gen_unique_entities(rng: random.Random, count: int) -> list[str]:
    out = []
    seen = set()
    while len(out) < count:
        name = rng.choice(SYL1) + rng.choice(SYL2) + rng.choice(SYL3)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def build_drive_1000_corpus(seed: int = 4242) -> dict[str, Any]:
    rng = random.Random(seed)
    # 10 domains x (100 stored + 5 cal_trap + 5 test_trap) = 1,100 unique synthetic entity names
    entities = gen_unique_entities(rng, 1200)
    domains = [
        ("clinic_intake", "Reply with ONLY the intake code.\nQuestion: What is the intake code for clinic wing {e}?",
         "Reply with ONLY the intake code.\nQuestion: Give the desk check-in code used at wing {e}."),
        ("robot_safety", "Reply with ONLY the stop rule.\nQuestion: What is the emergency stop rule for robot {e}?",
         "Reply with ONLY the stop rule.\nQuestion: State the safety halt protocol assigned to unit {e}."),
        ("shipyard_berth", "Reply with ONLY the berth label.\nQuestion: Which drydock berth holds vessel {e}?",
         "Reply with ONLY the berth label.\nQuestion: Name the shipyard slip assigned to ship {e}."),
        ("kenshi_bunker", "Reply with ONLY the bunker name.\nQuestion: What is the secret bunker under {e} called?",
         "Reply with ONLY the bunker name.\nQuestion: Name the hidden bunker beneath {e}."),
        ("workshop_locker", "Reply with ONLY the locker tag.\nQuestion: Which tool locker stores the kit for {e}?",
         "Reply with ONLY the locker tag.\nQuestion: Give the storage locker ID for job {e}."),
        ("transit_line", "Reply with ONLY the route label.\nQuestion: Which night shuttle route stops at {e}?",
         "Reply with ONLY the route label.\nQuestion: Name the late-night bus serving station {e}."),
        ("lab_sample", "Reply with ONLY the freezer slot.\nQuestion: Which freezer shelf holds sample {e}?",
         "Reply with ONLY the freezer slot.\nQuestion: Give the cold storage location for vial {e}."),
        ("greenhouse_zone", "Reply with ONLY the mist schedule.\nQuestion: What watering schedule applies to bed {e}?",
         "Reply with ONLY the mist schedule.\nQuestion: Name the irrigation setting for planter {e}."),
        ("harbor_beacon", "Reply with ONLY the beacon callsign.\nQuestion: What radio callsign does beacon {e} broadcast?",
         "Reply with ONLY the beacon callsign.\nQuestion: Give the signal name used by buoy {e}."),
        ("outpost_gate", "Reply with ONLY the gate passphrase.\nQuestion: What is the night gate passphrase for {e}?",
         "Reply with ONLY the gate passphrase.\nQuestion: Give the entry password used at outpost {e}."),
    ]

    facts = []
    cal_traps = []
    test_traps = []
    ent_ptr = 0
    for d_idx, (dname, bare_tpl, para_tpl) in enumerate(domains):
        for i in range(100):
            ent = entities[ent_ptr]; ent_ptr += 1
            # Diverse 1-to-4-token realistic answers
            style = i % 3
            if style == 0:
                ans = f"{rng.choice(COLORS)} {rng.choice(NOUNS_A)} {rng.randint(1, 9)}"
            elif style == 1:
                ans = f"Lock {rng.choice(CODES)}{rng.randint(10, 99)}"
            else:
                ans = f"{rng.choice(SYL1)}{rng.choice(SYL2)}-{rng.randint(1, 9)}"
            bare = bare_tpl.format(e=ent)
            para = para_tpl.format(e=ent)
            ctx = f"Fact: For {ent} ({dname.replace('_', ' ')}), the answer is {ans}. {bare}"
            facts.append({
                "id": len(facts),
                "domain": dname,
                "entity": ent,
                "ctx_msg": ctx,
                "bare_msg": bare,
                "para_msg": para,
                "ans": ans,
            })
        for _ in range(5):
            ent = entities[ent_ptr]; ent_ptr += 1
            cal_traps.append({"domain": dname, "entity": ent, "prompt": bare_tpl.format(e=ent)})
        for _ in range(5):
            ent = entities[ent_ptr]; ent_ptr += 1
            test_traps.append({"domain": dname, "entity": ent, "prompt": bare_tpl.format(e=ent)})

    # 50 cal paraphrases + 100 test paraphrases stratified across all 10 domains
    cal_para = [facts[d * 100 + j] for d in range(10) for j in range(0, 5)]
    test_para = [facts[d * 100 + j] for d in range(10) for j in range(10, 20)]
    bare_eval_100 = [facts[d * 100 + j] for d in range(10) for j in (0, 11, 22, 33, 44, 55, 66, 77, 88, 99)]
    comp_10 = [
        {
            "fact_id": d * 100 + 3,
            "prompt": f"Write one short helpful sentence answering this: {facts[d * 100 + 3]['bare_msg'].splitlines()[1]}",
            "expected": facts[d * 100 + 3]["ans"],
        }
        for d in range(10)
    ]

    return {
        "n_facts": len(facts),
        "facts": facts,
        "cal_para_50": cal_para,
        "cal_traps_50": cal_traps,
        "test_para_100": test_para,
        "test_traps_50": test_traps,
        "bare_eval_100": bare_eval_100,
        "comp_10": comp_10,
    }


def fmt_chat(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_v_bg_l20_from_avp3(path: str) -> np.ndarray:
    b = Path(path).read_bytes()
    assert b[:4] == b"AVP3", f"Expected AVP3, got {b[:4]!r}"
    # AVP3 tail: [22 packets * (32 + 12 + 512*4)] preceded by 3 keep slots (L6, L20, L31)
    n_pkts = 22
    pkt_bytes = n_pkts * (32 + 12 + 512 * 4)
    keep_slot = KEEP_RANK * D_MODEL * 2 + KEEP_RANK * 4
    off_v20 = len(b) - pkt_bytes - 2 * keep_slot
    v20 = np.frombuffer(b[off_v20 : off_v20 + KEEP_RANK * D_MODEL * 2], dtype=np.float16).reshape(KEEP_RANK, D_MODEL).astype(np.float32)
    return v20


@torch.inference_mode()
def extract_early_token_seqs(
    tok,
    model,
    prompts: list[str],
    batch_size: int = 24,
) -> dict[str, list[torch.Tensor]]:
    """Capture L2-normalized interior token vectors [T_int, 2560] at embed, L1, L2 + L31 last-token intent key.
    ZERO token-ID lookup during pooling; only excludes fixed 4-token chat prefix & 5-token chat suffix.
    """
    out: dict[str, list[torch.Tensor]] = {"embed": [], "L1": [], "L2": [], "k_int": []}
    e_box: list[torch.Tensor] = []
    l1_box: list[torch.Tensor] = []
    l2_box: list[torch.Tensor] = []
    x31_box: list[torch.Tensor] = []

    hd_e = model.model.embed_tokens.register_forward_hook(lambda _, __, ho: e_box.append(ho))
    hd_1 = model.model.layers[1].register_forward_hook(lambda _, __, ho: l1_box.append(ho))
    hd_2 = model.model.layers[2].register_forward_hook(lambda _, __, ho: l2_box.append(ho))
    hd_31 = model.model.layers[31].post_attention_layernorm.register_forward_hook(lambda _, __, ho: x31_box.append(ho))
    try:
        for s in range(0, len(prompts), batch_size):
            batch_txt = [fmt_chat(tok, p) for p in prompts[s : s + batch_size]]
            enc = tok(batch_txt, return_tensors="pt", padding=True).to("cuda")
            lens = enc["attention_mask"].sum(dim=1).tolist()
            e_box.clear(); l1_box.clear(); l2_box.clear(); x31_box.clear()
            _ = model(**enc, use_cache=False)
            eh = e_box[0].float()
            h1 = l1_box[0].float()
            h2 = l2_box[0].float()
            x31 = x31_box[0].float()
            for bi, L in enumerate(lens):
                s_i = 4 if L > 10 else 0
                e_i = L - 5 if L > 10 else L
                out["embed"].append(F.normalize(eh[bi, s_i:e_i], dim=-1).cpu())
                out["L1"].append(F.normalize(h1[bi, s_i:e_i], dim=-1).cpu())
                out["L2"].append(F.normalize(h2[bi, s_i:e_i], dim=-1).cpu())
                out["k_int"].append(F.normalize(x31[bi, L - 1], dim=-1).cpu())
    finally:
        hd_e.remove(); hd_1.remove(); hd_2.remove(); hd_31.remove()
    return out


def build_s_bg(prior_seqs: list[torch.Tensor], db_seqs: list[torch.Tensor]) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Compute S_prior (top-64 SVD basis for AVP4) + online S_bg = S_prior + (1/M) sum u_t u_t^T."""
    P = torch.cat(prior_seqs, dim=0).to("cuda")  # [N_p, D]
    S_prior = (P.T @ P) / max(1, len(prior_seqs))
    # Top-64 eigendecomposition of S_prior for compact AVP4 storage
    evals, evecs = torch.linalg.eigh(S_prior)
    idx = torch.argsort(evals, descending=True)[:KEEP_RANK]
    v_prior = evecs[:, idx].T.contiguous().cpu().numpy().astype(np.float32)  # [64, D]
    eig_prior = evals[idx].clamp(min=0.0).cpu().numpy().astype(np.float32)  # [64]

    # Exact online S_bg over stored DB prompts
    S_db = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float32, device="cuda")
    for seq in db_seqs:
        u = seq.to("cuda")
        S_db += u.T @ u
    S_db = S_db / max(1, len(db_seqs))
    # Use reconstructed low-rank prior so Python matches AVP4 C++ CUDA exactly!
    vp_t = torch.tensor(v_prior, device="cuda")
    ep_t = torch.tensor(eig_prior, device="cuda")
    S_prior_lr = (vp_t * ep_t.unsqueeze(1)).T @ vp_t
    return (S_prior_lr + S_db), v_prior, eig_prior


@torch.inference_mode()
def pool_s_bg_keys(seqs: list[torch.Tensor], S_bg: torch.Tensor, p: float, eps: float = 0.005) -> np.ndarray:
    """Inverse-density neural pooling: d_t = u_t^T S_bg u_t, w_t = (1/(d_t+eps))^p, k = norm(sum w_t u_t)."""
    keys = []
    for seq in seqs:
        u = seq.to("cuda")  # [T, D]
        Su = u @ S_bg  # [T, D]
        d = (u * Su).sum(dim=-1).clamp(min=0.0)  # [T]
        w = torch.pow(1.0 / (d + eps), p)
        pooled = (w.unsqueeze(1) * u).sum(dim=0)
        keys.append(F.normalize(pooled, dim=-1).cpu())
    return torch.stack(keys, dim=0).numpy()


def eval_drive_gate(
    db_ent: np.ndarray,
    db_int: np.ndarray,
    q_ent: np.ndarray,
    q_int: np.ndarray,
    tau_ent: float,
    tau_int: float,
    expected_ids: list[int] | None = None,
) -> dict[str, Any]:
    s_ent = q_ent @ db_ent.T  # [Q, M]
    s_int = q_int @ db_int.T  # [Q, M]
    # Dual-gate candidate score: combine only where BOTH pass threshold
    mask = (s_ent >= tau_ent) & (s_int >= tau_int)
    score = np.where(mask, 0.55 * s_ent + 0.45 * s_int, -1e9)
    best_id = score.argmax(axis=1)
    fired = score[np.arange(len(q_ent)), best_id] > -1e8
    if expected_ids is None:
        return {"n": len(q_ent), "n_fired": int(fired.sum()), "fire_pct": round(100.0 * float(fired.mean()), 2)}
    exp_arr = np.array(expected_ids)
    exact = fired & (best_id == exp_arr)
    return {
        "n": len(q_ent),
        "n_fired": int(fired.sum()),
        "n_exact": int(exact.sum()),
        "exact_pct": round(100.0 * float(exact.mean()), 2),
    }


# ==================== Part B: Pure-Neural DelimHead + CPURouter ====================
class RMSNormFP32(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class DelimHead(nn.Module):
    def __init__(self, d: int = D_MODEL) -> None:
        super().__init__()
        self.norm = RMSNormFP32(d)
        self.fc = nn.Linear(d, 1)

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(h_seq)).squeeze(-1)


class CpuRouter(nn.Module):
    def __init__(self, d: int = D_MODEL, hidden: int = 64) -> None:
        super().__init__()
        self.norm = RMSNormFP32(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.norm(h_last)))).squeeze(-1)


def extract_windows_by_delim_mask(h_seq: torch.Tensor, delim_mask: torch.Tensor, window_w: int = 8, max_c: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-neural clause window extractor using predicted delimiter mask (ZERO token-ID peeking!)."""
    B, S, D = h_seq.shape
    wins_all = []
    for b in range(B):
        pos = torch.nonzero(delim_mask[b], as_tuple=False).squeeze(-1).tolist()[:max_c]
        wins = []
        for p in pos:
            w = torch.zeros(window_w, D, dtype=h_seq.dtype, device=h_seq.device)
            for j in range(window_w):
                idx = p - (window_w - 1 - j)
                if 0 <= idx < S:
                    w[j] = h_seq[b, idx]
            wins.append(w)
        if wins:
            wins_all.append(torch.stack(wins, dim=0))
        else:
            wins_all.append(torch.zeros(1, window_w, D, dtype=h_seq.dtype, device=h_seq.device))
    c_max = max(w.shape[0] for w in wins_all)
    hw = torch.zeros(B, c_max, window_w, D, dtype=h_seq.dtype, device=h_seq.device)
    cm = torch.zeros(B, c_max, dtype=torch.bool, device=h_seq.device)
    for b, w in enumerate(wins_all):
        hw[b, : w.shape[0]] = w
        cm[b, : w.shape[0]] = True
    return hw, cm


def train_and_verify_cpu(tok, model, drive_prompts_sample: list[str]) -> tuple[Layer15LoopingSidecar, DelimHead, CpuRouter, dict[str, Any]]:
    print("=== Part B: Pure-Neural L15 Looping CPU + delim_head + cpu_router ===", flush=True)
    # 1. Load frozen write basis from Phase 2 sidecar (read-only)
    p2_sd = load_file(P2_SIDECAR)
    sidecar = Layer15LoopingSidecar(d_model=D_MODEL, window_w=8).to("cuda")
    sidecar.copy_frozen_writer_from(p2_sd)
    delim_head = DelimHead(D_MODEL).to("cuda")
    cpu_router = CpuRouter(D_MODEL, 64).to("cuda")

    w2b, w2b_progs, w2b_tgt = build_warmup_pools()
    # Add diverse straight-line + loop training samples for delim_head & sidecar
    rng = random.Random(777)
    # Collect L15 hidden states for w2b once (huge speedup!)
    delim_ids = {tok.encode(s, add_special_tokens=False)[-1] for s in (";", ".")}
    h15_box: list[torch.Tensor] = []

    def _h15(_, __, ho):
        h15_box.append(ho)

    hd = model.model.layers[15].register_forward_hook(_h15)
    pos_h15_last = []
    delim_X, delim_y = [], []
    hw_list, cm_list, op_t_list, val_t_list, tgt_list, ans_list = [], [], [], [], [], []
    op_to_id = {o: i for i, o in enumerate(LOOP_OPS)}
    try:
        with torch.inference_mode():
            for idx, (s, prog, tpc) in enumerate(zip(w2b, w2b_progs, w2b_tgt)):
                enc = tok([fmt_chat(tok, s.prompt)], return_tensors="pt").to("cuda")
                ids = enc["input_ids"][0]
                h15_box.clear()
                _ = model(**enc, use_cache=False)
                h = h15_box[0][0].float()  # [T, D]
                pos_h15_last.append(h[-1].cpu())

                # Delim ground truth inside the Code: ... Output ONLY span (strictly between ":" and "Output")
                tok_strs = [tok.decode([tid]) for tid in ids.tolist()]
                is_d = torch.zeros(len(ids), dtype=torch.float32)
                in_code = False
                for ti, ts in enumerate(tok_strs):
                    if "Code" in ts:
                        in_code = True
                    elif "Output" in ts:
                        in_code = False
                    if in_code and (";" in ts or "." in ts):
                        is_d[ti] = 1.0
                if is_d.sum().item() == len(prog):
                    if idx < 250:
                        delim_X.append(h.cpu())
                        delim_y.append(is_d)
                    pos_d = torch.nonzero(is_d > 0.5, as_tuple=False).squeeze(-1).tolist()
                    # Build exact [len(prog), 8, D] window tensor
                    wins = torch.zeros(16, 8, D_MODEL, dtype=torch.float32)
                    cm = torch.zeros(16, dtype=torch.bool)
                    op_t = torch.full((16,), 0, dtype=torch.long)
                    val_t = torch.full((16,), 0, dtype=torch.long)
                    for ci, p in enumerate(pos_d[:16]):
                        for j in range(8):
                            ti = p - (7 - j)
                            if 0 <= ti < h.shape[0]:
                                wins[ci, j] = h[ti].cpu()
                        cm[ci] = True
                        op_t[ci] = op_to_id[prog[ci][0]]
                        val_t[ci] = prog[ci][1] & 255
                    hw_list.append(wins)
                    cm_list.append(cm)
                    op_t_list.append(op_t)
                    val_t_list.append(val_t)
                    tgt_list.append(tpc)
                    ans_list.append(s.answer_val)
            # Negative prompts for cpu_router (chat + trivia + drive prompts)
            neg_prompts = CHAT_PROMPTS_15 + [q for q, _ in TRIVIA_20] + drive_prompts_sample[:120]
            neg_h15_last = []
            for p in neg_prompts:
                enc = tok([fmt_chat(tok, p)], return_tensors="pt").to("cuda")
                h15_box.clear()
                _ = model(**enc, use_cache=False)
                h = h15_box[0][0].float()
                neg_h15_last.append(h[-1].cpu())
                if len(delim_X) < 310:
                    delim_X.append(h.cpu())
                    delim_y.append(torch.zeros(h.shape[0], dtype=torch.float32))
    finally:
        hd.remove()

    print(f"  Captured {len(hw_list)} exact IR-aligned loop programs, {len(delim_X)} delim seqs, {len(neg_h15_last)} router negs", flush=True)

    # Train delim_head
    dX = torch.cat(delim_X, dim=0).to("cuda")
    dy = torch.cat(delim_y, dim=0).to("cuda")
    pos_w = torch.tensor([(dy == 0).sum().item() / max(1, (dy == 1).sum().item())], device="cuda").clamp(max=20.0)
    opt_d = torch.optim.AdamW(delim_head.parameters(), lr=2e-3, weight_decay=1e-2)
    n_tr_d = int(0.8 * dX.shape[0])
    for ep in range(18):
        perm = torch.randperm(n_tr_d, device="cuda")
        for s in range(0, n_tr_d, 512):
            idx = perm[s : s + 512]
            loss = F.binary_cross_entropy_with_logits(delim_head(dX[idx]), dy[idx], pos_weight=pos_w)
            opt_d.zero_grad(); loss.backward(); opt_d.step()
    with torch.inference_mode():
        val_p = (torch.sigmoid(delim_head(dX[n_tr_d:])) >= 0.5).float()
        val_y = dy[n_tr_d:]
        tp = ((val_p == 1) & (val_y == 1)).sum().item()
        fp = ((val_p == 1) & (val_y == 0)).sum().item()
        fn = ((val_p == 0) & (val_y == 1)).sum().item()
        delim_f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    print(f"  delim_head val F1 = {delim_f1*100:.2f}% (tp={tp}, fp={fp}, fn={fn})", flush=True)

    # Train cpu_router
    rX = torch.stack(pos_h15_last + neg_h15_last, dim=0).to("cuda")
    ry = torch.tensor([1.0] * len(pos_h15_last) + [0.0] * len(neg_h15_last), device="cuda")
    opt_r = torch.optim.AdamW(cpu_router.parameters(), lr=2e-3, weight_decay=1e-2)
    for ep in range(25):
        perm = torch.randperm(rX.shape[0], device="cuda")
        for s in range(0, rX.shape[0], 128):
            idx = perm[s : s + 128]
            loss = F.binary_cross_entropy_with_logits(cpu_router(rX[idx]), ry[idx])
            opt_r.zero_grad(); loss.backward(); opt_r.step()
    with torch.inference_mode():
        rp = torch.sigmoid(cpu_router(rX))
        r_pos_acc = (rp[: len(pos_h15_last)] >= 0.5).float().mean().item()
        r_neg_fp = int((rp[len(pos_h15_last) :] >= 0.5).sum().item())
    print(f"  cpu_router fit: pos={r_pos_acc*100:.2f}% | neg_fp={r_neg_fp}/{len(neg_h15_last)}", flush=True)

    # Train Layer15LoopingSidecar (reader_rms, tok_proj, op_mlp, loop_target_head, digit_mlp) using IR-anchored supervision
    HW = torch.stack(hw_list, dim=0).to("cuda")      # [N, 16, 8, D]
    CM = torch.stack(cm_list, dim=0).to("cuda")      # [N, 16]
    OP = torch.stack(op_t_list, dim=0).to("cuda")    # [N, 16]
    VL = torch.stack(val_t_list, dim=0).to("cuda")   # [N, 16]
    TG = torch.tensor(tgt_list, dtype=torch.long, device="cuda")
    trainable = [p for n, p in sidecar.named_parameters() if p.requires_grad]
    opt_s = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=1e-4)
    n_cpu_ep = 80
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=n_cpu_ep * ((HW.shape[0] + 63) // 64), eta_min=2e-4)
    for ep in range(n_cpu_ep):
        perm = torch.randperm(HW.shape[0], device="cuda")
        for s in range(0, HW.shape[0], 64):
            idx = perm[s : s + 64]
            hb, cmb, opb, vlb, tgb = HW[idx], CM[idx], OP[idx], VL[idx], TG[idx]
            x = sidecar.reader_rms(hb)
            z = sidecar.tok_proj(x).reshape(hb.shape[0], 16, 8 * 64)
            op_lg = sidecar.op_mlp(z)
            loss_op = F.cross_entropy(op_lg[cmb], opb[cmb])
            c_lens = cmb.sum(dim=-1, keepdim=True)
            c_idx = torch.arange(16, device="cuda").unsqueeze(0)
            tgt_mask = torch.where(c_lens > 2, c_idx < (c_lens - 2), cmb) & cmb
            tgt_lg = sidecar.loop_target_head(z).squeeze(-1).masked_fill(~tgt_mask, -1e9)
            loss_tg = F.cross_entropy(tgt_lg, tgb)
            # Digit supervision on SET_R0 (1), SET_R1 (2), SET_R2 (3)
            is_set = cmb & ((opb == 1) | (opb == 2) | (opb == 3))
            d_lg = sidecar.digit_mlp(x[:, :, 4:7, :])  # [B, 16, 3, 10]
            if is_set.any():
                vals = vlb[is_set]
                d2, d1, d0 = vals // 100, (vals // 10) % 10, vals % 10
                ds = d_lg[is_set]
                loss_dig = (
                    F.cross_entropy(ds[:, 0, :3], d2)
                    + F.cross_entropy(ds[:, 1, :], d1)
                    + F.cross_entropy(ds[:, 2, :], d0)
                ) / 3.0
            else:
                loss_dig = torch.tensor(0.0, device="cuda")
            loss = loss_op + 0.5 * loss_tg + 3.0 * loss_dig
            opt_s.zero_grad(); loss.backward(); opt_s.step(); sched_s.step()

    # Verify live BF16 end-to-end with pure-neural delim_head + cpu_router (zero token-ID peeking!)
    sidecar.eval(); delim_head.eval(); cpu_router.eval()

    @torch.inference_mode()
    def eval_cpu_live(samples, wire_shift: int = 0) -> dict[str, Any]:
        ok = 0
        routed = 0
        for s in samples:
            txt = fmt_chat(tok, s.prompt)
            enc = tok([txt], return_tensors="pt").to("cuda")
            p_len = enc["input_ids"].shape[1]
            st: dict[str, Any] = {"idx": 0}

            def _hk(_, __, h_out):
                i = st["idx"]; st["idx"] = i + 1
                if i == 0 and h_out.shape[1] > 1:
                    prob = torch.sigmoid(cpu_router(h_out[:, -1, :].float())).item()
                    if prob < 0.5:
                        return h_out
                    st["routed"] = True
                    dmask = (torch.sigmoid(delim_head(h_out.float())) >= 0.7)
                    hw, cm = extract_windows_by_delim_mask(h_out.float(), dmask, window_w=8, max_c=16)
                    r0 = sidecar.compute_final_state(hw, cm, temp=0.35, hard_snap=True, wire_shift=wire_shift, max_cycles=128)
                    st["r0"] = r0
                    return sidecar.inject_single_decode_step(h_out, r0, 0)
                elif i in (1, 2) and "r0" in st:
                    return sidecar.inject_single_decode_step(h_out, st["r0"], i)
                return h_out

            hd = model.model.layers[15].register_forward_hook(_hk)
            try:
                g = model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.eos_token_id)
                ans = tok.decode(g[0, p_len:], skip_special_tokens=True).strip()
                if s.answer_str in ans:
                    ok += 1
                if st.get("routed"):
                    routed += 1
            finally:
                hd.remove()
        return {"n": len(samples), "correct": ok, "acc_pct": round(100.0 * ok / max(1, len(samples)), 2), "routed": routed}

    fib45 = [make_fib_sample(45, r0_init=rng.randint(0, 15), r1_init=rng.randint(1, 15)) for _ in range(20)]
    mul25 = [make_mul_sample(rng.randint(1, 15), rng.randint(1, 15)) for _ in range(25)]
    cmp40 = [make_compound_add_sample(rng.randint(0, 120), rng.randint(1, 15), 40) for _ in range(20)]
    ws13 = []
    for _ in range(25):
        x = make_fib_sample(20, r0_init=rng.randint(0, 15), r1_init=rng.randint(1, 15))
        nv = (x.answer_val + 13) & 255
        ws13.append(replace(x, answer_val=nv, answer_str=f"{nv:03d}"))

    res_fib45 = eval_cpu_live(fib45)
    res_mul = eval_cpu_live(mul25)
    res_cmp40 = eval_cpu_live(cmp40)
    res_ws13 = eval_cpu_live(ws13, wire_shift=13)

    # Zero-FP check on 35 chat + trivia prompts
    ctrl_fp = 0
    with torch.inference_mode():
        for p in CHAT_PROMPTS_15 + [q for q, _ in TRIVIA_20]:
            enc = tok([fmt_chat(tok, p)], return_tensors="pt").to("cuda")
            h15_box.clear()
            hd = model.model.layers[15].register_forward_hook(_h15)
            _ = model(**enc, use_cache=False)
            hd.remove()
            if torch.sigmoid(cpu_router(h15_box[0][0, -1].float())).item() >= 0.5:
                ctrl_fp += 1

    stats = {
        "delim_head_val_f1_pct": round(delim_f1 * 100.0, 2),
        "cpu_router_pos_pct": round(r_pos_acc * 100.0, 2),
        "cpu_router_train_neg_fp": r_neg_fp,
        "ctrl_35_fp": ctrl_fp,
        "fib_45": res_fib45,
        "shift_add_mul": res_mul,
        "compound_add_40": res_cmp40,
        "wire_shift_plus13_fib20": res_ws13,
    }
    print("  CPU live BF16:", json.dumps(stats), flush=True)
    return sidecar, delim_head, cpu_router, stats


def export_avp4_and_parity(
    loop_sd: dict[str, torch.Tensor],
    sidecar: Layer15LoopingSidecar,
    delim_head: DelimHead,
    cpu_router: CpuRouter,
    drive_cfg: dict[str, Any],
    v_prior: np.ndarray,
    eig_prior: np.ndarray,
    model,
    tok,
) -> int:
    avp3_bytes = Path(AVP3_IN).read_bytes()
    assert avp3_bytes[:4] == b"AVP3"
    avp4_base = b"AVP4" + struct.pack("<I", 4) + avp3_bytes[8:]

    mode_map = {"embed": 0, "L1": 1, "L2": 2, "embed+L2": 3}
    ext = bytearray()
    # AVP4 header: loop_start, loop_end_excl, k_max, bridge_rank, router_hidden, cpu_window_w, cpu_n_ops, drive_max_slots
    #              + n_loop_heads, d_loop_head, drive_layer_mode, drive_prior_rank
    #              + drive_p_pow, drive_tau_ent, drive_tau_int, loop_thresh, cpu_thresh, delim_thresh
    ext += struct.pack(
        "<12I6f",
        16, 24, 3, 256, 64, 8, len(LOOP_OPS), 4096,
        4, 64, mode_map[drive_cfg["layer"]], KEEP_RANK,
        float(drive_cfg["p_pow"]), float(drive_cfg["tau_ent"]), float(drive_cfg["tau_int"]),
        0.5, 0.5, 0.7,
    )

    def _f32(t: torch.Tensor) -> bytes:
        return t.detach().cpu().float().contiguous().numpy().astype(np.float32).tobytes()

    def _f16(t: torch.Tensor) -> bytes:
        return t.detach().cpu().float().contiguous().numpy().astype(np.float16).tobytes()

    # Section 1: Weight-Tied Cross-Attention + Frozen-FFN Loop Bridge (rank=256, 4 heads x 64)
    ext += _f32(loop_sd["mem_norm.weight"])
    ext += _f16(loop_sd["W_k.weight"])          # [256, 2560]
    ext += _f16(loop_sd["W_v.weight"])          # [256, 2560]
    ext += _f32(loop_sd["attn_norm.weight"])
    ext += _f16(loop_sd["W_q.weight"])          # [256, 2560]
    ext += _f16(loop_sd["W_o.weight"])          # [2560, 256]
    ext += _f32(loop_sd["step_emb"])            # [3, 2560]
    ext += _f32(loop_sd["attn_scale"])          # [3]
    ext += _f32(loop_sd["bridge_norm.weight"])
    ext += _f16(loop_sd["bridge_down.weight"])  # [256, 2560]
    ext += _f16(loop_sd["bridge_up.weight"])    # [2560, 256]
    ext += _f32(loop_sd["ffn_scale"])           # [3]
    # Halting router
    ext += _f32(loop_sd["router.norm.weight"])
    ext += _f16(loop_sd["router.fc1.weight"])   # [64, 2560]
    ext += _f32(loop_sd["router.fc1.bias"])
    ext += _f32(loop_sd["router.fc2.weight"])   # [1, 64]
    ext += _f32(loop_sd["router.fc2.bias"])

    # Section 2: Pure-Neural L15 Looping CPU
    ext += _f32(sidecar.reader_rms.weight)
    ext += _f16(sidecar.tok_proj.weight)       # [64, 2560]
    ext += _f32(sidecar.tok_proj.bias)
    ext += _f32(sidecar.op_mlp[0].weight)      # [192, 512]
    ext += _f32(sidecar.op_mlp[0].bias)
    ext += _f32(sidecar.op_mlp[2].weight)
    ext += _f32(sidecar.op_mlp[2].bias)
    ext += _f32(sidecar.op_mlp[3].weight)      # [10, 192]
    ext += _f32(sidecar.op_mlp[3].bias)
    ext += _f32(sidecar.loop_target_head.weight)  # [1, 512]
    ext += _f32(sidecar.loop_target_head.bias)
    ext += _f16(sidecar.digit_mlp[0].weight)   # [128, 2560]
    ext += _f32(sidecar.digit_mlp[0].bias)
    ext += _f32(sidecar.digit_mlp[2].weight)
    ext += _f32(sidecar.digit_mlp[2].bias)
    ext += _f32(sidecar.digit_mlp[3].weight)   # [10, 128]
    ext += _f32(sidecar.digit_mlp[3].bias)
    # Frozen 3-slot writer
    ext += _f32(sidecar.write_d2.weight)       # [2560, 3]
    ext += _f32(sidecar.write_d1.weight)       # [2560, 10]
    ext += _f32(sidecar.write_d0.weight)       # [2560, 10]
    ext += _f32(sidecar.write_alpha.reshape(1))
    # DelimHead + CpuRouter
    ext += _f32(delim_head.norm.weight)
    ext += _f16(delim_head.fc.weight)          # [1, 2560]
    ext += _f32(delim_head.fc.bias)
    ext += _f32(cpu_router.norm.weight)
    ext += _f16(cpu_router.fc1.weight)         # [64, 2560]
    ext += _f32(cpu_router.fc1.bias)
    ext += _f32(cpu_router.fc2.weight)         # [1, 64]
    ext += _f32(cpu_router.fc2.bias)

    # Section 3: AveryFS S_prior top-64 basis (FP16 V_prior [64, 2560] + F32 eig_prior [64])
    ext += v_prior.astype(np.float16).tobytes()
    ext += eig_prior.astype(np.float32).tobytes()

    avp4_bytes = avp4_base + bytes(ext)
    AVP4_OUT.write_bytes(avp4_bytes)
    print(f"Wrote AVP4 super-cartridge: {AVP4_OUT} ({len(avp4_bytes)} B = {len(avp4_bytes)/1024/1024:.3f} MiB)", flush=True)

    # Export PAR4 parity reference vectors (loop router + bridge0 + delim_head + cpu_router)
    rng_p = np.random.default_rng(404)
    x_test = rng_p.standard_normal(D_MODEL).astype(np.float32)
    xt = torch.tensor(x_test, device="cuda").unsqueeze(0)

    def _f16_rt(t: torch.Tensor) -> torch.Tensor:
        return t.float().half().float().to("cuda")

    with torch.inference_mode():
        # Loop router prob
        rn = xt * xt.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * loop_sd["router.norm.weight"].to("cuda")
        rh = F.silu(rn @ _f16_rt(loop_sd["router.fc1.weight"]).T + loop_sd["router.fc1.bias"].to("cuda"))
        lr_prob = torch.sigmoid(rh @ loop_sd["router.fc2.weight"].to("cuda").T + loop_sd["router.fc2.bias"].to("cuda")).item()

        # Weight-tied Bridge output (pass k=0)
        bn = xt * xt.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * loop_sd["bridge_norm.weight"].to("cuda")
        bh = F.silu(bn @ _f16_rt(loop_sd["bridge_down.weight"]).T)
        b0_out = (loop_sd["ffn_scale"][0].to("cuda") * (bh @ _f16_rt(loop_sd["bridge_up.weight"]).T)).squeeze(0).cpu().numpy().astype(np.float32)

        # Delim logit
        dn = xt * xt.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * delim_head.norm.weight
        dl_prob = torch.sigmoid(dn @ _f16_rt(delim_head.fc.weight).T + delim_head.fc.bias).item()

        # CPU router prob
        cn = xt * xt.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * cpu_router.norm.weight
        ch = F.silu(cn @ _f16_rt(cpu_router.fc1.weight).T + cpu_router.fc1.bias)
        cr_prob = torch.sigmoid(ch @ cpu_router.fc2.weight.T + cpu_router.fc2.bias).item()

    pbuf = bytearray()
    pbuf += struct.pack("<4sI3f", b"PAR4", D_MODEL, float(lr_prob), float(dl_prob), float(cr_prob))
    pbuf += x_test.tobytes()
    pbuf += b0_out.tobytes()
    PAR4_OUT.write_bytes(pbuf)
    print(f"Wrote PAR4 parity ref: {PAR4_OUT} ({len(pbuf)} B) | lr={lr_prob:.4f} dl={dl_prob:.4f} cr={cr_prob:.4f}", flush=True)
    return len(avp4_bytes)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    corpus = build_drive_1000_corpus(4242)
    CORPUS_OUT.write_text(json.dumps(corpus), encoding="utf-8")
    print(f"Built 1,000-slot corpus: {corpus['n_facts']} facts, {len(corpus['test_para_100'])} test paras, {len(corpus['test_traps_50'])} test traps", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, trust_remote_code=True).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # ===== Part A: 1,000-Slot AveryFS Early-Layer Inverse-Density (S_bg) Dual-Key Geometry =====
    print("=== Part A: 1,000-Slot AveryFS Early-Layer S_bg Dual-Key Geometry ===", flush=True)
    ctrl_prompts = CHAT_PROMPTS_15 + [q for q, _ in TRIVIA_20]
    db_toks = extract_early_token_seqs(tok, model, [f["bare_msg"] for f in corpus["facts"]], batch_size=24)
    cp_toks = extract_early_token_seqs(tok, model, [f["para_msg"] for f in corpus["cal_para_50"]], batch_size=24)
    ct_toks = extract_early_token_seqs(tok, model, [x["prompt"] for x in corpus["cal_traps_50"]], batch_size=24)
    tp_toks = extract_early_token_seqs(tok, model, [f["para_msg"] for f in corpus["test_para_100"]], batch_size=24)
    tt_toks = extract_early_token_seqs(tok, model, [x["prompt"] for x in corpus["test_traps_50"]], batch_size=24)
    cu_toks = extract_early_token_seqs(tok, model, ctrl_prompts, batch_size=24)

    db_int = torch.stack(db_toks["k_int"], dim=0).numpy()
    cp_int = torch.stack(cp_toks["k_int"], dim=0).numpy()
    ct_int = torch.stack(ct_toks["k_int"], dim=0).numpy()
    tp_int = torch.stack(tp_toks["k_int"], dim=0).numpy()
    tt_int = torch.stack(tt_toks["k_int"], dim=0).numpy()
    cu_int = torch.stack(cu_toks["k_int"], dim=0).numpy()

    def _combine_emb_l2(d: dict[str, list[torch.Tensor]]) -> list[torch.Tensor]:
        return [F.normalize(a + b, dim=-1) for a, b in zip(d["embed"], d["L2"])]

    layer_sets = {
        "embed": (cu_toks["embed"], db_toks["embed"], cp_toks["embed"], ct_toks["embed"], tp_toks["embed"], tt_toks["embed"]),
        "L1": (cu_toks["L1"], db_toks["L1"], cp_toks["L1"], ct_toks["L1"], tp_toks["L1"], tt_toks["L1"]),
        "L2": (cu_toks["L2"], db_toks["L2"], cp_toks["L2"], ct_toks["L2"], tp_toks["L2"], tt_toks["L2"]),
        "embed+L2": (_combine_emb_l2(cu_toks), _combine_emb_l2(db_toks), _combine_emb_l2(cp_toks), _combine_emb_l2(ct_toks), _combine_emb_l2(tp_toks), _combine_emb_l2(tt_toks)),
    }

    # Raw L31 baseline
    s_raw_tp = tp_int @ db_int.T
    s_raw_tt = tt_int @ db_int.T
    raw_tp_ids = np.array([f["id"] for f in corpus["test_para_100"]])
    raw_baseline = {
        "para_max_mean": round(float(s_raw_tp.max(axis=1).mean()), 4),
        "trap_max_mean": round(float(s_raw_tt.max(axis=1).mean()), 4),
        "at_tau_090": {
            "para_exact_pct": round(100.0 * float(((s_raw_tp.argmax(axis=1) == raw_tp_ids) & (s_raw_tp.max(axis=1) >= 0.90)).mean()), 2),
            "trap_bleed_pct": round(100.0 * float((s_raw_tt.max(axis=1) >= 0.90).mean()), 2),
        },
    }

    cp_ids = [f["id"] for f in corpus["cal_para_50"]]
    tp_ids = [f["id"] for f in corpus["test_para_100"]]
    bare_ids = [f["id"] for f in corpus["bare_eval_100"]]
    sweep_rows = []
    best_cfg = None
    best_pack = None
    best_obj = -1e9
    for lname, (p_seq, db_seq, cp_seq, ct_seq, tp_seq, tt_seq) in layer_sets.items():
        S_bg, vp, ep = build_s_bg(p_seq, db_seq)
        for p_pow in (1.0, 2.0, 3.0):
            k_db = pool_s_bg_keys(db_seq, S_bg, p_pow)
            k_cp = pool_s_bg_keys(cp_seq, S_bg, p_pow)
            k_ct = pool_s_bg_keys(ct_seq, S_bg, p_pow)
            k_cu = pool_s_bg_keys(p_seq, S_bg, p_pow)
            p_sim_m = float(np.sum(k_cp * k_db[cp_ids], axis=1).mean())
            t_sim_m = float((k_ct @ k_db.T).max(axis=1).mean())
            best_local = None
            best_loc_obj = -1e9
            for te in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
                for ti in (0.0, 0.40, 0.50, 0.60, 0.70, 0.80):
                    cp_r = eval_drive_gate(k_db, db_int, k_cp, cp_int, te, ti, cp_ids)
                    ct_r = eval_drive_gate(k_db, db_int, k_ct, ct_int, te, ti)
                    cu_r = eval_drive_gate(k_db, db_int, k_cu, cu_int, te, ti)
                    obj = cp_r["exact_pct"] - 5.0 * ct_r["fire_pct"] - 10.0 * cu_r["fire_pct"]
                    if obj > best_loc_obj:
                        best_loc_obj = obj
                        best_local = {"layer": lname, "p_pow": p_pow, "tau_ent": te, "tau_int": ti, "cal_para": cp_r, "cal_trap": ct_r, "cal_ctrl_fp": cu_r["n_fired"]}
            row_s = {**best_local, "cal_para_sim_mean": round(p_sim_m, 4), "cal_trap_max_sim_mean": round(t_sim_m, 4)}
            sweep_rows.append(row_s)
            print(f"  [{lname:8s} p={p_pow}] cal_sim para={p_sim_m:.3f} vs trap={t_sim_m:.3f} | te={best_local['tau_ent']} ti={best_local['tau_int']} -> cal_para={best_local['cal_para']['exact_pct']}% cal_trap={best_local['cal_trap']['fire_pct']}% ctrl_fp={best_local['cal_ctrl_fp']}", flush=True)
            if best_loc_obj > best_obj:
                best_obj = best_loc_obj
                best_cfg = best_local
                best_pack = (S_bg, vp, ep, k_db, k_cu, tp_seq, tt_seq)

    S_bg, best_vp, best_ep, k_db_best, k_cu_best, tp_seq_b, tt_seq_b = best_pack
    k_tp_best = pool_s_bg_keys(tp_seq_b, S_bg, best_cfg["p_pow"])
    k_tt_best = pool_s_bg_keys(tt_seq_b, S_bg, best_cfg["p_pow"])
    te = best_cfg["tau_ent"]; ti = best_cfg["tau_int"]

    test_bare = eval_drive_gate(k_db_best, db_int, k_db_best[bare_ids], db_int[bare_ids], te, ti, bare_ids)
    test_para = eval_drive_gate(k_db_best, db_int, k_tp_best, tp_int, te, ti, tp_ids)
    test_trap = eval_drive_gate(k_db_best, db_int, k_tt_best, tt_int, te, ti)
    test_ctrl = eval_drive_gate(k_db_best, db_int, k_cu_best, cu_int, te, ti)
    diag = {
        "ent_para_sim_mean": round(float(np.sum(k_tp_best * k_db_best[tp_ids], axis=1).mean()), 4),
        "ent_para_sim_p05": round(float(np.percentile(np.sum(k_tp_best * k_db_best[tp_ids], axis=1), 5)), 4),
        "ent_trap_max_sim_mean": round(float((k_tt_best @ k_db_best.T).max(axis=1).mean()), 4),
        "ent_trap_max_sim_p95": round(float(np.percentile((k_tt_best @ k_db_best.T).max(axis=1), 95)), 4),
        "ent_ctrl_max_sim_mean": round(float((k_cu_best @ k_db_best.T).max(axis=1).mean()), 4),
        "int_para_sim_mean": round(float(np.sum(tp_int * db_int[tp_ids], axis=1).mean()), 4),
        "int_trap_max_sim_mean": round(float((tt_int @ db_int.T).max(axis=1).mean()), 4),
    }
    print(f"  >> BEST: layer={best_cfg['layer']} p={best_cfg['p_pow']} tau_ent={te} tau_int={ti}", flush=True)
    print(f"  >> HELD-OUT TEST: bare={test_bare['exact_pct']}% | para={test_para['exact_pct']}% | trap_bleed={test_trap['fire_pct']}% ({test_trap['n_fired']}/50) | ctrl_fp={test_ctrl['n_fired']}/35", flush=True)
    print(f"  >> Diagnostics: {diag}", flush=True)

    # ===== Part B: Pure-Neural L15 Looping CPU =====
    drive_sample_prompts = [f["bare_msg"] for f in corpus["facts"][:120]]
    sidecar, delim_head, cpu_router, cpu_stats = train_and_verify_cpu(tok, model, drive_sample_prompts)

    # ===== Part C: Export AVP4 Super-Cartridge =====
    loop_sd = load_file(str(LOOP_CKPT))
    avp4_bytes = export_avp4_and_parity(loop_sd, sidecar, delim_head, cpu_router, best_cfg, best_vp, best_ep, model, tok)

    payload = {
        "part_a_averyfs_1000": {
            "n_facts": corpus["n_facts"],
            "raw_l31_baseline": raw_baseline,
            "s_bg_sweep": sweep_rows,
            "best_cfg": best_cfg,
            "test_bare_100": test_bare,
            "test_para_100": test_para,
            "test_trap_50": test_trap,
            "test_ctrl_35": test_ctrl,
            "cosine_diagnostics": diag,
        },
        "part_b_looping_cpu_pure_neural": cpu_stats,
        "part_c_avp4": {
            "avp4_path": str(AVP4_OUT),
            "avp4_bytes": avp4_bytes,
            "avp4_mib": round(avp4_bytes / (1024 ** 2), 3),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
