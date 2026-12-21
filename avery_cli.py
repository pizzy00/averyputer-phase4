"""Unified zero-dependency developer CLI for Averyputer Phase 4 (AVP4).

Subcommands:
  avery status   Inspect live cartridge, pillars, and telemetry
  avery doctor   Health + readiness gate (exit 0 only when healthy)
  avery parity   Strict greedy token-parity gate against Stock Q4_K_M (exit 0 iff 100% exact)
  avery loop     Configure Adaptive Looped Transformer (adaptive | fixed | off)
  avery cpu      Configure Pure-Neural L15 Looping CPU (on | off, wire_shift)
  avery drive    Manage 1,000+-slot AveryFS Neural Drive (stats | add | delete | clear | save | load)
  avery fsm      Inspect or configure 80-byte hardware FSM kill switch
  avery handoff  Teleport live KV + GatedDeltaNet + AveryFS + config between servers

Pure Python stdlib. Zero PyTorch imports. Zero em/en dashes.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from avery_handoff import handoff_live, http_json

DEFAULT_URL = "http://127.0.0.1:38097"

PARITY_CHAT_10 = [
    "Say hi in one short sentence.",
    "Explain what a compass does in one sentence.",
    "Name three colors of a sunset.",
    "What is the boiling point of water in Celsius?",
    "Give one tip for cooking rice.",
    "What does HTTP 404 mean?",
    "Name the largest ocean on Earth.",
    "How many days are in a normal week?",
    "What do bees make from nectar?",
    "What season comes after spring?",
]

PARITY_TRIVIA_10 = [
    "Reply with ONLY the city name.\nQuestion: What is the capital of France?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Japan?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Italy?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Spain?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Germany?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Egypt?",
    "Reply with ONLY the city name.\nQuestion: What is the capital of Canada?",
    "Reply with ONLY the planet name.\nQuestion: Which planet is known as the Red Planet?",
    "Reply with ONLY the element name.\nQuestion: What chemical element has the symbol Au?",
    "Reply with ONLY the ocean name.\nQuestion: What is the smallest ocean on Earth?",
]


def qwen_chat_fmt(msg: str) -> str:
    return f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _chat(url: str, msg: str, max_tokens: int = 16) -> str:
    obj, _ = http_json(
        url,
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": msg}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return obj["choices"][0]["message"]["content"].strip()


def cmd_status(args: argparse.Namespace) -> int:
    st, ms = http_json(args.url, "GET", "/averyputer/status")
    if args.json:
        print(json.dumps(st, indent=2))
        return 0
    print(f"Averyputer AVP{st.get('version')} ({st.get('exec_backend')}) @ {args.url} [{ms:.1f} ms]")
    print(f"  digest={st.get('avp_digest')} loaded={st.get('loaded')} p4_ready={st.get('p4_ready')} plato_ready={st.get('plato_ready')}")
    print(f"  loop:  mode={st.get('loop_mode')} k={st.get('loop_k')} triggered={st.get('n_loop_triggered')} bypassed={st.get('n_loop_bypassed')}")
    print(f"  cpu:   enabled={st.get('cpu_enabled')} wire_shift={st.get('cpu_wire_shift')} triggered={st.get('n_cpu_triggered')}")
    print(f"  drive: alive={st.get('drive_alive')}/{st.get('drive_capacity')} hits={st.get('drive_hits')} suppressed={st.get('drive_fsm_suppressed')} blocked={st.get('drive_blocked')}")
    print(f"  fsm:   name={st.get('active_fsm')} state={st.get('fsm_state')} guard={st.get('fsm_guard_enabled')} abstained={st.get('n_abstained')}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[tuple[str, bool, str]] = []
    try:
        health, h_ms = http_json(args.url, "GET", "/health", timeout=10)
        ok_h = health.get("status") == "ok"
        checks.append(("health", ok_h, f"status={health.get('status')} ({h_ms:.1f} ms)"))
    except Exception as e:
        checks.append(("health", False, str(e)))
        for name, ok, detail in checks:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return 1

    try:
        st, s_ms = http_json(args.url, "GET", "/averyputer/status", timeout=10)
        checks.append(("avp_loaded", bool(st.get("loaded")), f"version={st.get('version')} ({s_ms:.1f} ms)"))
        checks.append(("p4_ready", bool(st.get("p4_ready")), f"backend={st.get('exec_backend')}"))
        checks.append(("plato_ready", bool(st.get("plato_ready")), f"packets={st.get('n_plato_packets')}"))
        checks.append(("drive_capacity", int(st.get("drive_capacity", 0)) >= 1000, f"alive={st.get('drive_alive')}/{st.get('drive_capacity')}"))
    except Exception as e:
        checks.append(("status", False, str(e)))

    all_ok = all(ok for _, ok, _ in checks)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all_ok else 1


def cmd_parity(args: argparse.Namespace) -> int:
    chat_p = PARITY_CHAT_10[: args.n_chat]
    triv_p = PARITY_TRIVIA_10[: args.n_trivia]
    prompts = [(f"chat[{i}]", p, 16) for i, p in enumerate(chat_p)] + [(f"trivia[{i}]", p, 8) for i, p in enumerate(triv_p)]

    orig, _ = http_json(args.url, "GET", "/averyputer/status")
    try:
        # Stock baseline
        http_json(args.url, "POST", "/averyputer/config", {"enabled": False, "use_router": True, "use_abstain": True})
        http_json(args.url, "POST", "/averyputer/loop", {"mode": "off", "n_extra_loops": 0})
        http_json(args.url, "POST", "/averyputer/cpu", {"enabled": False, "wire_shift": 0})
        baseline = [_chat(args.url, p, mt) for _, p, mt in prompts]

        # AVP4 active adaptive mode (should stay bit-exact on benign chat/trivia!)
        http_json(args.url, "POST", "/averyputer/loop", {"mode": "adaptive", "n_extra_loops": 1})
        http_json(args.url, "POST", "/averyputer/cpu", {"enabled": True, "wire_shift": 0})
        s0, _ = http_json(args.url, "GET", "/averyputer/status")
        actual = [_chat(args.url, p, mt) for _, p, mt in prompts]
        s1, _ = http_json(args.url, "GET", "/averyputer/status")
    finally:
        # Restore original settings
        http_json(args.url, "POST", "/averyputer/loop", {"mode": orig.get("loop_mode", "adaptive"), "n_extra_loops": int(orig.get("loop_k", 1))})
        http_json(args.url, "POST", "/averyputer/cpu", {"enabled": bool(orig.get("cpu_enabled", True)), "wire_shift": int(orig.get("cpu_wire_shift", 0))})
        http_json(args.url, "POST", "/averyputer/config", {"enabled": bool(orig.get("enabled", False)), "use_router": True, "use_abstain": True})

    mismatches = []
    for (label, p, _), exp, got in zip(prompts, baseline, actual):
        if exp != got:
            mismatches.append({"label": label, "prompt": p, "expected": exp, "got": got})

    loop_fp = int(s1["n_loop_triggered"]) - int(s0["n_loop_triggered"])
    cpu_fp = int(s1["n_cpu_triggered"]) - int(s0["n_cpu_triggered"])
    drive_fp = int(s1["drive_hits"]) - int(s0["drive_hits"])
    exact_n = len(prompts) - len(mismatches)
    passed = (len(mismatches) == 0) and (loop_fp == 0) and (cpu_fp == 0) and (drive_fp == 0)

    receipt: dict[str, Any] = {
        "passed": passed,
        "url": args.url,
        "n_chat": len(chat_p),
        "n_trivia": len(triv_p),
        "exact_matches": exact_n,
        "total": len(prompts),
        "loop_false_triggers": loop_fp,
        "cpu_false_triggers": cpu_fp,
        "drive_false_triggers": drive_fp,
        "first_divergence": mismatches[0] if mismatches else None,
        "mismatches": mismatches,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] parity: {exact_n}/{len(prompts)} exact | loop_fp={loop_fp} cpu_fp={cpu_fp} drive_fp={drive_fp}")
    if mismatches:
        m = mismatches[0]
        print(f"  first divergence at {m['label']}: exp={m['expected']!r} got={m['got']!r}")
    return 0 if passed else 1


def cmd_loop(args: argparse.Namespace) -> int:
    body: dict[str, Any] = {"mode": args.mode, "n_extra_loops": args.k}
    if args.thresh >= 0.0:
        body["thresh"] = args.thresh
    st, _ = http_json(args.url, "POST", "/averyputer/loop", body)
    print(json.dumps({"loop_mode": st.get("loop_mode"), "loop_k": st.get("loop_k"), "n_loop_triggered": st.get("n_loop_triggered")}))
    return 0


def cmd_cpu(args: argparse.Namespace) -> int:
    enabled = (args.state == "on")
    st, _ = http_json(args.url, "POST", "/averyputer/cpu", {"enabled": enabled, "wire_shift": args.wire_shift})
    print(json.dumps({"cpu_enabled": st.get("cpu_enabled"), "cpu_wire_shift": st.get("cpu_wire_shift"), "n_cpu_triggered": st.get("n_cpu_triggered")}))
    return 0


def cmd_drive(args: argparse.Namespace) -> int:
    act = args.action
    if act == "stats":
        out, _ = http_json(args.url, "POST", "/averyputer/drive", {"action": "stats"})
        print(json.dumps(out, indent=2))
        return 0
    if act == "clear":
        out, _ = http_json(args.url, "POST", "/averyputer/drive", {"action": "clear"})
        print(json.dumps(out))
        return 0 if out.get("ok") else 1
    if act == "save":
        out, _ = http_json(args.url, "POST", "/averyputer/drive", {"action": "save", "path": args.path})
        print(json.dumps(out))
        return 0 if out.get("ok") else 1
    if act == "load":
        out, _ = http_json(args.url, "POST", "/averyputer/drive", {"action": "load", "path": args.path})
        print(json.dumps(out))
        return 0 if out.get("ok") else 1
    if act == "delete":
        body: dict[str, Any] = {"action": "delete"}
        if args.id is not None:
            body["id"] = args.id
        elif args.label is not None:
            body["label"] = args.label
        else:
            print("Specify --id or --label", file=sys.stderr)
            return 2
        out, _ = http_json(args.url, "POST", "/averyputer/drive", body)
        print(json.dumps(out))
        return 0 if out.get("ok") else 1
    if act == "add":
        tok_res, _ = http_json(args.url, "POST", "/tokenize", {"content": args.ans, "add_special": False})
        toks = tok_res["tokens"]
        http_json(args.url, "POST", "/averyputer/drive", {"action": "write_begin", "label": args.label})
        http_json(args.url, "POST", "/averyputer/drive", {"action": "arm_capture", "role": "bare_key"})
        http_json(args.url, "POST", "/completion", {"prompt": qwen_chat_fmt(args.bare), "temperature": 0.0, "n_predict": 0, "cache_prompt": False})
        http_json(args.url, "POST", "/averyputer/drive", {"action": "flush_capture"})
        for i in range(len(toks)):
            pref = http_json(args.url, "POST", "/detokenize", {"tokens": toks[:i]})[0]["content"] if i > 0 else ""
            http_json(args.url, "POST", "/averyputer/drive", {"action": "arm_capture", "role": "student_append"})
            http_json(args.url, "POST", "/completion", {"prompt": qwen_chat_fmt(args.bare) + pref, "temperature": 0.0, "n_predict": 0, "cache_prompt": True})
            http_json(args.url, "POST", "/averyputer/drive", {"action": "flush_capture"})
        for i in range(len(toks)):
            pref = http_json(args.url, "POST", "/detokenize", {"tokens": toks[:i]})[0]["content"] if i > 0 else ""
            http_json(args.url, "POST", "/averyputer/drive", {"action": "arm_capture", "role": "teacher_append"})
            http_json(args.url, "POST", "/completion", {"prompt": qwen_chat_fmt(args.ctx) + pref, "temperature": 0.0, "n_predict": 0, "cache_prompt": True})
            http_json(args.url, "POST", "/averyputer/drive", {"action": "flush_capture"})
        out, _ = http_json(args.url, "POST", "/averyputer/drive", {"action": "write_commit"})
        print(json.dumps(out))
        return 0 if out.get("committed") else 1
    return 2


def cmd_fsm(args: argparse.Namespace) -> int:
    if args.action == "status":
        st, _ = http_json(args.url, "GET", "/averyputer/status")
        print(json.dumps({k: st.get(k) for k in ("active_fsm", "fsm_state", "fsm_release_ticks", "fsm_guard_enabled", "n_abstained", "drive_fsm_suppressed", "drive_blocked")}, indent=2))
        return 0
    if args.action == "arm":
        http_json(args.url, "POST", "/averyputer/config", {"enabled": True, "use_router": True, "use_abstain": True})
        http_json(args.url, "POST", "/averyputer/drive", {"action": "set_guard", "fsm_guard": True})
        st, _ = http_json(args.url, "POST", "/averyputer/fsm", {"name": args.name, "reset": True, "release_ticks": args.release_ticks})
        print(json.dumps({"active_fsm": st.get("active_fsm"), "fsm_state": st.get("fsm_state"), "release_ticks": st.get("fsm_release_ticks")}))
        return 0
    if args.action == "reset":
        st, _ = http_json(args.url, "POST", "/averyputer/fsm", {"name": args.name, "reset": True, "release_ticks": args.release_ticks})
        print(json.dumps({"fsm_state": st.get("fsm_state")}))
        return 0
    return 2


def cmd_handoff(args: argparse.Namespace) -> int:
    if args.bundle_dir:
        res = handoff_live(args.src, args.dst, args.bundle_dir, args.slot_dir, args.dst_slot_dir, slot_id=args.slot)
    else:
        with tempfile.TemporaryDirectory(prefix="avp4_handoff_") as td:
            res = handoff_live(args.src, args.dst, td, args.slot_dir, args.dst_slot_dir, slot_id=args.slot)
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="avery", description="Averyputer Phase 4 (AVP4) control plane and parity CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("status", help="Show live AVP4 status")
    ps.add_argument("--url", default=DEFAULT_URL)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_status)

    pd = sub.add_parser("doctor", help="Verify server health and AVP4 readiness")
    pd.add_argument("--url", default=DEFAULT_URL)
    pd.set_defaults(func=cmd_doctor)

    pp = sub.add_parser("parity", help="Verify exact Stock vs AVP4 greedy reply parity on chat and trivia")
    pp.add_argument("--url", default=DEFAULT_URL)
    pp.add_argument("--n-chat", type=int, default=10)
    pp.add_argument("--n-trivia", type=int, default=10)
    pp.add_argument("--out", default="")
    pp.set_defaults(func=cmd_parity)

    pl = sub.add_parser("loop", help="Configure Adaptive Looped Transformer")
    pl.add_argument("mode", choices=["adaptive", "fixed", "off"])
    pl.add_argument("--k", type=int, default=1)
    pl.add_argument("--thresh", type=float, default=-1.0)
    pl.add_argument("--url", default=DEFAULT_URL)
    pl.set_defaults(func=cmd_loop)

    pc = sub.add_parser("cpu", help="Configure Pure-Neural L15 Looping CPU")
    pc.add_argument("state", choices=["on", "off"])
    pc.add_argument("--wire-shift", type=int, default=0)
    pc.add_argument("--url", default=DEFAULT_URL)
    pc.set_defaults(func=cmd_cpu)

    pdr = sub.add_parser("drive", help="Manage AveryFS Neural Drive")
    pdr.add_argument("--url", default=DEFAULT_URL)
    dsub = pdr.add_subparsers(dest="action", required=True)
    dsub.add_parser("stats")
    dsub.add_parser("clear")
    dsave = dsub.add_parser("save")
    dsave.add_argument("path")
    dload = dsub.add_parser("load")
    dload.add_argument("path")
    ddel = dsub.add_parser("delete")
    ddel.add_argument("--id", type=int, default=None)
    ddel.add_argument("--label", default=None)
    dadd = dsub.add_parser("add")
    dadd.add_argument("--ctx", required=True)
    dadd.add_argument("--bare", required=True)
    dadd.add_argument("--ans", required=True)
    dadd.add_argument("--label", default="cli_fact")
    pdr.set_defaults(func=cmd_drive)

    pf = sub.add_parser("fsm", help="Inspect or arm the 80-byte hardware FSM kill switch")
    pf.add_argument("action", choices=["status", "arm", "reset"])
    pf.add_argument("--name", default="FSM1_HYSTERESIS_EVAC")
    pf.add_argument("--release-ticks", type=int, default=2)
    pf.add_argument("--url", default=DEFAULT_URL)
    pf.set_defaults(func=cmd_fsm)

    ph = sub.add_parser("handoff", help="Teleport live KV + GatedDeltaNet + AveryFS + config between servers")
    ph.add_argument("--src", required=True)
    ph.add_argument("--dst", required=True)
    ph.add_argument("--slot-dir", required=True)
    ph.add_argument("--dst-slot-dir", default=None)
    ph.add_argument("--bundle-dir", default="")
    ph.add_argument("--slot", type=int, default=0)
    ph.set_defaults(func=cmd_handoff)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
