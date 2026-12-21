"""CPU-only verification tests for Averyputer Phase 4 (AVP4 Full Stack)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
PATCH = ROOT / "llamacpp_cartridge_p4" / "llama_cpp_avery_p4.patch"
LEAN_FILE = ROOT / "formal" / "AveryP4Safety.lean"
LEAN_FALLBACK = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.37.0" / "bin" / "lean.exe"

EM_DASH = "\u2014"
EN_DASH = "\u2013"


def test_avp4_cartridge_header_and_size() -> None:
    avp = ARTIFACTS / "exp22_averyputer_p4_super_cartridge.avp"
    if not avp.exists():
        pytest.skip("Download exp22_averyputer_p4_super_cartridge.avp from GitHub Release v1.0 to run binary header check")
    data = avp.read_bytes()
    assert data[:4] == b"AVP4"
    version = int.from_bytes(data[4:8], "little")
    assert version == 4
    mib = len(data) / (1024 ** 2)
    assert 15.0 < mib < 25.0, f"Unexpected AVP4 size: {mib:.3f} MiB"


def test_exp20_looped_transformer_results() -> None:
    p = RESULTS / "exp20_looped_transformer.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    stock_mh = d["stock_k1"]["multi_hop"]["acc_pct"]
    stock_wp = d["stock_k1"]["word_problems"]["acc_pct"]
    k2_mh = d["learned_fixed_k"]["K=2"]["multi_hop"]["acc_pct"]
    k2_wp = d["learned_fixed_k"]["K=2"]["word_problems"]["acc_pct"]
    assert k2_mh > stock_mh + 5.0
    assert k2_wp > stock_wp + 4.0
    assert d["learned_adaptive"]["chat_exact_stock_identical"] == 15
    assert d["learned_adaptive"]["chat_router_fp"] == 0
    assert d["learned_adaptive"]["trivia_ok"] == 20
    assert d["learned_adaptive"]["trivia_router_fp"] == 0


def test_exp21_drive_and_cpu_fit() -> None:
    p = RESULTS / "exp21_drive_and_cpu_fit.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    pa = d["part_a_averyfs_1000"]
    assert pa["n_facts"] == 1000
    assert pa["test_bare_100"]["exact_pct"] == 100.0
    assert pa["test_para_100"]["exact_pct"] >= 85.0
    assert pa["test_trap_50"]["fire_pct"] <= 10.0
    assert pa["test_ctrl_35"]["n_fired"] == 0

    pb = d["part_b_looping_cpu_pure_neural"]
    assert pb["delim_head_val_f1_pct"] >= 95.0
    assert pb["cpu_router_pos_pct"] == 100.0
    assert pb["ctrl_35_fp"] == 0
    assert pb["shift_add_mul"]["acc_pct"] >= 95.0
    assert pb["fib_45"]["acc_pct"] >= 80.0
    assert pb["compound_add_40"]["acc_pct"] >= 75.0
    assert pb["wire_shift_plus13_fib20"]["acc_pct"] >= 75.0


def test_exp22_live_q4km_full_stack() -> None:
    p = RESULTS / "exp22_live_p4_full_bench.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["exec_backend"] == "cuda"

    # P4-A: Looped Transformer live on Q4_K_M
    pa = d["p4a_looped_transformer"]
    assert pa["adaptive_k2"]["chat_exact"] == 15
    assert pa["adaptive_k2"]["chat_fp"] == 0

    # P4-B: Pure-Neural L15 Looping CPU live on Q4_K_M
    pb = d["p4b_looping_cpu"]
    assert pb["live"]["shift_add_mul"]["acc_pct"] >= 80.0
    assert pb["live"]["fib_45"]["acc_pct"] >= 70.0
    assert pb["zero_fp"]["false_triggers"] == 0

    # P4-C: 1,000-Slot AveryFS live on Q4_K_M
    pc = d["p4c_averyfs_1000"]
    assert pc["n_facts_committed"] == 1000
    ck1000 = pc["checkpoints"]["1000"]
    assert ck1000["bare_pct"] >= 80.0
    assert ck1000["trap_bleed_pct"] <= 15.0
    assert pc["chat_exact_at_1000"] == 15
    assert pc["trivia_exact_at_1000"] == 20
    assert pc["delete_500_check"]["post_500_reverted"] is True
    assert pc["delete_500_check"]["post_499_ok"] is True
    assert pc["delete_500_check"]["post_501_ok"] is True
    assert pc["avm_roundtrip"]["save_ok"] is True
    assert pc["avm_roundtrip"]["load_ok"] is True
    assert pc["avm_roundtrip"]["reload_bare_10"] == 10
    assert pc["avm_roundtrip"]["reload_para_10"] == 10

    # P4-D: 80-byte FSM kill switch + AVP2/AVP3
    pd = d["p4d_fsm_and_regression"]
    fsm = pd["fsm"]
    assert fsm["blocked_write_status"] == "blocked_by_fsm"
    assert fsm["corrupted_abstained"] == 10
    assert fsm["s2_drive_5_suppressed"] == 0
    assert fsm["resumed_drive_5"] == 5


def test_exp23_handoff_parity_and_cli() -> None:
    p = RESULTS / "exp23_handoff_and_parity.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["doctor"]["exit_code"] == 0
    assert d["parity"]["exit_code"] == 0
    assert d["parity"]["result"]["passed"] is True
    assert d["parity"]["result"]["exact_matches"] == 20
    assert d["parity"]["result"]["loop_false_triggers"] == 0
    assert d["parity"]["result"]["cpu_false_triggers"] == 0
    assert d["parity"]["result"]["drive_false_triggers"] == 0

    t2 = d["turn2_verification"]
    assert t2["exact_continuation_match"] is True
    assert t2["secret_found_b"] is True
    assert t2["b_tokens_cached"] > 0

    drv = d["server_b_drive_check"]
    assert drv["n_entries_loaded"] == 999
    assert drv["bare_ok"] == 10
    assert drv["para_ok"] == 10

    cpu = d["server_b_cpu_check"]
    assert cpu["wire_shift"] == 13
    assert cpu["ok"] >= 4

    cli_proc = subprocess.run([sys.executable, str(ROOT / "avery_cli.py"), "--help"], capture_output=True, text=True)
    assert cli_proc.returncode == 0
    assert "handoff" in cli_proc.stdout and "parity" in cli_proc.stdout


def test_lean4_safety_proofs_typecheck() -> None:
    assert LEAN_FILE.exists(), f"Missing {LEAN_FILE}"
    txt = LEAN_FILE.read_text(encoding="utf-8")
    code = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    code = re.sub(r"--[^\n]*", "", code)
    assert re.search(r"\bsorry\b", code) is None, "Found sorry in Lean proof!"
    assert re.search(r"\baxiom\b", code) is None, "Found axiom in Lean proof!"
    lean_bin = str(LEAN_FALLBACK) if LEAN_FALLBACK.exists() else shutil.which("lean")
    if not lean_bin:
        pytest.skip("Lean 4 binary not installed on this machine")
    proc = subprocess.run([lean_bin, str(LEAN_FILE)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"


def test_patch_and_docs_exist_and_no_em_en_dashes() -> None:
    assert PATCH.exists() and PATCH.stat().st_size > 1000
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    checked = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.md"))
        + list(ROOT.glob("*.toml"))
        + list((ROOT / "formal").glob("*.lean"))
        + list((ROOT / "tests").glob("*.py"))
    )
    assert len(checked) >= 8
    for f in checked:
        txt = f.read_text(encoding="utf-8")
        assert EM_DASH not in txt, f"Em dash found in {f}"
        assert EN_DASH not in txt, f"En dash found in {f}"
