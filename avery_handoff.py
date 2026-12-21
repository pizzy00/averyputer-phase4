"""Zero-dependency AVS1 session handoff for Averyputer Phase 4 (AVP4).

Packages and teleports:
  1. Live llama.cpp KV cache + GatedDeltaNet recurrent state (slot binary via /slots/{id})
  2. Live AveryFS Neural Drive + online S_db snapshot (.avm)
  3. Active AVP4 hardware configuration (loop mode/k, CPU enabled/wire_shift, FSM guard)

Inspired by the cross-engine handoff pattern in joshuaswarren/neuralsplice (Apache-2.0),
extended to carry Averyputer's live neural memory and hardware state alongside KV/SSM state.
Pure Python stdlib. Zero PyTorch imports. Zero em/en dashes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

IO_MAGIC = 0xAF143CD8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def http_json(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: int = 120,
) -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {e.code} on {method} {url}: {detail}") from e
    return json.loads(raw), (time.perf_counter() - t0) * 1000.0


def inspect_ggml_slot_file(path: Path) -> dict[str, Any]:
    """Inspect a llama-server slot save file and locate the ggml 0xaf143cd8 state header.

    Handles both raw llama_state_seq_get_data blobs (magic at offset 0) and
    llama-server slot wrappers (token vector prefix followed by 0xaf143cd8).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Slot file not found: {p}")
    size = p.stat().st_size
    with p.open("rb") as f:
        head = f.read(min(size, 65536))

    magic_bytes = struct.pack("<I", IO_MAGIC)
    magic_offset = head.find(magic_bytes)
    info: dict[str, Any] = {
        "path": str(p),
        "bytes": size,
        "mib": round(size / (1024 ** 2), 3),
        "sha256": sha256_file(p),
        "head_hex": head[:32].hex(),
        "magic_found": magic_offset >= 0,
        "magic_hex": f"0x{IO_MAGIC:08x}",
        "magic_offset": magic_offset,
    }
    if magic_offset >= 0 and magic_offset + 16 <= len(head):
        magic, seq_id, n_stream, cell_count = struct.unpack_from("<IiII", head, magic_offset)
        info.update({
            "parsed_magic": f"0x{magic:08x}",
            "seq_id": int(seq_id),
            "n_stream": int(n_stream),
            "cell_count": int(cell_count),
        })
    return info


def export_session_bundle(
    src_url: str,
    bundle_dir: str | Path,
    slot_save_dir: str | Path,
    slot_id: int = 0,
    slot_filename: str = "slot0.bin",
    avm_filename: str = "drive.avm",
    timeout: int = 120,
) -> dict[str, Any]:
    """Snapshot live KV + GatedDeltaNet state + AveryFS Drive + AVP4 config into an AVS1 bundle."""
    bdir = Path(bundle_dir)
    sdir = Path(slot_save_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    status, _ = http_json(src_url, "GET", "/averyputer/status", timeout=timeout)
    slot_res, slot_save_ms = http_json(
        src_url,
        "POST",
        f"/slots/{slot_id}?action=save",
        {"filename": slot_filename},
        timeout=timeout,
    )
    slot_src_path = sdir / slot_filename
    slot_dst_path = bdir / slot_filename
    if slot_src_path.resolve() != slot_dst_path.resolve():
        shutil.copy2(slot_src_path, slot_dst_path)

    avm_path = bdir / avm_filename
    drive_res, drive_save_ms = http_json(
        src_url,
        "POST",
        "/averyputer/drive",
        {"action": "save", "path": str(avm_path)},
        timeout=timeout,
    )
    if not drive_res.get("ok"):
        raise RuntimeError(f"Drive save failed: {drive_res}")

    slot_info = inspect_ggml_slot_file(slot_dst_path)
    avm_bytes = avm_path.stat().st_size
    avm_sha256 = sha256_file(avm_path)

    manifest = {
        "format": "AVS1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "src_url": src_url,
        "slot_id": slot_id,
        "slot_filename": slot_filename,
        "slot_bytes": slot_info["bytes"],
        "slot_sha256": slot_info["sha256"],
        "slot_header": slot_info,
        "slot_save_response": slot_res,
        "slot_save_ms": round(slot_save_ms, 2),
        "avm_filename": avm_filename,
        "avm_bytes": avm_bytes,
        "avm_sha256": avm_sha256,
        "drive_save_ms": round(drive_save_ms, 2),
        "avp4_config": {
            "avp_digest": status.get("avp_digest"),
            "version": status.get("version"),
            "loop_mode": status.get("loop_mode", "adaptive"),
            "loop_k": int(status.get("loop_k", 1)),
            "cpu_enabled": bool(status.get("cpu_enabled", True)),
            "cpu_wire_shift": int(status.get("cpu_wire_shift", 0)),
            "fsm_state": int(status.get("fsm_state", 0)),
            "fsm_release_ticks": int(status.get("fsm_release_ticks", 2)),
            "active_bitstream": status.get("active_bitstream", "BS1_SURVIVAL"),
            "active_fsm": status.get("active_fsm", "FSM1_HYSTERESIS_EVAC"),
            "drive_alive": int(status.get("drive_alive", 0)),
            "enabled": bool(status.get("enabled", False)),
        },
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def import_session_bundle(
    dst_url: str,
    bundle_dir: str | Path,
    slot_save_dir: str | Path,
    slot_id: int = 0,
    timeout: int = 120,
) -> dict[str, Any]:
    """Verify SHA-256 hashes and restore an AVS1 bundle onto a target llama-server."""
    bdir = Path(bundle_dir)
    sdir = Path(slot_save_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "AVS1":
        raise ValueError(f"Unsupported bundle format: {manifest.get('format')}")

    slot_filename = manifest["slot_filename"]
    avm_filename = manifest["avm_filename"]
    slot_bundle_path = bdir / slot_filename
    avm_bundle_path = bdir / avm_filename

    if sha256_file(slot_bundle_path) != manifest["slot_sha256"]:
        raise RuntimeError("SHA-256 mismatch on slot binary")
    if sha256_file(avm_bundle_path) != manifest["avm_sha256"]:
        raise RuntimeError("SHA-256 mismatch on AveryFS .avm snapshot")

    slot_dst_path = sdir / slot_filename
    if slot_bundle_path.resolve() != slot_dst_path.resolve():
        shutil.copy2(slot_bundle_path, slot_dst_path)

    cfg = manifest["avp4_config"]
    drive_res, drive_load_ms = http_json(
        dst_url,
        "POST",
        "/averyputer/drive",
        {"action": "load", "path": str(avm_bundle_path)},
        timeout=timeout,
    )
    if not drive_res.get("ok"):
        raise RuntimeError(f"Drive load failed: {drive_res}")

    http_json(
        dst_url,
        "POST",
        "/averyputer/loop",
        {"mode": cfg["loop_mode"], "n_extra_loops": cfg["loop_k"], "clear_mem": False},
        timeout=timeout,
    )
    http_json(
        dst_url,
        "POST",
        "/averyputer/cpu",
        {"enabled": cfg["cpu_enabled"], "wire_shift": cfg["cpu_wire_shift"], "clear_mem": False},
        timeout=timeout,
    )

    slot_res, kv_restore_ms = http_json(
        dst_url,
        "POST",
        f"/slots/{slot_id}?action=restore",
        {"filename": slot_filename},
        timeout=timeout,
    )
    dst_status, _ = http_json(dst_url, "GET", "/averyputer/status", timeout=timeout)
    return {
        "ok": True,
        "dst_url": dst_url,
        "slot_id": slot_id,
        "slot_restore_response": slot_res,
        "kv_restore_ms": round(kv_restore_ms, 2),
        "drive_load_ms": round(drive_load_ms, 2),
        "n_restored_tokens": int(slot_res.get("n_restored", 0)),
        "n_drive_entries": int(drive_res.get("n_entries", 0)),
        "dst_loop_mode": dst_status.get("loop_mode"),
        "dst_loop_k": int(dst_status.get("loop_k", 0)),
        "dst_cpu_enabled": bool(dst_status.get("cpu_enabled", False)),
        "dst_cpu_wire_shift": int(dst_status.get("cpu_wire_shift", 0)),
    }


def handoff_live(
    src_url: str,
    dst_url: str,
    bundle_dir: str | Path,
    src_slot_dir: str | Path,
    dst_slot_dir: str | Path | None = None,
    slot_id: int = 0,
    timeout: int = 120,
) -> dict[str, Any]:
    """Export live session from src_url and restore it verbatim onto dst_url."""
    t0 = time.perf_counter()
    dst_sdir = dst_slot_dir if dst_slot_dir is not None else src_slot_dir
    exported = export_session_bundle(src_url, bundle_dir, src_slot_dir, slot_id=slot_id, timeout=timeout)
    imported = import_session_bundle(dst_url, bundle_dir, dst_sdir, slot_id=slot_id, timeout=timeout)
    return {
        "format": "AVS1",
        "total_handoff_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "export": exported,
        "import": imported,
    }
