#!/usr/bin/env python3
"""
DeepSeek-V4.1-Flash-1017-oQ4e-mtp (MLX + SGLang Paged Experts over TB4) Benchmark Suite.

Measures:
  1. Cold vs warm decode tok/s (Turn 1 cold slot-bank vs Turns 2-5 warm slot-bank)
  2. Prefill tok/s at 512, 2048, 4096, 8192 prompt tokens (with needle-in-haystack verification)
  3. SGLang Paged Experts & TB4 telemetry:
       - TBMOE v1 0xFF PING/STATS deltas from M4 tb-weight-srv (bytes_served, expert_reqs,
         engram_reqs, prefetch_reqs, avg_pread_us, effective wire GB/s)
       - oMLX log parsing for MTP/DSpark acceptance %, tok/cycle, slot hit rate %, Engram p50/p95 ms
  4. Host telemetry: M1 Max memory/swap/pressure/RSS + M4 tb-weight-srv RSS/CPU
  5. 5 Hermes tool-calling & reasoning quality probes + repetition loop detection

Zero third-party dependencies (Python 3 stdlib only). Includes --self-test mode.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

# TBMOE v1 wire constants (matching docs/ARCHITECTURE.md)
TBMOE_MAGIC = b"TBMO"
TBMOE_VERSION = 1
OP_PING_STATS = 0xFF
HDR_STRUCT = struct.Struct("<4sBBHIQQ")  # 24 bytes: magic, ver, op, flags, req_id, payload_len, reserved
STATS_RESP_STRUCT = struct.Struct("<IQQQQQ")  # 44 bytes: status, bytes_served, expert_reqs, engram_reqs, prefetch_reqs, avg_pread_us

NEEDLE_TOKEN = "dsv41_apex_needle_7391"

HERMES_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "offset": {"type": "integer", "description": "Start line"},
                    "limit": {"type": "integer", "description": "Max lines"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch",
            "description": "Apply a targeted search-and-replace edit to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Execute a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory",
            "description": "Store or retrieve persistent workspace notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                    "target": {"type": "string", "enum": ["memory", "user"]},
                    "content": {"type": "string"},
                },
                "required": ["action", "target", "content"],
            },
        },
    },
]


def detect_repetition_loop(text: str, min_unit: int = 24, repeats: int = 4) -> bool:
    if not text or len(text) < min_unit * repeats:
        return False
    tail = text[-4000:]
    for unit_len in (24, 48, 80, 128):
        if len(tail) < unit_len * repeats:
            continue
        pat = tail[-unit_len:]
        if pat.strip() and tail.count(pat) >= repeats:
            return True
    return False


def parse_host_port(spec: str) -> tuple[str, int, int]:
    """Parse IPv4:port or [IPv6%iface]:port into (host, port, scope_id)."""
    spec = spec.strip()
    if spec.startswith("["):
        inside, port_s = spec[1:].split("]:", 1)
        port = int(port_s)
        if "%" in inside:
            ip, zone = inside.split("%", 1)
            scope = int(zone) if zone.isdigit() else socket.if_nametoindex(zone)
            return ip, port, scope
        return inside, port, 0
    host, port_s = spec.rsplit(":", 1)
    return host, int(port_s), 0


def query_tb_srv_stats(
    addr_spec: str | None,
    timeout: float = 5.0,
    ssh_target: str | None = None,
    ssh_key: str | None = None,
) -> dict[str, Any] | None:
    """Query TBMOE v1 0xFF PING/STATS from M4 tb-weight-srv (falls back to SSH from M1 Max for local link-local)."""
    if not addr_spec:
        return None
    try:
        host, port, scope = parse_host_port(addr_spec)
        fam = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(fam, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            if fam == socket.AF_INET6:
                sock.connect((host, port, 0, scope))
            else:
                sock.connect((host, port))
            req = HDR_STRUCT.pack(TBMOE_MAGIC, TBMOE_VERSION, OP_PING_STATS, 0, 1, 0, 0)
            sock.sendall(req)
            hdr_raw = _recv_exact(sock, HDR_STRUCT.size)
            magic, ver, op, _flags, _rid, plen, _res = HDR_STRUCT.unpack(hdr_raw)
            if magic != TBMOE_MAGIC or ver != TBMOE_VERSION or op != OP_PING_STATS:
                return {"error": f"bad stats header magic={magic!r} ver={ver} op={op}"}
            payload = _recv_exact(sock, plen)
            if len(payload) < STATS_RESP_STRUCT.size:
                return {"error": f"short stats payload {len(payload)}"}
            status, b_served, e_reqs, g_reqs, p_reqs, avg_us = STATS_RESP_STRUCT.unpack_from(payload, 0)
            return {
                "status": status,
                "bytes_served": b_served,
                "expert_reqs": e_reqs,
                "engram_reqs": g_reqs,
                "prefetch_reqs": p_reqs,
                "avg_pread_us": avg_us,
                "timestamp_s": time.monotonic(),
            }
        finally:
            sock.close()
    except OSError:
        if ssh_target:
            py = (
                "import json; from mlx_tb_moe.omlx_adapter import open_tb_client; "
                f"c=open_tb_client({addr_spec!r}, streams=1); d=c.ping_stats(); c.close(); print(json.dumps(d))"
            )
            cmd = ["ssh", "-o", "ConnectTimeout=5"]
            if ssh_key:
                cmd += ["-i", ssh_key]
            remote_py = os.environ.get("REMOTE_PYTHON", "python3")
            remote_pypath = os.environ.get("REMOTE_PYTHONPATH", "")
            prefix = f"PYTHONPATH={remote_pypath} " if remote_pypath else ""
            cmd += [ssh_target, f"{prefix}{remote_py} -c {json.dumps(py)}"]
            out = _run_cmd(cmd, timeout=10.0)
            if out:
                try:
                    d = json.loads(out.splitlines()[-1])
                    d["timestamp_s"] = time.monotonic()
                    return d
                except Exception as exc:
                    return {"error": f"ssh stats parse err: {exc}"}
        return {"error": "connect failed"}
    except Exception as exc:
        return {"error": str(exc)}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r == 0:
            raise EOFError(f"EOF after {got}/{n} bytes")
        got += r
    return bytes(buf)


def diff_tb_stats(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any] | None:
    if not before or not after or "error" in before or "error" in after:
        return None
    dt = max(after["timestamp_s"] - before["timestamp_s"], 1e-6)
    d_bytes = max(0, after["bytes_served"] - before["bytes_served"])
    return {
        "delta_bytes": d_bytes,
        "delta_mib": round(d_bytes / (1024**2), 3),
        "delta_expert_reqs": max(0, after["expert_reqs"] - before["expert_reqs"]),
        "delta_engram_reqs": max(0, after["engram_reqs"] - before["engram_reqs"]),
        "delta_prefetch_reqs": max(0, after["prefetch_reqs"] - before["prefetch_reqs"]),
        "avg_pread_us": after["avg_pread_us"],
        "avg_tb4_gbs_over_phase": round(d_bytes / (dt * 1e9), 4),
    }


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""


def sample_m1max_host(ssh_target: str | None, ssh_key: str | None, omlx_port: int) -> dict[str, Any]:
    """Sample M1 Max memory, swap, memory_pressure, and omlx-server RSS/CPU."""
    script = (
        f"PID=$(lsof -tiTCP:{omlx_port} -sTCP:LISTEN 2>/dev/null | head -n 1); "
        'echo "PID=$PID"; '
        'if [ -n "$PID" ]; then ps -o rss=,pcpu= -p "$PID"; else echo "0 0"; fi; '
        "sysctl -n vm.swapusage 2>/dev/null || true; "
        "memory_pressure -Q 2>/dev/null | tail -n 1 || true; "
        "vm_stat 2>/dev/null | grep -E 'page size|Pages wired|Pages active|Pages occupied by compressor|Pages free' || true"
    )
    if ssh_target:
        cmd = ["ssh", "-o", "ConnectTimeout=5"]
        if ssh_key:
            cmd += ["-i", ssh_key]
        cmd += [ssh_target, script]
    else:
        cmd = ["bash", "-lc", script]

    out = _run_cmd(cmd, timeout=12.0)
    res: dict[str, Any] = {"raw_ok": bool(out)}
    if not out:
        return res
    lines = out.splitlines()
    for line in lines:
        if line.startswith("PID="):
            res["omlx_pid"] = line.split("=", 1)[1].strip()
        elif re.match(r"^\s*\d+\s+[\d.]+\s*$", line) and "omlx_rss_gib" not in res:
            parts = line.split()
            res["omlx_rss_gib"] = round(int(parts[0]) / (1024 * 1024), 3)
            res["omlx_cpu_pct"] = float(parts[1])
        elif "total =" in line and "used =" in line:
            res["swapusage"] = line.strip()
            m = re.search(r"used\s*=\s*([\d.]+)M", line)
            if m:
                res["swap_used_mib"] = float(m.group(1))
        elif "System-wide memory free percentage" in line:
            m = re.search(r"(\d+)%", line)
            if m:
                res["mem_free_pct"] = int(m.group(1))
    # Parse vm_stat pages
    page_size = 16384
    m_ps = re.search(r"page size of (\d+) bytes", out)
    if m_ps:
        page_size = int(m_ps.group(1))
    for label, key in [
        ("Pages wired down:", "wired_gib"),
        ("Pages active:", "active_gib"),
        ("Pages occupied by compressor:", "compressed_gib"),
        ("Pages free:", "free_gib"),
    ]:
        m = re.search(re.escape(label) + r"\s+(\d+)\.", out)
        if m:
            res[key] = round((int(m.group(1)) * page_size) / (1024**3), 3)
    return res


def sample_m4_srv(proc_pattern: str = "tb-weight-srv") -> dict[str, Any]:
    """Sample M4 tb-weight-srv RSS and CPU locally."""
    out = _run_cmd(["bash", "-lc", f"pgrep -f '{proc_pattern}' | head -n 1"], timeout=5.0)
    if not out:
        return {"running": False}
    pid = out.splitlines()[0].strip()
    ps_out = _run_cmd(["ps", "-o", "rss=,pcpu=", "-p", pid], timeout=5.0)
    parts = ps_out.split()
    if len(parts) >= 2:
        return {
            "running": True,
            "pid": int(pid),
            "rss_gib": round(int(parts[0]) / (1024 * 1024), 3),
            "cpu_pct": float(parts[1]),
        }
    return {"running": True, "pid": int(pid)}


def parse_omlx_log_telemetry(log_text: str) -> dict[str, Any]:
    """Extract MTP/DSpark acceptance, SGLang/oMLX Paged Experts hit-rate, and Engram latency from oMLX logs."""
    mtp_accepts: list[float] = []
    mtp_tok_per_cyc: list[float] = []
    for m in re.finditer(r"MTP\[\d+\].*?tok/cycle=([\d.]+)\s+accept=\d+/\d+\s+\(([\d.]+)%\)", log_text):
        mtp_tok_per_cyc.append(float(m.group(1)))
        mtp_accepts.append(float(m.group(2)))

    hit_rates: list[float] = []
    misses_per_tok: list[float] = []
    engram_ms: list[float] = []
    tb4_gbs: list[float] = []
    for m in re.finditer(r"hit_rate=([\d.]+)%?", log_text):
        hit_rates.append(float(m.group(1)))
    for m in re.finditer(r"misses_per_tok=([\d.]+)", log_text):
        misses_per_tok.append(float(m.group(1)))
    for m in re.finditer(r"engram(?:_rtt)?_ms=([\d.]+)", log_text):
        engram_ms.append(float(m.group(1)))
    for m in re.finditer(r"tb4_wire_gbs=([\d.]+)", log_text):
        tb4_gbs.append(float(m.group(1)))

    def _p(vals: list[float], pct: float) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
        return round(s[idx], 3)

    return {
        "mtp_samples": len(mtp_accepts),
        "mtp_accept_pct_mean": round(statistics.mean(mtp_accepts), 2) if mtp_accepts else None,
        "mtp_tok_per_cycle_mean": round(statistics.mean(mtp_tok_per_cyc), 3) if mtp_tok_per_cyc else None,
        "slot_hit_rate_mean": round(statistics.mean(hit_rates), 3) if hit_rates else None,
        "misses_per_tok_mean": round(statistics.mean(misses_per_tok), 3) if misses_per_tok else None,
        "engram_ms_p50": _p(engram_ms, 50),
        "engram_ms_p95": _p(engram_ms, 95),
        "tb4_wire_gbs_mean": round(statistics.mean(tb4_gbs), 3) if tb4_gbs else None,
    }


def read_log_tail(log_path: str | None, ssh_target: str | None, ssh_key: str | None, lines: int = 800) -> str:
    if not log_path:
        return ""
    if ssh_target:
        cmd = ["ssh", "-o", "ConnectTimeout=5"]
        if ssh_key:
            cmd += ["-i", ssh_key]
        cmd += [ssh_target, f"tail -n {lines} {log_path} 2>/dev/null || true"]
        return _run_cmd(cmd, timeout=10.0)
    try:
        txt = Path(log_path).read_text(errors="ignore").splitlines()
        return "\n".join(txt[-lines:])
    except Exception:
        return ""


def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
    timeout: float = 600.0,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if extra:
        payload.update(extra)

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return data, dt


def extract_usage(resp: dict[str, Any], wall_s: float) -> dict[str, Any]:
    u = resp.get("usage") or {}
    comp = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    prompt = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    gen_tps = u.get("generation_tokens_per_second")
    prompt_tps = u.get("prompt_tokens_per_second")
    ttft = u.get("time_to_first_token") or u.get("prompt_eval_duration")
    if gen_tps is None and comp > 0 and wall_s > 0:
        gen_tps = round(comp / wall_s, 2)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": comp,
        "reasoning_tokens": rtok,
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps is not None else None,
        "gen_tps": round(float(gen_tps), 2) if gen_tps is not None else None,
        "wall_tok_per_s": round(comp / max(wall_s, 1e-6), 2),
        "ttft_s": round(float(ttft), 3) if ttft is not None else None,
        "model_load_s": u.get("model_load_duration"),
        "wall_s": round(wall_s, 3),
    }


def make_prefill_prompt(target_tokens: int) -> str:
    """Build a deterministic code-context prompt sized to ~target_tokens with an embedded needle."""
    # Each block is ~32 tokens (~128 chars)
    block = (
        "def service_handler_{idx:04d}(req, ctx):\n"
        "    # Route telemetry and validate payload schema version 2\n"
        "    return ctx.dispatch('svc_{idx:04d}', req.get('body', {{}}))\n\n"
    )
    n_blocks = max(6, target_tokens // 34)
    needle_idx = n_blocks // 2
    parts = [
        "Below is a multi-module service registry. Find the exact string assigned to APEX_SECRET_KEY "
        "and return ONLY that exact string with no extra text.\n\n"
    ]
    for i in range(n_blocks):
        if i == needle_idx:
            parts.append(f'APEX_SECRET_KEY = "{NEEDLE_TOKEN}"\n\n')
        parts.append(block.format(idx=i))
    parts.append("\nReturn ONLY the exact value of APEX_SECRET_KEY.")
    return "".join(parts)


def run_cold_vs_warm_decode(
    base_url: str,
    model: str,
    tb_srv_addr: str | None,
    max_tokens: int,
    extra: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    prompts = [
        "Write a concise Python implementation of a thread-safe LRU cache with O(1) get/put using OrderedDict, plus edge-case handling.",
        "Explain how an asynchronous TCP reverse proxy prevents head-of-line blocking with per-stream flow-control windows.",
        "Write a compact Python function implementing CRC32C (Castagnoli) and a streaming frame decoder.",
        "Describe three subtle bugs when implementing snapshot isolation in an MVCC SQL storage engine.",
        "Write a Python context manager that enforces a strict per-turn token budget and tracks tool-call retries.",
    ]
    turns = []
    for idx, prompt in enumerate(prompts, 1):
        sb = query_tb_srv_stats(tb_srv_addr)
        resp, wall_s = chat_completion(
            base_url,
            model,
            [
                {"role": "system", "content": "You are a concise, precise systems engineer."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            extra=extra,
            timeout=timeout,
        )
        sa = query_tb_srv_stats(tb_srv_addr)
        ch = resp["choices"][0]
        msg = ch["message"]
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or msg.get("reasoning") or "")
        usage = extract_usage(resp, wall_s)
        turns.append(
            {
                "turn": idx,
                "phase": "cold" if idx == 1 else "warm",
                "finish_reason": ch.get("finish_reason"),
                "repetition_loop": detect_repetition_loop(text),
                **usage,
                "tb4_delta": diff_tb_stats(sb, sa),
            }
        )
    cold = turns[0]
    warm = turns[1:]
    warm_gen = [t["gen_tps"] for t in warm if t["gen_tps"] is not None]
    warm_wall = [t["wall_tok_per_s"] for t in warm]
    return {
        "turns": turns,
        "cold_gen_tps": cold["gen_tps"],
        "cold_wall_tok_per_s": cold["wall_tok_per_s"],
        "warm_gen_tps_mean": round(statistics.mean(warm_gen), 2) if warm_gen else None,
        "warm_wall_tok_per_s_mean": round(statistics.mean(warm_wall), 2) if warm_wall else None,
        "warm_vs_cold_ratio": (
            round(statistics.mean(warm_gen) / max(cold["gen_tps"], 1e-6), 2)
            if warm_gen and cold["gen_tps"]
            else None
        ),
        "loops_detected": sum(1 for t in turns if t["repetition_loop"]),
    }


def run_prefill_sweep(
    base_url: str,
    model: str,
    tb_srv_addr: str | None,
    lengths: list[int],
    extra: dict[str, Any] | None,
    timeout: float,
) -> list[dict[str, Any]]:
    results = []
    for target in lengths:
        prompt = make_prefill_prompt(target)
        sb = query_tb_srv_stats(tb_srv_addr)
        resp, wall_s = chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=32,
            temperature=0.0,
            extra=extra,
            timeout=timeout,
        )
        sa = query_tb_srv_stats(tb_srv_addr)
        ch = resp["choices"][0]
        msg = ch["message"]
        text = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or msg.get("reasoning") or "")
        usage = extract_usage(resp, wall_s)
        results.append(
            {
                "target_tokens": target,
                "needle_found": NEEDLE_TOKEN in text,
                "sample": (msg.get("content") or "").strip()[:80],
                **usage,
                "tb4_delta": diff_tb_stats(sb, sa),
            }
        )
    return results


def run_hermes_probes(
    base_url: str,
    model: str,
    tb_srv_addr: str | None,
    extra: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    sys_msg = {
        "role": "system",
        "content": "You are Hermes, a precise coding agent. Use the provided native tools when appropriate.",
    }
    probes = [
        (
            "tool_call_read",
            [sys_msg, {"role": "user", "content": "Read /workspace/app.py to inspect the request handler."}],
            HERMES_TOOLS,
            "read_file",
            ["path"],
        ),
        (
            "tool_call_patch_multiarg",
            [
                sys_msg,
                {
                    "role": "user",
                    "content": "In /workspace/config.py, replace `TIMEOUT = 10` with `TIMEOUT = 30` using the patch tool directly.",
                },
            ],
            HERMES_TOOLS,
            "patch",
            ["path", "old_string", "new_string"],
        ),
        (
            "tool_call_terminal",
            [sys_msg, {"role": "user", "content": "Run `pytest -q tests/test_core.py` via the terminal tool."}],
            HERMES_TOOLS,
            "terminal",
            ["command"],
        ),
        (
            "tool_call_memory_schema",
            [
                sys_msg,
                {
                    "role": "user",
                    "content": "Add a persistent note to memory stating that the build target uses Python 3.12.",
                },
            ],
            HERMES_TOOLS,
            "memory",
            ["action", "target", "content"],
        ),
        (
            "strict_json_math",
            [
                {
                    "role": "user",
                    "content": 'Compute 17 + 23 and 17 * 23. Return ONLY valid JSON with keys "sum" and "product" and no markdown fences.',
                }
            ],
            None,
            None,
            [],
        ),
    ]

    out = []
    passed = 0
    tool_passed = 0
    loops = 0
    for pid, msgs, tools, expected_tool, req_keys in probes:
        sb = query_tb_srv_stats(tb_srv_addr)
        resp, wall_s = chat_completion(
            base_url,
            model,
            msgs,
            max_tokens=512,
            temperature=0.0,
            tools=tools,
            extra=extra,
            timeout=timeout,
        )
        sa = query_tb_srv_stats(tb_srv_addr)
        ch = resp["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        is_loop = detect_repetition_loop(content + reasoning)
        if is_loop:
            loops += 1

        ok = False
        detail = ""
        if expected_tool is not None:
            tcs = msg.get("tool_calls") or []
            names = [tc.get("function", {}).get("name") for tc in tcs]
            matched = [tc for tc in tcs if tc.get("function", {}).get("name") == expected_tool]
            if matched:
                raw_args = matched[0].get("function", {}).get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    ok = isinstance(parsed, dict) and all(k in parsed and parsed[k] not in (None, "") for k in req_keys)
                    detail = f"tool={expected_tool} args_ok={ok} keys={sorted(parsed.keys()) if isinstance(parsed, dict) else None}"
                except Exception as exc:
                    detail = f"tool={expected_tool} json_err={exc}"
            else:
                detail = f"expected={expected_tool} got_tools={names}"
            if ok:
                tool_passed += 1
        else:
            cleaned = content.strip()
            m = re.search(r"\{.*\}", cleaned, re.S)
            try:
                parsed = json.loads(m.group(0) if m else cleaned)
                ok = parsed.get("sum") == 40 and parsed.get("product") == 391
                detail = f"parsed={parsed}"
            except Exception as exc:
                detail = f"json_err={exc} raw={cleaned[:80]!r}"

        if ok:
            passed += 1
        out.append(
            {
                "probe_id": pid,
                "passed": ok,
                "finish_reason": ch.get("finish_reason"),
                "repetition_loop": is_loop,
                "detail": detail,
                **extract_usage(resp, wall_s),
                "tb4_delta": diff_tb_stats(sb, sa),
            }
        )

    return {
        "probes_passed": passed,
        "probes_total": len(probes),
        "tool_call_compliance": f"{tool_passed}/4",
        "repetition_loops_detected": loops,
        "results": out,
    }


def render_markdown(report: dict[str, Any]) -> str:
    d = report["decode_cold_vs_warm"]
    p_rows = "\n".join(
        f"| `{r['target_tokens']}` (`{r['prompt_tokens']}` actual) | `{r['prompt_tps']}` tok/s | `{r['ttft_s']}s` | `{r['wall_s']}s` | `{r['needle_found']}` |"
        for r in report["prefill_sweep"]
    )
    pr = report["hermes_probes"]
    pr_rows = "\n".join(
        f"| `{r['probe_id']}` | `{'PASS' if r['passed'] else 'FAIL'}` | `{r['gen_tps']}` | `{r['completion_tokens']}` | `{r['detail']}` |"
        for r in pr["results"]
    )
    tb = report.get("tb4_total_delta") or {}
    log_tel = report.get("omlx_log_telemetry") or {}
    m1_after = report.get("host_m1max_after") or {}
    m4_after = report.get("host_m4_srv_after") or {}
    return (
        f"# DeepSeek-V4.1-Flash-1017 Benchmark Report (`{report['model']}`)\n\n"
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`\n"
        f"- **Endpoint:** `{report['base_url']}`\n"
        f"- **Cold vs Warm Decode:** Cold `{d['cold_gen_tps']}` tok/s (`{d['cold_wall_tok_per_s']}` wall) → "
        f"Warm `{d['warm_gen_tps_mean']}` tok/s (`{d['warm_wall_tok_per_s_mean']}` wall, `{d['warm_vs_cold_ratio']}×`), loops=`{d['loops_detected']}`\n"
        f"- **Hermes Probes:** `{pr['probes_passed']}/{pr['probes_total']}` passed (tool compliance `{pr['tool_call_compliance']}`, loops=`{pr['repetition_loops_detected']}`)\n"
        f"- **TB4 Server Delta:** `{tb.get('delta_mib')} MiB` served (`{tb.get('delta_expert_reqs')}` expert reqs, `{tb.get('delta_engram_reqs')}` engram reqs, `{tb.get('delta_prefetch_reqs')}` prefetches, avg pread `{tb.get('avg_pread_us')} µs`)\n"
        f"- **oMLX Telemetry:** MTP accept `{log_tel.get('mtp_accept_pct_mean')}%` (`{log_tel.get('mtp_tok_per_cycle_mean')}` tok/cyc), slot hit rate `{log_tel.get('slot_hit_rate_mean')}`, Engram p50/p95 `{log_tel.get('engram_ms_p50')}/{log_tel.get('engram_ms_p95')} ms`\n"
        f"- **Host Memory:** M1 Max RSS `{m1_after.get('omlx_rss_gib')} GiB`, swap `{m1_after.get('swap_used_mib')} MiB`, free `{m1_after.get('mem_free_pct')}%` | M4 `tb-weight-srv` RSS `{m4_after.get('rss_gib')} GiB`\n\n"
        f"## Prefill Sweep\n"
        f"| Prompt Tokens | Prefill Speed | TTFT | Wall | Needle |\n"
        f"| :--- | :---: | :---: | :---: | :---: |\n"
        f"{p_rows}\n\n"
        f"## Hermes Tool & JSON Probes\n"
        f"| Probe | Result | Gen `tok/s` | Comp Tok | Detail |\n"
        f"| :--- | :---: | :---: | :---: | :--- |\n"
        f"{pr_rows}\n"
    )


def run_self_test() -> int:
    """Spin up a local mock OpenAI HTTP server + mock TBMOE v1 0xFF stats server and verify end-to-end."""
    req_counter = {"n": 0}

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            req_counter["n"] += 1
            msgs = body.get("messages", [])
            last = msgs[-1]["content"]
            tools = body.get("tools")
            msg: dict[str, Any] = {"role": "assistant", "content": ""}
            finish = "stop"
            if tools:
                finish = "tool_calls"
                if "app.py" in last:
                    tc = ("read_file", {"path": "/workspace/app.py"})
                elif "patch" in last:
                    tc = ("patch", {"path": "/workspace/config.py", "old_string": "TIMEOUT = 10", "new_string": "TIMEOUT = 30"})
                elif "pytest" in last:
                    tc = ("terminal", {"command": "pytest -q tests/test_core.py"})
                else:
                    tc = ("memory", {"action": "add", "target": "memory", "content": "Python 3.12"})
                msg["tool_calls"] = [
                    {"id": "call_1", "type": "function", "function": {"name": tc[0], "arguments": json.dumps(tc[1])}}
                ]
            elif "APEX_SECRET_KEY" in last:
                msg["content"] = NEEDLE_TOKEN
            elif "17 + 23" in last:
                msg["content"] = '{"sum": 40, "product": 391}'
            else:
                msg["content"] = "Mock concise systems response for turn " + str(req_counter["n"])

            is_cold = req_counter["n"] == 1
            resp = {
                "id": f"mock-{req_counter['n']}",
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": max(32, len(last) // 4),
                    "completion_tokens": 64,
                    "completion_tokens_details": {"reasoning_tokens": 8},
                    "prompt_tokens_per_second": 450.0,
                    "generation_tokens_per_second": 12.0 if is_cold else 28.5,
                    "time_to_first_token": 0.15,
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = HTTPServer(("127.0.0.1", 0), MockHandler)
    http_port = httpd.server_address[1]
    t_http = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_http.start()

    # Mock TBMOE v1 0xFF stats server
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    srv_port = srv_sock.getsockname()[1]
    srv_sock.listen(16)
    stop_ev = threading.Event()
    calls = {"k": 0}

    def _tb_loop() -> None:
        srv_sock.settimeout(0.2)
        while not stop_ev.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                hdr = _recv_exact(conn, HDR_STRUCT.size)
                magic, ver, op, _f, rid, _pl, _r = HDR_STRUCT.unpack(hdr)
                assert magic == TBMOE_MAGIC and ver == TBMOE_VERSION and op == OP_PING_STATS
                calls["k"] += 1
                payload = STATS_RESP_STRUCT.pack(0, calls["k"] * 18_800_640, calls["k"] * 6, calls["k"] * 2, calls["k"], 420)
                conn.sendall(HDR_STRUCT.pack(TBMOE_MAGIC, TBMOE_VERSION, OP_PING_STATS, 0, rid, len(payload), 0) + payload)
            finally:
                conn.close()

    t_tb = threading.Thread(target=_tb_loop, daemon=True)
    t_tb.start()

    try:
        base_url = f"http://127.0.0.1:{http_port}/v1"
        tb_addr = f"127.0.0.1:{srv_port}"
        tb0 = query_tb_srv_stats(tb_addr)
        dec = run_cold_vs_warm_decode(base_url, "mock-dsv41", tb_addr, 64, None, 10.0)
        pre = run_prefill_sweep(base_url, "mock-dsv41", tb_addr, [512, 2048], None, 10.0)
        prb = run_hermes_probes(base_url, "mock-dsv41", tb_addr, None, 10.0)
        tb1 = query_tb_srv_stats(tb_addr)

        sample_log = (
            "MTP[1] finish=stop tokens=64 cycles=26 tok/cycle=2.46 accept=36/42 (85.7%)\n"
            "[mlx-tb-moe] layer=0 hit_rate=88.5% misses_per_tok=0.72 engram_rtt_ms=0.58 tb4_wire_gbs=2.04\n"
            "[mlx-tb-moe] layer=1 hit_rate=91.5% misses_per_tok=0.50 engram_rtt_ms=0.71 tb4_wire_gbs=2.12\n"
        )
        log_tel = parse_omlx_log_telemetry(sample_log)
        assert dec["cold_gen_tps"] == 12.0 and dec["warm_gen_tps_mean"] == 28.5
        assert all(r["needle_found"] for r in pre)
        assert prb["probes_passed"] == 5 and prb["tool_call_compliance"] == "4/4"
        assert log_tel["mtp_accept_pct_mean"] == 85.7
        assert log_tel["engram_ms_p50"] == 0.58 and log_tel["engram_ms_p95"] == 0.71
        delta = diff_tb_stats(tb0, tb1)
        assert delta is not None and delta["delta_bytes"] > 0
        md = render_markdown(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": "mock-dsv41",
                "base_url": base_url,
                "decode_cold_vs_warm": dec,
                "prefill_sweep": pre,
                "hermes_probes": prb,
                "tb4_total_delta": delta,
                "omlx_log_telemetry": log_tel,
                "host_m1max_after": {"omlx_rss_gib": 51.2, "swap_used_mib": 0.0, "mem_free_pct": 18},
                "host_m4_srv_after": {"rss_gib": 0.42},
            }
        )
        assert "DeepSeek-V4.1-Flash-1017 Benchmark Report" in md
        print("SELF-TEST PASS: cold/warm decode, prefill needle, 5/5 Hermes probes, TBMOE 0xFF stats, log telemetry, markdown rendering!")
        return 0
    finally:
        stop_ev.set()
        httpd.shutdown()
        srv_sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark DeepSeek-V4.1-Flash-1017-oQ4e-mtp on M1 Max over TB4")
    ap.add_argument("--self-test", action="store_true", help="Run offline mock self-test")
    ap.add_argument("--base-url", default="http://127.0.0.1:18100/v1")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017-oQ4e-mtp")
    ap.add_argument("--tb-srv", default=None, help="M4 tb-weight-srv address (e.g. 127.0.0.1:9555 or [fe80::...%%bridge0]:9555)")
    ap.add_argument("--ssh-target", default=None, help="Optional SSH host for client telemetry (e.g. user@macbook-pro)")
    ap.add_argument("--ssh-key", default=None, help="Optional path to SSH private key")
    ap.add_argument("--omlx-port", type=int, default=18100)
    ap.add_argument("--omlx-log", default=None, help="Optional path to remote oMLX server log for MTP/cache parsing")
    ap.add_argument("--decode-max-tokens", type=int, default=256)
    ap.add_argument("--prefill-lengths", default="512,2048,4096,8192")
    ap.add_argument("--enable-thinking", choices=["default", "true", "false"], default="default")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out-dir", default="./bench/results")
    ap.add_argument("--out-prefix", default="results_dsv41")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    extra: dict[str, Any] | None = None
    if args.enable_thinking == "true":
        extra = {"chat_template_kwargs": {"enable_thinking": True}}
    elif args.enable_thinking == "false":
        extra = {"chat_template_kwargs": {"enable_thinking": False}}

    lengths = [int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bench] Starting DeepSeek-V4.1 bench against {args.base_url} model={args.model}", flush=True)
    host_m1_before = sample_m1max_host(args.ssh_target, args.ssh_key, args.omlx_port)
    host_m4_before = sample_m4_srv()
    tb_before = query_tb_srv_stats(args.tb_srv, ssh_target=args.ssh_target, ssh_key=args.ssh_key)

    decode_res = run_cold_vs_warm_decode(args.base_url, args.model, None, args.decode_max_tokens, extra, args.timeout)
    print(f"[bench] Cold vs Warm Decode: cold={decode_res['cold_gen_tps']} warm={decode_res['warm_gen_tps_mean']} tok/s", flush=True)

    prefill_res = run_prefill_sweep(args.base_url, args.model, None, lengths, extra, args.timeout)
    for r in prefill_res:
        print(f"[bench] Prefill {r['target_tokens']} ({r['prompt_tokens']} actual): {r['prompt_tps']} tok/s needle={r['needle_found']}", flush=True)

    probes_res = run_hermes_probes(args.base_url, args.model, None, extra, args.timeout)
    print(f"[bench] Hermes Probes: {probes_res['probes_passed']}/{probes_res['probes_total']} (tools {probes_res['tool_call_compliance']})", flush=True)

    tb_after = query_tb_srv_stats(args.tb_srv, ssh_target=args.ssh_target, ssh_key=args.ssh_key)
    host_m1_after = sample_m1max_host(args.ssh_target, args.ssh_key, args.omlx_port)
    host_m4_after = sample_m4_srv()
    log_text = read_log_tail(args.omlx_log, args.ssh_target, args.ssh_key)
    log_tel = parse_omlx_log_telemetry(log_text)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "base_url": args.base_url,
        "tb_srv": args.tb_srv,
        "decode_cold_vs_warm": decode_res,
        "prefill_sweep": prefill_res,
        "hermes_probes": probes_res,
        "tb4_stats_before": tb_before,
        "tb4_stats_after": tb_after,
        "tb4_total_delta": diff_tb_stats(tb_before, tb_after),
        "omlx_log_telemetry": log_tel,
        "host_m1max_before": host_m1_before,
        "host_m1max_after": host_m1_after,
        "host_m4_srv_before": host_m4_before,
        "host_m4_srv_after": host_m4_after,
    }

    json_path = out_dir / f"{args.out_prefix}.json"
    md_path = out_dir / f"{args.out_prefix}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    md_path.write_text(render_markdown(report))
    print(f"[bench] Saved {json_path} & {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
