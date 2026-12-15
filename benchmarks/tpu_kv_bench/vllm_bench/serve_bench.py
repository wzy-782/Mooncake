#!/usr/bin/env python3
"""Tier 3 End-to-End vLLM Serving Benchmark Harness (multi-host CDK).

Drives live OpenAI-compatible vLLM endpoints (`/v1/completions` SSE streaming)
across realistic production scenarios, scrapes Prometheus `/metrics` from every
vLLM pod before and after each scenario, computes TTFT/TPOT/ITL/E2EL percentiles,
SLO goodput, and HBM + external prefix cache hit rates, and formats side-by-side
comparison tables across `baseline_hbm`, `tpu_sync`, and `mooncake`.

Zero third-party dependencies (stdlib asyncio + http.client) so it works inside
any vLLM-TPU container image cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import http.client
import json
import math
import os
import random
import re
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Deterministic vocabulary for constructing prompts with exact shared prefixes
# ---------------------------------------------------------------------------

# Common single-token English words (1 BPE token each under Qwen/Llama/GPT tokenizers)
# so requested approx_tokens closely matches real tokenized prompt length.
_VOCAB = [
    "time", "year", "work", "line", "part", "place", "case", "point",
    "fact", "hand", "high", "good", "long", "last", "same", "next",
    "fast", "open", "real", "best", "true", "free", "full", "main",
    "hard", "dark", "deep", "wide", "warm", "cool", "soft", "gold",
    "blue", "gray", "tree", "road", "star", "wind", "rain", "snow",
    "fire", "sand", "rock", "hill", "lake", "ship", "bird", "fish",
    "book", "page", "word", "code", "data", "node", "edge", "path",
    "loop", "list", "grid", "form", "view", "mode", "plan", "step",
    "task", "goal", "rule", "test", "mark", "note", "sign", "name",
    "card", "ring", "bell", "gate", "wall", "door", "room", "hall",
    "desk", "lamp", "iron", "wire", "gear", "wave", "beam", "core",
    "cell", "atom", "seed", "leaf", "root", "bark", "stem", "pine",
    "palm", "rose", "mint", "sage", "corn", "rice", "salt", "milk",
    "cake", "soup", "pear", "plum", "lime", "date", "bean", "silk",
    "wool", "felt", "lace", "cord", "rope", "tape", "belt", "band",
    "clip", "hook", "lock", "bolt", "nail", "pipe", "tube", "tank",
    "pump", "mill", "oven", "rack", "cart", "boat", "sail", "mast",
    "helm", "deck", "hull", "port", "pier", "dock", "cove", "gulf",
    "cape", "reef", "peak", "pass", "vale", "pond", "pool", "well",
    "arch", "span", "post", "pole", "rail", "lane", "mile", "yard",
    "foot", "inch", "gram", "volt", "watt", "byte", "chip", "disk",
    "host", "link", "mesh", "echo", "flow", "pipe", "zone", "tier",
    "rank", "slot", "pool", "page", "size", "rate", "load", "save",
    "read", "push", "pull", "send", "wait", "sync", "lock", "free",
    "hold", "drop", "keep", "move", "swap", "copy", "pack", "sort",
    "hash", "tree", "heap", "ring", "queue", "stack", "cache", "store",
    "batch", "chunk", "block", "frame", "slice", "shard", "layer", "head",
    "token", "model", "graph", "trace", "score", "metric", "clock", "timer",
    "event", "queue", "route", "proxy", "peer", "host", "node", "cluster",
    "river", "cloud", "stone", "light", "steel", "glass", "metal", "wood",
    "earth", "ocean", "field", "plain", "ridge", "cliff", "shore", "coast",
    "north", "south", "east", "west", "front", "back", "left", "right",
]


def _make_block_text(block_id: int, approx_tokens: int) -> str:
    """Deterministic text chunk for a logical KV block ID.

    Uses single-BPE-token common English words so shared block_ids produce
    byte-identical prompt prefixes whose tokenized length tracks approx_tokens.
    """
    rng = random.Random(block_id * 1000003 + 17)
    n_words = max(8, int(approx_tokens * 0.90))
    return " ".join(_VOCAB[rng.randrange(len(_VOCAB))] for _ in range(n_words))


@dataclass
class ServeRequest:
    req_id: int
    prompt: str
    max_tokens: int
    arrival_s: float
    approx_prompt_tokens: int
    phase: str = "main"


@dataclass
class ServeRequestResult:
    req_id: int
    phase: str
    ok: bool
    error: str
    ttft_ms: float
    e2el_ms: float
    tpot_ms: float
    itls_ms: List[float]
    prompt_tokens: int
    output_tokens: int
    meets_slo: bool


# ---------------------------------------------------------------------------
# Production serving workload generators
# ---------------------------------------------------------------------------


def gen_shared_prefix_offload(
    *,
    num_prefixes: int = 8,
    prefix_tokens: int = 8192,
    suffix_tokens: int = 128,
    output_tokens: int = 128,
    num_prompts: int = 80,
    request_rate: float = 2.0,
    seed: int = 42,
    prefix_order: str = "cyclic",
) -> List[ServeRequest]:
    """Multi-prefix shared offloading workload sized to overflow HBM and hit DRAM.

    - `prefix_order="cyclic"` (default): rotates across all `num_prefixes` with
      per-round parity shift (backwards compatible).
    - `prefix_order="uniform_random"`: emits every prefix once in deterministic
      shuffled order during `phase="warm"`, then samples `phase="main"`
      uniformly at random (`rng.randrange(num_prefixes)`) to avoid strict
      cyclic-LRU 0% thrashing when working_set > cache_capacity.
    """
    if prefix_order not in ("cyclic", "uniform_random"):
        raise ValueError(f"Unsupported prefix_order={prefix_order!r}")
    rng = random.Random(seed)
    chunk_tok = 512
    chunks_per_prefix = max(1, prefix_tokens // chunk_tok)
    prefixes: List[str] = []
    for p in range(num_prefixes):
        parts = [_make_block_text(10000 + p * 1000 + c, chunk_tok) for c in range(chunks_per_prefix)]
        prefixes.append(" ".join(parts))

    warm_order = list(range(num_prefixes))
    if prefix_order == "uniform_random":
        rng.shuffle(warm_order)

    reqs: List[ServeRequest] = []
    t = 0.0
    for i in range(num_prompts):
        if i > 0 and request_rate > 0:
            t += rng.expovariate(request_rate)
        if prefix_order == "uniform_random":
            p_idx = warm_order[i] if i < num_prefixes else rng.randrange(num_prefixes)
        else:
            # Rotate prefix parity each round so even num_prefixes do not stay
            # pinned to the same pod under 2-pod round_robin routing.
            p_idx = (i + (i // num_prefixes)) % num_prefixes
        suffix = _make_block_text(900000 + i, suffix_tokens)
        reqs.append(
            ServeRequest(
                req_id=i,
                prompt=f"{prefixes[p_idx]} {suffix}",
                max_tokens=output_tokens,
                arrival_s=t,
                approx_prompt_tokens=prefix_tokens + suffix_tokens,
                phase="warm" if i < num_prefixes else "main",
            )
        )
    return reqs


def gen_shared_prefix_offload_sweep(
    *,
    num_prefixes: int = 8,
    prefix_tokens: int = 8192,
    suffix_tokens: int = 128,
    output_tokens: int = 128,
    main_prompts_per_qps: int = 80,
    qps_values: Sequence[float] = (1.0, 2.0, 4.0),
    warmup_qps: Optional[float] = None,
    seed: int = 42,
    prefix_order: str = "uniform_random",
) -> Tuple[List[ServeRequest], List[Tuple[float, List[ServeRequest]]]]:
    """Build ONE shared warmup pass plus multiple QPS sweep points over the same prefix pool.

    Each QPS operating point draws from the same `num_prefixes` prefixes with
    unique suffixes (preventing accidental cross-point suffix caching) so a
    single job can map the QPS saturation knee without cold-reloading the model.
    """
    if prefix_order not in ("cyclic", "uniform_random"):
        raise ValueError(f"Unsupported prefix_order={prefix_order!r}")
    if not qps_values:
        raise ValueError("qps_values must be non-empty")

    rng_warm = random.Random(seed)
    chunk_tok = 512
    chunks_per_prefix = max(1, prefix_tokens // chunk_tok)
    prefixes: List[str] = []
    for p in range(num_prefixes):
        parts = [_make_block_text(10000 + p * 1000 + c, chunk_tok) for c in range(chunks_per_prefix)]
        prefixes.append(" ".join(parts))

    warm_order = list(range(num_prefixes))
    if prefix_order == "uniform_random":
        rng_warm.shuffle(warm_order)

    w_rate = float(warmup_qps if warmup_qps and warmup_qps > 0 else qps_values[0])
    warm_reqs: List[ServeRequest] = []
    t = 0.0
    for i in range(num_prefixes):
        if i > 0 and w_rate > 0:
            t += rng_warm.expovariate(w_rate)
        p_idx = warm_order[i] if prefix_order == "uniform_random" else (i % num_prefixes)
        suffix = _make_block_text(900000 + i, suffix_tokens)
        warm_reqs.append(
            ServeRequest(
                req_id=i,
                prompt=f"{prefixes[p_idx]} {suffix}",
                max_tokens=output_tokens,
                arrival_s=t,
                approx_prompt_tokens=prefix_tokens + suffix_tokens,
                phase="warm",
            )
        )

    sweep_runs: List[Tuple[float, List[ServeRequest]]] = []
    for sweep_idx, qps in enumerate(qps_values):
        qps_f = float(qps)
        # Fresh deterministic prefix draw per QPS point (identical across arms
        # for the same seed) so PROMPTS_PER_QPS < NUM_PREFIXES does not collapse
        # subsequent QPS points onto QPS #1's prefix subset; unique suffixes per point.
        rng_p = random.Random(seed + 1009 + sweep_idx * 9973)
        rng_t = random.Random(seed + 2003 + sweep_idx)
        reqs: List[ServeRequest] = []
        t = 0.0
        for i in range(main_prompts_per_qps):
            if i > 0 and qps_f > 0:
                t += rng_t.expovariate(qps_f)
            if prefix_order == "uniform_random":
                p_idx = rng_p.randrange(num_prefixes)
            else:
                j = num_prefixes + sweep_idx * main_prompts_per_qps + i
                p_idx = (j + (j // num_prefixes)) % num_prefixes
            suffix = _make_block_text(900000 + (sweep_idx + 1) * 100000 + i, suffix_tokens)
            reqs.append(
                ServeRequest(
                    req_id=i,
                    prompt=f"{prefixes[p_idx]} {suffix}",
                    max_tokens=output_tokens,
                    arrival_s=t,
                    approx_prompt_tokens=prefix_tokens + suffix_tokens,
                    phase="main",
                )
            )
        sweep_runs.append((qps_f, reqs))
    return warm_reqs, sweep_runs


def gen_multiturn_chat(
    *,
    num_sessions: int = 16,
    turns_per_session: int = 4,
    system_tokens: int = 4096,
    turn_tokens: int = 512,
    output_tokens: int = 128,
    request_rate: float = 2.0,
    seed: int = 43,
) -> List[ServeRequest]:
    """Interleaved multi-turn chat sessions sharing 4 system prompts."""
    rng = random.Random(seed)
    num_sys = max(2, min(4, num_sessions // 2))
    sys_texts = [_make_block_text(20000 + s, system_tokens) for s in range(num_sys)]
    session_histories = [sys_texts[s % num_sys] for s in range(num_sessions)]
    session_toks = [system_tokens for _ in range(num_sessions)]

    order: List[int] = []
    for _ in range(turns_per_session):
        batch = list(range(num_sessions))
        rng.shuffle(batch)
        order.extend(batch)

    reqs: List[ServeRequest] = []
    t = 0.0
    for i, s in enumerate(order):
        if i > 0 and request_rate > 0:
            t += rng.expovariate(request_rate)
        turn_text = _make_block_text(300000 + i, turn_tokens)
        session_histories[s] = f"{session_histories[s]} {turn_text}"
        session_toks[s] += turn_tokens
        reqs.append(
            ServeRequest(
                req_id=i,
                prompt=session_histories[s],
                max_tokens=output_tokens,
                arrival_s=t,
                approx_prompt_tokens=session_toks[s],
                phase="warm" if i < num_sessions else "main",
            )
        )
    return reqs


def gen_fast25_replay(
    trace_path: str,
    *,
    max_prompts: int = 80,
    max_blocks: int = 16,
    max_output_tokens: int = 256,
    request_rate: float = 2.0,
    seed: int = 44,
) -> List[ServeRequest]:
    """Replay real Mooncake FAST'25 JSONL prefix-sharing structure as live prompts."""
    if not os.path.isfile(trace_path):
        raise FileNotFoundError(f"FAST25 trace not found: {trace_path}")
    rng = random.Random(seed)
    block_cache: Dict[int, str] = {}
    reqs: List[ServeRequest] = []
    t = 0.0
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(reqs) >= max_prompts:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            hids = obj.get("hash_ids") or []
            if not hids:
                continue
            hids = hids[:max_blocks]
            parts: List[str] = []
            for hid in hids:
                hid_int = int(hid)
                if hid_int not in block_cache:
                    block_cache[hid_int] = _make_block_text(hid_int + 500000, 512)
                parts.append(block_cache[hid_int])
            if reqs and request_rate > 0:
                t += rng.expovariate(request_rate)
            out_tok = max(16, min(max_output_tokens, int(obj.get("output_length", 128))))
            reqs.append(
                ServeRequest(
                    req_id=len(reqs),
                    prompt=" ".join(parts),
                    max_tokens=out_tok,
                    arrival_s=t,
                    approx_prompt_tokens=len(hids) * 512,
                    phase="main",
                )
            )
    return reqs


def gen_disagg_workload(
    *,
    input_tokens: int = 8192,
    output_tokens: int = 256,
    num_prompts: int = 40,
    request_rate: float = 2.0,
    shared_prefix_ratio: float = 0.25,
    seed: int = 45,
) -> List[ServeRequest]:
    """Long-input disaggregated 1P1D serving workload for SLO goodput sweeps."""
    rng = random.Random(seed)
    shared_toks = int(input_tokens * shared_prefix_ratio)
    unique_toks = max(128, input_tokens - shared_toks)
    shared_pool = [
        _make_block_text(70000 + k, shared_toks) if shared_toks > 0 else ""
        for k in range(4)
    ]
    reqs: List[ServeRequest] = []
    t = 0.0
    for i in range(num_prompts):
        if i > 0 and request_rate > 0:
            t += rng.expovariate(request_rate)
        pref = shared_pool[i % len(shared_pool)]
        uniq = _make_block_text(800000 + i, unique_toks)
        prompt = f"{pref} {uniq}".strip()
        reqs.append(
            ServeRequest(
                req_id=i,
                prompt=prompt,
                max_tokens=output_tokens,
                arrival_s=t,
                approx_prompt_tokens=input_tokens,
                phase="main",
            )
        )
    return reqs


# ---------------------------------------------------------------------------
# Prometheus `/metrics` scraper for vLLM servers
# ---------------------------------------------------------------------------


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|NaN|Inf|-Inf)$")


def scrape_prometheus_metrics(endpoints: Sequence[str]) -> Dict[str, float]:
    """Sum relevant vLLM Prometheus counters/gauges across all server endpoints."""
    wanted_prefixes = (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:num_preemptions_total",
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm:num_requests_waiting",
        "vllm:kv_offload_",
        "vllm:prompt_tokens_cached_by_source",
        "tpu_raiden_",
    )
    totals: Dict[str, float] = {}
    gauge_counts: Dict[str, int] = {}
    for ep in endpoints:
        if not ep:
            continue
        url = ep if "://" in ep else f"http://{ep}"
        u = urlparse(url)
        host = u.hostname or "127.0.0.1"
        port = int(u.port or 8000)
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5.0)
            conn.request("GET", "/metrics")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status != 200:
                continue
        except Exception:
            continue
        for line in body.splitlines():
            if not line or line.startswith("#"):
                continue
            m = _PROM_LINE_RE.match(line.strip())
            if not m:
                continue
            name, labels_s, val_s = m.groups()
            if name.endswith(("_created", "_bucket")):
                continue
            if not any(name == p or name.startswith(p) for p in wanted_prefixes):
                continue
            try:
                val = float(val_s)
                if math.isnan(val) or math.isinf(val):
                    continue
            except ValueError:
                continue
            totals[name] = totals.get(name, 0.0) + val
            gauge_counts[name] = gauge_counts.get(name, 0) + 1
            if name.startswith("vllm:prompt_tokens_cached_by_source") and labels_s:
                sm = re.search(r'source="([^"]+)"', labels_s)
                if sm:
                    lkey = f"{name}[source={sm.group(1)}]"
                    totals[lkey] = totals.get(lkey, 0.0) + val
                    gauge_counts[lkey] = gauge_counts.get(lkey, 0) + 1

    # Average usage gauges across pods.
    for g in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
        if g in totals and gauge_counts.get(g, 0) > 1:
            totals[g] /= gauge_counts[g]
    return totals


def diff_prometheus_metrics(
    before: Dict[str, float], after: Dict[str, float]
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v_after in after.items():
        base_k = k.split("[", 1)[0]
        if base_k.endswith(("_total", "_sum", "_count")):
            out[k] = max(0.0, v_after - before.get(k, 0.0))
        else:
            out[k] = v_after
    # Derive HBM & external prefix cache hit rates when counters exist.
    h_q = out.get("vllm:prefix_cache_queries_total", 0.0)
    h_h = out.get("vllm:prefix_cache_hits_total", 0.0)
    out["hbm_prefix_hit_rate"] = (h_h / h_q) if h_q > 0 else 0.0

    e_q = out.get("vllm:external_prefix_cache_queries_total", 0.0)
    e_h = out.get("vllm:external_prefix_cache_hits_total", 0.0)
    out["external_prefix_hit_rate"] = (e_h / e_q) if e_q > 0 else 0.0
    return out


def _summarize_server_metrics(prom_delta: Dict[str, float]) -> Dict[str, Any]:
    return {
        "hbm_prefix_hit_rate": round(prom_delta.get("hbm_prefix_hit_rate", 0.0), 4),
        "external_prefix_hit_rate": round(prom_delta.get("external_prefix_hit_rate", 0.0), 4),
        "hbm_prefix_hits_total": int(prom_delta.get("vllm:prefix_cache_hits_total", 0.0)),
        "hbm_prefix_queries_total": int(prom_delta.get("vllm:prefix_cache_queries_total", 0.0)),
        "external_prefix_hits_total": int(prom_delta.get("vllm:external_prefix_cache_hits_total", 0.0)),
        "external_prefix_queries_total": int(prom_delta.get("vllm:external_prefix_cache_queries_total", 0.0)),
        "kv_cache_usage_perc": round(
            prom_delta.get("vllm:kv_cache_usage_perc", prom_delta.get("vllm:gpu_cache_usage_perc", 0.0)),
            4,
        ),
        "preemptions": int(prom_delta.get("vllm:num_preemptions_total", 0.0)),
        "offload_metrics": {
            k: round(v, 4)
            for k, v in sorted(prom_delta.items())
            if k.startswith(("vllm:kv_offload_", "vllm:prompt_tokens_cached_by_source", "tpu_raiden_"))
            and v > 0
        },
    }


def _post_json_sync(
    endpoint: str,
    path: str,
    payload_obj: Dict[str, Any],
    *,
    timeout_s: float = 180.0,
) -> Tuple[int, str]:
    url = endpoint if "://" in endpoint else f"http://{endpoint}"
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = int(u.port or 8000)
    payload = json.dumps(payload_obj).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return int(resp.status), body
    finally:
        conn.close()


def _send_completion_text_sync(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 128,
    timeout_s: float = 180.0,
) -> Tuple[int, str, Dict[str, Any]]:
    """Send one greedy non-streaming probe via /v1/chat/completions with
    `enable_thinking=False` (matching Qwen3.5 disagg smoke), falling back to
    /v1/completions if the server has no chat template."""
    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, body = _post_json_sync(
        endpoint, "/v1/chat/completions", chat_payload, timeout_s=timeout_s
    )
    if status == 200:
        data = json.loads(body)
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
        text = str((msg or {}).get("content") or "")
        # Some reasoning parsers leave final answer in content or reasoning_content.
        if not text.strip() and isinstance(msg, dict):
            text = str(msg.get("reasoning_content") or "")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return status, text, usage

    if status not in (400, 404, 405, 422):
        return status, body[:300], {}

    # Fallback for base models / endpoints without chat template support.
    comp_payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max(max_tokens, 256),
        "temperature": 0.0,
        "stream": False,
    }
    status, body = _post_json_sync(
        endpoint, "/v1/completions", comp_payload, timeout_s=timeout_s
    )
    if status != 200:
        return status, body[:300], {}
    data = json.loads(body)
    choices = data.get("choices") or []
    text = str(choices[0].get("text", "")) if choices else ""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return status, text, usage


def _strip_think_blocks(text: str) -> str:
    """Remove completed <think>...</think> blocks when inspecting final answers."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text.strip()


def _is_degenerate_repetition(text: str) -> bool:
    """Detect garbled Mamba/KV state token-loop collapse."""
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    if len(words) < 12:
        return False
    # High repetition of a single token (e.g. "the the the...") signals corrupted state.
    top_count = max(words.count(w) for w in set(words))
    return (top_count / len(words)) > 0.65 and len(set(words)) <= 3


def run_coherence_check(
    *,
    endpoint: str,
    model: str,
    long_prefix_tokens: int = 4096,
) -> Dict[str, Any]:
    """Run deterministic factual prompts across short, cold-long, and warm-long
    prefixes to verify end-to-end Attention+Mamba P2P and offload correctness."""
    # Construct a neutral readable filler prefix long enough to cross multiple
    # 1024-token blocks so both cold P->D and repeated offload->P->D paths execute.
    filler_unit = (
        "Reference archive entry: The library catalog lists geography, history, "
        "astronomy, and mathematics notes for factual verification. "
    )
    target_words = max(128, int(long_prefix_tokens * 0.65))
    reps = max(1, target_words // len(filler_unit.split()))
    long_prefix = (filler_unit * reps).strip()

    probes = [
        (
            "short_factual",
            "What is the capital city of France? Answer only the city name.",
            ("paris",),
        ),
        (
            "long_prefix_cold",
            f"{long_prefix}\n\nQuestion: What is the capital city of Japan? Answer only the city name.",
            ("tokyo",),
        ),
        (
            "long_prefix_warm_repeat",
            f"{long_prefix}\n\nQuestion: What is 7 multiplied by 8? Answer only the number.",
            ("56", "fifty-six", "fifty six"),
        ),
    ]

    records: List[Dict[str, Any]] = []
    all_passed = True
    for name, prompt, expected_any in probes:
        t0 = time.perf_counter()
        status, text, usage = _send_completion_text_sync(
            endpoint, model, prompt, max_tokens=128
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answer_text = _strip_think_blocks(text)
        lower = answer_text.lower()
        non_empty = bool(answer_text.strip())
        matched = any(tok in lower for tok in expected_any)
        degenerate = _is_degenerate_repetition(answer_text)
        passed = (status == 200) and non_empty and matched and not degenerate
        if not passed:
            all_passed = False
        details = usage.get("prompt_tokens_details")
        cached_tokens = (
            int(details["cached_tokens"])
            if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int)
            else 0
        )
        rec = {
            "probe": name,
            "status": status,
            "passed": passed,
            "matched_expected": matched,
            "degenerate_repetition": degenerate,
            "elapsed_ms": elapsed_ms,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "cached_tokens": cached_tokens,
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "output_preview": answer_text[:200],
        }
        records.append(rec)
        print(
            f"[coherence] {name}: passed={passed} status={status} "
            f"prompt_toks={rec['prompt_tokens']} cached_toks={cached_tokens} "
            f"ms={elapsed_ms:.1f} out={rec['output_preview']!r}",
            flush=True,
        )
    return {"passed": all_passed, "probes": records}


# ---------------------------------------------------------------------------
# Async SSE streaming OpenAI `/v1/completions` client
# ---------------------------------------------------------------------------


async def send_streaming_completion(
    host: str,
    port: int,
    model: str,
    req: ServeRequest,
    *,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    timeout_s: float = 300.0,
) -> ServeRequestResult:
    payload = json.dumps(
        {
            "model": model,
            "prompt": req.prompt,
            "max_tokens": req.max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    raw_http = (
        f"POST /v1/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + payload

    t_start = time.perf_counter()
    first_token_t: Optional[float] = None
    prev_token_t: Optional[float] = None
    itls_ms: List[float] = []
    output_tokens = 0
    prompt_tokens = req.approx_prompt_tokens

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=30.0
        )
        try:
            writer.write(raw_http)
            await writer.drain()

            # Read HTTP status line + headers.
            status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not status_line:
                raise RuntimeError("empty HTTP response")
            parts = status_line.decode("latin-1").strip().split(" ", 2)
            status_code = int(parts[1]) if len(parts) >= 2 else 500
            is_chunked = False
            while True:
                hline = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                if not hline or hline in (b"\r\n", b"\n"):
                    break
                hstr = hline.decode("latin-1").lower()
                if "transfer-encoding:" in hstr and "chunked" in hstr:
                    is_chunked = True

            if status_code != 200:
                err_body = await asyncio.wait_for(reader.read(4096), timeout=10.0)
                raise RuntimeError(
                    f"HTTP {status_code}: {err_body.decode('utf-8', errors='replace')[:200]}"
                )

            async def _iter_lines():
                if not is_chunked:
                    while True:
                        line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                        if not line:
                            break
                        yield line
                else:
                    buf = b""
                    while True:
                        size_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                        if not size_line:
                            break
                        size_s = size_line.strip().split(b";", 1)[0]
                        if not size_s:
                            continue
                        n = int(size_s, 16)
                        if n == 0:
                            await reader.readline()
                            break
                        chunk = await asyncio.wait_for(reader.readexactly(n), timeout=timeout_s)
                        await reader.readline()  # trailing CRLF
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            yield line + b"\n"
                    if buf:
                        yield buf

            async for raw_line in _iter_lines():
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if not data_s or data_s == "[DONE]":
                    continue
                try:
                    evt = json.loads(data_s)
                except json.JSONDecodeError:
                    continue
                usage = evt.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens"):
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens"):
                        output_tokens = int(usage["completion_tokens"])
                choices = evt.get("choices") or []
                if choices and (choices[0].get("text") or choices[0].get("delta")):
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    else:
                        itls_ms.append((now - prev_token_t) * 1000.0)  # type: ignore[operator]
                    prev_token_t = now
                    output_tokens = max(output_tokens, len(itls_ms) + 1)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
    except Exception as exc:  # noqa: BLE001
        return ServeRequestResult(
            req_id=req.req_id,
            phase=req.phase,
            ok=False,
            error=str(exc),
            ttft_ms=0.0,
            e2el_ms=(time.perf_counter() - t_start) * 1000.0,
            tpot_ms=0.0,
            itls_ms=[],
            prompt_tokens=prompt_tokens,
            output_tokens=0,
            meets_slo=False,
        )

    t_end = time.perf_counter()
    e2el_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((first_token_t - t_start) * 1000.0) if first_token_t is not None else e2el_ms
    decode_tokens = max(0, output_tokens - 1)
    tpot_ms = ((e2el_ms - ttft_ms) / decode_tokens) if decode_tokens > 0 else 0.0
    meets_slo = (ttft_ms <= ttft_slo_ms) and (tpot_ms <= tpot_slo_ms)
    return ServeRequestResult(
        req_id=req.req_id,
        phase=req.phase,
        ok=True,
        error="",
        ttft_ms=round(ttft_ms, 3),
        e2el_ms=round(e2el_ms, 3),
        tpot_ms=round(tpot_ms, 3),
        itls_ms=[round(x, 3) for x in itls_ms],
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        meets_slo=meets_slo,
    )


def _post_profile_action(
    ep: str, action: str, timeout: float = 180.0
) -> Tuple[str, int, str]:
    """Send POST /{action}_profile to a vLLM server endpoint."""
    url = ep if "://" in ep else f"http://{ep}"
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = int(u.port or 8000)
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("POST", f"/{action}_profile", body=b"", headers={"Content-Length": "0"})
        resp = conn.getresponse()
        detail = resp.read().decode("utf-8", errors="replace").strip()[:200]
        status = int(resp.status)
        conn.close()
        return ep, status, detail
    except Exception as exc:  # noqa: BLE001
        return ep, 0, str(exc)


async def run_scenario(
    *,
    endpoint: str,
    model: str,
    requests: Sequence[ServeRequest],
    max_concurrency: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    profile_endpoints: Sequence[str] = (),
    profile_start_delay_s: float = 4.0,
    profile_duration_s: float = 4.0,
    profile_meta_out: Optional[Dict[str, Any]] = None,
) -> Tuple[List[ServeRequestResult], float]:
    url = endpoint if "://" in endpoint else f"http://{endpoint}"
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = int(u.port or 8000)

    sem = asyncio.Semaphore(max(1, max_concurrency))
    t0 = time.perf_counter()

    warm_remaining = sum(1 for r in requests if r.phase == "warm")
    warm_done_evt = asyncio.Event()
    if warm_remaining == 0:
        warm_done_evt.set()
    scenario_done_evt = asyncio.Event()

    async def _dispatch(req: ServeRequest) -> ServeRequestResult:
        nonlocal warm_remaining
        delay = req.arrival_s - (time.perf_counter() - t0)
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            async with sem:
                return await send_streaming_completion(
                    host, port, model, req, ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms
                )
        finally:
            if req.phase == "warm":
                warm_remaining -= 1
                if warm_remaining <= 0:
                    warm_done_evt.set()

    async def _profile_window() -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "endpoints": list(profile_endpoints),
            "start_delay_s": profile_start_delay_s,
            "duration_s": profile_duration_s,
            "started": False,
            "stopped": False,
            "start_statuses": {},
            "stop_statuses": {},
        }
        # Wait until cold warmup requests complete (or scenario ends early).
        wait_warm = asyncio.create_task(warm_done_evt.wait())
        wait_done = asyncio.create_task(scenario_done_evt.wait())
        try:
            await asyncio.wait({wait_warm, wait_done}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            wait_warm.cancel()
            wait_done.cancel()
        if scenario_done_evt.is_set():
            meta["error"] = "scenario completed before warmup finished"
            print(f"[serve_bench] XProf skipped: {meta['error']}", flush=True)
            return meta

        meta["warm_done_at_s"] = round(time.perf_counter() - t0, 3)
        if profile_start_delay_s > 0:
            try:
                await asyncio.wait_for(scenario_done_evt.wait(), timeout=profile_start_delay_s)
                meta["error"] = "scenario completed during profile_start_delay_s"
                print(f"[serve_bench] XProf skipped: {meta['error']}", flush=True)
                return meta
            except asyncio.TimeoutError:
                pass

        meta["started_at_s"] = round(time.perf_counter() - t0, 3)
        start_res = await asyncio.gather(
            *(asyncio.to_thread(_post_profile_action, ep, "start", 120.0) for ep in profile_endpoints)
        )
        meta["start_statuses"] = {ep: st for ep, st, _ in start_res}
        start_errs = {ep: msg for ep, st, msg in start_res if st != 200}
        if start_errs:
            meta["start_errors"] = start_errs
        started_eps = [ep for ep, st, _ in start_res if st == 200]
        meta["started"] = bool(started_eps)
        print(
            f"[serve_bench] XProf start_profile at t={meta['started_at_s']:.2f}s "
            f"(warm_done={meta['warm_done_at_s']:.2f}s): {meta['start_statuses']}",
            flush=True,
        )
        if not started_eps:
            return meta

        try:
            try:
                await asyncio.wait_for(scenario_done_evt.wait(), timeout=max(0.05, profile_duration_s))
            except asyncio.TimeoutError:
                pass
        finally:
            t_stop0 = time.perf_counter()
            meta["stop_requested_at_s"] = round(t_stop0 - t0, 3)
            stop_res = await asyncio.gather(
                *(asyncio.to_thread(_post_profile_action, ep, "stop", 180.0) for ep in started_eps)
            )
            meta["stop_rpc_s"] = round(time.perf_counter() - t_stop0, 3)
            meta["stop_statuses"] = {ep: st for ep, st, _ in stop_res}
            stop_errs = {ep: msg for ep, st, msg in stop_res if st != 200}
            if stop_errs:
                meta["stop_errors"] = stop_errs
            meta["stopped"] = all(st == 200 for _, st, _ in stop_res)
            print(
                f"[serve_bench] XProf stop_profile at t={meta['stop_requested_at_s']:.2f}s "
                f"(rpc={meta['stop_rpc_s']:.2f}s): {meta['stop_statuses']}",
                flush=True,
            )
        return meta

    prof_task = asyncio.create_task(_profile_window()) if profile_endpoints else None
    tasks = [asyncio.create_task(_dispatch(r)) for r in requests]
    try:
        results = await asyncio.gather(*tasks)
    finally:
        scenario_done_evt.set()
        if prof_task is not None:
            prof_meta = await prof_task
            if profile_meta_out is not None:
                profile_meta_out.update(prof_meta)
    elapsed_s = time.perf_counter() - t0
    return list(results), elapsed_s


# ---------------------------------------------------------------------------
# Aggregation & comparison table
# ---------------------------------------------------------------------------


def _pct(vals: Sequence[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo))


def _dist(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "mean": round(statistics.fmean(vals), 2),
        "p50": round(_pct(vals, 50.0), 2),
        "p95": round(_pct(vals, 95.0), 2),
        "p99": round(_pct(vals, 99.0), 2),
    }


def summarize_scenario(
    *,
    label: str,
    scenario: str,
    results: Sequence[ServeRequestResult],
    elapsed_s: float,
    prom_delta: Dict[str, float],
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    prefill_prom_delta: Optional[Dict[str, float]] = None,
    decode_prom_delta: Optional[Dict[str, float]] = None,
    offered_qps: Optional[float] = None,
) -> Dict[str, Any]:
    non_warm = [r for r in results if r.phase != "warm"]
    measured = non_warm if non_warm else list(results)
    ok = [r for r in measured if r.ok]
    failed = len(measured) - len(ok)
    if failed > 0:
        sample_errs = sorted({r.error for r in measured if not r.ok and r.error})[:3]
        print(f"[serve_bench] {label}/{scenario}: {failed} failed reqs; sample errors: {sample_errs}", flush=True)
    all_itls = [x for r in ok for x in r.itls_ms]
    slo_ok = sum(1 for r in ok if r.meets_slo)

    multi_slo_goodput: Dict[str, Dict[str, Any]] = {}
    for ttft_thr in (500, 1000, 2000):
        met = sum(1 for r in ok if (r.ttft_ms <= ttft_thr and r.tpot_ms <= tpot_slo_ms))
        multi_slo_goodput[f"ttft_{ttft_thr}ms"] = {
            "ttft_slo_ms": float(ttft_thr),
            "tpot_slo_ms": float(tpot_slo_ms),
            "requests_met": met,
            "goodput_ratio": round(met / len(measured), 4) if measured else 0.0,
            "goodput_rps": round(met / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        }

    per_request_latencies: List[Dict[str, Any]] = [
        {
            "req_id": r.req_id,
            "ok": r.ok,
            "ttft_ms": r.ttft_ms,
            "tpot_ms": r.tpot_ms,
            "itl_p99_ms": round(_pct(r.itls_ms, 99.0), 3) if r.itls_ms else 0.0,
            "e2el_ms": r.e2el_ms,
            "prompt_tokens": r.prompt_tokens,
            "output_tokens": r.output_tokens,
        }
        for r in measured
    ]

    total_in = sum(r.prompt_tokens for r in ok)
    total_out = sum(r.output_tokens for r in ok)

    summary: Dict[str, Any] = {
        "label": label,
        "scenario": scenario,
        "requests_total": len(measured),
        "requests_ok": len(ok),
        "requests_failed": failed,
        "elapsed_s": round(elapsed_s, 3),
        "throughput_rps": round(len(ok) / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "input_tok_per_s": round(total_in / elapsed_s, 1) if elapsed_s > 0 else 0.0,
        "output_tok_per_s": round(total_out / elapsed_s, 1) if elapsed_s > 0 else 0.0,
        "slo": {
            "ttft_slo_ms": ttft_slo_ms,
            "tpot_slo_ms": tpot_slo_ms,
            "goodput_ratio": round(slo_ok / len(measured), 4) if measured else 0.0,
            "goodput_rps": round(slo_ok / elapsed_s, 3) if elapsed_s > 0 else 0.0,
            "multi_slo_goodput": multi_slo_goodput,
        },
        "ttft_ms": _dist([r.ttft_ms for r in ok]),
        "tpot_ms": _dist([r.tpot_ms for r in ok]),
        "itl_ms": _dist(all_itls),
        "e2el_ms": _dist([r.e2el_ms for r in ok]),
        "per_request_latencies": per_request_latencies,
        "server_metrics": _summarize_server_metrics(prom_delta),
    }
    if offered_qps is not None:
        summary["offered_qps"] = float(offered_qps)
    if prefill_prom_delta is not None:
        summary["prefill_metrics"] = _summarize_server_metrics(prefill_prom_delta)
    if decode_prom_delta is not None:
        summary["decode_metrics"] = _summarize_server_metrics(decode_prom_delta)
    return summary


def format_serving_comparison(summaries: Sequence[Dict[str, Any]]) -> str:
    by_scen: Dict[str, List[Dict[str, Any]]] = {}
    for s in summaries:
        by_scen.setdefault(s["scenario"], []).append(s)

    lines: List[str] = []
    for scen, runs in by_scen.items():
        lines.append(f"\n=== Serving Scenario: {scen} ===")
        labels = [r["label"] for r in runs]
        hdr = f"{'Metric':<34}" + "".join(f"{lb:>18}" for lb in labels)
        lines.append(hdr)
        lines.append("-" * len(hdr))

        def row(name: str, fn):
            lines.append(f"{name:<34}" + "".join(f"{fn(r):>18}" for r in runs))

        row("Completed / Failed reqs", lambda r: f"{r['requests_ok']}/{r['requests_failed']}")
        row("TTFT p50 / p99 (ms)", lambda r: f"{r['ttft_ms']['p50']:.1f}/{r['ttft_ms']['p99']:.1f}")
        row("TPOT p50 / p99 (ms)", lambda r: f"{r['tpot_ms']['p50']:.1f}/{r['tpot_ms']['p99']:.1f}")
        row("ITL p50 / p99 (ms)", lambda r: f"{r['itl_ms']['p50']:.1f}/{r['itl_ms']['p99']:.1f}")
        row("E2EL p50 / p99 (ms)", lambda r: f"{r['e2el_ms']['p50']:.1f}/{r['e2el_ms']['p99']:.1f}")
        row("Goodput (% meeting SLO)", lambda r: f"{r['slo']['goodput_ratio']*100:6.2f}%")
        if any("multi_slo_goodput" in r.get("slo", {}) for r in runs):
            row(
                "Goodput 500/1k/2k ms (%)",
                lambda r: "/".join(
                    f"{r['slo'].get('multi_slo_goodput', {}).get(k, {}).get('goodput_ratio', 0.0)*100:.0f}"
                    for k in ("ttft_500ms", "ttft_1000ms", "ttft_2000ms")
                ),
            )
        row("Throughput (req/s)", lambda r: f"{r['throughput_rps']:8.2f}")
        row("Output throughput (tok/s)", lambda r: f"{r['output_tok_per_s']:8.1f}")
        row("HBM prefix hit rate (/metrics)", lambda r: f"{r['server_metrics']['hbm_prefix_hit_rate']*100:6.2f}%")
        row("External prefix hit rate", lambda r: f"{r['server_metrics']['external_prefix_hit_rate']*100:6.2f}%")
        if any("prefill_metrics" in r for r in runs):
            row(
                "Prefill offload hit rate",
                lambda r: f"{r.get('prefill_metrics', {}).get('external_prefix_hit_rate', 0.0)*100:6.2f}%",
            )
            row(
                "Prefill HBM hit rate",
                lambda r: f"{r.get('prefill_metrics', {}).get('hbm_prefix_hit_rate', 0.0)*100:6.2f}%",
            )
        if any("decode_metrics" in r for r in runs):
            row(
                "Decode P2P/ext hit rate",
                lambda r: f"{r.get('decode_metrics', {}).get('external_prefix_hit_rate', 0.0)*100:6.2f}%",
            )
        row("KV cache usage / Preemptions", lambda r: f"{r['server_metrics']['kv_cache_usage_perc']*100:.1f}%/{r['server_metrics']['preemptions']}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Built-in mock streaming vLLM server for fast local validation of Tier 3
# ---------------------------------------------------------------------------


async def run_self_test_mock() -> None:
    """Spins up a tiny local mock streaming vLLM server and validates serve_bench."""
    metrics_state = {"queries": 0, "hits": 0, "ext_queries": 0, "ext_hits": 0}
    seen_prefixes: set[str] = set()
    profile_events: List[Tuple[str, int]] = []

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            req_line = (await reader.readline()).decode("latin-1").strip()
            if not req_line:
                return
            parts = req_line.split(" ")
            path = parts[1] if len(parts) >= 2 else "/"
            content_len = 0
            while True:
                h = await reader.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
                hs = h.decode("latin-1").lower()
                if hs.startswith("content-length:"):
                    content_len = int(hs.split(":", 1)[1].strip())
            body = await reader.readexactly(content_len) if content_len > 0 else b""

            if path in ("/start_profile", "/stop_profile"):
                profile_events.append((path, metrics_state["queries"]))
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return

            if path == "/metrics":
                txt = (
                    f"vllm:prefix_cache_queries_total {metrics_state['queries']}\n"
                    f"vllm:prefix_cache_hits_total {metrics_state['hits']}\n"
                    f"vllm:external_prefix_cache_queries_total {metrics_state['ext_queries']}\n"
                    f"vllm:external_prefix_cache_hits_total {metrics_state['ext_hits']}\n"
                    f'vllm:prompt_tokens_cached_by_source_total{{source="host"}} {metrics_state["ext_hits"] * 16}\n'
                    f"vllm:kv_cache_usage_perc 0.42\n"
                    f"vllm:num_preemptions_total 0\n"
                ).encode("utf-8")
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Length: {len(txt)}\r\nConnection: close\r\n\r\n".encode()
                    + txt
                )
                await writer.drain()
                return

            payload = json.loads(body.decode("utf-8"))
            if path == "/v1/chat/completions":
                assert payload.get("chat_template_kwargs") == {"enable_thinking": False}, payload
                messages = payload.get("messages") or []
                prompt = str(messages[-1].get("content", "")) if messages else ""
                low = prompt.lower()
                if "france" in low:
                    ans = "Paris"
                elif "japan" in low:
                    ans = "Tokyo"
                elif "multiplied by 8" in low:
                    ans = "56"
                else:
                    ans = "ok"
                resp_body = json.dumps(
                    {
                        "choices": [{"message": {"role": "assistant", "content": ans}}],
                        "usage": {
                            "prompt_tokens": max(8, len(prompt.split())),
                            "completion_tokens": 1,
                            "prompt_tokens_details": {"cached_tokens": 256 if "multiplied" in low else 0},
                        },
                    }
                ).encode("utf-8")
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(resp_body)}\r\nConnection: close\r\n\r\n".encode()
                    + resp_body
                )
                await writer.drain()
                return

            prompt = payload.get("prompt", "")
            if not payload.get("stream", True):
                low = prompt.lower()
                if "france" in low:
                    ans = " Paris."
                elif "japan" in low:
                    ans = " Tokyo."
                elif "multiplied by 8" in low:
                    ans = " 56"
                else:
                    ans = " ok"
                resp_body = json.dumps(
                    {
                        "choices": [{"text": ans}],
                        "usage": {"prompt_tokens": max(8, len(prompt.split())), "completion_tokens": 2},
                    }
                ).encode("utf-8")
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(resp_body)}\r\nConnection: close\r\n\r\n".encode()
                    + resp_body
                )
                await writer.drain()
                return
            prefix_key = prompt[:128]
            metrics_state["queries"] += 10
            metrics_state["ext_queries"] += 10
            is_hit = prefix_key in seen_prefixes
            seen_prefixes.add(prefix_key)
            if is_hit:
                metrics_state["hits"] += 2
                metrics_state["ext_hits"] += 8
                await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(0.03)

            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            out_n = min(6, int(payload.get("max_tokens", 4)))
            for i in range(out_n):
                evt = {"choices": [{"text": f" w{i}"}]}
                writer.write(f"data: {json.dumps(evt)}\n\n".encode())
                await writer.drain()
                await asyncio.sleep(0.004)
            usage_evt = {
                "choices": [],
                "usage": {"prompt_tokens": 512, "completion_tokens": out_n},
            }
            writer.write(f"data: {json.dumps(usage_evt)}\n\n".encode())
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    ep = f"127.0.0.1:{port}"
    try:
        coh = await asyncio.to_thread(
            run_coherence_check, endpoint=ep, model="mock-model", long_prefix_tokens=512
        )
        assert coh["passed"] is True and len(coh["probes"]) == 3, coh
        assert _is_degenerate_repetition("hello " * 20) is True
        assert _is_degenerate_repetition("The capital city of France is Paris.") is False

        # Verify uniform_random warms every prefix once and samples deterministically.
        ur1 = gen_shared_prefix_offload(
            num_prefixes=5, prefix_tokens=512, suffix_tokens=32, output_tokens=4,
            num_prompts=15, request_rate=20.0, seed=7, prefix_order="uniform_random",
        )
        ur2 = gen_shared_prefix_offload(
            num_prefixes=5, prefix_tokens=512, suffix_tokens=32, output_tokens=4,
            num_prompts=15, request_rate=20.0, seed=7, prefix_order="uniform_random",
        )
        assert [r.prompt for r in ur1] == [r.prompt for r in ur2]
        warm_prefixes = {r.prompt[:128] for r in ur1[:5]}
        assert len(warm_prefixes) == 5 and all(r.phase == "warm" for r in ur1[:5])
        assert all(r.phase == "main" and r.prompt[:128] in warm_prefixes for r in ur1[5:])

        reqs = gen_shared_prefix_offload(
            num_prefixes=3, prefix_tokens=1024, suffix_tokens=64, output_tokens=6,
            num_prompts=12, request_rate=20.0,
        )
        m0 = await asyncio.to_thread(scrape_prometheus_metrics, [ep])
        prof_meta: Dict[str, Any] = {}
        res, dt = await run_scenario(
            endpoint=ep, model="mock-model", requests=reqs,
            max_concurrency=4, ttft_slo_ms=500.0, tpot_slo_ms=50.0,
            profile_endpoints=[ep], profile_start_delay_s=0.05, profile_duration_s=0.05,
            profile_meta_out=prof_meta,
        )
        m1 = await asyncio.to_thread(scrape_prometheus_metrics, [ep])
        delta = diff_prometheus_metrics(m0, m1)
        summary = summarize_scenario(
            label="mock_mooncake", scenario="shared_prefix_offload",
            results=res, elapsed_s=dt, prom_delta=delta,
            ttft_slo_ms=500.0, tpot_slo_ms=50.0,
            prefill_prom_delta=delta, decode_prom_delta=delta,
        )
        print(format_serving_comparison([summary]), flush=True)
        assert summary["requests_ok"] == 9 and summary["requests_failed"] == 0, summary
        assert len(summary["per_request_latencies"]) == 9, summary
        assert all(
            {"req_id", "ok", "ttft_ms", "tpot_ms", "itl_p99_ms", "e2el_ms"}.issubset(rec)
            for rec in summary["per_request_latencies"]
        ), summary["per_request_latencies"][:2]
        mslo = summary["slo"]["multi_slo_goodput"]
        assert set(mslo) == {"ttft_500ms", "ttft_1000ms", "ttft_2000ms"}, mslo
        assert mslo["ttft_2000ms"]["goodput_ratio"] == 1.0, mslo
        assert summary["server_metrics"]["external_prefix_hit_rate"] > 0.5, summary
        assert summary["prefill_metrics"]["offload_metrics"].get(
            "vllm:prompt_tokens_cached_by_source_total[source=host]", 0
        ) > 0, summary
        assert prof_meta.get("started") and prof_meta.get("stopped"), prof_meta
        assert [ev[0] for ev in profile_events] == ["/start_profile", "/stop_profile"], profile_events
        assert profile_events[0][1] >= 30, f"expected start_profile after 3 warm reqs: {profile_events}"

        # Verify shared_prefix_offload single-warmup QPS sweep helper + execution.
        warm_s, sweep_s = gen_shared_prefix_offload_sweep(
            num_prefixes=3, prefix_tokens=512, suffix_tokens=32, output_tokens=4,
            main_prompts_per_qps=4, qps_values=(20.0, 40.0), seed=11, prefix_order="uniform_random",
        )
        assert len(warm_s) == 3 and all(r.phase == "warm" for r in warm_s)
        assert len(sweep_s) == 2 and all(len(reqs_q) == 4 for _, reqs_q in sweep_s)
        assert sweep_s[0][1][0].prompt != sweep_s[1][1][0].prompt

        # Verify per-QPS uniform_random sweep draws are deterministic across
        # repeated calls (arm parity) while sampling fresh distinct subsets
        # across sweep_idx=0,1,2 covering the full num_prefixes working set.
        w_a, sw_a = gen_shared_prefix_offload_sweep(
            num_prefixes=24, prefix_tokens=512, suffix_tokens=32, output_tokens=4,
            main_prompts_per_qps=16, qps_values=(1.0, 2.0, 3.0), seed=42,
            prefix_order="uniform_random",
        )
        w_b, sw_b = gen_shared_prefix_offload_sweep(
            num_prefixes=24, prefix_tokens=512, suffix_tokens=32, output_tokens=4,
            main_prompts_per_qps=16, qps_values=(1.0, 2.0, 3.0), seed=42,
            prefix_order="uniform_random",
        )
        assert [r.prompt for r in w_a] == [r.prompt for r in w_b]
        for idx in range(3):
            assert [r.prompt for r in sw_a[idx][1]] == [r.prompt for r in sw_b[idx][1]]
            assert [r.arrival_s for r in sw_a[idx][1]] == [r.arrival_s for r in sw_b[idx][1]]
        pool_prefixes = {r.prompt[:128] for r in w_a}
        assert len(pool_prefixes) == 24
        seq0 = [r.prompt[:128] for r in sw_a[0][1]]
        seq1 = [r.prompt[:128] for r in sw_a[1][1]]
        seq2 = [r.prompt[:128] for r in sw_a[2][1]]
        assert seq0 != seq1 and seq1 != seq2 and seq0 != seq2
        union_prefixes = set(seq0) | set(seq1) | set(seq2)
        assert union_prefixes <= pool_prefixes
        assert len(union_prefixes) > len(set(seq0)), (
            f"sweep points collapsed to QPS #0 subset: {len(union_prefixes)} vs {len(set(seq0))}"
        )
        assert len(union_prefixes) >= 18, (
            f"expected broad coverage of 24-prefix pool across 3 QPS points, got {len(union_prefixes)}"
        )
        w_res, _ = await run_scenario(
            endpoint=ep, model="mock-model", requests=warm_s,
            max_concurrency=3, ttft_slo_ms=500.0, tpot_slo_ms=50.0,
        )
        assert all(r.ok for r in w_res)
        for qps_val, q_reqs in sweep_s:
            q_res, q_dt = await run_scenario(
                endpoint=ep, model="mock-model", requests=q_reqs,
                max_concurrency=4, ttft_slo_ms=500.0, tpot_slo_ms=50.0,
            )
            q_sum = summarize_scenario(
                label="mock_mooncake", scenario=f"shared_prefix_offload_qps_{qps_val:g}",
                results=q_res, elapsed_s=q_dt, prom_delta=delta,
                ttft_slo_ms=500.0, tpot_slo_ms=50.0, offered_qps=qps_val,
            )
            assert q_sum["requests_ok"] == 4 and q_sum["offered_qps"] == qps_val

        # Verify FAST'25 replay helper against a synthetic JSONL trace.
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
            tf.write(json.dumps({"timestamp": 0, "input_length": 1024, "output_length": 4, "hash_ids": [0, 1]}) + "\n")
            tf.write(json.dumps({"timestamp": 1, "input_length": 1024, "output_length": 4, "hash_ids": [0, 1]}) + "\n")
            trace_tmp = tf.name
        try:
            f25 = gen_fast25_replay(trace_tmp, max_prompts=2, max_blocks=4, max_output_tokens=16, request_rate=20.0)
            assert len(f25) == 2 and f25[0].prompt == f25[1].prompt
        finally:
            os.unlink(trace_tmp)
        print("[serve_bench] mock self-test PASSED", flush=True)
    finally:
        server.close()
        await server.wait_closed()


def main() -> None:
    p = argparse.ArgumentParser(description="Tier 3 end-to-end vLLM serving benchmark")
    p.add_argument("--mode", choices=("run", "compare", "self_test"), default="run")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument(
        "--metrics-endpoints",
        default="",
        help="Comma-separated vLLM server host:port list for /metrics scraping",
    )
    p.add_argument(
        "--prefill-metrics-endpoints",
        default="",
        help="Optional comma-separated Prefill vLLM endpoints for P-only offload metrics",
    )
    p.add_argument(
        "--decode-metrics-endpoints",
        default="",
        help="Optional comma-separated Decode vLLM endpoints for D-only P2P metrics",
    )
    p.add_argument(
        "--check-coherence",
        action="store_true",
        help="Run deterministic short + long-prefix factual coherence probes before benchmarking",
    )
    p.add_argument(
        "--coherence-prefix-tokens",
        type=int,
        default=4096,
        help="Approximate token length of the long-prefix coherence probe",
    )
    p.add_argument("--label", default="mooncake")
    p.add_argument("--model", default="Qwen/Qwen3-32B")
    p.add_argument(
        "--scenarios",
        default="shared_prefix_offload,multiturn_chat,fast25_conversation",
    )
    p.add_argument("--trace-dir", default="/opt/mooncake-vllm/traces")
    p.add_argument("--num-prompts", type=int, default=60)
    p.add_argument("--num-prefixes", type=int, default=8)
    p.add_argument(
        "--prefix-order",
        choices=("cyclic", "uniform_random"),
        default="cyclic",
        help="Prefix access order for shared_prefix_offload (default: cyclic)",
    )
    p.add_argument("--prefix-tokens", type=int, default=8192)
    p.add_argument("--suffix-tokens", type=int, default=128)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--qps", type=float, default=2.0)
    p.add_argument(
        "--qps-sweep",
        default="",
        help="Optional comma-separated QPS operating points for shared_prefix_offload "
        "(single warmup + multi-QPS sweep) or disagg_slo_sweep (defaults to 1,2,4 for disagg_slo_sweep)",
    )
    p.add_argument(
        "--prompts-per-qps",
        type=int,
        default=0,
        help="Explicit main-phase prompt count per QPS operating point when --qps-sweep is set "
        "(0 = derive max(1, num_prompts - num_prefixes) if num_prompts > num_prefixes else num_prompts)",
    )
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--ttft-slo-ms", type=float, default=2000.0)
    p.add_argument("--tpot-slo-ms", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--profile-endpoints",
        default="",
        help="Optional comma-separated vLLM server endpoints to trigger /start_profile and /stop_profile on",
    )
    p.add_argument(
        "--profile-start-delay-s",
        type=float,
        default=4.0,
        help="Seconds after warmup completion before calling /start_profile",
    )
    p.add_argument(
        "--profile-duration-s",
        type=float,
        default=4.0,
        help="Duration in seconds between /start_profile and /stop_profile",
    )
    p.add_argument("--output-json", default="/tmp/vllm_bench_result.json")
    p.add_argument("--compare-files", nargs="*", default=[])
    args = p.parse_args()

    if args.mode == "self_test":
        asyncio.run(run_self_test_mock())
        return

    if args.mode == "compare":
        all_summaries: List[Dict[str, Any]] = []
        for path in args.compare_files:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            all_summaries.extend(data.get("summaries", data if isinstance(data, list) else []))
        print(format_serving_comparison(all_summaries), flush=True)
        return

    metrics_eps = [x.strip() for x in args.metrics_endpoints.split(",") if x.strip()]
    if not metrics_eps:
        metrics_eps = [args.endpoint]
    prefill_eps = [x.strip() for x in args.prefill_metrics_endpoints.split(",") if x.strip()]
    decode_eps = [x.strip() for x in args.decode_metrics_endpoints.split(",") if x.strip()]
    profile_eps = [x.strip() for x in args.profile_endpoints.split(",") if x.strip()]
    profile_triggered = False
    xprof_records: List[Dict[str, Any]] = []
    coherence_result: Optional[Dict[str, Any]] = None

    if args.check_coherence:
        coherence_result = run_coherence_check(
            endpoint=args.endpoint,
            model=args.model,
            long_prefix_tokens=args.coherence_prefix_tokens,
        )
        if not coherence_result["passed"]:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "label": args.label,
                        "model": args.model,
                        "endpoint": args.endpoint,
                        "coherence": coherence_result,
                        "summaries": [],
                    },
                    f,
                    indent=2,
                )
            raise RuntimeError(f"Coherence probe failed: {coherence_result}")

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    summaries: List[Dict[str, Any]] = []
    warmup_summary: Optional[Dict[str, Any]] = None

    for scen in scenarios:
        if scen == "disagg_slo_sweep":
            sweep_spec = args.qps_sweep.strip() or "1,2,4"
            qps_values = [float(x) for x in sweep_spec.split(",") if x.strip()]
            for qps in qps_values:
                scen_name = f"disagg_qps_{qps:g}"
                reqs = gen_disagg_workload(
                    input_tokens=args.prefix_tokens,
                    output_tokens=args.output_tokens,
                    num_prompts=args.num_prompts,
                    request_rate=qps,
                    seed=args.seed,
                )
                m0 = scrape_prometheus_metrics(metrics_eps)
                p0 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
                d0 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
                prof_meta: Dict[str, Any] = {}
                use_prof = profile_eps if (profile_eps and not profile_triggered) else ()
                if use_prof:
                    profile_triggered = True
                res, dt = asyncio.run(
                    run_scenario(
                        endpoint=args.endpoint,
                        model=args.model,
                        requests=reqs,
                        max_concurrency=args.max_concurrency,
                        ttft_slo_ms=args.ttft_slo_ms,
                        tpot_slo_ms=args.tpot_slo_ms,
                        profile_endpoints=use_prof,
                        profile_start_delay_s=args.profile_start_delay_s,
                        profile_duration_s=args.profile_duration_s,
                        profile_meta_out=prof_meta if use_prof else None,
                    )
                )
                m1 = scrape_prometheus_metrics(metrics_eps)
                p1 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
                d1 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
                s_item = summarize_scenario(
                    label=args.label,
                    scenario=scen_name,
                    results=res,
                    elapsed_s=dt,
                    prom_delta=diff_prometheus_metrics(m0, m1),
                    ttft_slo_ms=args.ttft_slo_ms,
                    tpot_slo_ms=args.tpot_slo_ms,
                    prefill_prom_delta=diff_prometheus_metrics(p0, p1) if (p0 is not None and p1 is not None) else None,
                    decode_prom_delta=diff_prometheus_metrics(d0, d1) if (d0 is not None and d1 is not None) else None,
                    offered_qps=qps,
                )
                if use_prof:
                    prof_meta["scenario"] = scen_name
                    s_item["xprof"] = prof_meta
                    xprof_records.append(prof_meta)
                summaries.append(s_item)
            continue

        if scen == "shared_prefix_offload" and args.qps_sweep.strip():
            qps_values = [float(x) for x in args.qps_sweep.split(",") if x.strip()]
            if args.prompts_per_qps > 0:
                main_per_qps = args.prompts_per_qps
            else:
                main_per_qps = (
                    args.num_prompts - args.num_prefixes
                    if args.num_prompts > args.num_prefixes
                    else args.num_prompts
                )
            warmup_qps_eff = float(args.qps if args.qps > 0 else qps_values[0])
            warm_reqs, sweep_runs = gen_shared_prefix_offload_sweep(
                num_prefixes=args.num_prefixes,
                prefix_tokens=args.prefix_tokens,
                suffix_tokens=args.suffix_tokens,
                output_tokens=args.output_tokens,
                main_prompts_per_qps=max(1, main_per_qps),
                qps_values=qps_values,
                warmup_qps=warmup_qps_eff,
                seed=args.seed,
                prefix_order=args.prefix_order,
            )
            print(
                f"[serve_bench] QPS sweep plan ({args.label}/{scen}): "
                f"warmup={len(warm_reqs)} prefixes @ {warmup_qps_eff:g} QPS, "
                f"main={max(1, main_per_qps)} prompts/point across QPS={qps_values}",
                flush=True,
            )
            wm0 = scrape_prometheus_metrics(metrics_eps)
            wp0 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
            wd0 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
            w_res, w_dt = asyncio.run(
                run_scenario(
                    endpoint=args.endpoint,
                    model=args.model,
                    requests=warm_reqs,
                    max_concurrency=args.max_concurrency,
                    ttft_slo_ms=args.ttft_slo_ms,
                    tpot_slo_ms=args.tpot_slo_ms,
                )
            )
            wm1 = scrape_prometheus_metrics(metrics_eps)
            wp1 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
            wd1 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
            warmup_summary = summarize_scenario(
                label=args.label,
                scenario=f"{scen}_warmup",
                results=w_res,
                elapsed_s=w_dt,
                prom_delta=diff_prometheus_metrics(wm0, wm1),
                ttft_slo_ms=args.ttft_slo_ms,
                tpot_slo_ms=args.tpot_slo_ms,
                prefill_prom_delta=diff_prometheus_metrics(wp0, wp1) if (wp0 is not None and wp1 is not None) else None,
                decode_prom_delta=diff_prometheus_metrics(wd0, wd1) if (wd0 is not None and wd1 is not None) else None,
                offered_qps=warmup_qps_eff,
            )
            for qps, q_reqs in sweep_runs:
                scen_name = f"{scen}_qps_{qps:g}"
                print(
                    f"[serve_bench] running {args.label} / {scen_name} ({len(q_reqs)} prompts @ {qps:g} QPS)...",
                    flush=True,
                )
                m0 = scrape_prometheus_metrics(metrics_eps)
                p0 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
                d0 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
                prof_meta = {}
                use_prof = profile_eps if (profile_eps and not profile_triggered) else ()
                if use_prof:
                    profile_triggered = True
                res, dt = asyncio.run(
                    run_scenario(
                        endpoint=args.endpoint,
                        model=args.model,
                        requests=q_reqs,
                        max_concurrency=args.max_concurrency,
                        ttft_slo_ms=args.ttft_slo_ms,
                        tpot_slo_ms=args.tpot_slo_ms,
                        profile_endpoints=use_prof,
                        profile_start_delay_s=args.profile_start_delay_s,
                        profile_duration_s=args.profile_duration_s,
                        profile_meta_out=prof_meta if use_prof else None,
                    )
                )
                m1 = scrape_prometheus_metrics(metrics_eps)
                p1 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
                d1 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
                s_item = summarize_scenario(
                    label=args.label,
                    scenario=scen_name,
                    results=res,
                    elapsed_s=dt,
                    prom_delta=diff_prometheus_metrics(m0, m1),
                    ttft_slo_ms=args.ttft_slo_ms,
                    tpot_slo_ms=args.tpot_slo_ms,
                    prefill_prom_delta=diff_prometheus_metrics(p0, p1) if (p0 is not None and p1 is not None) else None,
                    decode_prom_delta=diff_prometheus_metrics(d0, d1) if (d0 is not None and d1 is not None) else None,
                    offered_qps=qps,
                )
                if use_prof:
                    prof_meta["scenario"] = scen_name
                    s_item["xprof"] = prof_meta
                    xprof_records.append(prof_meta)
                summaries.append(s_item)
            continue

        if scen == "shared_prefix_offload":
            reqs = gen_shared_prefix_offload(
                num_prefixes=args.num_prefixes,
                prefix_tokens=args.prefix_tokens,
                suffix_tokens=args.suffix_tokens,
                output_tokens=args.output_tokens,
                num_prompts=args.num_prompts,
                request_rate=args.qps,
                seed=args.seed,
                prefix_order=args.prefix_order,
            )
        elif scen == "multiturn_chat":
            reqs = gen_multiturn_chat(
                num_sessions=max(4, args.num_prompts // 4),
                turns_per_session=4,
                system_tokens=max(1024, args.prefix_tokens // 2),
                turn_tokens=512,
                output_tokens=args.output_tokens,
                request_rate=args.qps,
                seed=args.seed,
            )
        elif scen in ("fast25_conversation", "fast25_toolagent"):
            fname = "conversation_trace.jsonl" if scen == "fast25_conversation" else "toolagent_trace.jsonl"
            reqs = gen_fast25_replay(
                os.path.join(args.trace_dir, fname),
                max_prompts=args.num_prompts,
                max_blocks=max(4, args.prefix_tokens // 512),
                max_output_tokens=args.output_tokens,
                request_rate=args.qps,
                seed=args.seed,
            )
        else:
            raise ValueError(f"Unknown serving scenario: {scen!r}")

        print(f"[serve_bench] running {args.label} / {scen} ({len(reqs)} prompts)...", flush=True)
        m0 = scrape_prometheus_metrics(metrics_eps)
        p0 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
        d0 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
        prof_meta = {}
        use_prof = profile_eps if (profile_eps and not profile_triggered) else ()
        if use_prof:
            profile_triggered = True
        res, dt = asyncio.run(
            run_scenario(
                endpoint=args.endpoint,
                model=args.model,
                requests=reqs,
                max_concurrency=args.max_concurrency,
                ttft_slo_ms=args.ttft_slo_ms,
                tpot_slo_ms=args.tpot_slo_ms,
                profile_endpoints=use_prof,
                profile_start_delay_s=args.profile_start_delay_s,
                profile_duration_s=args.profile_duration_s,
                profile_meta_out=prof_meta if use_prof else None,
            )
        )
        m1 = scrape_prometheus_metrics(metrics_eps)
        p1 = scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
        d1 = scrape_prometheus_metrics(decode_eps) if decode_eps else None
        s_item = summarize_scenario(
            label=args.label,
            scenario=scen,
            results=res,
            elapsed_s=dt,
            prom_delta=diff_prometheus_metrics(m0, m1),
            ttft_slo_ms=args.ttft_slo_ms,
            tpot_slo_ms=args.tpot_slo_ms,
            prefill_prom_delta=diff_prometheus_metrics(p0, p1) if (p0 is not None and p1 is not None) else None,
            decode_prom_delta=diff_prometheus_metrics(d0, d1) if (d0 is not None and d1 is not None) else None,
            offered_qps=args.qps,
        )
        if use_prof:
            prof_meta["scenario"] = scen
            s_item["xprof"] = prof_meta
            xprof_records.append(prof_meta)
        summaries.append(s_item)

    table = format_serving_comparison(summaries)
    print(table, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    out_doc: Dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "endpoint": args.endpoint,
        "summaries": summaries,
    }
    if warmup_summary is not None:
        out_doc["warmup"] = warmup_summary
    if coherence_result is not None:
        out_doc["coherence"] = coherence_result
    if xprof_records:
        out_doc["xprof"] = xprof_records
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)
    print(f"[serve_bench] saved {args.output_json}", flush=True)

    if xprof_records:
        for rec in xprof_records:
            start_ok = rec.get("started") and all(st == 200 for st in rec.get("start_statuses", {}).values())
            stop_ok = rec.get("stopped") and all(st == 200 for st in rec.get("stop_statuses", {}).values())
            if not (start_ok and stop_ok):
                raise RuntimeError(f"XProf capture failed: {rec}")


if __name__ == "__main__":
    main()
