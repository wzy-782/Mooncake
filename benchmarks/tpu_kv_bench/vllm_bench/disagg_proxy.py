#!/usr/bin/env python3
"""Benchmark-local disaggregated P/D proxy wrapping upstream toy_proxy_server.py.

Adds configurable Prefill routing (`--prefill-routing round_robin|prefix_hash`)
and a `/health` alias (for clients like `benchmark_agentic.py`) without
modifying `/home/wangziyi_google_com/vllm-torchtpu/examples/disagg/toy_proxy_server.py`.
"""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import itertools
import os
import sys
import time
from typing import Any, Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_CURRENT_REQ_DATA: contextvars.ContextVar[Optional[dict[str, Any]]] = (
    contextvars.ContextVar("disagg_proxy_current_req_data", default=None)
)


def extract_prefix_key(
    req_data: Optional[dict[str, Any]],
    *,
    max_chars: int = 8192,
    max_tokens: int = 1024,
) -> bytes:
    """Extract a deterministic prefix key from OpenAI completions or chat payloads.

    Uses up to `max_chars` (default 8192 chars, ~1.6K tokens = 3-4 FAST'25
    512-token blocks) so prompts sharing a 512-token global system header still
    spread across Prefill instances by their conversation/session prefix while
    staying strictly inside long shared prefixes (>=2K tokens).
    """
    if not isinstance(req_data, dict):
        return b""

    prompt = req_data.get("prompt")
    if isinstance(prompt, str) and prompt:
        return prompt[:max_chars].encode("utf-8", errors="ignore")
    if isinstance(prompt, list) and prompt:
        first = prompt[0]
        if isinstance(first, int):
            return ",".join(str(int(t)) for t in prompt[:max_tokens]).encode("ascii")
        if isinstance(first, str):
            return first[:max_chars].encode("utf-8", errors="ignore")
        if isinstance(first, list) and first and isinstance(first[0], int):
            return ",".join(str(int(t)) for t in first[:max_tokens]).encode("ascii")

    messages = req_data.get("messages")
    if isinstance(messages, list) and messages:
        chunks: list[str] = []
        total = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            content = msg.get("content")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                content_s = "".join(text_parts)
            else:
                content_s = str(content or "")
            piece = f"{role}:{content_s}\n"
            remaining = max_chars - total
            if remaining <= 0:
                break
            chunks.append(piece[:remaining])
            total += min(len(piece), remaining)
        if chunks:
            return "".join(chunks).encode("utf-8", errors="ignore")

    return b""


class PrefillRouter:
    """Routes Prefill requests via round_robin or deterministic prefix_hash."""

    def __init__(
        self,
        num_prefills: int,
        policy: str = "round_robin",
        prefix_hash_chars: int = 8192,
        log_interval_s: float = 30.0,
    ) -> None:
        if num_prefills < 1:
            raise ValueError(f"num_prefills must be >= 1, got {num_prefills}")
        if policy not in ("round_robin", "prefix_hash"):
            raise ValueError(f"Unsupported prefill routing policy: {policy!r}")
        self.num_prefills = num_prefills
        self.policy = policy
        self.prefix_hash_chars = max(64, int(prefix_hash_chars))
        self.dispatched = [0] * num_prefills
        self._cycle = itertools.cycle(range(num_prefills))
        self._log_interval_s = log_interval_s
        self._next_log = time.monotonic() + log_interval_s

    def select(self, req_data: Optional[dict[str, Any]] = None) -> int:
        if self.policy == "prefix_hash" and self.num_prefills > 1:
            key = extract_prefix_key(req_data, max_chars=self.prefix_hash_chars)
            if key:
                digest = hashlib.blake2b(key, digest_size=8).digest()
                idx = int.from_bytes(digest, "big") % self.num_prefills
            else:
                idx = next(self._cycle)
        else:
            idx = next(self._cycle)
        self.dispatched[idx] += 1
        self._maybe_log()
        return idx

    def _maybe_log(self) -> None:
        if self._log_interval_s <= 0:
            return
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self._log_interval_s
            print(
                f"PERF PROXY prefill_routing policy={self.policy} "
                f"dispatched={self.dispatched}",
                flush=True,
            )


def _run_self_test() -> None:
    # 1. Round-robin alternates evenly across 4 Prefill pods.
    rr = PrefillRouter(4, policy="round_robin", log_interval_s=0)
    seq = [rr.select({"prompt": f"hello {i}"}) for i in range(8)]
    assert seq == [0, 1, 2, 3, 0, 1, 2, 3], seq
    assert rr.dispatched == [2, 2, 2, 2], rr.dispatched

    # 2. prefix_hash pins identical prefixes (even with different suffixes) to
    #    the same Prefill pod, while spreading distinct prefixes after block 0.
    ph = PrefillRouter(
        4, policy="prefix_hash", prefix_hash_chars=8192, log_interval_s=0
    )
    shared_sys = "sys " * 600  # ~2400 chars (~1 FAST'25 512-tok block)
    long_p1 = shared_sys + ("alpha " * 2000)
    long_p2 = shared_sys + ("beta " * 2000)
    assert ph.select({"prompt": long_p1 + " suffix_a"}) == ph.select(
        {"prompt": long_p1 + " suffix_b"}
    )
    # Multi-turn chat / agentic messages sharing system + initial user prompt
    # pin to the same Prefill pod across turns.
    chat_t1 = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": long_p2},
        ]
    }
    chat_t2 = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": long_p2},
            {"role": "assistant", "content": "working on it"},
            {"role": "user", "content": "tool result"},
        ]
    }
    assert ph.select(chat_t1) == ph.select(chat_t2)

    # Spread check across 64 distinct prompts sharing a 2400-char system prefix.
    ph_spread = PrefillRouter(
        4, policy="prefix_hash", prefix_hash_chars=8192, log_interval_s=0
    )
    for i in range(64):
        ph_spread.select({"prompt": f"{shared_sys}session_{i:04d} " + ("x " * 1000)})
    assert all(c > 0 for c in ph_spread.dispatched), ph_spread.dispatched

    # Token-ID prompt support.
    tok_idx_a = ph.select({"prompt": list(range(1500)) + [9991]})
    tok_idx_b = ph.select({"prompt": list(range(1500)) + [9992]})
    assert tok_idx_a == tok_idx_b

    print(
        f"[disagg_proxy] self-test PASSED (prefix_hash spread={ph_spread.dispatched})",
        flush=True,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Disaggregated P/D proxy with configurable prefill routing."
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument(
        "--prefiller-hosts",
        "--prefiller-host",
        type=str,
        nargs="+",
        default=["localhost"],
    )
    parser.add_argument(
        "--prefiller-ports", "--prefiller-port", type=int, nargs="+", default=[8400]
    )
    parser.add_argument(
        "--decoder-hosts", "--decoder-host", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", "--decoder-port", type=int, nargs="+", default=[9400]
    )
    parser.add_argument(
        "--prefill-routing",
        choices=["round_robin", "prefix_hash"],
        default=os.getenv("PROXY_PREFILL_ROUTING", "round_robin"),
        help="How incoming requests choose a prefill instance (default: round_robin).",
    )
    parser.add_argument(
        "--prefix-hash-chars",
        type=int,
        default=int(os.getenv("PROXY_PREFIX_HASH_CHARS", "8192")),
        help="Prefix character window used by prefix_hash routing (default: 8192).",
    )
    parser.add_argument(
        "--decode-routing",
        choices=["round_robin", "least_loaded"],
        default=os.getenv("PROXY_DECODE_ROUTING", "round_robin"),
        help="How a request picks its decode instance once prefill returns.",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        return args
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller hosts must match number of prefiller ports"
        )
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


def _configure_upstream_proxy(args: argparse.Namespace):
    import toy_proxy_server  # noqa: PLC0415

    toy_proxy_server.global_args = args
    prefill_router = PrefillRouter(
        num_prefills=len(args.prefiller_instances),
        policy=args.prefill_routing,
        prefix_hash_chars=args.prefix_hash_chars,
        log_interval_s=toy_proxy_server._proxy_latency_interval(),
    )

    orig_get_next_client = toy_proxy_server.get_next_client

    def _routed_get_next_client(app, service_type: str):
        if service_type == "prefill":
            idx = prefill_router.select(_CURRENT_REQ_DATA.get())
            return app.state.prefill_clients[idx]
        return orig_get_next_client(app, service_type)

    orig_handle_completions = toy_proxy_server._handle_completions

    async def _wrapped_handle_completions(api: str, request):
        req_data: Optional[dict[str, Any]] = None
        if prefill_router.policy == "prefix_hash":
            try:
                parsed = await request.json()
                if isinstance(parsed, dict):
                    req_data = parsed
            except Exception:
                req_data = None
        token = _CURRENT_REQ_DATA.set(req_data)
        try:
            return await orig_handle_completions(api, request)
        finally:
            _CURRENT_REQ_DATA.reset(token)

    toy_proxy_server.get_next_client = _routed_get_next_client
    toy_proxy_server._handle_completions = _wrapped_handle_completions

    def _health_payload():
        decode_router = toy_proxy_server.app.state.decode_router
        return {
            "status": "ok",
            "prefill_instances": len(toy_proxy_server.app.state.prefill_clients),
            "decode_instances": len(toy_proxy_server.app.state.decode_clients),
            "prefill_routing": prefill_router.policy,
            "prefill_dispatched": prefill_router.dispatched,
            "decode_routing": decode_router.policy,
            "decode_inflight": decode_router.inflight,
            "decode_dispatched": decode_router.dispatched,
        }

    # Replace /healthcheck cleanly via public FastAPI route registration and
    # expose /health for OpenAI clients (e.g., benchmark_agentic.py).
    toy_proxy_server.app.router.routes[:] = [
        r
        for r in toy_proxy_server.app.router.routes
        if getattr(r, "path", None) not in ("/healthcheck", "/health")
    ]

    @toy_proxy_server.app.get("/healthcheck")
    async def healthcheck():
        return _health_payload()

    @toy_proxy_server.app.get("/health")
    async def health():
        return _health_payload()

    print(
        f"[disagg_proxy] configured prefill_routing={args.prefill_routing} "
        f"(prefix_hash_chars={args.prefix_hash_chars}), "
        f"decode_routing={args.decode_routing}",
        flush=True,
    )
    return toy_proxy_server


def main() -> None:
    args = parse_args()
    if args.self_test:
        _run_self_test()
        return

    import uvicorn  # noqa: PLC0415

    proxy_mod = _configure_upstream_proxy(args)
    uvicorn.run(
        proxy_mod.app,
        host=args.host,
        port=args.port,
        timeout_keep_alive=proxy_mod._env_int("PROXY_TIMEOUT_KEEP_ALIVE_S", 60),
    )


if __name__ == "__main__":
    main()
