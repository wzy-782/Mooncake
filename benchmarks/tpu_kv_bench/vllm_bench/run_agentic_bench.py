#!/usr/bin/env python3
"""Track C wrapper running vllm-torchtpu's benchmark_agentic.py with Prometheus audit.

Scrapes Prefill & Decode `/metrics` before and after `benchmark_agentic.py`,
runs optional coherence probes, parses the saved trajectory JSONL into a
summary JSON matching `serve_bench.py` conventions (so `extract_transfer_stats.py`
works uniformly across Tracks A-D), and exits non-zero if the agentic run fails.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import serve_bench  # noqa: E402


def _dist(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "mean": round(statistics.fmean(vals), 2),
        "p50": round(serve_bench._pct(vals, 50.0), 2),
        "p95": round(serve_bench._pct(vals, 95.0), 2),
        "p99": round(serve_bench._pct(vals, 99.0), 2),
    }


def summarize_agentic_trajectory(
    *,
    trajectory_path: str,
    label: str,
    elapsed_fallback_s: float,
    prom_delta: Dict[str, float],
    ttft_slo_ms: float = 2000.0,
    tpot_slo_ms: float = 50.0,
    prefill_prom_delta: Optional[Dict[str, float]] = None,
    decode_prom_delta: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Parse `benchmark_agentic.py --save-trajectory-file` JSONL into a summary dict."""
    meta: Dict[str, Any] = {}
    trajectories: List[Dict[str, Any]] = []
    turns: List[Dict[str, Any]] = []
    if os.path.isfile(trajectory_path):
        with open(trajectory_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rtype = rec.get("type")
                if rtype == "benchmark_meta":
                    meta = rec
                elif rtype == "trajectory":
                    trajectories.append(rec)
                elif rtype == "turn":
                    turns.append(rec)

    ok_turns = [t for t in turns if t.get("success")]
    failed_turns = len(turns) - len(ok_turns)
    elapsed_s = float(meta.get("total_duration_sec") or elapsed_fallback_s)

    ttfts = [float(t.get("ttft_ms", 0.0)) for t in ok_turns]
    tpots = [float(t.get("tpot_ms", 0.0)) for t in ok_turns]
    e2els = [float(t.get("total_time_ms", 0.0)) for t in ok_turns]
    turn1_ttfts = [float(t.get("ttft_ms", 0.0)) for t in ok_turns if t.get("turn") == 1]
    multiturn_ttfts = [
        float(t.get("ttft_ms", 0.0)) for t in ok_turns if (t.get("turn") or 0) > 1
    ]

    slo_ok = sum(
        1
        for t in ok_turns
        if float(t.get("ttft_ms", 0.0)) <= ttft_slo_ms
        and float(t.get("tpot_ms", 0.0)) <= tpot_slo_ms
    )
    multi_slo_goodput: Dict[str, Dict[str, Any]] = {}
    for ttft_thr in (500, 1000, 2000):
        met = sum(
            1
            for t in ok_turns
            if float(t.get("ttft_ms", 0.0)) <= ttft_thr
            and float(t.get("tpot_ms", 0.0)) <= tpot_slo_ms
        )
        multi_slo_goodput[f"ttft_{ttft_thr}ms"] = {
            "ttft_slo_ms": float(ttft_thr),
            "tpot_slo_ms": float(tpot_slo_ms),
            "requests_met": met,
            "goodput_ratio": round(met / len(turns), 4) if turns else 0.0,
            "goodput_rps": round(met / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        }

    total_in = sum(int(t.get("input_history_tokens", 0) or 0) for t in ok_turns)
    total_out = sum(int(t.get("output_tokens", 0) or 0) for t in ok_turns)
    traj_completed = sum(1 for tr in trajectories if tr.get("status") == "COMPLETED")

    per_request_latencies = [
        {
            "traj_id": t.get("traj_id"),
            "turn": t.get("turn"),
            "ok": bool(t.get("success")),
            "ttft_ms": float(t.get("ttft_ms", 0.0) or 0.0),
            "tpot_ms": float(t.get("tpot_ms", 0.0) or 0.0),
            "e2el_ms": float(t.get("total_time_ms", 0.0) or 0.0),
            "prompt_tokens": int(t.get("input_history_tokens", 0) or 0),
            "output_tokens": int(t.get("output_tokens", 0) or 0),
        }
        for t in turns
    ]

    summary: Dict[str, Any] = {
        "label": label,
        "scenario": "agentic_multiturn",
        "requests_total": len(turns),
        "requests_ok": len(ok_turns),
        "requests_failed": failed_turns,
        "trajectories_total": len(trajectories),
        "trajectories_completed": traj_completed,
        "trajectories_failed": len(trajectories) - traj_completed,
        "agentic_meta": meta,
        "elapsed_s": round(elapsed_s, 3),
        "throughput_rps": round(len(ok_turns) / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "input_tok_per_s": round(total_in / elapsed_s, 1) if elapsed_s > 0 else 0.0,
        "output_tok_per_s": round(total_out / elapsed_s, 1) if elapsed_s > 0 else 0.0,
        "slo": {
            "ttft_slo_ms": ttft_slo_ms,
            "tpot_slo_ms": tpot_slo_ms,
            "goodput_ratio": round(slo_ok / len(turns), 4) if turns else 0.0,
            "goodput_rps": round(slo_ok / elapsed_s, 3) if elapsed_s > 0 else 0.0,
            "multi_slo_goodput": multi_slo_goodput,
        },
        "ttft_ms": _dist(ttfts),
        "turn1_ttft_ms": _dist(turn1_ttfts),
        "multiturn_ttft_ms": _dist(multiturn_ttfts),
        "tpot_ms": _dist(tpots),
        "itl_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0},
        "e2el_ms": _dist(e2els),
        "per_request_latencies": per_request_latencies,
        "server_metrics": serve_bench._summarize_server_metrics(prom_delta),
    }
    if prefill_prom_delta is not None:
        summary["prefill_metrics"] = serve_bench._summarize_server_metrics(
            prefill_prom_delta
        )
    if decode_prom_delta is not None:
        summary["decode_metrics"] = serve_bench._summarize_server_metrics(
            decode_prom_delta
        )
    return summary


def _should_fail_agentic_run(returncode: int, summary: Dict[str, Any]) -> Optional[str]:
    """Return a failure reason if the agentic run exited non-zero or recorded 0 ok turns."""
    if returncode != 0:
        return f"benchmark_agentic.py exited with code {returncode}"
    total = int(summary.get("requests_total", 0) or 0)
    ok = int(summary.get("requests_ok", 0) or 0)
    if total == 0:
        return "agentic trajectory recorded 0 turns (empty or missing trajectory file)"
    if ok == 0:
        return f"0/{total} agentic turns succeeded ({summary.get('requests_failed', total)} failed)"
    return None


def _run_self_test() -> None:
    sample_rows = [
        {
            "type": "benchmark_meta",
            "num_batches": 1,
            "time_between_batches": 0.0,
            "concurrency": 2,
            "total_groups": 2,
            "total_trajectories": 2,
            "total_turns": 4,
            "total_duration_sec": 10.0,
            "batch_launch_times": [0.0],
        },
        {
            "type": "trajectory",
            "traj_id": "b0_g1_s0",
            "batch_idx": 0,
            "group_idx": 1,
            "stream_idx": 0,
            "num_turns": 2,
            "duration_s": 5.0,
            "status": "COMPLETED",
        },
        {
            "type": "trajectory",
            "traj_id": "b0_g2_s0",
            "batch_idx": 0,
            "group_idx": 2,
            "stream_idx": 0,
            "num_turns": 2,
            "duration_s": 5.0,
            "status": "COMPLETED",
        },
        {
            "type": "turn",
            "traj_id": "b0_g1_s0",
            "turn": 1,
            "ttft_ms": 420.0,
            "tpot_ms": 12.0,
            "total_time_ms": 1900.0,
            "output_tokens": 128,
            "input_history_tokens": 4096,
            "success": True,
        },
        {
            "type": "turn",
            "traj_id": "b0_g1_s0",
            "turn": 2,
            "ttft_ms": 180.0,
            "tpot_ms": 11.5,
            "total_time_ms": 1650.0,
            "output_tokens": 128,
            "input_history_tokens": 4352,
            "success": True,
        },
        {
            "type": "turn",
            "traj_id": "b0_g2_s0",
            "turn": 1,
            "ttft_ms": 850.0,
            "tpot_ms": 12.5,
            "total_time_ms": 2450.0,
            "output_tokens": 128,
            "input_history_tokens": 4096,
            "success": True,
        },
        {
            "type": "turn",
            "traj_id": "b0_g2_s0",
            "turn": 2,
            "ttft_ms": 210.0,
            "tpot_ms": 11.8,
            "total_time_ms": 1720.0,
            "output_tokens": 128,
            "input_history_tokens": 4352,
            "success": True,
        },
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        for row in sample_rows:
            tf.write(json.dumps(row) + "\n")
        path = tf.name
    try:
        prom = serve_bench.diff_prometheus_metrics(
            {
                "vllm:external_prefix_cache_queries_total": 0.0,
                "vllm:external_prefix_cache_hits_total": 0.0,
            },
            {
                "vllm:external_prefix_cache_queries_total": 1000.0,
                "vllm:external_prefix_cache_hits_total": 750.0,
            },
        )
        s = summarize_agentic_trajectory(
            trajectory_path=path,
            label="mock_agentic",
            elapsed_fallback_s=10.0,
            prom_delta=prom,
            prefill_prom_delta=prom,
            decode_prom_delta=prom,
        )
        assert s["requests_ok"] == 4 and s["requests_failed"] == 0, s
        assert s["trajectories_completed"] == 2, s
        assert s["slo"]["multi_slo_goodput"]["ttft_500ms"]["requests_met"] == 3, s
        assert s["slo"]["multi_slo_goodput"]["ttft_1000ms"]["requests_met"] == 4, s
        assert len(s["per_request_latencies"]) == 4, s
        assert s["prefill_metrics"]["external_prefix_hit_rate"] == 0.75, s
        assert _should_fail_agentic_run(0, s) is None
        assert _should_fail_agentic_run(2, s) is not None
        assert (
            _should_fail_agentic_run(0, {"requests_total": 0, "requests_ok": 0})
            is not None
        )
        assert (
            _should_fail_agentic_run(
                0, {"requests_total": 4, "requests_ok": 0, "requests_failed": 4}
            )
            is not None
        )
        print("[run_agentic_bench] self-test PASSED", flush=True)
    finally:
        os.unlink(path)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run benchmark_agentic.py with Prometheus metrics & JSON summary"
    )
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B-FP8")
    p.add_argument("--model-path-or-id", default="")
    p.add_argument("--label", default="mooncake_agentic")
    p.add_argument("--metrics-endpoints", default="")
    p.add_argument("--prefill-metrics-endpoints", default="")
    p.add_argument("--decode-metrics-endpoints", default="")
    p.add_argument("--check-coherence", action="store_true")
    p.add_argument("--coherence-prefix-tokens", type=int, default=4096)
    p.add_argument("--ttft-slo-ms", type=float, default=2000.0)
    p.add_argument("--tpot-slo-ms", type=float, default=50.0)
    p.add_argument(
        "--agentic-script", default=os.path.join(_THIS_DIR, "benchmark_agentic.py")
    )
    p.add_argument("--trajectory-file", default="/tmp/agentic_trajectories.jsonl")
    p.add_argument("--output-json", default="/tmp/vllm_agentic_result.json")
    args, extra_agentic_args = p.parse_known_args()

    if args.self_test:
        _run_self_test()
        return

    if not os.path.isfile(args.agentic_script):
        raise FileNotFoundError(
            f"benchmark_agentic.py not found at {args.agentic_script}"
        )

    url = args.endpoint if "://" in args.endpoint else f"http://{args.endpoint}"
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = int(u.port or 8000)

    metrics_eps = [
        x.strip() for x in args.metrics_endpoints.split(",") if x.strip()
    ] or [args.endpoint]
    prefill_eps = [
        x.strip() for x in args.prefill_metrics_endpoints.split(",") if x.strip()
    ]
    decode_eps = [
        x.strip() for x in args.decode_metrics_endpoints.split(",") if x.strip()
    ]

    coherence_result: Optional[Dict[str, Any]] = None
    if args.check_coherence:
        coherence_result = serve_bench.run_coherence_check(
            endpoint=args.endpoint,
            model=args.model,
            long_prefix_tokens=args.coherence_prefix_tokens,
        )
        if not coherence_result["passed"]:
            os.makedirs(
                os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
            )
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "label": args.label,
                        "model": args.model,
                        "endpoint": args.endpoint,
                        "driver": "agentic",
                        "coherence": coherence_result,
                        "summaries": [],
                    },
                    f,
                    indent=2,
                )
            raise RuntimeError(f"Coherence probe failed: {coherence_result}")

    os.makedirs(os.path.dirname(os.path.abspath(args.trajectory_file)), exist_ok=True)
    m0 = serve_bench.scrape_prometheus_metrics(metrics_eps)
    p0 = serve_bench.scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
    d0 = serve_bench.scrape_prometheus_metrics(decode_eps) if decode_eps else None

    cmd = [
        sys.executable,
        "-u",
        args.agentic_script,
        "--host",
        host,
        "--port",
        str(port),
        "--model",
        args.model,
        "--model-path-or-id",
        args.model_path_or_id or args.model,
        "--save-trajectory-file",
        args.trajectory_file,
        *extra_agentic_args,
    ]
    print(f"[run_agentic_bench] launching: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    elapsed_s = time.perf_counter() - t0

    m1 = serve_bench.scrape_prometheus_metrics(metrics_eps)
    p1 = serve_bench.scrape_prometheus_metrics(prefill_eps) if prefill_eps else None
    d1 = serve_bench.scrape_prometheus_metrics(decode_eps) if decode_eps else None

    summary = summarize_agentic_trajectory(
        trajectory_path=args.trajectory_file,
        label=args.label,
        elapsed_fallback_s=elapsed_s,
        prom_delta=serve_bench.diff_prometheus_metrics(m0, m1),
        ttft_slo_ms=args.ttft_slo_ms,
        tpot_slo_ms=args.tpot_slo_ms,
        prefill_prom_delta=serve_bench.diff_prometheus_metrics(p0, p1)
        if (p0 is not None and p1 is not None)
        else None,
        decode_prom_delta=serve_bench.diff_prometheus_metrics(d0, d1)
        if (d0 is not None and d1 is not None)
        else None,
    )
    print(serve_bench.format_serving_comparison([summary]), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    out_doc: Dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "endpoint": args.endpoint,
        "driver": "agentic",
        "trajectory_file": args.trajectory_file,
        "agentic_returncode": proc.returncode,
        "summaries": [summary],
    }
    if coherence_result is not None:
        out_doc["coherence"] = coherence_result
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)
    print(f"[run_agentic_bench] saved {args.output_json}", flush=True)
    if summary.get("requests_failed", 0) > 0:
        print(
            f"[run_agentic_bench] WARNING: {summary['requests_failed']}/{summary['requests_total']} "
            f"agentic turn(s) failed ({summary['trajectories_failed']}/{summary['trajectories_total']} trajectories failed)",
            file=sys.stderr,
            flush=True,
        )
    fail_reason = _should_fail_agentic_run(proc.returncode, summary)
    if fail_reason is not None:
        print(f"[run_agentic_bench] ERROR: {fail_reason}", file=sys.stderr, flush=True)
        raise SystemExit(proc.returncode if proc.returncode != 0 else 1)


if __name__ == "__main__":
    main()
