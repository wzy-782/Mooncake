#!/usr/bin/env python3
"""Harmonized per-pod (TP-parallel) transfer-stats extractor for TorchTPU xPyD benchmarks.

Implements the verified formulas from the Gate 2 transfer audit (#81), reporting
all bandwidths in harmonized decimal GB/s (`bytes / 1e9 / pod_wall_s`) alongside
binary GiB/s columns across Mooncake, Raiden local, and Raiden global runs:

  - Mooncake offload load/store: `vllm:kv_offload_*_time_total` sums across all
    TP ranks (`size_count == TP * jobs`), so pod wall time = `time_total / TP`.
  - Raiden offload recall: `tpu_raiden_kv_recall_duration_ms` is recorded once
    per pod-level recall batch (`h2d_dma_count == TP * recall_count`), so pod
    wall time = `recall_duration_ms_sum / 1000`.
  - Prefill sync lookup avg (ms): `vllm:kv_offload_lookup_sync_delay_seconds_sum
    / count * 1000` (uniform across all arms).
  - Mooncake Decode P-to-D P2P: parsed from the final per-(pod, rank)
    `[TPUMooncakeConnector] rank=<r> role=consumer stats:` lines in Decode logs,
    recomputed in decimal GB/s from `pull_mib * 1024^2`. Note: for multi-QPS
    sweep JSONs (`--all-summaries` / `--summary-index -1`), Prometheus offload
    metrics are per-summary while Mooncake Decode log stats are cumulative
    across all sweep points in that job.
  - Raiden Decode P-to-D P2P: `tpu_raiden_transfer_duration_ms` is recorded once
    per TP rank per request (`count == TP * total_reqs`), so pod wall time =
    `(transfer_duration_ms_sum / TP) / 1000`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

_GIB = float(1024**3)
_MIB = float(1024**2)

_MC_CONSUMER_RE = re.compile(
    r"\[TPUMooncakeConnector\]\s+rank=(\d+)\s+role=consumer\s+stats:\s+"
    r"pulls_attempted=(\d+)\s+pulls_ok=(\d+)\s+pulls_fail=(\d+)\s+"
    r".*?pull_mib=([0-9.]+)\s+.*?avg_pull_ms=([0-9.]+)"
    r"(?:.*?\bdp=(\d+))?"
)

CSV_COLUMNS = [
    "scale",
    "arm",
    "scenario",
    "tp_size",
    "offload_load_agg_gbs",
    "offload_load_agg_gibs",
    "offload_load_avg_ms",
    "offload_load_ops",
    "offload_load_mb_per_op",
    "offload_load_total_gb",
    "offload_load_remote_p2p_gb",
    "offload_store_agg_gbs",
    "offload_store_agg_gibs",
    "offload_store_total_gb",
    "prefill_sync_lookup_avg_ms",
    "prefill_sync_lookup_count",
    "decode_p2p_avg_ms",
    "decode_p2p_agg_gbs",
    "decode_p2p_agg_gibs",
    "decode_p2p_wire_mib_per_req",
    "decode_p2p_reqs_sampled",
    "decode_p2p_pulls_fail",
]


def _pick_bench_json(run_dir: str) -> str:
    cands = sorted(
        p
        for p in glob.glob(os.path.join(run_dir, "*.json"))
        if os.path.basename(p).startswith(("vllm_", "bench_result"))
    )
    if not cands:
        cands = sorted(glob.glob(os.path.join(run_dir, "*.json")))
    if not cands:
        # Fallback for nested `cdk job sync-outputs` / `cdk job logs` trees.
        cands = sorted(
            p
            for p in glob.glob(os.path.join(run_dir, "**", "*.json"), recursive=True)
            if os.path.basename(p).startswith(("vllm_", "bench_result"))
        )
    if not cands:
        cands = sorted(glob.glob(os.path.join(run_dir, "**", "*.json"), recursive=True))
    if not cands:
        raise FileNotFoundError(f"No benchmark JSON found in {run_dir}")
    return cands[0]


def _detect_arm(
    arm_hint: str, prefill_offload: Dict[str, Any], decode_offload: Dict[str, Any]
) -> str:
    hint = arm_hint.lower()
    if "mooncake" in hint:
        return "mooncake"
    if "raiden" in hint or "tpu_sync" in hint:
        return hint
    keys = set(prefill_offload) | set(decode_offload)
    if any(k.startswith("tpu_raiden_") for k in keys):
        return (
            "raiden_global"
            if "tpu_raiden_received_bytes_total" in prefill_offload
            else "raiden_local"
        )
    return "mooncake"


def parse_mooncake_decode_logs(
    run_dir: str,
) -> Dict[Tuple[str, int, int], Dict[str, float]]:
    """Return the final cumulative consumer stats dict per (decode_log, dp_rank, tp_rank)."""
    patterns = [
        (os.path.join(run_dir, "peer", "vllm_decode_*.log"), False),
        (os.path.join(run_dir, "vllm_decode_*.log"), False),
        (os.path.join(run_dir, "peer", "vllm_peer_*.log"), False),
        (os.path.join(run_dir, "**", "vllm_decode_*.log"), True),
        (os.path.join(run_dir, "**", "vllm_peer_*.log"), True),
    ]
    log_files: List[str] = []
    seen = set()
    for pat, rec in patterns:
        for p in sorted(glob.glob(pat, recursive=rec)):
            ap = os.path.abspath(p)
            if ap not in seen:
                seen.add(ap)
                log_files.append(p)
        if log_files and not rec:
            # Prefer flat/standard layout when present; use recursive fallback otherwise.
            break

    latest: Dict[Tuple[str, int, int], Dict[str, float]] = {}
    for lf in log_files:
        rel_key = os.path.relpath(lf, run_dir)
        with open(lf, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "role=consumer stats:" not in line:
                    continue
                m = _MC_CONSUMER_RE.search(line)
                if not m:
                    continue
                rank = int(m.group(1))
                dp_rank = int(m.group(7)) if m.group(7) is not None else 0
                latest[(rel_key, dp_rank, rank)] = {
                    "pulls_attempted": float(m.group(2)),
                    "pulls_ok": float(m.group(3)),
                    "pulls_fail": float(m.group(4)),
                    "pull_mib": float(m.group(5)),
                    "avg_pull_ms": float(m.group(6)),
                }
    return latest


def extract_run_transfer_stats(
    run_dir: str,
    *,
    scale: str = "",
    arm: str = "",
    tp_size: int = 8,
    summary_index: int = 0,
) -> Dict[str, Any]:
    """Extract harmonized per-pod (TP-parallel) transfer stats from one run directory."""
    json_path = _pick_bench_json(run_dir)
    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    summaries = doc.get("summaries") or []
    if not summaries:
        raise ValueError(f"No summaries found in {json_path}")
    s = summaries[summary_index]

    p_off = (s.get("prefill_metrics") or {}).get("offload_metrics") or {}
    d_off = (s.get("decode_metrics") or {}).get("offload_metrics") or {}

    if not arm:
        arm = _detect_arm(
            str(doc.get("label") or os.path.basename(run_dir)), p_off, d_off
        )
    if not scale:
        m = re.search(r"(\d+p\d+d)", str(doc.get("label") or run_dir), re.IGNORECASE)
        scale = (
            m.group(1).lower()
            if m
            else os.path.basename(os.path.dirname(os.path.abspath(run_dir)))
        )

    is_mooncake = "mooncake" in arm.lower()

    # Prefill sync lookup latency (identical counter across Mooncake and Raiden).
    lookup_sum = float(p_off.get("vllm:kv_offload_lookup_sync_delay_seconds_sum", 0.0))
    lookup_cnt = float(
        p_off.get("vllm:kv_offload_lookup_sync_delay_seconds_count", 0.0)
    )
    lookup_avg_ms = (lookup_sum / lookup_cnt * 1000.0) if lookup_cnt > 0 else None

    load_agg_gbs: Optional[float] = None
    load_agg_gibs: Optional[float] = None
    load_avg_ms: Optional[float] = None
    load_ops: int = 0
    load_mb_per_op: Optional[float] = None
    load_total_gb: float = 0.0
    load_remote_p2p_gb: float = 0.0
    store_agg_gbs: Optional[float] = None
    store_agg_gibs: Optional[float] = None
    store_total_gb: float = 0.0

    p2p_avg_ms: Optional[float] = None
    p2p_agg_gbs: Optional[float] = None
    p2p_agg_gibs: Optional[float] = None
    p2p_wire_mib_per_req: Optional[float] = None
    p2p_reqs_sampled: int = 0
    p2p_pulls_fail: int = 0

    if is_mooncake:
        load_bytes = float(p_off.get("vllm:kv_offload_load_bytes_total", 0.0))
        load_time_s = float(p_off.get("vllm:kv_offload_load_time_total", 0.0))
        load_size_cnt = float(p_off.get("vllm:kv_offload_load_size_count", 0.0))
        load_ops = int(round(load_size_cnt / tp_size)) if load_size_cnt > 0 else 0
        load_total_gb = load_bytes / 1e9
        if load_bytes > 0 and load_time_s > 0:
            wall_s = load_time_s / tp_size
            load_agg_gbs = (load_bytes / 1e9) / wall_s
            load_agg_gibs = (load_bytes / _GIB) / wall_s
            if load_ops > 0:
                load_avg_ms = (wall_s / load_ops) * 1000.0
                load_mb_per_op = (load_bytes / 1e6) / load_ops

        store_bytes = float(p_off.get("vllm:kv_offload_store_bytes_total", 0.0))
        store_time_s = float(p_off.get("vllm:kv_offload_store_time_total", 0.0))
        store_total_gb = store_bytes / 1e9
        if store_bytes > 0 and store_time_s > 0:
            wall_s = store_time_s / tp_size
            store_agg_gbs = (store_bytes / 1e9) / wall_s
            store_agg_gibs = (store_bytes / _GIB) / wall_s

        mc_decode = parse_mooncake_decode_logs(run_dir)
        if mc_decode:
            sum_pulls_ok = sum(v["pulls_ok"] for v in mc_decode.values())
            sum_pulls_fail = sum(v["pulls_fail"] for v in mc_decode.values())
            sum_pull_ms = sum(
                v["pulls_ok"] * v["avg_pull_ms"] for v in mc_decode.values()
            )
            sum_bytes = sum(v["pull_mib"] * _MIB for v in mc_decode.values())
            p2p_pulls_fail = int(round(sum_pulls_fail))
            if sum_pulls_ok > 0 and sum_pull_ms > 0:
                p2p_avg_ms = sum_pull_ms / sum_pulls_ok
                pod_wall_s = (sum_pull_ms / tp_size) / 1000.0
                p2p_agg_gbs = (sum_bytes / 1e9) / pod_wall_s
                p2p_agg_gibs = (sum_bytes / _GIB) / pod_wall_s
                p2p_reqs_sampled = int(round(sum_pulls_ok / tp_size))
                if p2p_reqs_sampled > 0:
                    p2p_wire_mib_per_req = (sum_bytes / _MIB) / p2p_reqs_sampled
    else:
        h2d_bytes = float(p_off.get("tpu_raiden_h2d_bytes_total", 0.0))
        recall_ms_sum = float(p_off.get("tpu_raiden_kv_recall_duration_ms_sum", 0.0))
        recall_cnt = int(
            round(float(p_off.get("tpu_raiden_kv_recall_duration_ms_count", 0.0)))
        )
        load_ops = recall_cnt
        load_total_gb = h2d_bytes / 1e9
        load_remote_p2p_gb = (
            float(p_off.get("tpu_raiden_received_bytes_total", 0.0)) / 1e9
        )
        if h2d_bytes > 0 and recall_ms_sum > 0:
            wall_s = recall_ms_sum / 1000.0
            load_agg_gbs = (h2d_bytes / 1e9) / wall_s
            load_agg_gibs = (h2d_bytes / _GIB) / wall_s
            if recall_cnt > 0:
                load_avg_ms = recall_ms_sum / recall_cnt
                load_mb_per_op = (h2d_bytes / 1e6) / recall_cnt

        # Raiden exposes only async per-block D2H histograms, not synchronous job store wall time.
        store_total_gb = float(p_off.get("tpu_raiden_d2h_bytes_total", 0.0)) / 1e9

        recv_bytes = float(d_off.get("tpu_raiden_received_bytes_total", 0.0))
        dur_ms_sum = float(d_off.get("tpu_raiden_transfer_duration_ms_sum", 0.0))
        dur_cnt = float(d_off.get("tpu_raiden_transfer_duration_ms_count", 0.0))
        if recv_bytes > 0 and dur_ms_sum > 0 and dur_cnt > 0:
            p2p_avg_ms = dur_ms_sum / dur_cnt
            pod_wall_s = (dur_ms_sum / tp_size) / 1000.0
            p2p_agg_gbs = (recv_bytes / 1e9) / pod_wall_s
            p2p_agg_gibs = (recv_bytes / _GIB) / pod_wall_s
            p2p_reqs_sampled = int(round(dur_cnt / tp_size))
            if p2p_reqs_sampled > 0:
                p2p_wire_mib_per_req = (recv_bytes / _MIB) / p2p_reqs_sampled

    def _r(val: Optional[float], digits: int = 2) -> Any:
        return "" if val is None else round(val, digits)

    return {
        "scale": scale.upper(),
        "arm": arm,
        "scenario": s.get("scenario", ""),
        "tp_size": tp_size,
        "offload_load_agg_gbs": _r(load_agg_gbs, 2),
        "offload_load_agg_gibs": _r(load_agg_gibs, 2),
        "offload_load_avg_ms": _r(load_avg_ms, 2),
        "offload_load_ops": load_ops,
        "offload_load_mb_per_op": _r(load_mb_per_op, 1),
        "offload_load_total_gb": round(load_total_gb, 2),
        "offload_load_remote_p2p_gb": round(load_remote_p2p_gb, 2),
        "offload_store_agg_gbs": _r(store_agg_gbs, 2),
        "offload_store_agg_gibs": _r(store_agg_gibs, 2),
        "offload_store_total_gb": round(store_total_gb, 2),
        "prefill_sync_lookup_avg_ms": _r(lookup_avg_ms, 3),
        "prefill_sync_lookup_count": int(round(lookup_cnt)),
        "decode_p2p_avg_ms": _r(p2p_avg_ms, 2),
        "decode_p2p_agg_gbs": _r(p2p_agg_gbs, 2),
        "decode_p2p_agg_gibs": _r(p2p_agg_gibs, 2),
        "decode_p2p_wire_mib_per_req": _r(p2p_wire_mib_per_req, 2),
        "decode_p2p_reqs_sampled": p2p_reqs_sampled,
        "decode_p2p_pulls_fail": p2p_pulls_fail,
    }


def extract_run_transfer_stats_all(
    run_dir: str,
    *,
    scale: str = "",
    arm: str = "",
    tp_size: int = 8,
) -> List[Dict[str, Any]]:
    """Extract one transfer-stats row per summary in a multi-summary (e.g. QPS sweep) JSON."""
    json_path = _pick_bench_json(run_dir)
    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    summaries = doc.get("summaries") or []
    if not summaries:
        raise ValueError(f"No summaries found in {json_path}")
    return [
        extract_run_transfer_stats(
            run_dir, scale=scale, arm=arm, tp_size=tp_size, summary_index=idx
        )
        for idx in range(len(summaries))
    ]


def discover_campaign_runs(root: str) -> List[Tuple[str, str, str]]:
    """Find `{scale}/{arm}` run directories under `root` in canonical order."""
    scale_order = {"1p1d": 1, "1p3d": 2, "2p2d": 3, "3p3d": 4, "4p4d": 5}
    arm_order = {"mooncake": 1, "raiden_local": 2, "raiden_global": 3}
    found: List[Tuple[Tuple[int, str, int, str], str, str, str]] = []
    for scale in sorted(os.listdir(root)):
        sdir = os.path.join(root, scale)
        if not os.path.isdir(sdir) or scale.startswith(("gate", ".")):
            continue
        for arm in sorted(os.listdir(sdir)):
            adir = os.path.join(sdir, arm)
            if not os.path.isdir(adir):
                continue
            if any(tag in arm for tag in ("_diag", "_http_", "_r1", "_r2")):
                continue
            if not (
                glob.glob(os.path.join(adir, "*.json"))
                or glob.glob(os.path.join(adir, "**", "vllm_*.json"), recursive=True)
            ):
                continue
            key = (
                scale_order.get(scale.lower(), 99),
                scale.lower(),
                arm_order.get(arm.lower(), 99),
                arm.lower(),
            )
            found.append((key, scale, arm, adir))
    found.sort(key=lambda x: x[0])
    return [(s, a, d) for _, s, a, d in found]


def format_markdown_table(rows: Sequence[Dict[str, Any]]) -> str:
    hdr = (
        "| Scale | Arm | Offload Load (GB/s) | Load Avg (ms) | Load Ops (MB/op) | "
        "Store (GB/s) | Sync Lookup (ms) | Decode P2P (ms) | Decode P2P (GB/s) | P2P Wire (MiB/req, N) |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [hdr, sep]
    for r in rows:
        store_s = (
            "N/A"
            if r["offload_store_agg_gbs"] == ""
            else f"{r['offload_store_agg_gbs']:.2f}"
        )
        load_ops_s = f"{r['offload_load_ops']} ({r['offload_load_mb_per_op']})"
        wire_s = (
            f"{r['decode_p2p_wire_mib_per_req']:.2f} ({r['decode_p2p_reqs_sampled']})"
            if r["decode_p2p_wire_mib_per_req"] != ""
            else "N/A"
        )
        lines.append(
            f"| {r['scale']} | {r['arm']} | {r['offload_load_agg_gbs']} | {r['offload_load_avg_ms']} | "
            f"{load_ops_s} | {store_s} | {r['prefill_sync_lookup_avg_ms']} | "
            f"{r['decode_p2p_avg_ms']} | {r['decode_p2p_agg_gbs']} | {wire_s} |"
        )
    return "\n".join(lines)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mc_dir = os.path.join(tmp, "1p1d", "mooncake")
        os.makedirs(os.path.join(mc_dir, "peer"))
        with open(
            os.path.join(mc_dir, "vllm_1p1d_mooncake.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(
                {
                    "label": "torchtpu_1p1d_mooncake",
                    "summaries": [
                        {
                            "scenario": "shared_prefix_offload",
                            "prefill_metrics": {
                                "offload_metrics": {
                                    "vllm:kv_offload_load_bytes_total": 7843348480.0,
                                    "vllm:kv_offload_load_time_total": 2.1287,
                                    "vllm:kv_offload_load_size_count": 136.0,
                                    "vllm:kv_offload_store_bytes_total": 97811169280.0,
                                    "vllm:kv_offload_store_time_total": 50.4426,
                                    "vllm:kv_offload_lookup_sync_delay_seconds_sum": 0.1277,
                                    "vllm:kv_offload_lookup_sync_delay_seconds_count": 242.0,
                                }
                            },
                            "decode_metrics": {"offload_metrics": {}},
                        }
                    ],
                },
                f,
            )
        with open(
            os.path.join(mc_dir, "peer", "vllm_decode_0.log"), "w", encoding="utf-8"
        ) as f:
            for rank in range(8):
                f.write(
                    f"(Worker_TP{rank}) INFO [mooncake_connector.py:991] [TPUMooncakeConnector] "
                    f"rank={rank} role=consumer stats: pulls_attempted=240 pulls_ok=240 pulls_fail=0 "
                    f"release_only=0 pull_blocks=2862 pull_mib=14310.00 pull_spans=27830 "
                    f"avg_pull_ms=34.01 pull_bw_gbs=1.70 sends_reg=0 sends_done=0 sends_expired=0\n"
                )
        row = extract_run_transfer_stats(
            mc_dir, scale="1p1d", arm="mooncake", tp_size=8
        )
        assert row["offload_load_agg_gbs"] == 29.48, row
        assert row["offload_load_avg_ms"] == 15.65, row
        assert row["offload_load_ops"] == 17, row
        assert row["offload_store_agg_gbs"] == 15.51, row
        assert row["prefill_sync_lookup_avg_ms"] == 0.528, row
        assert row["decode_p2p_avg_ms"] == 34.01, row
        assert row["decode_p2p_agg_gbs"] == 14.71, row
        assert row["decode_p2p_wire_mib_per_req"] == 477.0, row

        # Verify nested cdk job outputs layout + multi-summary extraction (--all-summaries).
        nested = os.path.join(tmp, "nested_job")
        init_sub = os.path.join(
            nested, "outputs", "job-initiator-0", "pod-0", "initiator"
        )
        peer_sub = os.path.join(
            nested, "outputs", "job-peer-0", "pod-0", "peer", "peer"
        )
        os.makedirs(init_sub)
        os.makedirs(peer_sub)
        with open(
            os.path.join(init_sub, "vllm_2p2d_mooncake.json"), "w", encoding="utf-8"
        ) as f:
            with open(
                os.path.join(mc_dir, "vllm_1p1d_mooncake.json"), "r", encoding="utf-8"
            ) as src_f:
                base_doc = json.load(src_f)
            s1 = dict(base_doc["summaries"][0], scenario="shared_prefix_offload_qps_1")
            s2 = dict(base_doc["summaries"][0], scenario="shared_prefix_offload_qps_2")
            json.dump({"label": "torchtpu_2p2d_mooncake", "summaries": [s1, s2]}, f)
        with open(
            os.path.join(mc_dir, "peer", "vllm_decode_0.log"), "r", encoding="utf-8"
        ) as src_l:
            log_txt = src_l.read()
        with open(
            os.path.join(peer_sub, "vllm_decode_0.log"), "w", encoding="utf-8"
        ) as dst_l:
            dst_l.write(log_txt)
        all_rows = extract_run_transfer_stats_all(
            nested, scale="2p2d", arm="mooncake", tp_size=8
        )
        assert len(all_rows) == 2, all_rows
        assert [r["scenario"] for r in all_rows] == [
            "shared_prefix_offload_qps_1",
            "shared_prefix_offload_qps_2",
        ], all_rows
        assert all(r["decode_p2p_agg_gbs"] == 14.71 for r in all_rows), all_rows

        # Verify DP=8, TP=1 Decode logs (rank=0 with trailing dp=0..7) aggregate all 8 DP ranks.
        dp_dir = os.path.join(tmp, "dp8_tp1_mooncake")
        os.makedirs(os.path.join(dp_dir, "peer"))
        with open(
            os.path.join(dp_dir, "vllm_1p1d_mooncake.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(
                {
                    "label": "torchtpu_1p1d_mooncake",
                    "summaries": [
                        {
                            "scenario": "shared_prefix_offload",
                            "prefill_metrics": {"offload_metrics": {}},
                            "decode_metrics": {"offload_metrics": {}},
                        }
                    ],
                },
                f,
            )
        with open(
            os.path.join(dp_dir, "peer", "vllm_decode_0.log"), "w", encoding="utf-8"
        ) as f:
            for dp_r in range(8):
                f.write(
                    f"(Worker_DP{dp_r}_TP0) INFO [mooncake_connector.py:991] [TPUMooncakeConnector] "
                    f"rank=0 role=consumer stats: pulls_attempted=30 pulls_ok=30 pulls_fail=0 "
                    f"release_only=0 pull_blocks=300 pull_mib=1500.00 pull_spans=300 "
                    f"avg_pull_ms=20.00 pull_bw_gbs=2.50 sends_reg=0 sends_done=0 sends_expired=0 "
                    f"dp={dp_r}\n"
                )
        dp_row = extract_run_transfer_stats(
            dp_dir, scale="1p1d", arm="mooncake", tp_size=1
        )
        assert dp_row["decode_p2p_reqs_sampled"] == 240, dp_row
        assert dp_row["decode_p2p_wire_mib_per_req"] == 50.0, dp_row
        assert dp_row["decode_p2p_avg_ms"] == 20.0, dp_row
        print("[extract_transfer_stats] self-test PASSED", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Extract harmonized per-pod transfer stats from TorchTPU xPyD runs"
    )
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--root",
        default="",
        help="Campaign root containing {scale}/{arm}/ subdirectories",
    )
    p.add_argument(
        "--run-dir",
        default="",
        help="Single run directory containing vllm_*.json and peer/vllm_*.log",
    )
    p.add_argument("--scale", default="")
    p.add_argument("--arm", default="")
    p.add_argument("--tp-size", type=int, default=8)
    p.add_argument(
        "--summary-index",
        type=int,
        default=0,
        help="Summary index to extract (pass -1 or --all-summaries for multi-QPS sweep JSONs)",
    )
    p.add_argument(
        "--all-summaries",
        action="store_true",
        help="Extract one row per summary (for Track B multi-QPS sweeps; note Mooncake Decode P2P logs are cumulative)",
    )
    p.add_argument("--output-csv", default="", help="Optional CSV output path")
    args = p.parse_args()

    if args.self_test:
        _run_self_test()
        return

    extract_all = args.all_summaries or args.summary_index < 0
    rows: List[Dict[str, Any]] = []
    if args.run_dir:
        if extract_all:
            rows.extend(
                extract_run_transfer_stats_all(
                    args.run_dir, scale=args.scale, arm=args.arm, tp_size=args.tp_size
                )
            )
        else:
            rows.append(
                extract_run_transfer_stats(
                    args.run_dir,
                    scale=args.scale,
                    arm=args.arm,
                    tp_size=args.tp_size,
                    summary_index=args.summary_index,
                )
            )
    elif args.root:
        for scale, arm, adir in discover_campaign_runs(args.root):
            if extract_all:
                rows.extend(
                    extract_run_transfer_stats_all(
                        adir, scale=scale, arm=arm, tp_size=args.tp_size
                    )
                )
            else:
                rows.append(
                    extract_run_transfer_stats(
                        adir,
                        scale=scale,
                        arm=arm,
                        tp_size=args.tp_size,
                        summary_index=args.summary_index,
                    )
                )
    else:
        p.error("Provide --root, --run-dir, or --self-test")

    if extract_all and any("mooncake" in str(r.get("arm", "")).lower() for r in rows):
        print(
            "[extract_transfer_stats] note: for multi-summary Mooncake sweeps, Prometheus offload "
            "metrics are per-summary while Decode P2P log stats are cumulative across the job.",
            file=sys.stderr,
            flush=True,
        )

    if args.output_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(
            f"[extract_transfer_stats] wrote {len(rows)} row(s) to {args.output_csv}",
            flush=True,
        )

    print(format_markdown_table(rows), flush=True)


if __name__ == "__main__":
    main()
