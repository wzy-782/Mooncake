#!/usr/bin/env python3
# Copyright 2026 KVCache.AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multi-host concurrent TPU ProxyManager staging sweep benchmark.

Measures end-to-end TPU HBM <-> TPU HBM transfers over DCN (hp_tcp, default 16
connections) between two separate TPU hosts (`target` and `initiator`), using
real JAX sharded HBM buffers exported through `mooncake.tpu` and tpu-sync.

Architecture:
- The parent process on each pod NEVER imports `jax` or `mooncake`, so it never
  opens `/dev/vfio` or initializes `TransferEngine`.
- Initiator parent connects to target parent over a persistent control TCP
  socket, exchanges pod identity, and enforces hard DCN checks (distinct
  hostnames, distinct non-loopback IPs, `MEGASCALE_*` unset, `MC_FORCE_TCP`
  unset, `hp_tcp` enabled).
- For every config point (1 point in single-config mode, or N points in
  `--sweep-spec` mode), both parents write a temp `MC_TENT_CONF` JSON file
  (with identical `staging` and `transports` settings and each pod's own
  routable `rpc_server_hostname`) and a temp `MC_TENT_STAGING_STATS_FILE`, then
  spawn a fresh worker subprocess (`sys.executable`) that imports JAX/Mooncake,
  runs Workloads A & B with full destination HBM byte verification, and exits
  cleanly so `ProxyManager::deconstruct()` flushes staging stats and `/dev/vfio`
  releases cleanly before the next config point.

Workloads (all TPU offsets strictly 32-byte aligned; disjoint HBM regions per
caller thread; full destination HBM verification outside timed windows):
- Workload A (scattered PagedAttention KV batches): 1 and 10 concurrent callers
  submitting batches of 128 genuinely non-contiguous blocks (32 layers x 4
  chips) across configurable block sizes (default 64 KiB, 256 KiB, 512 KiB),
  both WRITE and READ.
- Workload B (large contiguous transfers): 64 MiB (c=1, c=10) and 256 MiB
  (c=1), both WRITE and READ.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import ipaddress
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

# tpu-sync DMA requires 32-byte aligned TPU HBM offsets and 64-byte aligned
# host pointers to avoid bounce-buffer copies.
TPU_OFFSET_ALIGNMENT = 32
HOST_DMA_ALIGNMENT = 64
# One float32 row of 1024 elements = 4096 bytes; 8 rows = 32 KiB avoids XLA
# tiled layout padding on TPU v6e / v7x.
ROW_FLOATS = 1024
ROW_BYTES = ROW_FLOATS * 4
TILE_GROUP_ROWS = 8
TILE_GROUP_BYTES = TILE_GROUP_ROWS * ROW_BYTES  # 32 KiB

STAGING_KEYS = (
    "chunk_size",
    "chunk_count",
    "worker_count",
    "max_buffers_per_task",
)
STAGING_STAT_KEYS = (
    "chunk_size",
    "chunk_count",
    "worker_count",
    "max_buffers_per_task",
    "tasks_total",
    "reserve_retries",
    "local_retries",
    "remote_retries",
    "reserve_wait_us",
)
MEGASCALE_PREFIX = "MEGASCALE_"
DEFAULT_JAX_PROVIDER_CANDIDATES = (
    "tpu_sync.solutions.mooncake.jax.mooncake_provider",
    "tpu_sync.api.jax.mooncake_provider",
)
SLOTS_PER_CALLER = 4  # src_0, src_1, dst, plus 1 decoy slot for shuffling
VERIFY_CHUNK_BYTES = 16 << 20  # 16 MiB chunks for large-buffer fill/verify
POISON_TAG_BASE = 0x5A5A0001


class DCNVerificationError(RuntimeError):
    """Raised when hard multi-host DCN invariants are violated."""


# --- Formatting & Parsing Helpers ---------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_size(value: Any) -> int:
    """Parse an integer byte count or human size string (e.g. '64K', '4MiB')."""
    if isinstance(value, bool):
        raise ValueError(f"invalid size value: {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"size must be > 0, got {value}")
        return value
    text = str(value).strip().upper()
    if not text:
        raise ValueError("empty size string")
    if text.endswith("IB"):
        text = text[:-2]
    elif text.endswith("B"):
        text = text[:-1]
    units = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    if text[-1] in units:
        nbytes = int(float(text[:-1]) * units[text[-1]])
    else:
        nbytes = int(text)
    if nbytes <= 0:
        raise ValueError(f"size must be > 0, got {value!r}")
    return nbytes


def human_bytes(nbytes: int) -> str:
    val = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if val < 1024.0 or unit == "GiB":
            if unit == "B":
                return f"{int(val)} B"
            if abs(val - round(val)) < 1e-6:
                return f"{int(round(val))} {unit}"
            return f"{val:.3g} {unit}"
        val /= 1024.0
    return f"{nbytes} B"


def human_bytes_compact(nbytes: int) -> str:
    return human_bytes(nbytes).replace(" ", "")


def round_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile matching numpy.percentile(..., 'linear')."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[int(pos)])
    return float(ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo))


def parse_large_specs(spec_items: Sequence[Any]) -> List[Tuple[int, int]]:
    """Parse large transfer specs like ['64M:1', '64M:10', '256M:1']."""
    out: List[Tuple[int, int]] = []
    for item in spec_items:
        if isinstance(item, dict):
            sz = parse_size(
                item["size_bytes"] if "size_bytes" in item else item["size"]
            )
            conc = int(item.get("concurrency", 1))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            sz = parse_size(item[0])
            conc = int(item[1])
        else:
            text = str(item).strip()
            if not text:
                continue
            if ":" in text:
                sz_str, c_str = text.split(":", 1)
                sz = parse_size(sz_str)
                conc = int(c_str)
            else:
                sz = parse_size(text)
                conc = 1
        if conc <= 0:
            raise ValueError(f"large spec concurrency must be > 0, got {conc}")
        if sz % TILE_GROUP_BYTES != 0:
            raise ValueError(
                f"large transfer size {sz} must be a multiple of "
                f"{TILE_GROUP_BYTES} bytes (TPU tile alignment)"
            )
        out.append((sz, conc))
    return out


def parse_directions(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    for raw in items:
        d = str(raw).strip().lower()
        if not d:
            continue
        if d not in ("write", "read"):
            raise ValueError(f"unsupported direction {d!r}; expected 'write' or 'read'")
        if d not in out:
            out.append(d)
    if not out:
        raise ValueError("at least one direction ('write' or 'read') is required")
    return out


# --- DCN & Transport Validation -----------------------------------------------


def collect_nonempty_megascale_env(
    environ: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    env = os.environ if environ is None else environ
    return {k: v for k, v in env.items() if k.startswith(MEGASCALE_PREFIX) and v != ""}


def _parse_ip(ip_str: str, label: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if not ip_str:
        raise DCNVerificationError(f"{label} IP is empty")
    try:
        return ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise DCNVerificationError(
            f"{label} IP {ip_str!r} is not a valid IP address"
        ) from exc


def validate_dcn_or_raise(
    *,
    initiator_hostname: str,
    target_hostname: str,
    initiator_ip: str,
    target_ip: str,
    initiator_peer_ip: Optional[str] = None,
    target_peer_ip: Optional[str] = None,
    initiator_megascale_env: Optional[Dict[str, str]] = None,
    target_megascale_env: Optional[Dict[str, str]] = None,
    initiator_force_tcp: bool = False,
    target_force_tcp: bool = False,
    protocol: str = "hp_tcp",
    allow_loopback_for_test: bool = False,
) -> None:
    """Enforce non-negotiable multi-host DCN invariants.

    Fails immediately if initiator and target share a hostname or IP, if either
    IP is loopback/unspecified, if MEGASCALE_* is non-empty, or if MC_FORCE_TCP
    conflicts with hp_tcp.
    """
    init_addr = _parse_ip(initiator_ip, "initiator")
    tgt_addr = _parse_ip(target_ip, "target")

    if initiator_megascale_env:
        raise DCNVerificationError(
            f"initiator has non-empty MEGASCALE_* env vars (ICI must be off): "
            f"{sorted(initiator_megascale_env.keys())}"
        )
    if target_megascale_env:
        raise DCNVerificationError(
            f"target has non-empty MEGASCALE_* env vars (ICI must be off): "
            f"{sorted(target_megascale_env.keys())}"
        )
    if protocol == "hp_tcp" and (initiator_force_tcp or target_force_tcp):
        raise DCNVerificationError(
            "MC_FORCE_TCP is set while protocol=hp_tcp; unset MC_FORCE_TCP so "
            "TENT uses hp_tcp instead of falling back to tcp"
        )

    if allow_loopback_for_test:
        return

    if not initiator_hostname or not target_hostname:
        raise DCNVerificationError(
            f"hostnames must be non-empty (initiator={initiator_hostname!r}, "
            f"target={target_hostname!r})"
        )
    if initiator_hostname == target_hostname:
        raise DCNVerificationError(
            f"DCN check FAILED: initiator and target share the same hostname "
            f"{initiator_hostname!r} (must run on two distinct TPU pods)"
        )
    if init_addr.is_loopback or init_addr.is_unspecified:
        raise DCNVerificationError(
            f"DCN check FAILED: initiator IP {initiator_ip!r} is loopback or unspecified"
        )
    if tgt_addr.is_loopback or tgt_addr.is_unspecified:
        raise DCNVerificationError(
            f"DCN check FAILED: target IP {target_ip!r} is loopback or unspecified"
        )
    if init_addr == tgt_addr:
        raise DCNVerificationError(
            f"DCN check FAILED: initiator and target share the same IP "
            f"{initiator_ip!r} (must run on two distinct TPU pods)"
        )
    if initiator_peer_ip:
        peer_addr = _parse_ip(initiator_peer_ip, "initiator control peer")
        if peer_addr.is_loopback or peer_addr.is_unspecified:
            raise DCNVerificationError(
                f"DCN check FAILED: initiator sees loopback/unspecified control peer IP "
                f"{initiator_peer_ip!r}"
            )
        if peer_addr == init_addr:
            raise DCNVerificationError(
                f"DCN check FAILED: initiator peer IP {initiator_peer_ip!r} equals "
                f"initiator IP {initiator_ip!r}"
            )
    if target_peer_ip:
        tpeer_addr = _parse_ip(target_peer_ip, "target control peer")
        if tpeer_addr.is_loopback or tpeer_addr.is_unspecified:
            raise DCNVerificationError(
                f"DCN check FAILED: target sees loopback/unspecified control peer IP "
                f"{target_peer_ip!r}"
            )
        if tpeer_addr == tgt_addr:
            raise DCNVerificationError(
                f"DCN check FAILED: target peer IP {target_peer_ip!r} equals "
                f"target IP {target_ip!r}"
            )


def validate_endpoint_ip(
    endpoint: str,
    expected_ip: str,
    other_ip: str,
    role: str,
    allow_loopback_for_test: bool = False,
) -> None:
    """Validate that a TransferEngine advertised endpoint uses its pod IP."""
    if ":" not in endpoint:
        raise DCNVerificationError(
            f"{role} TransferEngine endpoint malformed: {endpoint!r}"
        )
    host, port_str = endpoint.rsplit(":", 1)
    host = host.strip("[]")
    try:
        port = int(port_str)
    except ValueError as exc:
        raise DCNVerificationError(
            f"{role} TransferEngine endpoint has invalid port: {endpoint!r}"
        ) from exc
    if port <= 0 or port > 65535:
        raise DCNVerificationError(
            f"{role} TransferEngine endpoint port out of range: {endpoint!r}"
        )
    addr = _parse_ip(host, f"{role} TransferEngine endpoint")
    if allow_loopback_for_test:
        return
    if addr.is_loopback or addr.is_unspecified:
        raise DCNVerificationError(
            f"DCN check FAILED: {role} TransferEngine advertised loopback/unspecified "
            f"endpoint {endpoint!r}"
        )
    if expected_ip and addr != _parse_ip(expected_ip, f"{role} expected"):
        raise DCNVerificationError(
            f"DCN check FAILED: {role} TransferEngine advertised {host!r} instead of "
            f"routable pod IP {expected_ip!r}"
        )
    if other_ip and addr == _parse_ip(other_ip, "peer"):
        raise DCNVerificationError(
            f"DCN check FAILED: {role} TransferEngine endpoint {endpoint!r} matches "
            f"peer pod IP {other_ip!r}"
        )


# --- MC_TENT_CONF & Sweep Spec Helpers ----------------------------------------


def load_tent_conf_from_env(
    env_value: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load MC_TENT_CONF from a JSON file path or inline JSON string."""
    raw = os.environ.get("MC_TENT_CONF") if env_value is None else env_value
    if not raw or not raw.strip():
        return None
    raw = raw.strip()
    if os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("MC_TENT_CONF must decode to a JSON object")
    return data


def normalize_staging_overrides(raw: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Validate and normalize optional staging/* integer overrides."""
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"staging config must be a dict, got {type(raw).__name__}")
    out: Dict[str, int] = {}
    for key, val in raw.items():
        if key not in STAGING_KEYS:
            raise ValueError(
                f"unknown staging key {key!r}; expected one of {STAGING_KEYS}"
            )
        if val is None:
            continue
        parsed = parse_size(val) if key == "chunk_size" else int(val)
        if isinstance(val, bool) or parsed <= 0:
            raise ValueError(f"staging.{key} must be a positive integer, got {val!r}")
        out[key] = parsed
    return out


def deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def build_tent_conf(
    *,
    protocol: str,
    connections: int,
    log_level: str,
    staging_overrides: Optional[Dict[str, int]] = None,
    base_conf: Optional[Dict[str, Any]] = None,
    extra_conf: Optional[Dict[str, Any]] = None,
    rpc_server_hostname: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a validated MC_TENT_CONF dictionary.

    Leaves `staging` omitted when `staging_overrides` is empty (so built-in TENT
    defaults are exercised directly).
    """
    if protocol not in ("hp_tcp", "tcp"):
        raise ValueError(f"unsupported protocol {protocol!r}")
    if protocol == "hp_tcp" and connections <= 0:
        raise ValueError(f"hp_tcp connections must be > 0, got {connections}")

    hp_tcp: Dict[str, Any] = {"enable": protocol == "hp_tcp"}
    if protocol == "hp_tcp":
        hp_tcp["connections_per_peer"] = int(connections)

    default_conf: Dict[str, Any] = {
        "log_level": log_level,
        "transports": {
            "tcp": {"enable": protocol == "tcp"},
            "hp_tcp": hp_tcp,
            "rdma": {"enable": False},
            "shm": {"enable": False},
            "io_uring": {"enable": False},
            "tpu": {"enable": True},
        },
    }
    conf = deep_merge_dict(default_conf, base_conf or {})
    if extra_conf:
        conf = deep_merge_dict(conf, extra_conf)

    # Apply explicit staging overrides only when non-empty; if staging_overrides
    # is explicitly passed as {} (e.g. a sweep point testing unset defaults) and
    # base_conf didn't supply staging, keep "staging" omitted.
    norm_staging = normalize_staging_overrides(staging_overrides)
    if norm_staging:
        existing_staging = conf.get("staging")
        merged_staging = (
            dict(existing_staging) if isinstance(existing_staging, dict) else {}
        )
        merged_staging.update(norm_staging)
        conf["staging"] = merged_staging

    if rpc_server_hostname and not conf.get("rpc_server_hostname"):
        conf["rpc_server_hostname"] = rpc_server_hostname

    validate_tent_conf_transport(
        conf, expected_protocol=protocol, expected_connections=connections
    )
    return conf


def validate_tent_conf_transport(
    conf: Dict[str, Any],
    *,
    expected_protocol: str,
    expected_connections: Optional[int] = None,
) -> None:
    """Validate that TENT transport config matches the requested transport."""
    transports = conf.get("transports")
    if not isinstance(transports, dict):
        raise ValueError("MC_TENT_CONF missing 'transports' object")
    tpu_cfg = transports.get("tpu")
    if not isinstance(tpu_cfg, dict) or tpu_cfg.get("enable") is not True:
        raise ValueError("MC_TENT_CONF must have transports.tpu.enable == true")
    tcp_cfg = transports.get("tcp", {})
    hp_tcp_cfg = transports.get("hp_tcp", {})
    if expected_protocol == "hp_tcp":
        if hp_tcp_cfg.get("enable") is not True:
            raise ValueError("MC_TENT_CONF must have transports.hp_tcp.enable == true")
        if tcp_cfg.get("enable", True) is not False:
            raise ValueError(
                "MC_TENT_CONF must set transports.tcp.enable == false when hp_tcp is enabled"
            )
        conn = hp_tcp_cfg.get("connections_per_peer")
        if expected_connections is not None and conn != expected_connections:
            raise ValueError(
                f"MC_TENT_CONF transports.hp_tcp.connections_per_peer={conn!r} "
                f"!= expected {expected_connections}"
            )
    elif expected_protocol == "tcp":
        if tcp_cfg.get("enable") is not True:
            raise ValueError("MC_TENT_CONF must have transports.tcp.enable == true")
        if hp_tcp_cfg.get("enable", False) is not False:
            raise ValueError("MC_TENT_CONF must disable hp_tcp when protocol == tcp")


def load_sweep_spec(spec_arg: str) -> Dict[str, Any]:
    """Load --sweep-spec from a JSON file path or inline JSON string."""
    raw = spec_arg.strip()
    if os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(raw)

    if isinstance(data, list):
        data = {"points": data}
    if not isinstance(data, dict):
        raise ValueError("--sweep-spec must decode to a JSON object or list of points")
    points = data.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("--sweep-spec must contain a non-empty 'points' list")

    normalized_points = []
    for idx, pt in enumerate(points):
        if not isinstance(pt, dict):
            raise ValueError(f"sweep point #{idx} must be a JSON object")
        name = str(pt.get("name") or f"point_{idx:02d}")
        staging = normalize_staging_overrides(pt.get("staging"))
        tent_conf = pt.get("tent_conf")
        if tent_conf is not None and not isinstance(tent_conf, dict):
            raise ValueError(f"sweep point {name!r} 'tent_conf' must be a JSON object")
        entry: Dict[str, Any] = {
            "name": name,
            "staging": staging,
            "tent_conf": tent_conf or {},
        }
        if "repeat" in pt:
            entry["repeat"] = pt["repeat"]
        normalized_points.append(entry)

    out = dict(data)
    out["points"] = normalized_points
    return out


def read_staging_stats_file(path: str) -> Optional[Dict[str, int]]:
    """Read the last JSON object line written to MC_TENT_STAGING_STATS_FILE."""
    if not path or not os.path.isfile(path):
        return None
    last_line = ""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                last_line = stripped
    if not last_line:
        return None
    raw = json.loads(last_line)
    if not isinstance(raw, dict):
        raise ValueError(f"staging stats line is not a JSON object: {last_line!r}")
    parsed: Dict[str, int] = {}
    for k in STAGING_STAT_KEYS:
        if k not in raw:
            raise ValueError(f"staging stats missing required key {k!r}: {raw}")
        parsed[k] = int(raw[k])
    return parsed


def validate_staging_stats_match(
    stats: Optional[Dict[str, int]],
    requested_staging: Dict[str, int],
    role: str,
    require_stats: bool = True,
) -> None:
    """Verify MC_TENT_STAGING_STATS_FILE exists and matches requested overrides."""
    if stats is None:
        if require_stats:
            raise RuntimeError(
                f"{role} did not emit MC_TENT_STAGING_STATS_FILE on ProxyManager "
                f"deconstruct (verify SITE build includes staging stats support)"
            )
        return
    for key, expected in requested_staging.items():
        actual = stats.get(key)
        if actual != expected:
            raise RuntimeError(
                f"{role} effective staging.{key}={actual} != requested {expected} "
                f"(MC_TENT_CONF override did not take effect!)"
            )


# --- Control Channel ----------------------------------------------------------


class Channel:
    """Line-delimited JSON RPC channel over a socket or pipe pair."""

    def __init__(self, reader: Any, writer: Any, sock: Optional[socket.socket] = None):
        self._reader = reader
        self._writer = writer
        self._sock = sock
        self._lock = threading.Lock()

    def send(self, **message: Any) -> None:
        payload = json.dumps(message, separators=(",", ":")) + "\n"
        with self._lock:
            self._writer.write(payload)
            self._writer.flush()

    def recv(self) -> Dict[str, Any]:
        line = self._reader.readline()
        if not line:
            raise EOFError("peer closed control channel")
        return json.loads(line)

    def call(self, op: str, **kwargs: Any) -> Dict[str, Any]:
        self.send(op=op, **kwargs)
        return self.recv()

    def close(self) -> None:
        for obj in (self._writer, self._reader, self._sock):
            if obj is not None:
                try:
                    obj.close()
                except OSError:
                    pass


def connect_tcp_with_retry(address: str, timeout_s: float = 600.0) -> socket.socket:
    """Connect to HOST:PORT, retrying while the remote pod starts up."""
    host, port_str = address.rsplit(":", 1)
    host = host.strip("[]")
    port = int(port_str)
    deadline = time.monotonic() + timeout_s
    last_err: Optional[OSError] = None
    attempt = 0
    while True:
        attempt += 1
        try:
            sock = socket.create_connection((host, port), timeout=10.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(None)
            return sock
        except OSError as exc:
            last_err = exc
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out after {timeout_s:.0f}s connecting to {address}: {last_err}"
                ) from exc
            if attempt == 1 or attempt % 15 == 0:
                print(
                    f"initiator: waiting for target {address} ({exc})...",
                    file=sys.stderr,
                    flush=True,
                )
            time.sleep(1.0)


def create_listen_socket(port: int) -> Tuple[socket.socket, int]:
    """Create an IPv4 TCP listening socket on ('', port) with SO_REUSEADDR."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("", port))
    srv.listen(4)
    bound_port = srv.getsockname()[1]
    return srv, bound_port


# --- Deterministic Pattern & Scattered Layout Generators ----------------------


def compute_pattern_tag(*parts: Any) -> int:
    """Return a stable non-zero 32-bit tag uniquely identifying a buffer/phase."""
    h = hashlib.blake2b(
        ":".join(str(p) for p in parts).encode("utf-8"), digest_size=4
    ).digest()
    tag = int.from_bytes(h, "little")
    return tag if tag != 0 else 1


def make_pattern_bytes(nbytes: int, tag: int, byte_offset: int = 0) -> Any:
    """Generate a fast, position-dependent bijective uint8 pattern.

    Every 4-byte word is computed via a bijection on uint32:
      f(w, tag) = (((w + tag) * C1) ^ (((w + tag) * C1) >> 16)) * C2  (mod 2^32)
    Guarantees:
    - Any two distinct tags differ at EVERY 4-byte word (0 collisions).
    - Any byte shift, chunk reorder, or cross-caller mixup fails verification.
    - Prefix property: make_pattern_bytes(512 KiB, tag)[:64 KiB] equals
      make_pattern_bytes(64 KiB, tag), so source slots can be filled once!
    """
    import numpy as np

    if nbytes % 4 != 0 or byte_offset % 4 != 0:
        raise ValueError(
            f"pattern length ({nbytes}) and byte_offset ({byte_offset}) must be multiples of 4"
        )
    n_words = nbytes // 4
    start_word = byte_offset // 4
    idx = np.arange(start_word, start_word + n_words, dtype=np.uint32)
    x = (idx + np.uint32(tag & 0xFFFFFFFF)) * np.uint32(0x9E3779B1)
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x85EBCA6B)
    return x.view(np.uint8)


def alloc_aligned_host_buffer(nbytes: int, alignment: int = HOST_DMA_ALIGNMENT) -> Any:
    """Allocate a numpy uint8 buffer aligned to `alignment` bytes for direct DMA."""
    import numpy as np

    raw = np.empty(nbytes + alignment, dtype=np.uint8)
    offset = (-raw.ctypes.data) % alignment
    return raw[offset : offset + nbytes]


@dataclass(frozen=True)
class ScatteredSlotPlan:
    """Deterministic scattered HBM slot assignments across layers and chips."""

    num_layers: int
    num_devices: int
    max_concurrency: int
    slot_stride: int
    total_slots_per_shard: int
    # Per caller -> list of (layer, chip, local_src0_off, local_src1_off,
    # local_dst_off, remote_src0_off, remote_src1_off, remote_dst_off).
    caller_blocks: Tuple[Tuple[Tuple[int, int, int, int, int, int, int, int], ...], ...]


def build_scattered_slot_plan(
    num_layers: int,
    num_devices: int,
    max_concurrency: int,
    slot_stride: int,
    seed: int = 20260414,
) -> ScatteredSlotPlan:
    """Build genuinely non-contiguous, 32-byte aligned, caller-disjoint slots.

    Each (layer, chip) shard has `max_concurrency * SLOTS_PER_CALLER` slots.
    Caller `c` owns strided slots `{c + k * max_concurrency for k in 0..3}`, so:
    - Adjacent slots belong to DIFFERENT callers (never contiguous per caller).
    - Local and remote slot permutations differ per (caller, layer, chip).
    - Block submission order within each batch is deterministically shuffled
      across all (layer, chip) pairs.
    """
    if slot_stride % TPU_OFFSET_ALIGNMENT != 0:
        raise ValueError(
            f"slot_stride {slot_stride} must be a multiple of {TPU_OFFSET_ALIGNMENT}"
        )
    if num_layers <= 0 or num_devices <= 0 or max_concurrency <= 0:
        raise ValueError("num_layers, num_devices, max_concurrency must be > 0")

    total_slots = max_concurrency * SLOTS_PER_CALLER
    caller_blocks: List[Tuple[Tuple[int, int, int, int, int, int, int, int], ...]] = []
    for caller in range(max_concurrency):
        rng_order = random.Random(seed + caller * 1009)
        pairs = [
            (layer_idx, dev_idx)
            for layer_idx in range(num_layers)
            for dev_idx in range(num_devices)
        ]
        rng_order.shuffle(pairs)
        entries: List[Tuple[int, int, int, int, int, int, int, int]] = []
        owned_slots = [caller + k * max_concurrency for k in range(SLOTS_PER_CALLER)]
        for layer, dev in pairs:
            rng_loc = random.Random(seed + caller * 100003 + layer * 977 + dev * 31 + 1)
            rng_rem = random.Random(seed + caller * 100003 + layer * 977 + dev * 31 + 2)
            loc_perm = list(owned_slots)
            rem_perm = list(owned_slots)
            rng_loc.shuffle(loc_perm)
            rng_rem.shuffle(rem_perm)
            # Ensure local dst slot differs from remote dst slot whenever possible
            if rem_perm[2] == loc_perm[2]:
                rem_perm[2], rem_perm[3] = rem_perm[3], rem_perm[2]
            loc_s0, loc_s1, loc_dst = (
                loc_perm[0] * slot_stride,
                loc_perm[1] * slot_stride,
                loc_perm[2] * slot_stride,
            )
            rem_s0, rem_s1, rem_dst = (
                rem_perm[0] * slot_stride,
                rem_perm[1] * slot_stride,
                rem_perm[2] * slot_stride,
            )
            for off in (loc_s0, loc_s1, loc_dst, rem_s0, rem_s1, rem_dst):
                assert off % TPU_OFFSET_ALIGNMENT == 0
            entries.append(
                (layer, dev, loc_s0, loc_s1, loc_dst, rem_s0, rem_s1, rem_dst)
            )
        caller_blocks.append(tuple(entries))

    return ScatteredSlotPlan(
        num_layers=num_layers,
        num_devices=num_devices,
        max_concurrency=max_concurrency,
        slot_stride=slot_stride,
        total_slots_per_shard=total_slots,
        caller_blocks=tuple(caller_blocks),
    )


# --- Worker Runtime: Real TPU/Mooncake AND Unit-Test Fake Backend -------------


def load_jax_tpu_provider() -> Tuple[Any, str]:
    """Load tpu-sync's JAX Mooncake provider across old & new tpu-sync layouts."""
    errors: List[str] = []
    for mod_path in DEFAULT_JAX_PROVIDER_CANDIDATES:
        try:
            mod = importlib.import_module(mod_path)
            return mod, mod_path
        except ImportError as exc:
            errors.append(f"{mod_path}: {exc}")
    raise ImportError(
        "Could not import tpu-sync JAX Mooncake provider; tried: " + "; ".join(errors)
    )


class RealTPUAdapterIO:
    """Direct HBM <-> host copy wrapper over libmooncake_tpu_pjrt.so."""

    def __init__(self, adapter_path: str):
        lib = ctypes.CDLL(adapter_path)
        for name in ("mc_tpu_pjrt_copy_d2h", "mc_tpu_pjrt_copy_h2d"):
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_int
        self._lib = lib

    def d2h(self, host_buf: Any, device_addr: int, nbytes: int) -> None:
        if device_addr % TPU_OFFSET_ALIGNMENT != 0:
            raise ValueError(f"unaligned TPU addr {device_addr:#x}")
        rc = self._lib.mc_tpu_pjrt_copy_d2h(
            ctypes.c_void_p(int(host_buf.ctypes.data)),
            ctypes.c_void_p(int(device_addr)),
            ctypes.c_size_t(int(nbytes)),
        )
        if rc != 0:
            raise RuntimeError(
                f"mc_tpu_pjrt_copy_d2h failed rc={rc} addr={device_addr:#x} len={nbytes}"
            )

    def h2d(self, device_addr: int, host_buf: Any, nbytes: int) -> None:
        if device_addr % TPU_OFFSET_ALIGNMENT != 0:
            raise ValueError(f"unaligned TPU addr {device_addr:#x}")
        rc = self._lib.mc_tpu_pjrt_copy_h2d(
            ctypes.c_void_p(int(device_addr)),
            ctypes.c_void_p(int(host_buf.ctypes.data)),
            ctypes.c_size_t(int(nbytes)),
        )
        if rc != 0:
            raise RuntimeError(
                f"mc_tpu_pjrt_copy_h2d failed rc={rc} addr={device_addr:#x} len={nbytes}"
            )


def fill_device_pattern(io: Any, device_addr: int, nbytes: int, tag: int) -> None:
    """Fill [device_addr, device_addr + nbytes) with deterministic bijective bytes."""
    chunk = min(nbytes, VERIFY_CHUNK_BYTES)
    scratch = alloc_aligned_host_buffer(chunk)
    offset = 0
    while offset < nbytes:
        step = min(chunk, nbytes - offset)
        pat = make_pattern_bytes(step, tag, byte_offset=offset)
        scratch[:step] = pat
        io.h2d(device_addr + offset, scratch, step)
        offset += step


def verify_device_pattern(
    io: Any, device_addr: int, nbytes: int, tag: int
) -> Tuple[bool, Optional[str]]:
    """Read back full bytes from HBM and compare against expected bijective pattern."""
    import numpy as np

    chunk = min(nbytes, VERIFY_CHUNK_BYTES)
    scratch = alloc_aligned_host_buffer(chunk)
    offset = 0
    while offset < nbytes:
        step = min(chunk, nbytes - offset)
        io.d2h(scratch, device_addr + offset, step)
        expected = make_pattern_bytes(step, tag, byte_offset=offset)
        got = scratch[:step]
        if not np.array_equal(got, expected):
            diff_idx = int(np.nonzero(got != expected)[0][0])
            abs_off = offset + diff_idx
            return (
                False,
                f"byte mismatch at offset {abs_off}/{nbytes}: "
                f"got 0x{int(got[diff_idx]):02x}, expected 0x{int(expected[diff_idx]):02x}",
            )
        offset += step
    return True, None


class RealTPUBackend:
    """Real JAX + mooncake.tpu + TransferEngine worker backend."""

    def __init__(
        self,
        *,
        local_ip: str,
        protocol: str,
        adapter_path: Optional[str],
    ):
        os.environ["MC_USE_TENT"] = "1"
        import jax
        import jax.numpy as jnp
        from jax.sharding import (
            Mesh,
            NamedSharding,
            PartitionSpec,
            SingleDeviceSharding,
        )
        import numpy as np
        from mooncake import tpu as mc_tpu

        self._jax = jax
        self._jnp = jnp
        self._Mesh = Mesh
        self._NamedSharding = NamedSharding
        self._PartitionSpec = PartitionSpec
        self._SingleDeviceSharding = SingleDeviceSharding
        self._np = np
        self._mc_tpu = mc_tpu

        self.devices = list(jax.local_devices(backend="tpu"))
        if not self.devices:
            raise RuntimeError("No local TPU devices visible to JAX")
        self.num_devices = len(self.devices)
        self.device_kind = str(self.devices[0].device_kind)
        self.jax_version = str(jax.__version__)
        self.provider, self.provider_module = load_jax_tpu_provider()
        self.adapter = mc_tpu.get_adapter(adapter_path)
        self.io = RealTPUAdapterIO(self.adapter.path)
        self.local_ip = local_ip
        self.protocol = protocol

        self._arrays: List[Any] = []
        self._all_shards: List[Any] = []
        self._registered_addrs: List[int] = []
        self.engine: Any = None
        self.rpc_port: int = 0

    def info(self) -> Dict[str, Any]:
        return {
            "backend": "real_tpu",
            "num_devices": self.num_devices,
            "device_kind": self.device_kind,
            "jax_version": self.jax_version,
            "provider_module": self.provider_module,
            "adapter_path": self.adapter.path,
        }

    def alloc_scattered_pool(
        self, num_layers: int, shard_bytes: int
    ) -> List[List[int]]:
        """Allocate `num_layers` sharded JAX arrays across all local TPU chips."""
        if shard_bytes % TILE_GROUP_BYTES != 0:
            raise ValueError(
                f"shard_bytes {shard_bytes} must be a multiple of {TILE_GROUP_BYTES}"
            )
        rows_per_shard = shard_bytes // ROW_BYTES
        mesh = self._Mesh(self._np.array(self.devices), ("x",))
        sharding = self._NamedSharding(mesh, self._PartitionSpec("x", None))

        layer_arrays = []
        for _ in range(num_layers):
            per_dev = []
            for dev in self.devices:
                with self._jax.default_device(dev):
                    z = self._jnp.zeros(
                        (rows_per_shard, ROW_FLOATS), dtype=self._jnp.float32
                    )
                per_dev.append(self._jax.device_put(z, self._SingleDeviceSharding(dev)))
            arr = self._jax.make_array_from_single_device_arrays(
                (rows_per_shard * self.num_devices, ROW_FLOATS), sharding, per_dev
            )
            layer_arrays.append(arr)
        self._jax.block_until_ready(layer_arrays)
        self._arrays.extend(layer_arrays)

        prepared = self._mc_tpu.prepare(
            layer_arrays, provider=self.provider, adapter=self.adapter
        )
        addr_grid: List[List[int]] = []
        for layer_idx, shards in enumerate(prepared):
            if len(shards) != self.num_devices:
                raise RuntimeError(
                    f"layer {layer_idx}: expected {self.num_devices} shards, got {len(shards)}"
                )
            row_addrs: List[int] = []
            for dev_idx, shard in enumerate(shards):
                if shard.size != shard_bytes:
                    raise RuntimeError(
                        f"layer {layer_idx} dev {dev_idx}: shard.size={shard.size} != "
                        f"expected {shard_bytes} (XLA tile padding mismatch)"
                    )
                if shard.fake_addr % TPU_OFFSET_ALIGNMENT != 0:
                    raise RuntimeError(
                        f"layer {layer_idx} dev {dev_idx}: fake_addr {shard.fake_addr:#x} "
                        f"not {TPU_OFFSET_ALIGNMENT}-byte aligned"
                    )
                row_addrs.append(int(shard.fake_addr))
                self._all_shards.append(shard)
            addr_grid.append(row_addrs)
        return addr_grid

    def alloc_large_buffers(
        self, large_specs: Sequence[Tuple[int, int]]
    ) -> Dict[int, List[int]]:
        """Allocate per-size contiguous HBM buffers (3 * size_bytes per caller)."""
        max_c_by_size: Dict[int, int] = {}
        for sz, conc in large_specs:
            max_c_by_size[sz] = max(max_c_by_size.get(sz, 0), conc)

        result: Dict[int, List[int]] = {}
        for sz, max_c in sorted(max_c_by_size.items()):
            buf_bytes = sz * 3  # [src_0, src_1, dst]
            rows = buf_bytes // ROW_BYTES
            arrays = []
            for caller in range(max_c):
                dev = self.devices[caller % self.num_devices]
                with self._jax.default_device(dev):
                    z = self._jnp.zeros((rows, ROW_FLOATS), dtype=self._jnp.float32)
                arr = self._jax.device_put(z, self._SingleDeviceSharding(dev))
                arrays.append(arr)
            self._jax.block_until_ready(arrays)
            self._arrays.extend(arrays)

            prepared = self._mc_tpu.prepare(
                arrays, provider=self.provider, adapter=self.adapter
            )
            addrs: List[int] = []
            for caller, shards in enumerate(prepared):
                if len(shards) != 1:
                    raise RuntimeError(
                        f"large buffer size={sz} caller={caller}: expected 1 shard, got {len(shards)}"
                    )
                shard = shards[0]
                if shard.size != buf_bytes:
                    raise RuntimeError(
                        f"large buffer size={sz} caller={caller}: shard.size={shard.size} != {buf_bytes}"
                    )
                if shard.fake_addr % TPU_OFFSET_ALIGNMENT != 0:
                    raise RuntimeError(
                        f"large buffer fake_addr {shard.fake_addr:#x} not aligned"
                    )
                addrs.append(int(shard.fake_addr))
                self._all_shards.append(shard)
            result[sz] = addrs
        return result

    def init_engine(self) -> str:
        """Initialize TransferEngine AFTER all TPU shards are exported."""
        # Ensure at least one TPU shard is exported on every visible device so
        # TENT discovers the full local TPU topology at engine construction.
        covered = {s.device for s in self._all_shards}
        if len(covered) < self.num_devices:
            anchors = []
            for idx, dev in enumerate(self.devices):
                if idx not in covered:
                    with self._jax.default_device(dev):
                        z = self._jnp.zeros(
                            (TILE_GROUP_ROWS, ROW_FLOATS), dtype=self._jnp.float32
                        )
                    anchors.append(
                        self._jax.device_put(z, self._SingleDeviceSharding(dev))
                    )
            self._jax.block_until_ready(anchors)
            self._arrays.extend(anchors)
            for per_arr in self._mc_tpu.prepare(
                anchors, provider=self.provider, adapter=self.adapter
            ):
                self._all_shards.extend(per_arr)

        from mooncake.engine import TransferEngine

        self.engine = TransferEngine()
        rc = self.engine.initialize(self.local_ip, "P2PHANDSHAKE", self.protocol, "")
        if rc != 0:
            raise RuntimeError(
                f"TransferEngine.initialize({self.local_ip!r}, 'P2PHANDSHAKE', "
                f"{self.protocol!r}, '') failed with rc={rc}"
            )
        self._mc_tpu.register_with_engine(self.engine, [self._all_shards])
        self._registered_addrs = [int(s.fake_addr) for s in self._all_shards]
        self.rpc_port = int(self.engine.get_rpc_port())
        if self.rpc_port <= 0:
            raise RuntimeError(
                f"TransferEngine returned invalid rpc_port={self.rpc_port}"
            )
        return f"{self.local_ip}:{self.rpc_port}"

    def write(self, peer: str, local_addr: int, remote_addr: int, nbytes: int) -> int:
        return int(
            self.engine.transfer_sync_write(peer, local_addr, remote_addr, nbytes)
        )

    def read(self, peer: str, local_addr: int, remote_addr: int, nbytes: int) -> int:
        return int(
            self.engine.transfer_sync_read(peer, local_addr, remote_addr, nbytes)
        )

    def batch_write(
        self,
        peer: str,
        locals_: Sequence[int],
        remotes: Sequence[int],
        lengths: Sequence[int],
    ) -> int:
        return int(
            self.engine.batch_transfer_sync_write(
                peer, list(locals_), list(remotes), list(lengths)
            )
        )

    def batch_read(
        self,
        peer: str,
        locals_: Sequence[int],
        remotes: Sequence[int],
        lengths: Sequence[int],
    ) -> int:
        return int(
            self.engine.batch_transfer_sync_read(
                peer, list(locals_), list(remotes), list(lengths)
            )
        )

    def shutdown_engine(self) -> None:
        """Unregister memory and destroy TransferEngine BEFORE unregistering TPU shards."""
        if self.engine is not None:
            for addr in reversed(self._registered_addrs):
                try:
                    self.engine.unregister_memory(addr)
                except Exception:
                    pass
            self._registered_addrs.clear()
            self.engine = None
            gc.collect()

    def close(self) -> None:
        self.shutdown_engine()
        if self._all_shards:
            try:
                self._mc_tpu.unregister(self._all_shards, adapter=self.adapter)
            except Exception:
                pass
            self._all_shards.clear()
        self._arrays.clear()
        gc.collect()


class _FakeTCPServer:
    """In-memory TCP server simulating remote HBM for unit testing without TPUs."""

    def __init__(self, buffers: Dict[int, bytearray], lock: threading.Lock):
        self._buffers = buffers
        self._lock = lock
        self._srv, self.port = create_listen_socket(0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _find_buf(self, addr: int, nbytes: int) -> Tuple[bytearray, int]:
        for base, buf in self._buffers.items():
            if base <= addr and addr + nbytes <= base + len(buf):
                return buf, addr - base
        raise KeyError(f"unknown fake HBM range {addr:#x}+{nbytes}")

    def _serve(self) -> None:
        self._srv.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._handle_conn, args=(conn,), daemon=True
            ).start()

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            data = conn.recv(rem)
            if not data:
                raise EOFError("short read")
            chunks.append(data)
            rem -= len(data)
        return b"".join(chunks)

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            while True:
                hdr_len_bytes = self._recv_exact(conn, 4)
                hdr_len = int.from_bytes(hdr_len_bytes, "big")
                hdr = json.loads(self._recv_exact(conn, hdr_len).decode("utf-8"))
                op = hdr["op"]
                addr = int(hdr["addr"])
                nbytes = int(hdr["len"])
                if op == "W":
                    payload = self._recv_exact(conn, nbytes)
                    with self._lock:
                        buf, off = self._find_buf(addr, nbytes)
                        buf[off : off + nbytes] = payload
                    conn.sendall(b"\x00")
                elif op == "R":
                    with self._lock:
                        buf, off = self._find_buf(addr, nbytes)
                        payload = bytes(buf[off : off + nbytes])
                    conn.sendall(b"\x00" + payload)
        except (EOFError, OSError, KeyError):
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class FakeTPUBackend:
    """Test-only in-memory backend exercising full subprocess, TCP, and verify paths."""

    def __init__(self, *, local_ip: str, protocol: str, num_devices: int = 4):
        self.local_ip = local_ip
        self.protocol = protocol
        self.num_devices = num_devices
        self._next_addr = 0x10000000
        self._buffers: Dict[int, bytearray] = {}
        self._lock = threading.Lock()
        self._tasks_total = 0
        self._server: Optional[_FakeTCPServer] = None
        self.rpc_port = 0
        self._stats_written = False
        self._corrupt_once = (
            os.environ.get("TPU_STAGING_BENCH_TEST_INJECT_CORRUPT", "") == "1"
        )
        self._corrupted = False
        self.io = self

    def info(self) -> Dict[str, Any]:
        return {
            "backend": "fake_test",
            "num_devices": self.num_devices,
            "device_kind": "FakeTPU-Test",
            "jax_version": "0.0-test",
            "provider_module": "fake",
            "adapter_path": "fake",
        }

    def _alloc(self, nbytes: int) -> int:
        base = self._next_addr
        self._next_addr += round_up(nbytes, 1 << 20)
        self._buffers[base] = bytearray(nbytes)
        return base

    def _find_buf(self, addr: int, nbytes: int) -> Tuple[bytearray, int]:
        for base, buf in self._buffers.items():
            if base <= addr and addr + nbytes <= base + len(buf):
                return buf, addr - base
        raise KeyError(f"unknown local fake HBM range {addr:#x}+{nbytes}")

    def d2h(self, host_buf: Any, device_addr: int, nbytes: int) -> None:
        assert device_addr % TPU_OFFSET_ALIGNMENT == 0
        with self._lock:
            buf, off = self._find_buf(device_addr, nbytes)
            host_buf[:nbytes] = memoryview(buf)[off : off + nbytes]

    def h2d(self, device_addr: int, host_buf: Any, nbytes: int) -> None:
        assert device_addr % TPU_OFFSET_ALIGNMENT == 0
        with self._lock:
            buf, off = self._find_buf(device_addr, nbytes)
            buf[off : off + nbytes] = bytes(memoryview(host_buf)[:nbytes])

    def alloc_scattered_pool(
        self, num_layers: int, shard_bytes: int
    ) -> List[List[int]]:
        return [
            [self._alloc(shard_bytes) for _ in range(self.num_devices)]
            for _ in range(num_layers)
        ]

    def alloc_large_buffers(
        self, large_specs: Sequence[Tuple[int, int]]
    ) -> Dict[int, List[int]]:
        max_c_by_size: Dict[int, int] = {}
        for sz, conc in large_specs:
            max_c_by_size[sz] = max(max_c_by_size.get(sz, 0), conc)
        return {
            sz: [self._alloc(sz * 3) for _ in range(max_c)]
            for sz, max_c in sorted(max_c_by_size.items())
        }

    def init_engine(self) -> str:
        self._server = _FakeTCPServer(self._buffers, self._lock)
        self.rpc_port = self._server.port
        return f"{self.local_ip}:{self.rpc_port}"

    def _xfer_one(
        self, peer: str, op: str, local_addr: int, remote_addr: int, nbytes: int
    ) -> int:
        if (
            local_addr % TPU_OFFSET_ALIGNMENT != 0
            or remote_addr % TPU_OFFSET_ALIGNMENT != 0
        ):
            return -1
        host, port_s = peer.rsplit(":", 1)
        hdr = json.dumps({"op": op, "addr": remote_addr, "len": nbytes}).encode("utf-8")
        with socket.create_connection((host, int(port_s)), timeout=10.0) as sock:
            if op == "W":
                with self._lock:
                    buf, off = self._find_buf(local_addr, nbytes)
                    payload = bytearray(buf[off : off + nbytes])
                    if self._corrupt_once and not self._corrupted:
                        payload[0] ^= 0xFF
                        self._corrupted = True
                sock.sendall(len(hdr).to_bytes(4, "big") + hdr + payload)
                ack = sock.recv(1)
                rc = 0 if ack == b"\x00" else -1
            else:
                sock.sendall(len(hdr).to_bytes(4, "big") + hdr)
                ack = sock.recv(1)
                if ack != b"\x00":
                    return -1
                chunks = []
                rem = nbytes
                while rem > 0:
                    data = sock.recv(rem)
                    if not data:
                        return -1
                    chunks.append(data)
                    rem -= len(data)
                payload = bytearray(b"".join(chunks))
                if self._corrupt_once and not self._corrupted:
                    payload[0] ^= 0xFF
                    self._corrupted = True
                with self._lock:
                    buf, off = self._find_buf(local_addr, nbytes)
                    buf[off : off + nbytes] = payload
                rc = 0
        with self._lock:
            self._tasks_total += 1
        return rc

    def write(self, peer: str, local_addr: int, remote_addr: int, nbytes: int) -> int:
        return self._xfer_one(peer, "W", local_addr, remote_addr, nbytes)

    def read(self, peer: str, local_addr: int, remote_addr: int, nbytes: int) -> int:
        return self._xfer_one(peer, "R", local_addr, remote_addr, nbytes)

    def batch_write(
        self,
        peer: str,
        locals_: Sequence[int],
        remotes: Sequence[int],
        lengths: Sequence[int],
    ) -> int:
        for l_addr, r_addr, n in zip(locals_, remotes, lengths):
            rc = self._xfer_one(peer, "W", l_addr, r_addr, n)
            if rc != 0:
                return rc
        return 0

    def batch_read(
        self,
        peer: str,
        locals_: Sequence[int],
        remotes: Sequence[int],
        lengths: Sequence[int],
    ) -> int:
        for l_addr, r_addr, n in zip(locals_, remotes, lengths):
            rc = self._xfer_one(peer, "R", l_addr, r_addr, n)
            if rc != 0:
                return rc
        return 0

    def shutdown_engine(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
        stats_path = os.environ.get("MC_TENT_STAGING_STATS_FILE")
        if stats_path and not self._stats_written:
            self._stats_written = True
            conf = load_tent_conf_from_env() or {}
            staging = (
                conf.get("staging", {}) if isinstance(conf.get("staging"), dict) else {}
            )
            record = {
                "chunk_size": int(staging.get("chunk_size", 4194304)),
                "chunk_count": int(staging.get("chunk_count", 256)),
                "worker_count": int(staging.get("worker_count", 32)),
                "max_buffers_per_task": int(staging.get("max_buffers_per_task", 16)),
                "tasks_total": int(self._tasks_total),
                "reserve_retries": 0,
                "local_retries": 0,
                "remote_retries": 0,
                "reserve_wait_us": 0,
            }
            with open(stats_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.shutdown_engine()
        self._buffers.clear()


# --- Worker Subprocess Logic (Target & Initiator) -----------------------------


def _make_worker_backend(
    local_ip: str, protocol: str, adapter_path: Optional[str], use_fake: bool
) -> Any:
    if use_fake:
        num_dev = int(os.environ.get("TPU_STAGING_BENCH_TEST_NUM_DEVICES", "4"))
        return FakeTPUBackend(local_ip=local_ip, protocol=protocol, num_devices=num_dev)
    return RealTPUBackend(
        local_ip=local_ip, protocol=protocol, adapter_path=adapter_path
    )


def _init_scattered_sources(
    io: Any,
    addr_grid: List[List[int]],
    plan: ScatteredSlotPlan,
    role: str,
) -> None:
    """Fill src_0 and src_1 slots across all callers/layers/chips in parallel."""
    # role == "initiator" fills local_src0/local_src1 (used for WRITE).
    # role == "target" fills remote_src0/remote_src1 (used for READ).
    is_target = role == "target"

    def fill_device(dev_idx: int) -> None:
        for caller in range(plan.max_concurrency):
            for entry in plan.caller_blocks[caller]:
                layer, dev, loc_s0, loc_s1, _loc_dst, rem_s0, rem_s1, _rem_dst = entry
                if dev != dev_idx:
                    continue
                base = addr_grid[layer][dev]
                s0_off = rem_s0 if is_target else loc_s0
                s1_off = rem_s1 if is_target else loc_s1
                src_side = "read" if is_target else "write"
                tag0 = compute_pattern_tag(
                    "scattered", src_side, "p0", caller, layer, dev
                )
                tag1 = compute_pattern_tag(
                    "scattered", src_side, "p1", caller, layer, dev
                )
                fill_device_pattern(io, base + s0_off, plan.slot_stride, tag0)
                fill_device_pattern(io, base + s1_off, plan.slot_stride, tag1)

    with ThreadPoolExecutor(max_workers=plan.num_devices) as pool:
        futs = [pool.submit(fill_device, d) for d in range(plan.num_devices)]
        for f in futs:
            f.result()


def _init_large_sources(
    io: Any,
    large_addrs: Dict[int, List[int]],
    role: str,
    num_devices: int,
) -> None:
    """Fill src_0 (offset 0) and src_1 (offset sz) for all large buffers."""
    src_side = "read" if role == "target" else "write"

    def fill_one(sz: int, caller: int, base: int) -> None:
        tag0 = compute_pattern_tag("large", src_side, "p0", sz, caller)
        tag1 = compute_pattern_tag("large", src_side, "p1", sz, caller)
        fill_device_pattern(io, base, sz, tag0)
        fill_device_pattern(io, base + sz, sz, tag1)

    with ThreadPoolExecutor(max_workers=max(1, num_devices)) as pool:
        futs = []
        for sz, addrs in large_addrs.items():
            for caller, base in enumerate(addrs):
                futs.append(pool.submit(fill_one, sz, caller, base))
        for f in futs:
            f.result()


def _poison_scattered_dst(
    io: Any,
    addr_grid: List[List[int]],
    plan: ScatteredSlotPlan,
    concurrency: int,
    block_size: int,
    role: str,
    poison_nonce: int,
) -> None:
    is_target = role == "target"

    def poison_dev(dev_idx: int) -> None:
        for caller in range(concurrency):
            for entry in plan.caller_blocks[caller]:
                layer, dev, _ls0, _ls1, loc_dst, _rs0, _rs1, rem_dst = entry
                if dev != dev_idx:
                    continue
                base = addr_grid[layer][dev]
                dst_off = rem_dst if is_target else loc_dst
                ptag = compute_pattern_tag("poison", poison_nonce, caller, layer, dev)
                fill_device_pattern(io, base + dst_off, block_size, ptag)

    with ThreadPoolExecutor(max_workers=plan.num_devices) as pool:
        futs = [pool.submit(poison_dev, d) for d in range(plan.num_devices)]
        for f in futs:
            f.result()


def _verify_scattered_dst(
    io: Any,
    addr_grid: List[List[int]],
    plan: ScatteredSlotPlan,
    concurrency: int,
    block_size: int,
    direction: str,
    phase: str,
    role: str,
) -> Tuple[bool, Optional[str]]:
    is_target = role == "target"

    def verify_dev(dev_idx: int) -> Optional[str]:
        for caller in range(concurrency):
            for entry in plan.caller_blocks[caller]:
                layer, dev, _ls0, _ls1, loc_dst, _rs0, _rs1, rem_dst = entry
                if dev != dev_idx:
                    continue
                base = addr_grid[layer][dev]
                dst_off = rem_dst if is_target else loc_dst
                expected_tag = compute_pattern_tag(
                    "scattered", direction, phase, caller, layer, dev
                )
                ok, err = verify_device_pattern(
                    io, base + dst_off, block_size, expected_tag
                )
                if not ok:
                    return (
                        f"scattered {direction} {phase} caller={caller} "
                        f"layer={layer} dev={dev} block={block_size}: {err}"
                    )
        return None

    with ThreadPoolExecutor(max_workers=plan.num_devices) as pool:
        futs = [pool.submit(verify_dev, d) for d in range(plan.num_devices)]
        for f in futs:
            err = f.result()
            if err is not None:
                return False, err
    return True, None


def _poison_large_dst(
    io: Any,
    large_addrs: Dict[int, List[int]],
    size_bytes: int,
    concurrency: int,
    num_devices: int,
    poison_nonce: int,
) -> None:
    addrs = large_addrs[size_bytes]

    def poison_one(caller: int) -> None:
        ptag = compute_pattern_tag("poison_large", poison_nonce, size_bytes, caller)
        fill_device_pattern(io, addrs[caller] + 2 * size_bytes, size_bytes, ptag)

    with ThreadPoolExecutor(max_workers=max(1, num_devices)) as pool:
        futs = [pool.submit(poison_one, c) for c in range(concurrency)]
        for f in futs:
            f.result()


def _verify_large_dst(
    io: Any,
    large_addrs: Dict[int, List[int]],
    size_bytes: int,
    concurrency: int,
    direction: str,
    phase: str,
    num_devices: int,
) -> Tuple[bool, Optional[str]]:
    addrs = large_addrs[size_bytes]

    def verify_one(caller: int) -> Optional[str]:
        expected_tag = compute_pattern_tag(
            "large", direction, phase, size_bytes, caller
        )
        ok, err = verify_device_pattern(
            io, addrs[caller] + 2 * size_bytes, size_bytes, expected_tag
        )
        if not ok:
            return f"large {direction} {phase} size={size_bytes} caller={caller}: {err}"
        return None

    with ThreadPoolExecutor(max_workers=max(1, num_devices)) as pool:
        futs = [pool.submit(verify_one, c) for c in range(concurrency)]
        for f in futs:
            err = f.result()
            if err is not None:
                return False, err
    return True, None


def run_target_worker(args: argparse.Namespace) -> int:
    """Target worker subprocess: owns target HBM & TransferEngine for 1 point."""
    cfg = json.loads(args.worker_config_json)
    local_ip = cfg["local_ip"]
    protocol = cfg["protocol"]
    layers = int(cfg["layers"])
    scattered_sizes = [int(x) for x in cfg["scattered_sizes"]]
    scattered_concurrencies = [int(x) for x in cfg["scattered_concurrencies"]]
    large_specs = [(int(s), int(c)) for s, c in cfg["large_specs"]]
    use_fake = bool(cfg.get("use_fake_backend", False))
    adapter_path = cfg.get("adapter")

    backend = _make_worker_backend(local_ip, protocol, adapter_path, use_fake)
    srv: Optional[socket.socket] = None
    channel: Optional[Channel] = None
    try:
        plan: Optional[ScatteredSlotPlan] = None
        addr_grid: List[List[int]] = []
        if scattered_sizes and scattered_concurrencies and layers > 0:
            slot_stride = round_up(max(scattered_sizes), TILE_GROUP_BYTES)
            max_c = max(scattered_concurrencies)
            plan = build_scattered_slot_plan(
                layers, backend.num_devices, max_c, slot_stride
            )
            shard_bytes = plan.total_slots_per_shard * plan.slot_stride
            addr_grid = backend.alloc_scattered_pool(layers, shard_bytes)

        large_addrs = backend.alloc_large_buffers(large_specs) if large_specs else {}

        engine_endpoint = backend.init_engine()

        if plan is not None:
            _init_scattered_sources(backend.io, addr_grid, plan, role="target")
        if large_addrs:
            _init_large_sources(
                backend.io, large_addrs, role="target", num_devices=backend.num_devices
            )

        srv, worker_port = create_listen_socket(0)
        # Notify target parent via ready_fd pipe.
        ready_msg = {
            "ok": True,
            "worker_port": worker_port,
            "engine_endpoint": engine_endpoint,
            "tpu_info": backend.info(),
        }
        with os.fdopen(args.ready_fd, "w", encoding="utf-8") as ready_pipe:
            ready_pipe.write(json.dumps(ready_msg) + "\n")
            ready_pipe.flush()

        srv.settimeout(300.0)
        conn, _ = srv.accept()
        srv.close()
        srv = None
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(None)
        channel = Channel(
            conn.makefile("r", encoding="utf-8"),
            conn.makefile("w", encoding="utf-8"),
            sock=conn,
        )

        # Send remote buffer tables to initiator worker.
        channel.send(
            op="ready",
            engine_endpoint=engine_endpoint,
            tpu_info=backend.info(),
            scattered_addrs=addr_grid,
            large_addrs={str(k): v for k, v in large_addrs.items()},
        )

        while True:
            try:
                msg = channel.recv()
            except EOFError:
                break
            op = msg.get("op")
            if op == "exit":
                channel.send(ok=True)
                break
            if op == "poison_scattered":
                assert plan is not None
                _poison_scattered_dst(
                    backend.io,
                    addr_grid,
                    plan,
                    int(msg["concurrency"]),
                    int(msg["block_size"]),
                    role="target",
                    poison_nonce=int(msg["nonce"]),
                )
                channel.send(ok=True)
            elif op == "verify_scattered":
                assert plan is not None
                ok, err = _verify_scattered_dst(
                    backend.io,
                    addr_grid,
                    plan,
                    int(msg["concurrency"]),
                    int(msg["block_size"]),
                    str(msg["direction"]),
                    str(msg["phase"]),
                    role="target",
                )
                channel.send(ok=ok, error=err)
            elif op == "poison_large":
                _poison_large_dst(
                    backend.io,
                    large_addrs,
                    int(msg["size_bytes"]),
                    int(msg["concurrency"]),
                    backend.num_devices,
                    poison_nonce=int(msg["nonce"]),
                )
                channel.send(ok=True)
            elif op == "verify_large":
                ok, err = _verify_large_dst(
                    backend.io,
                    large_addrs,
                    int(msg["size_bytes"]),
                    int(msg["concurrency"]),
                    str(msg["direction"]),
                    str(msg["phase"]),
                    backend.num_devices,
                )
                channel.send(ok=ok, error=err)
            else:
                channel.send(ok=False, error=f"unknown worker op: {op!r}")
        return 0
    finally:
        if channel is not None:
            channel.close()
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        backend.close()


def _run_concurrent_phase(
    *,
    concurrency: int,
    iters: int,
    submit_fn: Any,
    use_alternating_src: bool,
) -> Tuple[List[float], float, int, Optional[str]]:
    """Run `iters` back-to-back iterations across `concurrency` threads.

    All threads launch together at a start barrier so all callers continuously
    pressure ProxyManager in parallel. When `use_alternating_src` is True,
    iterations alternate source slots such that the final iteration ALWAYS uses
    slot 1 (`p1`), proving timed iterations actually overwrote warmup (`p0`).
    """
    start_holder = [0.0]

    def _mark_start() -> None:
        start_holder[0] = time.perf_counter()

    barrier = threading.Barrier(concurrency, action=_mark_start)

    def worker(caller: int) -> Tuple[List[float], float, int, Optional[str]]:
        lats_us: List[float] = []
        errs = 0
        first_err: Optional[str] = None
        barrier.wait()
        for i in range(iters):
            if use_alternating_src:
                # Guarantee final iteration (i == iters - 1) uses src_idx = 1.
                src_idx = 1 if (iters - 1 - i) % 2 == 0 else 0
            else:
                src_idx = 0
            t0 = time.perf_counter()
            try:
                rc = submit_fn(caller, src_idx)
            except Exception as exc:
                rc = -1
                if first_err is None:
                    first_err = f"caller {caller} iter {i} raised: {exc}"
            t1 = time.perf_counter()
            if rc != 0:
                errs += 1
                if first_err is None:
                    first_err = f"caller {caller} iter {i} transfer rc={rc}"
            lats_us.append((t1 - t0) * 1e6)
        return lats_us, time.perf_counter(), errs, first_err

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, c) for c in range(concurrency)]
        all_lats_us: List[float] = []
        max_end = 0.0
        total_errs = 0
        first_err: Optional[str] = None
        for f in futures:
            lats, end_t, errs, err_msg = f.result()
            all_lats_us.extend(lats)
            if end_t > max_end:
                max_end = end_t
            total_errs += errs
            if first_err is None and err_msg is not None:
                first_err = err_msg

    wall_s = max(max_end - start_holder[0], 1e-9)
    return all_lats_us, wall_s, total_errs, first_err


def _summarize_case(
    *,
    workload: str,
    case_name: str,
    direction: str,
    concurrency: int,
    block_size_bytes: int,
    blocks_per_batch: int,
    warmup: int,
    iters: int,
    lats_us: Sequence[float],
    wall_s: float,
    verified_warmup: bool,
    verified_final: bool,
    errors: int,
    error_detail: Optional[str],
) -> Dict[str, Any]:
    bytes_per_batch = block_size_bytes * blocks_per_batch
    total_bytes = bytes_per_batch * concurrency * iters
    agg_gbps = (total_bytes / wall_s) / 1e9 if wall_s > 0 else 0.0
    verified = bool(verified_warmup and verified_final)
    return {
        "workload": workload,
        "case": case_name,
        "direction": direction,
        "concurrency": concurrency,
        "block_size_bytes": block_size_bytes,
        "blocks_per_batch": blocks_per_batch,
        "bytes_per_batch": bytes_per_batch,
        "warmup": warmup,
        "iters": iters,
        "total_bytes": total_bytes,
        "wall_s": round(wall_s, 6),
        "agg_gbps": round(agg_gbps, 4),
        "p50_us": round(percentile(lats_us, 50.0), 2),
        "p95_us": round(percentile(lats_us, 95.0), 2),
        "p99_us": round(percentile(lats_us, 99.0), 2),
        "min_us": round(min(lats_us), 2) if lats_us else 0.0,
        "max_us": round(max(lats_us), 2) if lats_us else 0.0,
        "mean_us": round(sum(lats_us) / len(lats_us), 2) if lats_us else 0.0,
        "verified_warmup": verified_warmup,
        "verified_final": verified_final,
        "verified": verified,
        "errors": int(errors),
        "error_detail": error_detail,
    }


def run_initiator_worker(args: argparse.Namespace) -> int:
    """Initiator worker subprocess: runs Workloads A & B for 1 config point."""
    cfg = json.loads(args.worker_config_json)
    local_ip = cfg["local_ip"]
    target_ip = cfg["target_ip"]
    protocol = cfg["protocol"]
    layers = int(cfg["layers"])
    scattered_sizes = [int(x) for x in cfg["scattered_sizes"]]
    scattered_concurrencies = [int(x) for x in cfg["scattered_concurrencies"]]
    large_specs = [(int(s), int(c)) for s, c in cfg["large_specs"]]
    directions = list(cfg["directions"])
    warmup = int(cfg["warmup"])
    iters = int(cfg["iters"])
    use_fake = bool(cfg.get("use_fake_backend", False))
    allow_loopback = bool(cfg.get("allow_loopback_for_test", False))
    adapter_path = cfg.get("adapter")
    fail_fast = bool(cfg.get("fail_fast", True))

    backend = _make_worker_backend(local_ip, protocol, adapter_path, use_fake)
    channel: Optional[Channel] = None
    workloads: List[Dict[str, Any]] = []
    init_endpoint = ""
    target_endpoint = ""
    target_tpu_info: Dict[str, Any] = {}
    worker_error: Optional[str] = None
    nonce = 1

    try:
        plan: Optional[ScatteredSlotPlan] = None
        local_grid: List[List[int]] = []
        if scattered_sizes and scattered_concurrencies and layers > 0:
            slot_stride = round_up(max(scattered_sizes), TILE_GROUP_BYTES)
            max_c = max(scattered_concurrencies)
            plan = build_scattered_slot_plan(
                layers, backend.num_devices, max_c, slot_stride
            )
            shard_bytes = plan.total_slots_per_shard * plan.slot_stride
            local_grid = backend.alloc_scattered_pool(layers, shard_bytes)

        local_large = backend.alloc_large_buffers(large_specs) if large_specs else {}
        init_endpoint = backend.init_engine()
        validate_endpoint_ip(
            init_endpoint,
            expected_ip=local_ip,
            other_ip=target_ip,
            role="initiator",
            allow_loopback_for_test=allow_loopback,
        )

        if plan is not None:
            _init_scattered_sources(backend.io, local_grid, plan, role="initiator")
        if local_large:
            _init_large_sources(
                backend.io,
                local_large,
                role="initiator",
                num_devices=backend.num_devices,
            )

        sock = connect_tcp_with_retry(args.worker_target, timeout_s=120.0)
        channel = Channel(
            sock.makefile("r", encoding="utf-8"),
            sock.makefile("w", encoding="utf-8"),
            sock=sock,
        )
        ready = channel.recv()
        if ready.get("op") != "ready":
            raise RuntimeError(f"unexpected target worker handshake: {ready}")
        target_endpoint = str(ready["engine_endpoint"])
        target_tpu_info = dict(ready["tpu_info"])
        remote_grid: List[List[int]] = ready["scattered_addrs"]
        remote_large: Dict[int, List[int]] = {
            int(k): [int(a) for a in v] for k, v in ready["large_addrs"].items()
        }

        validate_endpoint_ip(
            target_endpoint,
            expected_ip=target_ip,
            other_ip=local_ip,
            role="target",
            allow_loopback_for_test=allow_loopback,
        )
        if target_tpu_info.get("num_devices") != backend.num_devices:
            raise RuntimeError(
                f"TPU device count mismatch: initiator={backend.num_devices}, "
                f"target={target_tpu_info.get('num_devices')}"
            )

        # --- Workload A: Scattered PagedAttention KV Batches ---
        if plan is not None:
            blocks_per_batch = plan.num_layers * plan.num_devices
            for block_size in scattered_sizes:
                if block_size % TPU_OFFSET_ALIGNMENT != 0:
                    raise ValueError(
                        f"scattered block_size {block_size} must be 32-byte aligned"
                    )
                lengths = [block_size] * blocks_per_batch
                for concurrency in scattered_concurrencies:
                    for direction in directions:
                        nonce += 1
                        case_name = (
                            f"scattered_{human_bytes_compact(block_size)}_"
                            f"{blocks_per_batch}blk_c{concurrency}_{direction}"
                        )
                        # Precompute address lists per (caller, src_idx) outside timing!
                        # WRITE: local_src -> remote_dst
                        # READ:  remote_src -> local_dst (TransferEnginePy read: buffers=local, peer=remote)
                        caller_addrs: List[
                            Tuple[
                                Tuple[List[int], List[int]], Tuple[List[int], List[int]]
                            ]
                        ] = []
                        for caller in range(concurrency):
                            l0, r0, l1, r1 = [], [], [], []
                            for (
                                layer,
                                dev,
                                ls0,
                                ls1,
                                ldst,
                                rs0,
                                rs1,
                                rdst,
                            ) in plan.caller_blocks[caller]:
                                lb = local_grid[layer][dev]
                                rb = remote_grid[layer][dev]
                                if direction == "write":
                                    l0.append(lb + ls0)
                                    r0.append(rb + rdst)
                                    l1.append(lb + ls1)
                                    r1.append(rb + rdst)
                                else:
                                    l0.append(lb + ldst)
                                    r0.append(rb + rs0)
                                    l1.append(lb + ldst)
                                    r1.append(rb + rs1)
                            caller_addrs.append(((l0, r0), (l1, r1)))

                        def submit_scattered(
                            caller: int,
                            src_idx: int,
                            _addrs=caller_addrs,
                            _lens=lengths,
                            _dir=direction,
                        ) -> int:
                            locs, rems = _addrs[caller][src_idx]
                            if _dir == "write":
                                return backend.batch_write(
                                    target_endpoint, locs, rems, _lens
                                )
                            return backend.batch_read(
                                target_endpoint, locs, rems, _lens
                            )

                        # 1. Poison destination HBM outside timing.
                        if direction == "write":
                            ack = channel.call(
                                "poison_scattered",
                                concurrency=concurrency,
                                block_size=block_size,
                                nonce=nonce,
                            )
                            if not ack.get("ok"):
                                raise RuntimeError(
                                    f"target poison_scattered failed: {ack}"
                                )
                        else:
                            _poison_scattered_dst(
                                backend.io,
                                local_grid,
                                plan,
                                concurrency,
                                block_size,
                                role="initiator",
                                poison_nonce=nonce,
                            )

                        # 2. Warmup with src_idx=0 (p0) + FULL byte verification.
                        _, _, w_errs, w_err_detail = _run_concurrent_phase(
                            concurrency=concurrency,
                            iters=warmup,
                            submit_fn=submit_scattered,
                            use_alternating_src=False,
                        )
                        if direction == "write":
                            v_res = channel.call(
                                "verify_scattered",
                                concurrency=concurrency,
                                block_size=block_size,
                                direction=direction,
                                phase="p0",
                            )
                            ver_warm = bool(v_res.get("ok"))
                            ver_warm_err = v_res.get("error")
                        else:
                            ver_warm, ver_warm_err = _verify_scattered_dst(
                                backend.io,
                                local_grid,
                                plan,
                                concurrency,
                                block_size,
                                direction=direction,
                                phase="p0",
                                role="initiator",
                            )

                        # 3. Timed iterations alternating p0/p1 (ending with p1) + FULL verification.
                        lats_us, wall_s, t_errs, t_err_detail = _run_concurrent_phase(
                            concurrency=concurrency,
                            iters=iters,
                            submit_fn=submit_scattered,
                            use_alternating_src=True,
                        )
                        if direction == "write":
                            v_res2 = channel.call(
                                "verify_scattered",
                                concurrency=concurrency,
                                block_size=block_size,
                                direction=direction,
                                phase="p1",
                            )
                            ver_final = bool(v_res2.get("ok"))
                            ver_final_err = v_res2.get("error")
                        else:
                            ver_final, ver_final_err = _verify_scattered_dst(
                                backend.io,
                                local_grid,
                                plan,
                                concurrency,
                                block_size,
                                direction=direction,
                                phase="p1",
                                role="initiator",
                            )

                        total_errs = w_errs + t_errs
                        if not ver_warm:
                            total_errs += 1
                        if not ver_final:
                            total_errs += 1
                        err_detail = (
                            w_err_detail
                            or ver_warm_err
                            or t_err_detail
                            or ver_final_err
                        )
                        rec = _summarize_case(
                            workload="scattered",
                            case_name=case_name,
                            direction=direction,
                            concurrency=concurrency,
                            block_size_bytes=block_size,
                            blocks_per_batch=blocks_per_batch,
                            warmup=warmup,
                            iters=iters,
                            lats_us=lats_us,
                            wall_s=wall_s,
                            verified_warmup=ver_warm,
                            verified_final=ver_final,
                            errors=total_errs,
                            error_detail=err_detail,
                        )
                        workloads.append(rec)
                        if total_errs > 0 and fail_fast:
                            raise RuntimeError(
                                f"case {case_name} failed (errors={total_errs}): {err_detail}"
                            )

        # --- Workload B: Large Contiguous Transfers ---
        for size_bytes, concurrency in large_specs:
            for direction in directions:
                nonce += 1
                case_name = f"large_{human_bytes_compact(size_bytes)}_c{concurrency}_{direction}"
                l_bases = local_large[size_bytes]
                r_bases = remote_large[size_bytes]

                def submit_large(
                    caller: int,
                    src_idx: int,
                    _lb=l_bases,
                    _rb=r_bases,
                    _sz=size_bytes,
                    _dir=direction,
                ) -> int:
                    src_off = 0 if src_idx == 0 else _sz
                    dst_off = 2 * _sz
                    if _dir == "write":
                        return backend.write(
                            target_endpoint,
                            _lb[caller] + src_off,
                            _rb[caller] + dst_off,
                            _sz,
                        )
                    return backend.read(
                        target_endpoint,
                        _lb[caller] + dst_off,
                        _rb[caller] + src_off,
                        _sz,
                    )

                # 1. Poison destination HBM outside timing.
                if direction == "write":
                    ack = channel.call(
                        "poison_large",
                        size_bytes=size_bytes,
                        concurrency=concurrency,
                        nonce=nonce,
                    )
                    if not ack.get("ok"):
                        raise RuntimeError(f"target poison_large failed: {ack}")
                else:
                    _poison_large_dst(
                        backend.io,
                        local_large,
                        size_bytes,
                        concurrency,
                        backend.num_devices,
                        poison_nonce=nonce,
                    )

                # 2. Warmup with p0 + FULL verification.
                _, _, w_errs, w_err_detail = _run_concurrent_phase(
                    concurrency=concurrency,
                    iters=warmup,
                    submit_fn=submit_large,
                    use_alternating_src=False,
                )
                if direction == "write":
                    v_res = channel.call(
                        "verify_large",
                        size_bytes=size_bytes,
                        concurrency=concurrency,
                        direction=direction,
                        phase="p0",
                    )
                    ver_warm = bool(v_res.get("ok"))
                    ver_warm_err = v_res.get("error")
                else:
                    ver_warm, ver_warm_err = _verify_large_dst(
                        backend.io,
                        local_large,
                        size_bytes,
                        concurrency,
                        direction=direction,
                        phase="p0",
                        num_devices=backend.num_devices,
                    )

                # 3. Timed iterations alternating p0/p1 (ending with p1) + FULL verification.
                lats_us, wall_s, t_errs, t_err_detail = _run_concurrent_phase(
                    concurrency=concurrency,
                    iters=iters,
                    submit_fn=submit_large,
                    use_alternating_src=True,
                )
                if direction == "write":
                    v_res2 = channel.call(
                        "verify_large",
                        size_bytes=size_bytes,
                        concurrency=concurrency,
                        direction=direction,
                        phase="p1",
                    )
                    ver_final = bool(v_res2.get("ok"))
                    ver_final_err = v_res2.get("error")
                else:
                    ver_final, ver_final_err = _verify_large_dst(
                        backend.io,
                        local_large,
                        size_bytes,
                        concurrency,
                        direction=direction,
                        phase="p1",
                        num_devices=backend.num_devices,
                    )

                total_errs = w_errs + t_errs
                if not ver_warm:
                    total_errs += 1
                if not ver_final:
                    total_errs += 1
                err_detail = (
                    w_err_detail or ver_warm_err or t_err_detail or ver_final_err
                )
                rec = _summarize_case(
                    workload="large",
                    case_name=case_name,
                    direction=direction,
                    concurrency=concurrency,
                    block_size_bytes=size_bytes,
                    blocks_per_batch=1,
                    warmup=warmup,
                    iters=iters,
                    lats_us=lats_us,
                    wall_s=wall_s,
                    verified_warmup=ver_warm,
                    verified_final=ver_final,
                    errors=total_errs,
                    error_detail=err_detail,
                )
                workloads.append(rec)
                if total_errs > 0 and fail_fast:
                    raise RuntimeError(
                        f"case {case_name} failed (errors={total_errs}): {err_detail}"
                    )

    except Exception as exc:
        worker_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc(file=sys.stderr)
    finally:
        # Teardown order:
        # 1. Destroy initiator TransferEngine FIRST so all remote stage pins on
        #    target are released before target tears down its ProxyManager.
        backend.shutdown_engine()
        # 2. Tell target worker to exit cleanly.
        if channel is not None:
            try:
                channel.call("exit")
            except (EOFError, OSError):
                pass
            channel.close()
        # 3. Unregister initiator TPU shards.
        backend.close()

        result_payload = {
            "initiator_engine_endpoint": init_endpoint,
            "target_engine_endpoint": target_endpoint,
            "initiator_tpu": backend.info(),
            "target_tpu": target_tpu_info,
            "workloads": workloads,
            "error": worker_error,
        }
        with open(args.result_file, "w", encoding="utf-8") as fh:
            json.dump(result_payload, fh, indent=2)

    return 0 if worker_error is None else 1


# --- Parent Process Orchestration (Target & Initiator) ------------------------


def _terminate_proc(proc: Optional[Any], timeout_s: float = 30.0) -> int:
    if proc is None:
        return 0
    if proc.poll() is None:
        try:
            return proc.wait(timeout=timeout_s)
        except Exception:
            try:
                proc.terminate()
                return proc.wait(timeout=10.0)
            except Exception:
                proc.kill()
                return proc.wait()
    return int(proc.returncode or 0)


def run_target_parent(args: argparse.Namespace) -> int:
    """Target parent process (NO jax/mooncake imports): spawns 1 worker per point."""
    import subprocess

    listen_port = int(args.listen_port)
    env_tent_conf = load_tent_conf_from_env()
    local_hostname = socket.gethostname()
    local_megascale = collect_nonempty_megascale_env()
    local_force_tcp = bool(os.environ.get("MC_FORCE_TCP"))

    srv, bound_port = create_listen_socket(listen_port)
    print(
        f"target-parent: listening on port {bound_port} (hostname={local_hostname})",
        flush=True,
    )
    conn: Optional[socket.socket] = None
    channel: Optional[Channel] = None
    active_proc: Optional[subprocess.Popen[Any]] = None
    active_tmpdir: Optional[str] = None
    active_stats_path: Optional[str] = None

    try:
        conn, _ = srv.accept()
        srv.close()
        srv = None
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(None)
        local_ip = conn.getsockname()[0]
        peer_ip = conn.getpeername()[0]
        channel = Channel(
            conn.makefile("r", encoding="utf-8"),
            conn.makefile("w", encoding="utf-8"),
            sock=conn,
        )

        # Exchange hello and validate DCN on target side as well.
        init_hello = channel.recv()
        if init_hello.get("op") != "hello":
            raise RuntimeError(f"target-parent expected hello, got {init_hello}")
        channel.send(
            op="hello_ack",
            hostname=local_hostname,
            pod_ip=local_ip,
            peer_ip=peer_ip,
            megascale_env=local_megascale,
            force_tcp=local_force_tcp,
            env_tent_conf=env_tent_conf,
        )
        validate_dcn_or_raise(
            initiator_hostname=str(init_hello["hostname"]),
            target_hostname=local_hostname,
            initiator_ip=str(init_hello["pod_ip"]),
            target_ip=local_ip,
            initiator_peer_ip=str(init_hello.get("peer_ip", "")),
            target_peer_ip=peer_ip,
            initiator_megascale_env=dict(init_hello.get("megascale_env") or {}),
            target_megascale_env=local_megascale,
            initiator_force_tcp=bool(init_hello.get("force_tcp", False)),
            target_force_tcp=local_force_tcp,
            protocol=str(init_hello.get("protocol", "hp_tcp")),
            allow_loopback_for_test=bool(args.allow_loopback_for_test),
        )
        print(
            f"target-parent: DCN VERIFIED "
            f"target={local_hostname} ({local_ip}) <-> "
            f"initiator={init_hello['hostname']} ({init_hello['pod_ip']})",
            flush=True,
        )

        while True:
            try:
                msg = channel.recv()
            except EOFError:
                print(
                    "target-parent: initiator closed control channel; cleaning up",
                    file=sys.stderr,
                    flush=True,
                )
                break
            op = msg.get("op")
            if op == "shutdown":
                if active_proc is not None:
                    _terminate_proc(active_proc, timeout_s=30.0)
                    active_proc = None
                if active_tmpdir is not None:
                    shutil.rmtree(active_tmpdir, ignore_errors=True)
                    active_tmpdir = None
                channel.send(ok=True)
                print("target-parent: clean shutdown complete", flush=True)
                break

            if op == "start_point":
                if active_proc is not None:
                    _terminate_proc(active_proc, timeout_s=30.0)
                    active_proc = None
                if active_tmpdir is not None:
                    shutil.rmtree(active_tmpdir, ignore_errors=True)
                    active_tmpdir = None

                point_name = str(msg["point_name"])
                tent_conf = copy.deepcopy(msg["tent_conf"])
                tent_conf["rpc_server_hostname"] = local_ip
                worker_cfg = dict(msg["worker_cfg"])
                worker_cfg["local_ip"] = local_ip

                active_tmpdir = tempfile.mkdtemp(prefix="tpu_staging_tgt_")
                conf_path = os.path.join(active_tmpdir, "tent_conf.json")
                active_stats_path = os.path.join(active_tmpdir, "staging_stats.jsonl")
                with open(conf_path, "w", encoding="utf-8") as fh:
                    json.dump(tent_conf, fh, indent=2)

                print(
                    f"target-parent: starting point {point_name!r} "
                    f"(staging={tent_conf.get('staging', 'default')})",
                    flush=True,
                )
                ready_r, ready_w = os.pipe()
                env = dict(os.environ)
                env["MC_USE_TENT"] = "1"
                env["MC_TENT_CONF"] = conf_path
                env["MC_TENT_STAGING_STATS_FILE"] = active_stats_path
                env.setdefault("GLOG_logtostderr", "1")
                env.setdefault("GLOG_minloglevel", "0")
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--internal-worker",
                    "--role",
                    "target",
                    "--ready-fd",
                    str(ready_w),
                    "--worker-config-json",
                    json.dumps(worker_cfg),
                ]
                active_proc = subprocess.Popen(cmd, env=env, pass_fds=(ready_w,))
                os.close(ready_w)
                try:
                    with os.fdopen(ready_r, "r", encoding="utf-8") as rpipe:
                        ready_line = rpipe.readline()
                    if not ready_line:
                        rc = _terminate_proc(active_proc, timeout_s=30.0)
                        active_proc = None
                        channel.send(
                            ok=False,
                            error=f"target worker exited early before ready (rc={rc})",
                        )
                        continue
                    ready_data = json.loads(ready_line)
                    channel.send(
                        ok=True,
                        worker_port=int(ready_data["worker_port"]),
                        engine_endpoint=str(ready_data["engine_endpoint"]),
                        tpu_info=ready_data.get("tpu_info", {}),
                    )
                except Exception as exc:
                    rc = _terminate_proc(active_proc, timeout_s=30.0)
                    active_proc = None
                    channel.send(
                        ok=False,
                        error=f"target worker startup error (rc={rc}): {exc}",
                    )
                continue

            if op == "finish_point":
                rc = _terminate_proc(active_proc, timeout_s=60.0)
                active_proc = None
                stats = None
                stats_err = None
                try:
                    if active_stats_path:
                        stats = read_staging_stats_file(active_stats_path)
                except Exception as exc:
                    stats_err = str(exc)
                if active_tmpdir is not None:
                    shutil.rmtree(active_tmpdir, ignore_errors=True)
                    active_tmpdir = None
                active_stats_path = None
                channel.send(
                    ok=(rc == 0 and stats_err is None),
                    returncode=rc,
                    staging_stats=stats,
                    error=stats_err,
                )
                continue

            channel.send(ok=False, error=f"unknown target-parent op: {op!r}")
        return 0
    finally:
        if active_proc is not None:
            _terminate_proc(active_proc, timeout_s=15.0)
        if active_tmpdir is not None:
            shutil.rmtree(active_tmpdir, ignore_errors=True)
        if channel is not None:
            channel.close()
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass


def _write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        fh.flush()


def print_point_table(point_rec: Dict[str, Any]) -> None:
    """Print a clean, readable per-config-point table to stdout and flush."""
    eff = point_rec.get("effective_staging") or {}
    istats = point_rec.get("initiator_staging_stats") or {}
    tstats = point_rec.get("target_staging_stats") or {}
    pool_str = human_bytes(eff["pool_bytes"]) if "pool_bytes" in eff else "unknown"
    chunk_str = human_bytes(eff["chunk_size"]) if "chunk_size" in eff else "?"
    print(
        f"\n=== Point [{point_rec['point_index']}] {point_rec['name']} "
        f"| status={point_rec['status']} | duration={point_rec['duration_s']:.1f}s ===",
        flush=True,
    )
    print(
        f"  staging: chunk_size={chunk_str}, chunk_count={eff.get('chunk_count', '?')}, "
        f"pool={pool_str}, worker_count={eff.get('worker_count', '?')}, "
        f"max_buffers_per_task={eff.get('max_buffers_per_task', '?')}",
        flush=True,
    )
    print(
        f"  endpoints: initiator={point_rec.get('initiator_engine_endpoint', '')} "
        f"-> target={point_rec.get('target_engine_endpoint', '')}",
        flush=True,
    )
    print(
        f"  init_stats: tasks={istats.get('tasks_total', '?')} "
        f"retries={istats.get('reserve_retries', '?')} "
        f"(local={istats.get('local_retries', '?')}, remote={istats.get('remote_retries', '?')}) "
        f"wait_us={istats.get('reserve_wait_us', '?')} | "
        f"tgt_stats: chunk={tstats.get('chunk_size', '?')}x{tstats.get('chunk_count', '?')} "
        f"w={tstats.get('worker_count', '?')} cap={tstats.get('max_buffers_per_task', '?')}",
        flush=True,
    )
    header = (
        f"  {'case':<34} {'dir':<5} {'c':>2} {'batch':>9} "
        f"{'agg_GB/s':>9} {'p50_us':>10} {'p99_us':>10} {'ver':>4} {'err':>4}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    for w in point_rec.get("workloads", []):
        print(
            f"  {w['case']:<34} {w['direction']:<5} {w['concurrency']:>2} "
            f"{human_bytes_compact(w['bytes_per_batch']):>9} "
            f"{w['agg_gbps']:>9.2f} {w['p50_us']:>10.1f} {w['p99_us']:>10.1f} "
            f"{'OK' if w['verified'] else 'FAIL':>4} {w['errors']:>4}",
            flush=True,
        )
    if point_rec.get("error"):
        print(f"  ERROR: {point_rec['error']}", flush=True)


def run_initiator_parent(args: argparse.Namespace) -> int:
    """Initiator parent process (NO jax/mooncake imports): orchestrates sweep."""
    import subprocess

    if not args.target:
        raise ValueError("--target HOST:PORT is required for --role initiator")

    # Resolve sweep spec vs single-config mode.
    sweep_spec: Optional[Dict[str, Any]] = (
        load_sweep_spec(args.sweep_spec) if args.sweep_spec else None
    )
    env_tent_conf = load_tent_conf_from_env()

    def _pick(cli_val: Any, spec_key: str, default_val: Any) -> Any:
        if cli_val is not None:
            return cli_val
        if sweep_spec is not None and spec_key in sweep_spec:
            return sweep_spec[spec_key]
        return default_val

    env_connections = None
    if isinstance(env_tent_conf, dict):
        env_hp = (env_tent_conf.get("transports") or {}).get("hp_tcp")
        if isinstance(env_hp, dict) and env_hp.get("connections_per_peer") is not None:
            env_connections = int(env_hp["connections_per_peer"])

    protocol = str(_pick(args.protocol, "protocol", "hp_tcp"))
    connections = int(
        _pick(
            args.connections,
            "connections",
            env_connections
            if (sweep_spec is None and env_connections is not None)
            else 16,
        )
    )
    log_level = str(_pick(args.log_level, "log_level", "info"))
    warmup = int(_pick(args.warmup, "warmup", 2))
    iters = int(_pick(args.iters, "iters", 10))
    layers = int(_pick(args.layers, "layers", 32))

    raw_sc_sizes = _pick(
        [s for s in args.scattered_sizes.split(",") if s.strip()]
        if args.scattered_sizes is not None
        else None,
        "scattered_sizes",
        ["64K", "256K", "512K"],
    )
    scattered_sizes = [parse_size(s) for s in raw_sc_sizes]

    raw_sc_concs = _pick(
        [int(c) for c in args.scattered_concurrencies.split(",") if c.strip()]
        if args.scattered_concurrencies is not None
        else None,
        "scattered_concurrencies",
        [1, 10],
    )
    scattered_concurrencies = [int(c) for c in raw_sc_concs]

    raw_large = _pick(
        [s for s in args.large_specs.split(",") if s.strip()]
        if args.large_specs is not None
        else None,
        "large_specs",
        ["64M:1", "64M:10", "256M:1"],
    )
    large_specs = parse_large_specs(raw_large)

    raw_dirs = _pick(
        [d for d in args.directions.split(",") if d.strip()]
        if args.directions is not None
        else None,
        "directions",
        ["write", "read"],
    )
    directions = parse_directions(raw_dirs)

    if warmup < 1:
        raise ValueError(f"--warmup must be >= 1, got {warmup}")
    if iters < 1:
        raise ValueError(f"--iters must be >= 1, got {iters}")

    local_hostname = socket.gethostname()
    local_megascale = collect_nonempty_megascale_env()
    local_force_tcp = bool(os.environ.get("MC_FORCE_TCP"))
    if args.allow_loopback_for_test:
        print(
            "WARNING: --allow-loopback-for-test enabled (UNIT TEST ONLY!)",
            file=sys.stderr,
            flush=True,
        )

    # 1. Connect control TCP channel to target parent and enforce Hard DCN checks.
    sock = connect_tcp_with_retry(args.target, timeout_s=float(args.connect_timeout))
    local_ip = sock.getsockname()[0]
    peer_ip = sock.getpeername()[0]
    channel = Channel(
        sock.makefile("r", encoding="utf-8"),
        sock.makefile("w", encoding="utf-8"),
        sock=sock,
    )

    try:
        channel.send(
            op="hello",
            hostname=local_hostname,
            pod_ip=local_ip,
            peer_ip=peer_ip,
            megascale_env=local_megascale,
            force_tcp=local_force_tcp,
            protocol=protocol,
        )
        tgt_hello = channel.recv()
        if tgt_hello.get("op") != "hello_ack":
            raise RuntimeError(f"unexpected target hello_ack: {tgt_hello}")

        target_hostname = str(tgt_hello["hostname"])
        target_ip = str(tgt_hello["pod_ip"])
        target_peer_ip = str(tgt_hello.get("peer_ip", ""))
        target_megascale = dict(tgt_hello.get("megascale_env") or {})
        target_force_tcp = bool(tgt_hello.get("force_tcp", False))
        target_env_tent_conf = tgt_hello.get("env_tent_conf")

        validate_dcn_or_raise(
            initiator_hostname=local_hostname,
            target_hostname=target_hostname,
            initiator_ip=local_ip,
            target_ip=target_ip,
            initiator_peer_ip=peer_ip,
            target_peer_ip=target_peer_ip,
            initiator_megascale_env=local_megascale,
            target_megascale_env=target_megascale,
            initiator_force_tcp=local_force_tcp,
            target_force_tcp=target_force_tcp,
            protocol=protocol,
            allow_loopback_for_test=bool(args.allow_loopback_for_test),
        )

        # Build point list.
        cli_staging = normalize_staging_overrides(
            {
                "chunk_size": args.chunk_size,
                "chunk_count": args.chunk_count,
                "worker_count": args.worker_count,
                "max_buffers_per_task": args.max_buffers_per_task,
            }
        )
        points: List[Dict[str, Any]] = []
        if sweep_spec is not None:
            points = sweep_spec["points"]
        else:
            # Single-config mode: respect MC_TENT_CONF injected on both pods.
            init_env_staging = (
                normalize_staging_overrides(env_tent_conf.get("staging"))
                if isinstance(env_tent_conf, dict)
                else {}
            )
            tgt_env_staging = (
                normalize_staging_overrides(target_env_tent_conf.get("staging"))
                if isinstance(target_env_tent_conf, dict)
                else {}
            )
            if (
                not cli_staging
                and env_tent_conf is not None
                and target_env_tent_conf is not None
                and init_env_staging != tgt_env_staging
            ):
                raise ValueError(
                    f"single-config MC_TENT_CONF staging mismatch between initiator "
                    f"{init_env_staging} and target {tgt_env_staging}"
                )
            merged_staging = dict(init_env_staging)
            merged_staging.update(cli_staging)
            points = [
                {
                    "name": args.point_name,
                    "staging": merged_staging,
                    "tent_conf": {},
                    "base_conf": env_tent_conf or {},
                }
            ]

        print(
            "=== DCN VERIFIED ===\n"
            f"  initiator: hostname={local_hostname} ip={local_ip} (peer_seen={peer_ip}) "
            f"MEGASCALE_*={'unset' if not local_megascale else local_megascale}\n"
            f"  target:    hostname={target_hostname} ip={target_ip} (peer_seen={target_peer_ip}) "
            f"MEGASCALE_*={'unset' if not target_megascale else target_megascale}\n"
            f"  transport: protocol={protocol} connections_per_peer={connections} "
            f"log_level={log_level} points={len(points)}",
            flush=True,
        )

        # Resolve JSON and JSONL output paths.
        json_out = args.json_out
        jsonl_out = args.jsonl_out
        if json_out and not jsonl_out:
            stem, ext = os.path.splitext(json_out)
            jsonl_out = (stem + ".jsonl") if ext == ".json" else (json_out + ".jsonl")
        if jsonl_out and os.path.exists(jsonl_out):
            os.remove(jsonl_out)

        run_doc: Dict[str, Any] = {
            "schema_version": 1,
            "timestamp_utc": utc_now_iso(),
            "dcn": {
                "verified": not bool(args.allow_loopback_for_test),
                "allow_loopback_for_test": bool(args.allow_loopback_for_test),
                "initiator_hostname": local_hostname,
                "target_hostname": target_hostname,
                "initiator_ip": local_ip,
                "target_ip": target_ip,
                "initiator_peer_ip": peer_ip,
                "target_peer_ip": target_peer_ip,
                "initiator_megascale_env": local_megascale,
                "target_megascale_env": target_megascale,
            },
            "transport": {
                "protocol": protocol,
                "connections_per_peer": connections,
                "log_level": log_level,
            },
            "benchmark_config": {
                "warmup": warmup,
                "iters": iters,
                "layers": layers,
                "scattered_sizes": scattered_sizes,
                "scattered_concurrencies": scattered_concurrencies,
                "large_specs": [
                    {"size_bytes": sz, "concurrency": c} for sz, c in large_specs
                ],
                "directions": directions,
            },
            "points": [],
            "summary": {
                "points_total": len(points),
                "points_completed": 0,
                "points_ok": 0,
                "points_failed": 0,
                "total_errors": 0,
                "all_verified": True,
            },
        }
        if json_out:
            _write_json_atomic(json_out, run_doc)

        any_failure = False
        fail_fast = not bool(args.continue_on_error)
        use_fake = bool(args.test_fake_backend)

        for idx, pt in enumerate(points):
            t_start = time.monotonic()
            pt_name = str(pt["name"])
            requested_staging = normalize_staging_overrides(pt.get("staging"))
            base_conf = copy.deepcopy(pt.get("base_conf") or {})
            # Never carry a stale rpc_server_hostname from env across pods.
            base_conf.pop("rpc_server_hostname", None)
            if sweep_spec is not None:
                # In sweep mode, each point defines its own clean staging dict.
                base_conf.pop("staging", None)
            shared_tent_conf = build_tent_conf(
                protocol=protocol,
                connections=connections,
                log_level=log_level,
                staging_overrides=requested_staging,
                base_conf=base_conf,
                extra_conf=pt.get("tent_conf") or {},
            )
            init_tent_conf = copy.deepcopy(shared_tent_conf)
            init_tent_conf["rpc_server_hostname"] = local_ip

            worker_cfg = {
                "local_ip": local_ip,
                "target_ip": target_ip,
                "protocol": protocol,
                "layers": layers,
                "scattered_sizes": scattered_sizes,
                "scattered_concurrencies": scattered_concurrencies,
                "large_specs": [[sz, c] for sz, c in large_specs],
                "directions": directions,
                "warmup": warmup,
                "iters": iters,
                "adapter": args.adapter,
                "fail_fast": fail_fast,
                "use_fake_backend": use_fake,
                "allow_loopback_for_test": bool(args.allow_loopback_for_test),
            }

            point_error: Optional[str] = None
            init_stats: Optional[Dict[str, int]] = None
            tgt_stats: Optional[Dict[str, int]] = None
            worker_result: Dict[str, Any] = {}
            tmpdir = tempfile.mkdtemp(prefix="tpu_staging_init_")
            proc: Optional[subprocess.Popen[Any]] = None
            target_started = False

            try:
                tgt_ready = channel.call(
                    "start_point",
                    point_index=idx,
                    point_name=pt_name,
                    tent_conf=shared_tent_conf,
                    worker_cfg=worker_cfg,
                )
                if not tgt_ready.get("ok"):
                    raise RuntimeError(
                        f"target failed to start point {pt_name!r}: {tgt_ready.get('error')}"
                    )
                target_started = True
                worker_port = int(tgt_ready["worker_port"])
                validate_endpoint_ip(
                    str(tgt_ready["engine_endpoint"]),
                    expected_ip=target_ip,
                    other_ip=local_ip,
                    role="target",
                    allow_loopback_for_test=bool(args.allow_loopback_for_test),
                )

                conf_path = os.path.join(tmpdir, "tent_conf.json")
                stats_path = os.path.join(tmpdir, "staging_stats.jsonl")
                result_path = os.path.join(tmpdir, "worker_result.json")
                with open(conf_path, "w", encoding="utf-8") as fh:
                    json.dump(init_tent_conf, fh, indent=2)

                env = dict(os.environ)
                env["MC_USE_TENT"] = "1"
                env["MC_TENT_CONF"] = conf_path
                env["MC_TENT_STAGING_STATS_FILE"] = stats_path
                env.setdefault("GLOG_logtostderr", "1")
                env.setdefault("GLOG_minloglevel", "0")

                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--internal-worker",
                    "--role",
                    "initiator",
                    "--worker-target",
                    f"{target_ip}:{worker_port}",
                    "--result-file",
                    result_path,
                    "--worker-config-json",
                    json.dumps(worker_cfg),
                ]
                proc = subprocess.Popen(cmd, env=env)
                try:
                    init_rc = proc.wait(timeout=float(args.point_timeout))
                except subprocess.TimeoutExpired:
                    _terminate_proc(proc, timeout_s=5.0)
                    raise TimeoutError(
                        f"initiator worker timed out after {args.point_timeout}s on point {pt_name!r}"
                    )

                if os.path.isfile(result_path):
                    with open(result_path, "r", encoding="utf-8") as fh:
                        worker_result = json.load(fh)
                init_stats = read_staging_stats_file(stats_path)

                tgt_fin = channel.call("finish_point")
                target_started = False
                tgt_stats = tgt_fin.get("staging_stats")

                if init_rc != 0:
                    raise RuntimeError(
                        f"initiator worker failed rc={init_rc}: "
                        f"{worker_result.get('error') or 'see stderr'}"
                    )
                if not tgt_fin.get("ok"):
                    raise RuntimeError(
                        f"target worker failed rc={tgt_fin.get('returncode')}: "
                        f"{tgt_fin.get('error')}"
                    )

                require_stats = not bool(args.no_require_staging_stats)
                validate_staging_stats_match(
                    init_stats,
                    requested_staging,
                    role="initiator",
                    require_stats=require_stats,
                )
                validate_staging_stats_match(
                    tgt_stats,
                    requested_staging,
                    role="target",
                    require_stats=require_stats,
                )
                if init_stats is not None and tgt_stats is not None:
                    for key in STAGING_KEYS:
                        if init_stats[key] != tgt_stats[key]:
                            raise RuntimeError(
                                f"effective staging.{key} mismatch: "
                                f"initiator={init_stats[key]} != target={tgt_stats[key]}"
                            )
            except Exception as exc:
                point_error = str(exc)
                if target_started:
                    try:
                        tgt_fin = channel.call("finish_point")
                        tgt_stats = tgt_fin.get("staging_stats")
                    except (EOFError, OSError):
                        pass
            finally:
                if proc is not None and proc.poll() is None:
                    _terminate_proc(proc, timeout_s=10.0)
                shutil.rmtree(tmpdir, ignore_errors=True)

            workloads = list(worker_result.get("workloads") or [])
            total_errors = sum(int(w.get("errors", 0)) for w in workloads)
            all_verified = bool(workloads) and all(
                bool(w.get("verified")) for w in workloads
            )
            if point_error is not None or total_errors > 0 or not all_verified:
                status = "failed"
                any_failure = True
                if point_error is None:
                    point_error = (
                        f"workload errors={total_errors}, all_verified={all_verified}"
                    )
            else:
                status = "ok"

            eff_staging: Dict[str, int] = {}
            src_stats = init_stats or tgt_stats
            if src_stats is not None:
                eff_staging = {k: int(src_stats[k]) for k in STAGING_KEYS}
                eff_staging["pool_bytes"] = (
                    eff_staging["chunk_size"] * eff_staging["chunk_count"]
                )

            point_rec: Dict[str, Any] = {
                "point_index": idx,
                "name": pt_name,
                "timestamp_utc": utc_now_iso(),
                "duration_s": round(time.monotonic() - t_start, 3),
                "status": status,
                "error": point_error,
                "requested_staging": requested_staging,
                "effective_staging": eff_staging,
                "initiator_engine_endpoint": worker_result.get(
                    "initiator_engine_endpoint", ""
                ),
                "target_engine_endpoint": worker_result.get(
                    "target_engine_endpoint", ""
                ),
                "initiator_tpu": worker_result.get("initiator_tpu", {}),
                "target_tpu": worker_result.get("target_tpu", {}),
                "initiator_staging_stats": init_stats,
                "target_staging_stats": tgt_stats,
                "workloads": workloads,
                "total_errors": total_errors,
                "all_verified": all_verified,
            }
            if "repeat" in pt:
                point_rec["repeat"] = pt["repeat"]

            run_doc["points"].append(point_rec)
            run_doc["summary"]["points_completed"] = len(run_doc["points"])
            run_doc["summary"]["points_ok"] = sum(
                1 for p in run_doc["points"] if p["status"] == "ok"
            )
            run_doc["summary"]["points_failed"] = sum(
                1 for p in run_doc["points"] if p["status"] != "ok"
            )
            run_doc["summary"]["total_errors"] = sum(
                int(p["total_errors"]) for p in run_doc["points"]
            )
            run_doc["summary"]["all_verified"] = all(
                bool(p["all_verified"]) and p["status"] == "ok"
                for p in run_doc["points"]
            )

            print_point_table(point_rec)
            if jsonl_out:
                _append_jsonl(jsonl_out, point_rec)
            if json_out:
                _write_json_atomic(json_out, run_doc)

            if status != "ok" and fail_fast:
                print(
                    f"\nABORTING sweep (fail-fast) after point {pt_name!r} failed: "
                    f"{point_error}",
                    file=sys.stderr,
                    flush=True,
                )
                break

        print(
            f"\n=== SWEEP COMPLETE: {run_doc['summary']['points_ok']}/"
            f"{run_doc['summary']['points_total']} points ok, "
            f"total_errors={run_doc['summary']['total_errors']}, "
            f"all_verified={run_doc['summary']['all_verified']} ===",
            flush=True,
        )
        return 0 if not any_failure else 1
    finally:
        try:
            channel.call("shutdown")
        except (EOFError, OSError):
            pass
        channel.close()


# --- CLI Entrypoint -----------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-host concurrent TPU ProxyManager staging sweep benchmark"
    )
    parser.add_argument(
        "--role",
        choices=("initiator", "target"),
        default=os.environ.get("TPU_STAGING_BENCH_ROLE", "initiator"),
        help="pod role: 'target' listens; 'initiator' drives transfers & writes outputs",
    )
    parser.add_argument(
        "--listen-port",
        type=int,
        default=int(os.environ.get("TPU_STAGING_BENCH_LISTEN", "5555")),
        help="target control TCP port (default: 5555 or TPU_STAGING_BENCH_LISTEN)",
    )
    parser.add_argument(
        "--target",
        default=None,
        metavar="HOST:PORT",
        help="target parent control address (required for --role initiator)",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=600.0,
        help="seconds to retry connecting to target parent (default: 600)",
    )
    parser.add_argument(
        "--point-timeout",
        type=float,
        default=900.0,
        help="per-config-point worker timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--sweep-spec",
        default=None,
        help="JSON file path or inline JSON defining multi-config sweep points",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="path to write structured JSON results (updated atomically per point)",
    )
    parser.add_argument(
        "--jsonl-out",
        default=None,
        help="optional path for incremental per-point JSONL (default: <json-out stem>.jsonl)",
    )
    parser.add_argument(
        "--point-name",
        default="single",
        help="label for single-config mode (default: 'single')",
    )
    parser.add_argument(
        "--protocol",
        choices=("hp_tcp", "tcp"),
        default=None,
        help="host-to-host transport (default: hp_tcp)",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=None,
        help="hp_tcp connections_per_peer (default: 16)",
    )
    parser.add_argument(
        "--log-level",
        choices=("info", "warning", "error"),
        default=None,
        help="TENT log_level in MC_TENT_CONF (default: info)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="warmup iterations per workload case (default: 2)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="timed iterations per workload case (default: 10)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="number of KV layers for Workload A (default: 32 -> 128 blocks across 4 chips)",
    )
    parser.add_argument(
        "--scattered-sizes",
        default=None,
        help="comma-separated block sizes for Workload A (default: 64K,256K,512K)",
    )
    parser.add_argument(
        "--scattered-concurrencies",
        default=None,
        help="comma-separated caller counts for Workload A (default: 1,10)",
    )
    parser.add_argument(
        "--large-specs",
        default=None,
        help="comma-separated SIZE:CONCURRENCY cases for Workload B (default: 64M:1,64M:10,256M:1)",
    )
    parser.add_argument(
        "--directions",
        default=None,
        help="comma-separated directions: write,read (default: write,read)",
    )
    parser.add_argument(
        "--chunk-size", default=None, help="override staging/chunk_size"
    )
    parser.add_argument(
        "--chunk-count", type=int, default=None, help="override staging/chunk_count"
    )
    parser.add_argument(
        "--worker-count", type=int, default=None, help="override staging/worker_count"
    )
    parser.add_argument(
        "--max-buffers-per-task",
        type=int,
        default=None,
        help="override staging/max_buffers_per_task",
    )
    parser.add_argument(
        "--adapter", default=None, help="explicit path to libmooncake_tpu_pjrt.so"
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="continue remaining sweep points if a point fails (still exits non-zero)",
    )
    parser.add_argument(
        "--no-require-staging-stats",
        action="store_true",
        help="do not fail if MC_TENT_STAGING_STATS_FILE is absent",
    )
    # Internal & test-only flags (hidden from normal help).
    parser.add_argument(
        "--internal-worker", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument("--ready-fd", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--worker-target", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--result-file", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-config-json", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-loopback-for-test", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--test-fake-backend", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.internal_worker:
        if args.role == "target":
            return run_target_worker(args)
        return run_initiator_worker(args)
    if args.role == "target":
        return run_target_parent(args)
    return run_initiator_parent(args)


if __name__ == "__main__":
    sys.exit(main())
