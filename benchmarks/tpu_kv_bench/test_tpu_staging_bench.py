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
"""Unit and end-to-end orchestration tests for tpu_staging_bench.py."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpu_staging_bench as bench  # noqa: E402

BENCH_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tpu_staging_bench.py"
)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDCNValidation(unittest.TestCase):
    def test_valid_distinct_pods_pass(self) -> None:
        bench.validate_dcn_or_raise(
            initiator_hostname="job-initiator-0-0",
            target_hostname="job-target-0-0",
            initiator_ip="10.10.1.11",
            target_ip="10.10.1.12",
            initiator_peer_ip="10.10.1.12",
            target_peer_ip="10.10.1.11",
            initiator_megascale_env={},
            target_megascale_env={},
            protocol="hp_tcp",
        )

    def test_same_hostname_fails(self) -> None:
        with self.assertRaises(bench.DCNVerificationError):
            bench.validate_dcn_or_raise(
                initiator_hostname="same-pod",
                target_hostname="same-pod",
                initiator_ip="10.10.1.11",
                target_ip="10.10.1.12",
            )

    def test_same_ip_fails(self) -> None:
        with self.assertRaises(bench.DCNVerificationError):
            bench.validate_dcn_or_raise(
                initiator_hostname="pod-a",
                target_hostname="pod-b",
                initiator_ip="10.10.1.11",
                target_ip="10.10.1.11",
            )

    def test_loopback_ipv4_and_ipv6_fail(self) -> None:
        for bad_ip in ("127.0.0.1", "127.0.1.1", "::1", "0.0.0.0", "::"):
            with self.subTest(bad_ip=bad_ip):
                with self.assertRaises(bench.DCNVerificationError):
                    bench.validate_dcn_or_raise(
                        initiator_hostname="pod-a",
                        target_hostname="pod-b",
                        initiator_ip=bad_ip,
                        target_ip="10.10.1.12",
                    )
                with self.assertRaises(bench.DCNVerificationError):
                    bench.validate_dcn_or_raise(
                        initiator_hostname="pod-a",
                        target_hostname="pod-b",
                        initiator_ip="10.10.1.11",
                        target_ip=bad_ip,
                    )

    def test_megascale_env_fails(self) -> None:
        with self.assertRaises(bench.DCNVerificationError):
            bench.validate_dcn_or_raise(
                initiator_hostname="pod-a",
                target_hostname="pod-b",
                initiator_ip="10.10.1.11",
                target_ip="10.10.1.12",
                initiator_megascale_env={"MEGASCALE_NUM_SLICES": "2"},
            )
        with self.assertRaises(bench.DCNVerificationError):
            bench.validate_dcn_or_raise(
                initiator_hostname="pod-a",
                target_hostname="pod-b",
                initiator_ip="10.10.1.11",
                target_ip="10.10.1.12",
                target_megascale_env={"MEGASCALE_SLICE_ID": "0"},
            )

    def test_force_tcp_conflict_fails(self) -> None:
        with self.assertRaises(bench.DCNVerificationError):
            bench.validate_dcn_or_raise(
                initiator_hostname="pod-a",
                target_hostname="pod-b",
                initiator_ip="10.10.1.11",
                target_ip="10.10.1.12",
                initiator_force_tcp=True,
                protocol="hp_tcp",
            )

    def test_validate_endpoint_ip(self) -> None:
        bench.validate_endpoint_ip(
            "10.10.1.12:15432", "10.10.1.12", "10.10.1.11", "target"
        )
        for bad in (
            "127.0.0.1:15432",
            "10.10.1.11:15432",
            "10.10.1.99:15432",
            "10.10.1.12:0",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(bench.DCNVerificationError):
                    bench.validate_endpoint_ip(
                        bad, "10.10.1.12", "10.10.1.11", "target"
                    )


class TestConfigAndStats(unittest.TestCase):
    def test_build_tent_conf_default_omits_staging(self) -> None:
        conf = bench.build_tent_conf(
            protocol="hp_tcp",
            connections=16,
            log_level="info",
            staging_overrides={},
            rpc_server_hostname="10.1.2.3",
        )
        self.assertEqual(conf["rpc_server_hostname"], "10.1.2.3")
        self.assertEqual(conf["log_level"], "info")
        self.assertIs(conf["transports"]["tcp"]["enable"], False)
        self.assertIs(conf["transports"]["hp_tcp"]["enable"], True)
        self.assertEqual(conf["transports"]["hp_tcp"]["connections_per_peer"], 16)
        self.assertIs(conf["transports"]["tpu"]["enable"], True)
        self.assertNotIn("staging", conf)

    def test_build_tent_conf_with_staging_overrides(self) -> None:
        conf = bench.build_tent_conf(
            protocol="hp_tcp",
            connections=16,
            log_level="info",
            staging_overrides=bench.normalize_staging_overrides(
                {
                    "chunk_size": "512K",
                    "chunk_count": 512,
                    "worker_count": 16,
                    "max_buffers_per_task": 4,
                }
            ),
        )
        self.assertEqual(
            conf["staging"],
            {
                "chunk_size": 524288,
                "chunk_count": 512,
                "worker_count": 16,
                "max_buffers_per_task": 4,
            },
        )

    def test_hp_tcp_with_tcp_enabled_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bench.build_tent_conf(
                protocol="hp_tcp",
                connections=16,
                log_level="info",
                base_conf={"transports": {"tcp": {"enable": True}}},
            )

    def test_staging_stats_parse_and_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "stats.jsonl")
            line = {
                "chunk_size": 524288,
                "chunk_count": 512,
                "worker_count": 16,
                "max_buffers_per_task": 4,
                "tasks_total": 1000,
                "reserve_retries": 7,
                "local_retries": 3,
                "remote_retries": 4,
                "reserve_wait_us": 420,
            }
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
            stats = bench.read_staging_stats_file(path)
            self.assertEqual(stats, line)
            bench.validate_staging_stats_match(
                stats,
                {"chunk_size": 524288, "max_buffers_per_task": 4},
                role="initiator",
            )
            with self.assertRaises(RuntimeError):
                bench.validate_staging_stats_match(
                    stats, {"chunk_size": 4194304}, role="initiator"
                )
            with self.assertRaises(RuntimeError):
                bench.validate_staging_stats_match(
                    None, {"chunk_size": 524288}, role="target", require_stats=True
                )

    def test_load_sweep_spec_inline_and_file(self) -> None:
        spec_obj = {
            "warmup": 2,
            "iters": 10,
            "points": [
                {"name": "default", "staging": {}},
                {"name": "p1", "staging": {"chunk_size": "1M", "chunk_count": 256}},
            ],
        }
        parsed = bench.load_sweep_spec(json.dumps(spec_obj))
        self.assertEqual(len(parsed["points"]), 2)
        self.assertEqual(parsed["points"][0]["staging"], {})
        self.assertEqual(
            parsed["points"][1]["staging"], {"chunk_size": 1048576, "chunk_count": 256}
        )


class TestPatternsAndScatteredLayout(unittest.TestCase):
    def test_bijective_pattern_uniqueness_and_prefix(self) -> None:
        import numpy as np

        t0 = bench.compute_pattern_tag("scattered", "write", "p0", 0, 0, 0)
        t1 = bench.compute_pattern_tag("scattered", "write", "p1", 0, 0, 0)
        self.assertNotEqual(t0, t1)

        p0_full = bench.make_pattern_bytes(512 << 10, t0)
        p1_full = bench.make_pattern_bytes(512 << 10, t1)
        # Zero colliding 4-byte words across the entire 512 KiB block.
        self.assertEqual(
            int(np.count_nonzero(p0_full.view(np.uint32) == p1_full.view(np.uint32))), 0
        )
        # Prefix property: 64 KiB slice matches 64 KiB generation directly.
        p0_64k = bench.make_pattern_bytes(64 << 10, t0)
        self.assertTrue(np.array_equal(p0_full[: 64 << 10], p0_64k))
        # Slice offset property matches full generation.
        p0_slice = bench.make_pattern_bytes(64 << 10, t0, byte_offset=128 << 10)
        self.assertTrue(np.array_equal(p0_full[128 << 10 : 192 << 10], p0_slice))

    def test_scattered_slot_plan_disjoint_aligned_noncontiguous(self) -> None:
        layers, devs, max_c, stride = 32, 4, 10, 512 << 10
        plan = bench.build_scattered_slot_plan(layers, devs, max_c, stride)
        shard_bytes = plan.total_slots_per_shard * stride

        # Track (layer, dev, offset) usage per caller across local and remote.
        seen_local = {}
        seen_remote = {}
        for caller in range(max_c):
            entries = plan.caller_blocks[caller]
            self.assertEqual(len(entries), layers * devs)
            seen_pairs = set()
            for layer, dev, ls0, ls1, ldst, rs0, rs1, rdst in entries:
                seen_pairs.add((layer, dev))
                self.assertEqual(len({ls0, ls1, ldst}), 3)
                self.assertEqual(len({rs0, rs1, rdst}), 3)
                self.assertNotEqual(ldst, rdst)
                for off in (ls0, ls1, ldst, rs0, rs1, rdst):
                    self.assertEqual(off % bench.TPU_OFFSET_ALIGNMENT, 0)
                    self.assertGreaterEqual(off, 0)
                    self.assertLessEqual(off + stride, shard_bytes)
                for off in (ls0, ls1, ldst):
                    key = (layer, dev, off)
                    self.assertNotIn(key, seen_local)
                    seen_local[key] = caller
                for off in (rs0, rs1, rdst):
                    key = (layer, dev, off)
                    self.assertNotIn(key, seen_remote)
                    seen_remote[key] = caller
            self.assertEqual(len(seen_pairs), layers * devs)


class TestEndToEndSubprocessOrchestration(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for k in list(env):
            if k.startswith("MEGASCALE_") or k in ("MC_FORCE_TCP", "MC_TENT_CONF"):
                env.pop(k, None)
        return env

    def test_hard_dcn_rejects_loopback_end_to_end(self) -> None:
        """Without --allow-loopback-for-test, localhost MUST fail immediately on both pods."""
        port = _pick_free_port()
        env = self._clean_env()
        tgt = subprocess.Popen(
            [
                sys.executable,
                BENCH_SCRIPT,
                "--role",
                "target",
                "--listen-port",
                str(port),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            init = subprocess.run(
                [
                    sys.executable,
                    BENCH_SCRIPT,
                    "--role",
                    "initiator",
                    "--target",
                    f"127.0.0.1:{port}",
                    "--connect-timeout",
                    "10",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            tgt_out, tgt_err = tgt.communicate(timeout=20)
            self.assertNotEqual(init.returncode, 0)
            self.assertNotEqual(tgt.returncode, 0)
            self.assertIn("DCN check FAILED", init.stderr)
            self.assertIn("DCN check FAILED", tgt_err)
        finally:
            if tgt.poll() is None:
                tgt.kill()
                tgt.wait()

    def test_multi_config_sweep_and_stats_end_to_end(self) -> None:
        """3-point sweep (unset default + 2 overridden configs) via real subprocesses."""
        port = _pick_free_port()
        env = self._clean_env()
        env["TPU_STAGING_BENCH_TEST_NUM_DEVICES"] = "2"
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = os.path.join(tmp, "sweep.json")
            json_out = os.path.join(tmp, "results.json")
            jsonl_out = os.path.join(tmp, "results.jsonl")
            spec = {
                "protocol": "hp_tcp",
                "connections": 16,
                "warmup": 1,
                "iters": 3,
                "layers": 2,
                "scattered_sizes": ["32K", "64K"],
                "scattered_concurrencies": [1, 4],
                "large_specs": ["128K:1", "128K:2"],
                "directions": ["write", "read"],
                "points": [
                    {"name": "baseline_default", "staging": {}},
                    {
                        "name": "s1_buf512K_cap4",
                        "staging": {
                            "chunk_size": "512K",
                            "chunk_count": 512,
                            "worker_count": 16,
                            "max_buffers_per_task": 4,
                        },
                    },
                    {
                        "name": "s1_buf2M_cap8",
                        "staging": {
                            "chunk_size": 2097152,
                            "chunk_count": 128,
                            "worker_count": 16,
                            "max_buffers_per_task": 8,
                        },
                    },
                ],
            }
            with open(spec_path, "w", encoding="utf-8") as fh:
                json.dump(spec, fh)

            tgt = subprocess.Popen(
                [
                    sys.executable,
                    BENCH_SCRIPT,
                    "--role",
                    "target",
                    "--listen-port",
                    str(port),
                    "--allow-loopback-for-test",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                init = subprocess.run(
                    [
                        sys.executable,
                        BENCH_SCRIPT,
                        "--role",
                        "initiator",
                        "--target",
                        f"127.0.0.1:{port}",
                        "--sweep-spec",
                        spec_path,
                        "--json-out",
                        json_out,
                        "--allow-loopback-for-test",
                        "--test-fake-backend",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                tgt_out, tgt_err = tgt.communicate(timeout=30)
                self.assertEqual(
                    init.returncode,
                    0,
                    msg=f"INIT STDERR:\n{init.stderr}\nTGT STDERR:\n{tgt_err}",
                )
                self.assertEqual(tgt.returncode, 0, msg=f"TGT STDERR:\n{tgt_err}")

                with open(json_out, "r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                self.assertEqual(doc["summary"]["points_total"], 3)
                self.assertEqual(doc["summary"]["points_ok"], 3)
                self.assertEqual(doc["summary"]["points_failed"], 0)
                self.assertEqual(doc["summary"]["total_errors"], 0)
                self.assertTrue(doc["summary"]["all_verified"])

                # Verify JSONL has 3 lines matching points.
                with open(jsonl_out, "r", encoding="utf-8") as fh:
                    lines = [json.loads(line) for line in fh if line.strip()]
                self.assertEqual(len(lines), 3)

                # Verify effective staging params took effect on BOTH initiator and target.
                expected_eff = [
                    (4194304, 256, 32, 16),
                    (524288, 512, 16, 4),
                    (2097152, 128, 16, 8),
                ]
                for pt, (cs, cc, wc, cap) in zip(doc["points"], expected_eff):
                    self.assertEqual(pt["status"], "ok")
                    self.assertEqual(pt["total_errors"], 0)
                    self.assertTrue(pt["all_verified"])
                    for stats_key in (
                        "initiator_staging_stats",
                        "target_staging_stats",
                    ):
                        st = pt[stats_key]
                        self.assertEqual(st["chunk_size"], cs)
                        self.assertEqual(st["chunk_count"], cc)
                        self.assertEqual(st["worker_count"], wc)
                        self.assertEqual(st["max_buffers_per_task"], cap)
                    self.assertGreater(pt["initiator_staging_stats"]["tasks_total"], 0)
                    # 2 sizes * 2 concs * 2 dirs (8 scattered) + 2 large * 2 dirs (4 large) = 12
                    self.assertEqual(len(pt["workloads"]), 12)
                    for w in pt["workloads"]:
                        self.assertTrue(w["verified"])
                        self.assertEqual(w["errors"], 0)
                        self.assertGreater(w["agg_gbps"], 0.0)
                        self.assertGreaterEqual(w["p99_us"], w["p50_us"])
            finally:
                if tgt.poll() is None:
                    tgt.kill()
                    tgt.wait()

    def test_single_config_mode_with_mc_tent_conf_file(self) -> None:
        port = _pick_free_port()
        env = self._clean_env()
        env["TPU_STAGING_BENCH_TEST_NUM_DEVICES"] = "2"
        with tempfile.TemporaryDirectory() as tmp:
            conf_path = os.path.join(tmp, "mc_tent_conf.json")
            json_out = os.path.join(tmp, "single.json")
            with open(conf_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "log_level": "info",
                        "transports": {
                            "tcp": {"enable": False},
                            "hp_tcp": {"enable": True, "connections_per_peer": 16},
                            "tpu": {"enable": True},
                        },
                        "staging": {
                            "chunk_size": 1048576,
                            "chunk_count": 256,
                            "worker_count": 16,
                            "max_buffers_per_task": 8,
                        },
                    },
                    fh,
                )
            env["MC_TENT_CONF"] = conf_path
            tgt = subprocess.Popen(
                [
                    sys.executable,
                    BENCH_SCRIPT,
                    "--role",
                    "target",
                    "--listen-port",
                    str(port),
                    "--allow-loopback-for-test",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                init = subprocess.run(
                    [
                        sys.executable,
                        BENCH_SCRIPT,
                        "--role",
                        "initiator",
                        "--target",
                        f"127.0.0.1:{port}",
                        "--json-out",
                        json_out,
                        "--warmup",
                        "1",
                        "--iters",
                        "2",
                        "--layers",
                        "2",
                        "--scattered-sizes",
                        "32K",
                        "--scattered-concurrencies",
                        "1,2",
                        "--large-specs",
                        "64K:1",
                        "--allow-loopback-for-test",
                        "--test-fake-backend",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                _, tgt_err = tgt.communicate(timeout=20)
                self.assertEqual(init.returncode, 0, msg=init.stderr + tgt_err)
                self.assertEqual(tgt.returncode, 0, msg=tgt_err)
                with open(json_out, "r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                self.assertEqual(len(doc["points"]), 1)
                self.assertEqual(
                    doc["points"][0]["effective_staging"]["chunk_size"], 1048576
                )
                self.assertEqual(
                    doc["points"][0]["target_staging_stats"]["max_buffers_per_task"], 8
                )
            finally:
                if tgt.poll() is None:
                    tgt.kill()
                    tgt.wait()

    def test_byte_corruption_caught_and_target_exits_cleanly(self) -> None:
        port = _pick_free_port()
        env_tgt = self._clean_env()
        env_tgt["TPU_STAGING_BENCH_TEST_NUM_DEVICES"] = "2"
        env_init = dict(env_tgt)
        env_init["TPU_STAGING_BENCH_TEST_INJECT_CORRUPT"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            json_out = os.path.join(tmp, "corrupt.json")
            tgt = subprocess.Popen(
                [
                    sys.executable,
                    BENCH_SCRIPT,
                    "--role",
                    "target",
                    "--listen-port",
                    str(port),
                    "--allow-loopback-for-test",
                ],
                env=env_tgt,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                init = subprocess.run(
                    [
                        sys.executable,
                        BENCH_SCRIPT,
                        "--role",
                        "initiator",
                        "--target",
                        f"127.0.0.1:{port}",
                        "--json-out",
                        json_out,
                        "--warmup",
                        "1",
                        "--iters",
                        "2",
                        "--layers",
                        "1",
                        "--scattered-sizes",
                        "32K",
                        "--scattered-concurrencies",
                        "1",
                        "--large-specs",
                        "",
                        "--directions",
                        "write",
                        "--allow-loopback-for-test",
                        "--test-fake-backend",
                    ],
                    env=env_init,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                _, tgt_err = tgt.communicate(timeout=20)
                self.assertNotEqual(init.returncode, 0)
                # Target parent must shut down cleanly without hanging!
                self.assertEqual(tgt.returncode, 0, msg=tgt_err)
                with open(json_out, "r", encoding="utf-8") as fh:
                    doc = json.load(fh)
                self.assertEqual(doc["points"][0]["status"], "failed")
                self.assertFalse(doc["points"][0]["all_verified"])
                self.assertGreater(doc["points"][0]["total_errors"], 0)
                self.assertIn(
                    "byte mismatch",
                    str(doc["points"][0]["workloads"][0]["error_detail"]),
                )
            finally:
                if tgt.poll() is None:
                    tgt.kill()
                    tgt.wait()


if __name__ == "__main__":
    unittest.main()
