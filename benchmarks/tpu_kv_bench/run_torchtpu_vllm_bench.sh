#!/usr/bin/env bash
# Run Tier 3 multi-host end-to-end TorchTPU vLLM serving benchmark on CDK.
#
# Builds a lightweight overlay (<2 GiB) containing:
#   - Mooncake (`mooncake` + ABI v2 `libmooncake_tpu_pjrt.so` + `mooncake_master` ELF)
#   - `tpu-sync-torch` (including `tpu_sync.solutions.mooncake.torch.mooncake_provider`,
#     `_tpu_raiden_torch_*.so`, and `global_registry_server` ELF)
#   - `vllm-torchtpu` source overlay (PR #3717 Mooncake connectors on `origin/main`)
#   - `serve_bench.py`, `rr_router.py`, `toy_proxy_server.py`, `run_raiden_controller.py`,
#     and FAST'25 traces
#
# Maps the overlay onto `IMAGE` (default: vllm-torchtpu-prod:nightly-20261129)
# and submits a multi-host CDK JobSet using recipe `mooncake-torchtpu-vllm-bench`
# (leaving the archived JAX `mooncake-tpu-vllm-bench` recipe untouched).
#
# Examples:
#   # Distributed prefix-cache offload cluster (2 tpu7x pods):
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=offload_cluster BACKEND=baseline PEERS=1 MODEL=Qwen/Qwen3-32B HF_TOKEN=$HF_TOKEN
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=offload_cluster BACKEND=raiden PEERS=1 MODEL=Qwen/Qwen3-32B HF_TOKEN=$HF_TOKEN
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=offload_cluster BACKEND=mooncake PEERS=1 MODEL=Qwen/Qwen3-32B HF_TOKEN=$HF_TOKEN
#
#   # Disaggregated 1P1D serving (1 Prefill pod + 1 Decode pod):
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=disagg_1p1d BACKEND=mooncake PEERS=1 MODEL=Qwen/Qwen3-32B HF_TOKEN=$HF_TOKEN
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=disagg_1p1d BACKEND=raiden PEERS=1 MODEL=Qwen/Qwen3.5-35B-A3B-FP8 HF_TOKEN=$HF_TOKEN
#
#   # xPyD scaling (1P1D..4P4D) with TPUMultiConnector (P/D + offload) on Qwen3.5-35B-A3B-FP8:
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=xpyd_multi BACKEND=mooncake NUM_PREFILL=2 NUM_DECODE=2 HF_TOKEN=$HF_TOKEN
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=xpyd_multi BACKEND=raiden_local NUM_PREFILL=2 NUM_DECODE=2 HF_TOKEN=$HF_TOKEN
#   benchmarks/tpu_kv_bench/run_torchtpu_vllm_bench.sh MODE=xpyd_multi BACKEND=raiden_global NUM_PREFILL=2 NUM_DECODE=2 HF_TOKEN=$HF_TOKEN
#
# Environment overrides:
#   CDK_HOST, CDK_CLUSTER, PYTHON_BIN, SITE, TPU_SYNC_SITE, VLLM_TORCHTPU,
#   TRACE_DIR, BUNDLE, RUNAI_WHEEL_CACHE, BUNDLE_RUNAI_WHEELS, CDK_TAGS,
#   CDK_ACK, RSYNC_BWLIMIT, PENDING_TIMEOUT_S, ACTIVE_DEADLINE_S, BUNDLE_ONLY=1,
#   RENDER_ONLY=1.
set -euo pipefail

CDK_HOST=${CDK_HOST:-wangziyi@10.128.0.211}
RSYNC_BWLIMIT=${RSYNC_BWLIMIT:-1500}
PENDING_TIMEOUT_S=${PENDING_TIMEOUT_S:-3600}
ACTIVE_DEADLINE_S=${ACTIVE_DEADLINE_S:-7200}
PYTHON_BIN=${PYTHON_BIN:-$HOME/.venvs/tpu-torch/bin/python}
[[ -x $PYTHON_BIN ]] || PYTHON_BIN="$HOME/.venvs/mooncake/bin/python"
SITE=${SITE:-/mnt/disks/vllm-data/wangziyi/mooncake-tpu-py312-site}
TPU_SYNC_SITE=${TPU_SYNC_SITE:-$HOME/.venvs/tpu-torch/lib/python3.12/site-packages}
VLLM_TORCHTPU=${VLLM_TORCHTPU:-$HOME/vllm-torchtpu}
BUNDLE=${BUNDLE:-/mnt/disks/vllm-data/wangziyi/mooncake-cdk-torchtpu-overlay}
BUNDLE_RUNAI_WHEELS=${BUNDLE_RUNAI_WHEELS:-1}
RUNAI_WHEEL_CACHE=${RUNAI_WHEEL_CACHE:-/mnt/disks/vllm-data/wangziyi/runai-streamer-wheels-py312}
[[ -d $(dirname "$RUNAI_WHEEL_CACHE") ]] || RUNAI_WHEEL_CACHE="$HOME/.cache/mooncake-torchtpu-runai-wheels"
TAGS=${CDK_TAGS:-mooncake-torchtpu-vllm-bench}${CDK_ACK:+,antigravity,agent-jobs}
RECIPE=${RECIPE:-mooncake-torchtpu-vllm-bench}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
BENCH_DIR="$HERE/vllm_bench"
TRACE_DIR=${TRACE_DIR:-$REPO/FAST25-release/traces}
[[ -d $TRACE_DIR ]] || TRACE_DIR="$HOME/Mooncake/FAST25-release/traces"
SSH=(ssh -o BatchMode=yes)

# Normalize MODE=xpyd_multi peer count: PEERS = NUM_PREFILL + NUM_DECODE - 1.
CDK_ARGS=("$@")
_arg_mode="" _arg_np="" _arg_nd="" _arg_peers="" _arg_xla="" _arg_xla_dir="" _arg_xla_bkt=""
_arg_model_uri="" _arg_model_stage="" _arg_model_dir="" _arg_model_bkt=""
for _kv in "${CDK_ARGS[@]}"; do
    case "$_kv" in
        MODE=*) _arg_mode="${_kv#MODE=}" ;;
        NUM_PREFILL=*) _arg_np="${_kv#NUM_PREFILL=}" ;;
        NUM_DECODE=*) _arg_nd="${_kv#NUM_DECODE=}" ;;
        PEERS=*) _arg_peers="${_kv#PEERS=}" ;;
        VLLM_XLA_CACHE_PATH=*) _arg_xla="${_kv#VLLM_XLA_CACHE_PATH=}" ;;
        XLA_CACHE_GCS_DIR=*) _arg_xla_dir="${_kv#XLA_CACHE_GCS_DIR=}" ;;
        XLA_CACHE_GCS_BUCKET=*) _arg_xla_bkt="${_kv#XLA_CACHE_GCS_BUCKET=}" ;;
        MODEL_GCS_URI=*) _arg_model_uri="${_kv#MODEL_GCS_URI=}" ;;
        MODEL_STAGE_MODE=*) _arg_model_stage="${_kv#MODEL_STAGE_MODE=}" ;;
        MODEL_GCS_DIR=*) _arg_model_dir="${_kv#MODEL_GCS_DIR=}" ;;
        MODEL_GCS_BUCKET=*) _arg_model_bkt="${_kv#MODEL_GCS_BUCKET=}" ;;
    esac
done
if [[ "$_arg_xla" == gs://*/* && -z "$_arg_xla_dir" ]]; then
    _xla_rest="${_arg_xla#gs://}"
    _xla_bkt="${_xla_rest%%/*}"
    _xla_dir="${_xla_rest#*/}"
    _xla_dir="${_xla_dir%/}"
    if [[ -n "$_xla_bkt" && -n "$_xla_dir" ]]; then
        [[ -z "$_arg_xla_bkt" ]] && CDK_ARGS+=("XLA_CACHE_GCS_BUCKET=$_xla_bkt")
        CDK_ARGS+=("XLA_CACHE_GCS_DIR=$_xla_dir")
    fi
fi
if [[ "$_arg_model_uri" == gs://*/* && -z "$_arg_model_dir" && "$_arg_model_stage" == "gcsfuse_copy" ]]; then
    _m_rest="${_arg_model_uri#gs://}"
    _m_bkt="${_m_rest%%/*}"
    _m_dir="${_m_rest#*/}"
    _m_dir="${_m_dir%/}"
    if [[ -n "$_m_bkt" && -n "$_m_dir" ]]; then
        [[ -z "$_arg_model_bkt" ]] && CDK_ARGS+=("MODEL_GCS_BUCKET=$_m_bkt")
        CDK_ARGS+=("MODEL_GCS_DIR=$_m_dir")
    fi
fi
if [[ "$_arg_mode" == "xpyd_multi" ]]; then
    _np="${_arg_np:-1}"
    _nd="${_arg_nd:-1}"
    if (( _np < 1 || _nd < 1 )); then
        echo "MODE=xpyd_multi requires NUM_PREFILL>=1 and NUM_DECODE>=1 (got $_np, $_nd)" >&2
        exit 1
    fi
    _expected_peers=$(( _np + _nd - 1 ))
    if [[ -z "$_arg_peers" ]]; then
        CDK_ARGS+=("PEERS=$_expected_peers")
    elif (( _arg_peers != _expected_peers )); then
        echo "MODE=xpyd_multi requires PEERS=NUM_PREFILL+NUM_DECODE-1 ($_expected_peers), got PEERS=$_arg_peers" >&2
        exit 1
    fi
fi

if [[ -n ${RENDER_ONLY:-} ]]; then
    echo "== RENDER_ONLY=1: syncing recipe $RECIPE to $CDK_HOST (skipping overlay bundle)"
    "${SSH[@]}" "$CDK_HOST" "mkdir -p cloud-devkit/recipes/experimental/$RECIPE"
    rsync -a -e "${SSH[*]}" "$HERE/torchtpu_vllm_bench.yml" \
        "$CDK_HOST:cloud-devkit/recipes/experimental/$RECIPE/values.yml"
    "${SSH[@]}" "$CDK_HOST" bash -s -- "$RECIPE" "$(whoami)" <<'SH'
f=~/cloud-devkit/recipes.yml
grep -q "name: \"$1\"" "$f" && exit 0
[ -z "$(tail -c1 "$f")" ] || echo >>"$f"
printf -- '- name: "%s"\n  owner: "%s"\n  k8s_file: "recipes/experimental/%s/values.yml"\n  require_gcs_mount: true\n' \
    "$1" "$2" "$1" >>"$f"
echo "registered $1 in $f"
SH
    ack=${CDK_ACK:+--agent-code=$CDK_ACK}
    args=$(printf ' %q' "${CDK_ARGS[@]}")
    echo "== cdk recipe render $RECIPE ${CDK_ARGS[*]} (RENDER_ONLY)"
    "${SSH[@]}" "$CDK_HOST" "cdk $ack recipe render $RECIPE$args"
    exit 0
fi

echo "== 1/4 bundling lightweight TorchTPU vLLM overlay into $BUNDLE"
"$PYTHON_BIN" - "$BUNDLE" "$SITE" "$TPU_SYNC_SITE" "$VLLM_TORCHTPU" "$BENCH_DIR" "$TRACE_DIR" "$RUNAI_WHEEL_CACHE" "$BUNDLE_RUNAI_WHEELS" <<'PY'
import glob
import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

bundle, mc_site, ts_site, vllm_tt, bench_dir, trace_dir, runai_cache, bundle_runai = sys.argv[1:]
site, ts_dst, vtt_dst, lib, bindir, bdest, tdest, rdest = (
    os.path.join(bundle, d)
    for d in (
        "site-packages",
        "tpu-sync",
        "vllm-torchtpu",
        "lib",
        "bin",
        "vllm_bench",
        "traces",
        "runai-wheels",
    )
)
for d in (site, ts_dst, vtt_dst, lib, bindir, bdest, tdest, rdest):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.realpath(src), dst)


def is_elf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


# 1. Mooncake package from SITE (must include ABI v2 libmooncake_tpu_pjrt.so + tpu.py).
mc_dists = {norm(d.metadata["Name"]): d for d in md.distributions(path=[mc_site])}
mc_dist = mc_dists.get("mooncake-transfer-engine")
if mc_dist is None:
    raise RuntimeError(f"mooncake-transfer-engine not found in SITE={mc_site}")
for f in mc_dist.files or []:
    if f.parts[0] != ".." and "__pycache__" not in f.parts:
        src = f.locate()
        if os.path.isfile(src):
            copy(src, os.path.join(site, f))

# Verify mooncake.tpu and ABI v2 adapter exist in bundled Mooncake.
mc_tpu_py = os.path.join(site, "mooncake", "tpu.py")
mc_adapter_so = os.path.join(site, "mooncake", "libmooncake_tpu_pjrt.so")
if not os.path.isfile(mc_tpu_py) or not os.path.isfile(mc_adapter_so):
    raise FileNotFoundError(
        f"Mooncake SITE={mc_site} missing tpu.py or libmooncake_tpu_pjrt.so"
    )

# Locate real ELF mooncake_master binary (skip Python venv wrapper scripts).
mc_master_cands = [
    os.path.join(site, "mooncake", "mooncake_master"),
    os.path.join(mc_site, "mooncake", "mooncake_master"),
    os.path.join(mc_site, "bin", "mooncake_master"),
]
for cand in mc_master_cands:
    if os.path.isfile(cand) and is_elf(cand):
        copy(cand, os.path.join(bindir, "mooncake_master"))
        os.chmod(os.path.join(bindir, "mooncake_master"), 0o755)
        break
else:
    raise FileNotFoundError(f"ELF mooncake_master not found in {mc_master_cands}")

# 2. tpu-sync-torch from TPU_SYNC_SITE (provides TorchTPU mooncake_provider + Raiden).
ts_root = os.path.join(ts_site, "tpu_sync")
if not os.path.isdir(ts_root):
    raise FileNotFoundError(f"tpu_sync package not found in TPU_SYNC_SITE={ts_site}")
ts_dists = {norm(d.metadata["Name"]): d for d in md.distributions(path=[ts_site])}
ts_dist = ts_dists.get("tpu-sync-torch")
ts_ver = ts_dist.version if ts_dist is not None else "unknown"

for root, dirs, files in os.walk(ts_root):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in files:
        if f.endswith(".pyc") or f == "_telemetry_binding_test_ext.so":
            continue
        src = os.path.join(root, f)
        rel = os.path.relpath(src, ts_site)
        copy(src, os.path.join(ts_dst, rel))

provider_py = os.path.join(
    ts_dst, "tpu_sync", "solutions", "mooncake", "torch", "mooncake_provider.py"
)
if not os.path.isfile(provider_py):
    raise FileNotFoundError(
        f"tpu-sync-torch in {ts_site} missing solutions/mooncake/torch/mooncake_provider.py"
    )

for rel_bin, dst_name in (
    (
        "tpu_sync/kv_cache_offload/global_registry/global_registry_server",
        "global_registry_server",
    ),
):
    src = os.path.join(ts_site, rel_bin)
    if os.path.isfile(src) and is_elf(src):
        dst = os.path.join(bindir, dst_name)
        copy(src, dst)
        os.chmod(dst, 0o755)

# 3. vllm-torchtpu source overlay (rebased PR #3717 connectors).
vtt_src = os.path.join(vllm_tt, "src", "vllm_torchtpu")
if not os.path.isdir(vtt_src):
    raise FileNotFoundError(f"vllm_torchtpu source not found at {vtt_src}")
for root, dirs, files in os.walk(vtt_src):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in files:
        if f.endswith(".pyc"):
            continue
        src = os.path.join(root, f)
        rel = os.path.relpath(src, os.path.join(vllm_tt, "src"))
        copy(src, os.path.join(vtt_dst, rel))
sitecustomize = os.path.join(vllm_tt, "src", "sitecustomize.py")
if os.path.isfile(sitecustomize):
    copy(sitecustomize, os.path.join(vtt_dst, "sitecustomize.py"))

try:
    vtt_git = subprocess.check_output(
        ["git", "-C", vllm_tt, "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    vtt_branch = subprocess.check_output(
        ["git", "-C", vllm_tt, "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
except Exception:
    vtt_git, vtt_branch = "unknown", "unknown"

# 4. Serving benchmark harness, router, disagg proxy, agentic driver, Raiden controller, and traces.
for fname in (
    "serve_bench.py",
    "rr_router.py",
    "disagg_proxy.py",
    "run_agentic_bench.py",
    "extract_transfer_stats.py",
):
    src = os.path.join(bench_dir, fname)
    if os.path.isfile(src):
        copy(src, os.path.join(bdest, fname))
for fname in ("toy_proxy_server.py", "run_raiden_controller.py"):
    src = os.path.join(vllm_tt, "examples", "disagg", fname)
    if os.path.isfile(src):
        copy(src, os.path.join(bdest, fname))
agentic_src = os.path.join(
    vllm_tt, "scripts", "vllm", "benchmarking", "agentic_benchmark", "benchmark_agentic.py"
)
if os.path.isfile(agentic_src):
    copy(agentic_src, os.path.join(bdest, "benchmark_agentic.py"))

if os.path.isdir(trace_dir):
    for f in ("conversation_trace.jsonl", "toolagent_trace.jsonl"):
        src = os.path.join(trace_dir, f)
        if os.path.isfile(src):
            copy(src, os.path.join(tdest, f))

# 5. Non-system, non-torch/torch_tpu/libtpu shared libraries required by Mooncake
#    and bundled binaries. Container glibc, libstdc++, libpython, torch, torch_tpu,
#    libtpu, libibverbs, and libtcmalloc remain authoritative.
skip_lib = re.compile(
    r"(ld-linux|libc|libm|libmvec|libpthread|libdl|librt|libresolv|libutil|"
    r"libnsl|libanl|libnss_\w+|libBrokenLocale|libthread_db|libpython|"
    r"libstdc\+\+|libgcc_s|libgomp|libtorch\w*|libc10\w*|libtpu\w*|"
    r"libibverbs|libtcmalloc\w*|libpywrap\w*|libssl|libcrypto)[.-]"
)
objects = [os.path.join(bindir, b) for b in os.listdir(bindir)]
for search_root in (site, ts_dst):
    for root, _, files in os.walk(search_root):
        objects += [
            os.path.join(root, f) for f in files if re.search(r"\.so(\.\d+)*$", f)
        ]
needed = {}
ldd_env = dict(os.environ)
ldd_env["LD_LIBRARY_PATH"] = (
    os.path.join(site, "mooncake") + ":" + ldd_env.get("LD_LIBRARY_PATH", "")
)
for obj in objects:
    ldd = subprocess.run(["ldd", obj], capture_output=True, text=True, env=ldd_env).stdout
    for name, path in re.findall(r"^\s*(\S+) => (/\S+)", ldd, re.M):
        if not skip_lib.match(name) and not path.startswith(bundle):
            needed[name] = path
for name, path in needed.items():
    copy(path, os.path.join(lib, name))

# 6. Offline wheelhouse for runai-model-streamer + GCS backend (~19 MiB) so
#    vllm-torchtpu-prod pods stream gs:// weights with zero runtime PyPI access
#    and without shadowing container protobuf/torch/numpy on PYTHONPATH.
runai_summary = "disabled"
if bundle_runai == "1":
    os.makedirs(runai_cache, exist_ok=True)
    have_cache = (
        bool(glob.glob(os.path.join(runai_cache, "runai_model_streamer-*.whl")))
        and bool(glob.glob(os.path.join(runai_cache, "runai_model_streamer_gcs-*.whl")))
        and bool(glob.glob(os.path.join(runai_cache, "google_cloud_storage-*.whl")))
        and bool(glob.glob(os.path.join(runai_cache, "humanize-*.whl")))
    )
    if not have_cache:
        stage_dir = tempfile.mkdtemp(prefix=".stage_runai_", dir=runai_cache)
        try:
            subprocess.run(
                [
                    sys.executable, "-m", "pip", "download", "-q", "-d", stage_dir,
                    "--no-deps", "--only-binary=:all:",
                    "runai-model-streamer>=0.17", "runai-model-streamer-gcs>=0.17",
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable, "-m", "pip", "download", "-q", "-d", stage_dir,
                    "--only-binary=:all:",
                    "humanize", "google-cloud-storage>=2.0", "google-auth>=2.0",
                ],
                check=True,
            )
            for whl in glob.glob(os.path.join(stage_dir, "*.whl")):
                shutil.move(whl, os.path.join(runai_cache, os.path.basename(whl)))
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
    whls = sorted(glob.glob(os.path.join(runai_cache, "*.whl")))
    for whl in whls:
        copy(whl, os.path.join(rdest, os.path.basename(whl)))
    tot_mib = sum(os.path.getsize(w) for w in whls) / (1024 * 1024)
    core_whls = [
        os.path.basename(w) for w in whls
        if os.path.basename(w).startswith("runai_model_streamer")
    ]
    runai_summary = f"{len(whls)} wheels ({tot_mib:.1f} MiB: {', '.join(core_whls)})"

with open(os.path.join(bundle, "BUNDLE_INFO"), "w") as out:
    out.write(
        f"torchtpu-vllm overlay built {time.strftime('%Y-%m-%d %H:%M:%S %Z')} "
        f"on {os.uname().nodename}\n"
        f"mooncake-transfer-engine {mc_dist.version} (site={mc_site})\n"
        f"tpu-sync-torch {ts_ver} (site={ts_site})\n"
        f"vllm-torchtpu {vtt_branch}@{vtt_git} ({vllm_tt})\n"
        f"runai-wheels {runai_summary}\n"
    )
PY
cat "$BUNDLE/BUNDLE_INFO"
size_kib=$(du -sk "$BUNDLE" | cut -f1)
echo "overlay bundle: $((size_kib / 1024)) MiB"
if ((size_kib > 2 * 1024 * 1024)); then
    echo "overlay bundle exceeds --map-dir's 2 GiB cap" >&2
    exit 1
fi

if [[ -n ${BUNDLE_ONLY:-} ]]; then
    echo "== BUNDLE_ONLY=1: stopping after overlay bundle verification"
    exit 0
fi

echo "== 2/4 syncing overlay + recipe to $CDK_HOST"
"${SSH[@]}" "$CDK_HOST" "mkdir -p mooncake-cdk-torchtpu cloud-devkit/recipes/experimental/$RECIPE"
# Pace rsync (--bwlimit, default 1500 KB/s) with --partial retries to avoid
# SSH packet-corruption disconnects observed on unthrottled cross-subnet bursts.
RSYNC_OPTS=(-a --delete --partial)
[[ -n ${RSYNC_BWLIMIT:-} ]] && RSYNC_OPTS+=("--bwlimit=$RSYNC_BWLIMIT")
for attempt in 1 2 3; do
    if rsync "${RSYNC_OPTS[@]}" -e "${SSH[*]}" "$BUNDLE/" "$CDK_HOST:mooncake-cdk-torchtpu/bundle/"; then
        break
    fi
    if ((attempt == 3)); then
        echo "rsync failed after 3 attempts" >&2
        exit 1
    fi
    echo "rsync attempt $attempt failed; retrying with --partial..." >&2
    sleep 2
done
rsync -a -e "${SSH[*]}" "$HERE/torchtpu_vllm_bench.yml" \
    "$CDK_HOST:cloud-devkit/recipes/experimental/$RECIPE/values.yml"
"${SSH[@]}" "$CDK_HOST" bash -s -- "$RECIPE" "$(whoami)" <<'SH'
f=~/cloud-devkit/recipes.yml
grep -q "name: \"$1\"" "$f" && exit 0
[ -z "$(tail -c1 "$f")" ] || echo >>"$f"
printf -- '- name: "%s"\n  owner: "%s"\n  k8s_file: "recipes/experimental/%s/values.yml"\n  require_gcs_mount: true\n' \
    "$1" "$2" "$1" >>"$f"
echo "registered $1 in $f"
SH

ack=${CDK_ACK:+--agent-code=$CDK_ACK}
cluster_flag=""
[[ -n ${CDK_CLUSTER:-} ]] && printf -v cluster_flag ' --cluster %q' "$CDK_CLUSTER"
args=$(printf ' %q' "${CDK_ARGS[@]}")

echo "== 3/4 cdk job create $RECIPE${cluster_flag} ${CDK_ARGS[*]}"
out=$("${SSH[@]}" "$CDK_HOST" "cdk $ack job create $RECIPE$cluster_flag -t $TAGS \
    --active-deadline-seconds $ACTIVE_DEADLINE_S \
    --pending-timeout-seconds $PENDING_TIMEOUT_S \
    --map-dir \"\$HOME/mooncake-cdk-torchtpu/bundle:*:/opt/mooncake-torchtpu\"$args" 2>&1) || {
    echo "$out" >&2
    exit 1
}
echo "$out"
job=$(grep -oE 'j-[0-9a-f]{8}(-[0-9a-f]{4}){3}' <<<"$out" | head -1)
[[ -n $job ]] || { echo "no job id in cdk's output" >&2; exit 1; }

echo "== 4/4 $job: waiting for the initiator, then following its log"
"${SSH[@]}" "$CDK_HOST" bash -s -- "$job" "$ack" <<'SH'
job=$1 ack=$2
status() {
    cdk $ack job list -o json | python3 -c "
import json, sys
print(next((j['job_status'] for j in json.load(sys.stdin) if j['id'] == '$job'), 'unknown'))"
}
until cdk $ack job log "$job" -c initiator >/dev/null 2>&1; do
    s=$(status)
    echo "  $(date +%T) $s"
    case $s in Succeeded | Failed | Deleted*) break ;; esac
    sleep 30
done
cdk $ack job log "$job" -c initiator -f || true
echo "== $job: $(status)"
SH
