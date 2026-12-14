#!/usr/bin/env bash
# Run Mooncake's multi-host TPU DCN ProxyManager staging sweep benchmark on CDK.
#
#   benchmarks/tpu_kv_bench/run_tpu_staging_bench.sh [KEY=VALUE ...]
#   SITE=/mnt/disks/vllm-data/wangziyi/site-staging-bench \
#     SWEEP_SPEC=benchmarks/tpu_kv_bench/staging_sweep_specs/smoke.json \
#     benchmarks/tpu_kv_bench/run_tpu_staging_bench.sh
#
#   # Single-config run with explicit MC_TENT_CONF injected on both pods:
#   SITE=/mnt/disks/vllm-data/wangziyi/site-staging-bench \
#     MC_TENT_CONF_JSON='{"log_level":"info","staging":{"chunk_size":1048576,"chunk_count":256,"worker_count":16,"max_buffers_per_task":8}}' \
#     benchmarks/tpu_kv_bench/run_tpu_staging_bench.sh \
#     BENCH_ARGS="--protocol hp_tcp --connections 16 --iters 10 --warmup 2"
#
# Environment overrides:
#   CDK_HOST          SSH destination of the CDK VM (default: wangziyi@10.128.0.211).
#   VENV              Local Python venv containing jax/jaxlib/libtpu (default: $HOME/.venvs/mooncake).
#   SITE              Optional `pip install --target` dir overriding mooncake-transfer-engine.
#   TPU_SYNC          Path to tpu-sync checkout (default: $HOME/tpu-sync-1279).
#   BUNDLE            Local bundle staging dir (default: /mnt/disks/vllm-data/wangziyi/mooncake-cdk-staging-bundle).
#   REMOTE_DIR        Remote dir under $HOME on CDK_HOST (default: mooncake-cdk-staging).
#   SWEEP_SPEC        Optional local JSON sweep spec copied to $BUNDLE/sweep_spec.json.
#   MC_TENT_CONF_FILE Optional local JSON file base64-encoded into MC_TENT_CONF_B64 for both pods.
#   MC_TENT_CONF_JSON Optional inline JSON string base64-encoded into MC_TENT_CONF_B64 for both pods.
#   DEADLINE_SECONDS  Job active deadline in seconds (default: 3600).
#   CDK_TAGS          Comma-separated tags (default: mooncake-tpu-staging-bench).
#   CDK_ACK           Agent ack codes (or "auto" to read `cdk agent-letter` before each command).
#   BUNDLE_ONLY=1     Stop after building and verifying the local bundle.
#   RENDER_ONLY=1     Stop after `cdk recipe render` without creating a job.
#   NO_FOLLOW=1       Exit immediately after creating the job (prints JOB_ID).
set -euo pipefail

CDK_HOST=${CDK_HOST:-wangziyi@10.128.0.211}
VENV=${VENV:-$HOME/.venvs/mooncake}
SITE=${SITE:-}
TPU_SYNC=${TPU_SYNC:-$HOME/tpu-sync-1279}
BUNDLE=${BUNDLE:-/mnt/disks/vllm-data/wangziyi/mooncake-cdk-staging-bundle}
REMOTE_DIR=${REMOTE_DIR:-mooncake-cdk-staging}
RSYNC_BWLIMIT=${RSYNC_BWLIMIT:-2000}
SWEEP_SPEC=${SWEEP_SPEC:-}
MC_TENT_CONF_FILE=${MC_TENT_CONF_FILE:-}
MC_TENT_CONF_JSON=${MC_TENT_CONF_JSON:-}
DEADLINE_SECONDS=${DEADLINE_SECONDS:-3600}
TAGS=${CDK_TAGS:-mooncake-tpu-staging-bench}${CDK_ACK:+,antigravity,agent-jobs}
RECIPE=mooncake-tpu-staging-bench
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH="$HERE/tpu_staging_bench.py"
SSH=(ssh -o BatchMode=yes)

if [[ -n "$SITE" && ! -d "$SITE" ]]; then
    echo "SITE directory does not exist: $SITE" >&2
    exit 1
fi
if [[ -n "$SWEEP_SPEC" && ! -f "$SWEEP_SPEC" ]]; then
    echo "SWEEP_SPEC file does not exist: $SWEEP_SPEC" >&2
    exit 1
fi
if [[ -n "$MC_TENT_CONF_FILE" && -n "$MC_TENT_CONF_JSON" ]]; then
    echo "Set at most one of MC_TENT_CONF_FILE and MC_TENT_CONF_JSON" >&2
    exit 1
fi
if [[ -n "$MC_TENT_CONF_FILE" && ! -f "$MC_TENT_CONF_FILE" ]]; then
    echo "MC_TENT_CONF_FILE does not exist: $MC_TENT_CONF_FILE" >&2
    exit 1
fi

EXTRA_RECIPE_ARGS=()
if [[ -n "$SWEEP_SPEC" ]]; then
    "$VENV/bin/python" -c 'import json, sys; json.load(open(sys.argv[1]))' "$SWEEP_SPEC"
    EXTRA_RECIPE_ARGS+=("USE_SWEEP_SPEC=1")
fi
if [[ -n "$MC_TENT_CONF_FILE" ]]; then
    MC_TENT_CONF_B64=$("$VENV/bin/python" - "$MC_TENT_CONF_FILE" <<'PY'
import base64, json, sys
raw = open(sys.argv[1], "rb").read()
json.loads(raw.decode("utf-8"))
print(base64.b64encode(raw).decode("ascii"))
PY
)
    EXTRA_RECIPE_ARGS+=("MC_TENT_CONF_B64=$MC_TENT_CONF_B64")
elif [[ -n "$MC_TENT_CONF_JSON" ]]; then
    MC_TENT_CONF_B64=$("$VENV/bin/python" - "$MC_TENT_CONF_JSON" <<'PY'
import base64, json, sys
raw = sys.argv[1].encode("utf-8")
json.loads(sys.argv[1])
print(base64.b64encode(raw).decode("ascii"))
PY
)
    EXTRA_RECIPE_ARGS+=("MC_TENT_CONF_B64=$MC_TENT_CONF_B64")
fi

# Allow RENDER_ONLY even before tpu_staging_bench.py is finalized if caller
# explicitly sets SKIP_BUNDLE=1; otherwise build and verify the bundle.
if [[ -z ${SKIP_BUNDLE:-} ]]; then
    if [[ ! -f "$BENCH" ]]; then
        echo "Benchmark script not found: $BENCH" >&2
        exit 1
    fi
    echo "== 1/4 bundling into $BUNDLE"
    "$VENV/bin/python" - "$BUNDLE" "$TPU_SYNC" "$BENCH" "$SITE" "$SWEEP_SPEC" <<'PY'
import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sys
import time

bundle, tpu_sync, bench, extra_site, sweep_spec = sys.argv[1:]
py, site, ts, lib = (
    os.path.join(bundle, d) for d in ("python", "site-packages", "tpu-sync", "lib")
)
for d in (py, site, ts, lib, os.path.join(bundle, "__pycache__")):
    shutil.rmtree(d, ignore_errors=True)
for stale in ("sweep_spec.json", "tpu_staging_bench.py", "BUNDLE_INFO"):
    p = os.path.join(bundle, stale)
    if os.path.exists(p):
        os.remove(p)


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.realpath(src), dst)


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


# 1. Python 3.12 interpreter and stdlib (located via PYTHONHOME=$B/python).
copy("/usr/bin/python3.12", os.path.join(py, "bin", "python3.12"))
shutil.copytree(
    "/usr/lib/python3.12",
    os.path.join(py, "lib", "python3.12"),
    ignore=shutil.ignore_patterns(
        "__pycache__", "test", "dist-packages", "config-3.12-*"
    ),
)

# 2. jax, jaxlib, libtpu, mooncake-transfer-engine (+ transitive non-extra deps).
dists = {norm(d.metadata["Name"]): d for d in md.distributions()}
if extra_site:
    extra_dists = {
        norm(d.metadata["Name"]): d for d in md.distributions(path=[extra_site])
    }
    if "mooncake-transfer-engine" not in extra_dists:
        raise RuntimeError(
            f"SITE={extra_site} does not contain mooncake-transfer-engine .dist-info metadata"
        )
    dists.update(extra_dists)

todo, wanted = ["jax", "jaxlib", "libtpu", "mooncake-transfer-engine"], set()
while todo:
    name = todo.pop()
    if name in wanted or name not in dists:
        continue
    wanted.add(name)
    for req in dists[name].requires or []:
        if "extra ==" not in req:
            todo.append(norm(re.split(r"[\s;<>=!~\[(]", req, maxsplit=1)[0]))

for name in wanted:
    for f in dists[name].files or []:
        if f.parts[0] != ".." and "__pycache__" not in f.parts:
            copy(f.locate(), os.path.join(site, f))

# Verify critical Mooncake TPU files made it into the bundle.
mc_files = list(dists["mooncake-transfer-engine"].files or [])
engine = next(
    (f for f in mc_files if f.name.startswith("engine.") and f.name.endswith(".so")),
    None,
)
adapter = next((f for f in mc_files if f.name == "libmooncake_tpu_pjrt.so"), None)
tpu_py = next((f for f in mc_files if f.name == "tpu.py"), None)
if engine is None or adapter is None or tpu_py is None:
    raise RuntimeError(
        "mooncake-transfer-engine RECORD missing required TPU files: "
        f"engine={engine}, adapter={adapter}, tpu_py={tpu_py}"
    )

# 3. tpu-sync Python sources and the JAX Mooncake provider extension.
provider_sos = []
for root, dirs, files in os.walk(os.path.join(tpu_sync, "tpu_sync")):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in files:
        if f.endswith(".py") or f.startswith("_mooncake_provider.") or (
            "solutions/mooncake" in root and re.search(r"\.so(\.\d+)*$", f)
        ):
            src = os.path.join(root, f)
            copy(src, os.path.join(ts, os.path.relpath(src, tpu_sync)))
            if f.startswith("_mooncake_provider.") and ".so" in f:
                provider_sos.append(src)
if not provider_sos:
    raise RuntimeError(f"No _mooncake_provider*.so found under {tpu_sync}/tpu_sync")

# 4. Benchmark script and optional sweep spec.
copy(bench, os.path.join(bundle, "tpu_staging_bench.py"))
if sweep_spec:
    copy(sweep_spec, os.path.join(bundle, "sweep_spec.json"))

# 5. Collect every non-glibc shared library linked by bundled binaries/.so files.
glibc = re.compile(
    r"(ld-linux|libc|libm|libmvec|libpthread|libdl|librt|libresolv|libutil|"
    r"libnsl|libanl|libnss_\w+|libBrokenLocale|libthread_db)[.-]"
)
objects = [os.path.join(py, "bin", "python3.12")]
for root, _, files in os.walk(bundle):
    objects += [
        os.path.join(root, f) for f in files if re.search(r"\.so(\.\d+)*$", f)
    ]
needed = {}
ldd_env = dict(os.environ)
ldd_env["LD_LIBRARY_PATH"] = (
    os.path.join(site, "mooncake") + ":" + ldd_env.get("LD_LIBRARY_PATH", "")
)
for obj in objects:
    ldd = subprocess.run(
        ["ldd", obj], capture_output=True, text=True, env=ldd_env
    ).stdout
    for name, path in re.findall(r"^\s*(\S+) => (/\S+)", ldd, re.M):
        if not glibc.match(name) and not path.startswith(bundle):
            needed[name] = path
for name, path in needed.items():
    copy(path, os.path.join(lib, name))

git_rev = subprocess.run(
    ["git", "-C", os.path.dirname(bench), "describe", "--always", "--dirty"],
    capture_output=True,
    text=True,
).stdout.strip()
with open(os.path.join(bundle, "BUNDLE_INFO"), "w") as out:
    out.write(
        f"staging bundle built {time.strftime('%Y-%m-%d %H:%M:%S %Z')} on {os.uname().nodename}\n"
        f"mooncake-transfer-engine {dists['mooncake-transfer-engine'].version} "
        f"(extra_site={extra_site or 'none'})\n"
        f"engine {engine.locate()} mtime={time.ctime(os.path.getmtime(engine.locate()))}\n"
        f"adapter {adapter.locate()} mtime={time.ctime(os.path.getmtime(adapter.locate()))}\n"
        f"jax {dists['jax'].version}, libtpu {dists['libtpu'].version}, tpu-sync {tpu_sync}\n"
        f"provider {provider_sos[0]} mtime={time.ctime(os.path.getmtime(provider_sos[0]))}\n"
        f"tpu_staging_bench.py from {git_rev}"
        + (f", sweep_spec={os.path.basename(sweep_spec)}" if sweep_spec else "")
        + "\n"
    )
PY
    cat "$BUNDLE/BUNDLE_INFO"
    size_kib=$(du -sk "$BUNDLE" | cut -f1)
    echo "bundle: $((size_kib / 1024)) MiB"
    if ((size_kib > 2 * 1024 * 1024)); then
        echo "bundle exceeds --map-dir's 2 GiB cap" >&2
        exit 1
    fi
fi

if [[ -n ${BUNDLE_ONLY:-} ]]; then
    echo "== BUNDLE_ONLY=1: stopping after bundle verification"
    exit 0
fi

echo "== 2/4 syncing to $CDK_HOST"
# Guard against kernel 7.0.0-1011-gcp virtio_net rx-gro-hw bulk SSH corruption.
"${SSH[@]}" "$CDK_HOST" bash -s -- "$REMOTE_DIR" "$RECIPE" <<'SH'
set -euo pipefail
if command -v ethtool >/dev/null 2>&1 && ethtool -k ens4 2>/dev/null | grep -Eq '^(rx-gro-hw|generic-receive-offload): on'; then
    echo "WARNING: ens4 GRO/rx-gro-hw is ON on CDK VM; disabling before rsync..." >&2
    sudo -n ethtool -K ens4 rx-gro-hw off gro off || {
        echo "ERROR: could not disable rx-gro-hw/gro on ens4; run 'sudo ethtool -K ens4 rx-gro-hw off gro off' on CDK VM first." >&2
        exit 1
    }
fi
mkdir -p "$HOME/$1" "$HOME/cloud-devkit/recipes/experimental/$2"
if [[ ! -d "$HOME/$1/bundle" && -d "$HOME/mooncake-cdk/bundle" ]]; then
    rsync -a --delete "$HOME/mooncake-cdk/bundle/" "$HOME/$1/bundle/"
fi
SH

if [[ -z ${SKIP_BUNDLE:-} ]]; then
    bw_args=()
    if [[ -n "$RSYNC_BWLIMIT" && "$RSYNC_BWLIMIT" != "0" ]]; then
        bw_args=(--bwlimit="$RSYNC_BWLIMIT")
    fi
    rsync -a --delete --exclude='__pycache__' ${bw_args[@]+"${bw_args[@]}"} \
        -e "${SSH[*]}" "$BUNDLE/" "$CDK_HOST:$REMOTE_DIR/bundle/"
fi
rsync -a -e "${SSH[*]}" "$HERE/tpu_staging_bench.yml" \
    "$CDK_HOST:cloud-devkit/recipes/experimental/$RECIPE/values.yml"

"${SSH[@]}" "$CDK_HOST" bash -s -- "$RECIPE" "$(whoami)" <<'SH'
set -euo pipefail
f=~/cloud-devkit/recipes.yml
grep -q "name: \"$1\"" "$f" && exit 0
[ -z "$(tail -c1 "$f")" ] || echo >>"$f"
printf -- '- name: "%s"\n  owner: "%s"\n  k8s_file: "recipes/experimental/%s/values.yml"\n  require_gcs_mount: true\n' \
    "$1" "$2" "$1" >>"$f"
echo "registered $1 in $f"
SH

ALL_RECIPE_ARGS=(${EXTRA_RECIPE_ARGS[@]+"${EXTRA_RECIPE_ARGS[@]}"} "$@")
QUOTED_RECIPE_ARGS=()
for a in "${ALL_RECIPE_ARGS[@]}"; do
    QUOTED_RECIPE_ARGS+=("$(printf '%q' "$a")")
done

# Helper run on CDK_HOST: when CDK_ACK is non-empty, runs `cdk agent-letter`
# right before each real cdk command (per agent-letter rule 1) and resolves
# --agent-code=... (either auto-parsed from the letter or using CDK_ACK).
CDK_ACK_MODE=${CDK_ACK:-}

if [[ -n ${RENDER_ONLY:-} ]]; then
    echo "== 3/4 cdk recipe render $RECIPE ${ALL_RECIPE_ARGS[*]} (RENDER_ONLY)"
    "${SSH[@]}" "$CDK_HOST" bash -s -- \
        "$(printf '%q' "$CDK_ACK_MODE")" \
        "$(printf '%q' "$RECIPE")" \
        ${QUOTED_RECIPE_ARGS[@]+"${QUOTED_RECIPE_ARGS[@]}"} <<'SH'
set -euo pipefail
ack_mode=$1 recipe=$2
shift 2
ack_flag=""
if [[ -n "$ack_mode" ]]; then
    letter=$(cdk agent-letter)
    if [[ "$ack_mode" == "auto" ]]; then
        codes=$(python3 -c 'import re,sys; print("-".join(re.findall(r"\[ack \d+/\d+: ([0-9A-Fa-f]+)\]", sys.stdin.read())))' <<<"$letter")
        ack_flag="--agent-code=$codes"
    else
        ack_flag="--agent-code=$ack_mode"
    fi
fi
cdk ${ack_flag:+"$ack_flag"} recipe render "$recipe" "$@"
SH
    exit 0
fi

echo "== 3/4 cdk job create $RECIPE ${ALL_RECIPE_ARGS[*]}"
out=$("${SSH[@]}" "$CDK_HOST" bash -s -- \
    "$(printf '%q' "$CDK_ACK_MODE")" \
    "$(printf '%q' "$RECIPE")" \
    "$(printf '%q' "$TAGS")" \
    "$(printf '%q' "$DEADLINE_SECONDS")" \
    "$(printf '%q' "$REMOTE_DIR")" \
    ${QUOTED_RECIPE_ARGS[@]+"${QUOTED_RECIPE_ARGS[@]}"} <<'SH' 2>&1
set -euo pipefail
ack_mode=$1 recipe=$2 tags=$3 deadline=$4 remote_dir=$5
shift 5
ack_flag=""
if [[ -n "$ack_mode" ]]; then
    letter=$(cdk agent-letter)
    if [[ "$ack_mode" == "auto" ]]; then
        codes=$(python3 -c 'import re,sys; print("-".join(re.findall(r"\[ack \d+/\d+: ([0-9A-Fa-f]+)\]", sys.stdin.read())))' <<<"$letter")
        ack_flag="--agent-code=$codes"
    else
        ack_flag="--agent-code=$ack_mode"
    fi
fi
cdk ${ack_flag:+"$ack_flag"} job create "$recipe" \
    -t "$tags" \
    --active-deadline-seconds "$deadline" \
    --map-dir "$HOME/$remote_dir/bundle:*:/opt/mooncake-bench" \
    "$@"
SH
) || {
    echo "$out" >&2
    exit 1
}
echo "$out"
job=$(grep -oE 'j-[0-9a-f]{8}(-[0-9a-f]{4}){3}' <<<"$out" | head -1)
[[ -n $job ]] || { echo "no job id in cdk's output" >&2; exit 1; }
echo "JOB_ID=$job"

if [[ -n ${NO_FOLLOW:-} ]]; then
    echo "== NO_FOLLOW=1: job $job submitted"
    exit 0
fi

echo "== 4/4 $job: waiting for the initiator, then following its log"
"${SSH[@]}" "$CDK_HOST" bash -s -- "$job" "$CDK_ACK_MODE" <<'SH'
set -euo pipefail
job=$1 ack_mode=$2
get_ack_flag() {
    if [[ -z "$ack_mode" ]]; then
        echo ""
        return
    fi
    local letter
    letter=$(cdk agent-letter)
    if [[ "$ack_mode" == "auto" ]]; then
        local codes
        codes=$(python3 -c 'import re,sys; print("-".join(re.findall(r"\[ack \d+/\d+: ([0-9A-Fa-f]+)\]", sys.stdin.read())))' <<<"$letter")
        echo "--agent-code=$codes"
    else
        echo "--agent-code=$ack_mode"
    fi
}
status() {
    local af
    af=$(get_ack_flag)
    cdk $af job list -o json | python3 -c "
import json, sys
print(next((j['job_status'] for j in json.load(sys.stdin) if j['id'] == '$job'), 'unknown'))"
}
initiator_ready() {
    local af log_out
    af=$(get_ack_flag)
    log_out=$(cdk $af job log "$job" -c initiator 2>&1) || return 1
    if grep -qE "Error from server|Error reading logs from Kubernetes|waiting to start|PodInitializing|ContainerCreating" <<<"$log_out"; then
        return 1
    fi
    [[ -n "$log_out" ]]
}
until initiator_ready; do
    s=$(status)
    echo "  $(date +%T) $s"
    case $s in Succeeded | Failed | Deleted* | Cancelled*) break ;; esac
    sleep 20
done
af=$(get_ack_flag)
cdk $af job log "$job" -c initiator -f || true
final_status="unknown"
for _ in $(seq 1 24); do
    final_status=$(status)
    case $final_status in Succeeded | Failed | Deleted* | Cancelled*) break ;; esac
    sleep 5
done
echo "== $job: $final_status"
if [[ "$final_status" != "Succeeded" ]]; then
    exit 1
fi
SH
