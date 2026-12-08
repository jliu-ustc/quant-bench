#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# Shared environments may have a different checkout installed in editable mode.
export PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}"
envs_dir="${QUANT_BENCH_ENVS_DIR:-${project_dir%/*}/envs}"
export PATH="$PATH:$project_dir/.venv/bin:$envs_dir/quant-bench/.venv/bin"
bench="${QUANT_BENCH_BIN:-quant-bench}"
if ! command -v "$bench" >/dev/null 2>&1; then
    printf '[%s] ERROR [初始化] 找不到 Quant Bench 可执行文件。请安装项目或设置 QUANT_BENCH_BIN。\n' "$(date '+%m/%d/%y %H:%M:%S')" >&2
    exit 2
fi
exec "$bench" run --config "${QUANT_BENCH_CONFIG:-$project_dir/run.yaml}" "$@"
