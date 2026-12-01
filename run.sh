#!/usr/bin/env bash
set -euo pipefail

# 默认配置。模型、DataElf 程序和镜像也可由对应的环境变量覆盖。
project_dir="/mnt/shared-storage-user/evobox-share/liujiang/quant-bench"
task_file="/mnt/shared-storage-user/evobox-share/liujiang/quant-bench/tasks/factor/cn_001_research.yaml"  # 默认因子题，可选用研究资料
runs_dir="/mnt/shared-storage-user/evobox-share/liujiang/quant-bench/runs"                              # 结果目录
activate_file="/mnt/shared-storage-user/evobox-share/liujiang/envs/quant-bench/activate.sh"             # 运行环境
model="${DATAELF_PI_MODEL:-pjlab/DeepSeek-V4.1-Flash}"       # 模型标识
dataelf_bin="${DATAELF_BIN:-/mnt/shared-storage-user/evobox-share/liujiang/envs/dataelf/.venv/bin/dataelf}"
research_image="${QUANT_BENCH_IMAGE:-quant-bench-research:1}" # 预测镜像

cd -- "$project_dir"
source "$activate_file"
export DATAELF_PI_MODEL="$model"
export DATAELF_BIN="$dataelf_bin"
export QUANT_BENCH_IMAGE="$research_image"

# 首个参数可以指定任务，仅传选项时使用默认任务。
if (( $# == 0 )) || [[ $1 == -* ]]; then
    set -- "$task_file" "$@"
fi
exec quant-bench run --runs-dir "$runs_dir" "$@"
