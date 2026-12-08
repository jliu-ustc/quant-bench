# GPU 研究与分级收益预测

## 调度和隔离

用 `quant-bench run pi --config run.yaml --task tasks/prediction/us_1d_easy.yaml` 启动。省略 `--config` 的旧式原生入口不读取该文件。Harbor 的会话服务和独立 MCP 服务也读取同一配置。只有评测方持有调度配置。

从 `run.example.yaml` 复制 `gpu` 段。选择 `backend`，将 `root` 和 `storage_uri` 指向同一个独立暂存目录。H 集群示例使用常规配额。使用闲时队列时将提交命令中的项目、配额组和专用机器三个参数换成 `--task-type=idle`，查询及取消命令也应使用相同项目。使用具备所需库的受信镜像。正式实验应使用 `仓库@sha256:摘要`，仅使用标签时结果中的 `image_digest` 为空。部署前先用独立测试配置开启 GPU 做验收，成功后再打开正式配置的 `enabled`。默认关闭时不注册 GPU 工具。

调度命令是参数数组，支持 `{name}`、`{job_id}`、`{root}`、`{mount}`、`{timeout}` 和评测方提供的 `params`。提交和状态正则的第一个捕获组分别是调度编号和状态名。可配置历史查询 `history`、上传 `stage`、日志同步 `logs` 和回传 `collect`。共享盘无需额外复制命令。Slurm 示例的受信启动脚本由集群管理员提供，必须在单卡、无特权、独立容器中运行本次作业的 `worker.py`。特殊后端在 `type` 指定 `模块:工厂`，接收后端配置并实现 `GPUBackend` 的五个方法。评测端不得把调度原始输出直接交给智能体。

每个作业仅挂载一个由框架创建的随机目录。训练数据逐文件复制自 CPU 容器的授权挂载，代码通过 CPU 容器内的相对路径导出。Linux 启动程序清理环境变量、关闭额外文件描述符、降权，并使用 Landlock 和 seccomp 限制文件及网络访问。启动前检查敏感路径不可读、训练目录不可写、无法创建联网套接字、CUDA 可初始化并且仅有一张卡。失败时不执行提交代码。镜像应只含运行库，禁止在库目录放凭据、项目数据或额外挂载。集群本身负责容器、进程、内存和存储配额隔离。程序检查不能替代集群隔离。

## 智能体接口

1. 在 CPU 沙箱用 `run_python` 创建 `/work/exp/train.py` 和依赖文件。调用 `submit_gpu_job(bundle_dir="exp", seed=1207)`。作业异步运行，CPU 仍可继续研究。
2. 脚本从环境变量 `QB_TRAIN_DIR` 读取训练文件，从 `QB_SEED` 读取种子，自行设置所用库的随机种子，写入 `QB_OUTPUT_DIR`。各库与网络条件取决于离线镜像。
3. 用 `get_gpu_job(job_id)`，或 `wait_gpu_job(job_id, seconds=20)` 等待 1 至 60 秒。可调用 `cancel_gpu_job(job_id)`。成功后由 CPU 在 `/work/gpu_outputs/<job_id>/` 读取普通文件。日志只包含通过隔离检查后的训练输出。
4. 验证和正式评分始终在 CPU 完成。保存能在 CPU 载入的参数及推理代码，最终提交上限为 32 MiB。冻结后取消活动作业，复评不重新训练。

默认每轮最多五次提交、一次一个单卡作业，每个最多 1800 秒，累计 3600 秒。只对主动等待且处于排队状态的重叠时间抵扣，最多 1800 秒。不对普通查询、并行研究或训练时间抵扣。单次中间输出默认 64 MiB，CPU 的 /work 共 128 MiB，及时清理不再需要的中间产物。训练用量依据工作进程计时和调度轮询，精度受轮询和启动开销影响。结果记录预算、时长、训练代码和输出摘要、镜像、设备、驱动及种子。CUDA 字段来自 nvidia-smi，表示驱动支持的版本。

## 预测题

`tasks/prediction` 中每个市场和周期各有三个难度。A 股使用沪深 300 与中证 500 的逐日并集，美股使用标普 500。三档均提供 6 列行情、完整 Alpha158 和训练标签。训练文件为 `/data/train/features.csv`。时点 T 的标签为 `open[T+h+1] / open[T+1] - 1`，h 为 1 或 5。每个分区末尾 h+1 天无可用标签。

初级提供可改写的 `/data/baseline/train.py` 岭回归模板。中级自主开发。高级按固定种子和股票代码哈希分桶，70%、10%、20% 是分组概率，实际每日占比随成分变化。研究接口只可见训练组。验证和隐藏推理分别使用训练组及对应留出组，要求对所有指定股票给出有限预测，主分只取该期留出组。泛化差距为已见组减留出组。

提交目录必须有 `predict.py` 和拟合产物，入口为 `predict(history, as_of, symbols)`。框架逐日发送增量，提供最近 60 个交易日内的合资格记录，推理无 y。每组至少 90% 的可评分日须有有效横截面排名。每日 RankIC 等权，三个季度再等权。结果包含 RankICIR、正 IC 比例、MSE、RMSE 及相对同口径岭回归的差值。固定评分版本为 `prediction-transfer-v1`。

## 复现

在仓库根目录运行。每次更换快照或评分规则使用新输出目录。实验目录只给评测方，不能挂载到智能体。使用完整快照计算的固定特征仅用于受信机械对照，正式验收走逐日 Docker 评分器。

```bash
quant-bench harbor prepare
export PYTHONPATH="$PWD:$PWD/src:$PWD/tests"
QUANT_BENCH_DOCKER_TESTS=1 python -m unittest discover -s tests -q
QUANT_BENCH_HARNESS_TESTS=1 python -m unittest test_harnesses.NativeHarnessTests
out=runs/prediction-controls
for market in cn us
do
  python scripts/prediction_panels.py "$out" "$market"
  python scripts/prediction_acceptance.py "$out" "$market"
  python scripts/prediction_baselines.py --root "$out" --market "$market"
done
python scripts/prediction_report.py "$out"
python scripts/prediction_device.py "$out/ridge" --model ridge --device cpu
python scripts/prediction_device.py "$out/ridge" --model ridge --device gpu --config run.yaml
# 以下两项需要各自的镜像安装 PyTorch
python scripts/prediction_device.py "$out/mlp" --model mlp --device cpu
python scripts/prediction_device.py "$out/mlp" --model mlp --device gpu --config run.yaml
```

九种机械对照为单特征、普通线性回归、岭回归、LightGBM、XGBoost、MLP、GRU、Transformer 和集成。每组固定抽取 16384 个合法训练样本，在相同样本上对比 158 列和 164 列，覆盖完整股票组和留出组。初级与中级采用相同机械提交，故共享一组结果。设备对照在训练期按相同随机键抽样，冻结模型后用 CPU 逐日评分。岭回归对照用 CUDA 驱动执行双精度矩阵乘积，求解线性方程和推理均在 CPU 完成。单独计时包含 CUDA 初始化、即时编译和数据传输，不能代表完整训练速度。MLP 对照需要 GPU 镜像安装支持 CUDA 的 PyTorch。模板效应需比较独立智能体运行，不能从相同机械提交推断。

跨集群验收需要验证提交、查询、取消、超时回收、输出回传、隔离失败时拒绝执行以及 CPU 加载冻结模型。仅通过调度模拟或显卡发现测试不足以开放正式 GPU 权限。
