# 示例和历史任务

这里保留 14 道未分级题。演示矩阵、调试和历史复评沿用原题号、评分规则、股票池与时间表。正式实验使用 [12 道因子题](../harbor/harbor-factor-12.json)和 [18 道盲诊题](../harbor/harbor-audit-18.json)。

| 目录 | 题数 | 内容 |
| --- | ---: | --- |
| `factor/` | 3 | 两市日频因子与旧版因子入库 |
| `prediction/` | 3 | 两市日频预测与旧版次日收益预测 |
| `portfolio/` | 3 | 两市日频组合与旧版反转组合 |
| `diagnosis/` | 3 | 策略修复、自由改进、受限调仓改进 |
| `end_to_end/` | 2 | 两市端到端研究 |

从项目根目录执行下列命令可以只检查配置，不调用模型。

```bash
./run.sh --check-config --task examples/factor/cn_daily_001.yaml
```

原十题演示矩阵仍为 `harbor/harbor-matrix.json`。七题诊断矩阵包含六道正式盲诊题和示例中的 `diagnosis/us_643.yaml`，可用于兼容性测试。使用旧路径复评时，加载器会在项目原文件缺失时查找迁移后的同名题。复评须使用当时的快照和冻结目录。参见[滚动前推回测](../docs/walk-forward.md)。
