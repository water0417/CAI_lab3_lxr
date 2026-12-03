# 实验数据与重新作图索引

所有准确率在机器文件中使用0—1比例，时间使用秒，内存使用字节。报告显示百分数时乘100。

| 查找目标 | 文件位置 | 内容 |
|---|---|---|
| 初始固定实验计划 | `results/experiment_plan.csv` | 初始51组实验ID、组别、章节、对照、预算、配置路径 |
| 全部已生成实验计划 | `results/full_experiment_plan.csv` | 包含验证选型后各阶段，逐项记录预算、种子、对照、配置路径及状态 |
| 全部已完成实验 | `results/run_registry.csv` | 结果与源文件路径；pilot和formal分开标记 |
| 跨实验对比绘图 | `results/comparison_data.csv`、`results/comparison_figures/*_data.csv` | 扁平指标、配置因素、源文件和各对比图数据 |
| 原始数据及校验 | `data/metadata.json` | 数据SHA256、类别、归一化参数、划分信息 |
| 数据划分 | `data/split_manifest.csv`、`data/splits.npz` | 官方训练源索引及用途 |
| 实际训练样本/噪声 | `runs/<id>/training_manifest.csv` | 源索引、干净标签、实际训练标签 |
| 实际配置与环境 | `runs/<id>/config.json`、`environment.json` | 参数、软件、硬件、种子、划分哈希 |
| 跨实验配置并列表 | `results/configuration_overview.csv` | 所有已执行配置的关键变量及完整配置路径 |
| 运行代码版本 | `runs/<id>/source_manifest.json` | 源文件逐项SHA-256与组合校验值 |
| Loss/Accuracy曲线 | `runs/<id>/history.csv` | 每轮训练与验证指标、学习率、时间、吞吐 |
| 验证/测试逐样本输出 | `runs/<id>/*_predictions.npz` | `logits[N,10]`、`labels[N]`、`source_indices[N]` |
| 预测明细CSV | `runs/<id>/figures/*_predictions.csv` | 真实/预测类别、置信度、是否正确 |
| 混淆矩阵 | `runs/<id>/figures/*_confusion.csv` | 行=真实类，列=预测类，10类顺序固定 |
| 每类准确率 | `runs/<id>/figures/*_per_class.csv` | 类别、准确率（召回率）、样本数 |
| 校准与拒识曲线 | `runs/<id>/figures/*_reliability.csv`、`*_risk_coverage.csv` | 分箱统计、覆盖率、风险 |
| 校准温度 | `runs/<id>/temperature.json` | 独立校准集拟合结果 |
| Grad-CAM与特征图 | `runs/<id>/explanations/gradcam_data.npz` | 原图、归一化热图、全部通道激活、完整特征梯度、通道权重、ReLU前CAM、索引与类别 |
| 相同图像的跨模型解释 | `runs/<id>/matched_explanations/` | 与最终模型相同索引/排列的基线和学生热图、完整梯度及清单 |
| 解释样本选择 | `runs/<id>/explanations/sample_manifest.csv` | 真实/预测类别、置信度、目标类别 |
| 鲁棒性曲线 | `runs/<id>/robustness/robustness.csv` | 扰动类型、强度、指标 |
| 扰动原始预测 | `runs/<id>/robustness/*_predictions.npz` | 每个扰动条件逐样本logits |
| 扰动示例 | `runs/<id>/robustness/corruption_examples.npz` | 代表图像及索引 |
| 重复种子统计 | `results/seed_statistics.csv` | 均值、样本标准差、训练种子均值区间 |
| 配对统计 | `results/paired_statistics.json` | 配对bootstrap、McNemar及Holm校正 |
| 种子配对差值 | `results/seed_paired_differences.csv`、`seed_paired_summary.json` | 同种子最终方案减基线的差值与描述性区间 |
| 实际计算预算 | `results/compute_budget.csv` | 完整/部分遍历、处理图像数和批次更新尝试数 |
| 资源与存储汇总 | `results/training_resource_summary.csv`、`model_storage_summary.csv` | 训练吞吐/分配显存、推理与恢复文件的实际字节数 |
| 优化收益与成本 | `results/optimization_gain_cost.csv` | 匹配对照、评价集、准确率差、参数增量及共享训练观测耗时 |
| 长尾头部与尾部指标 | `results/longtail_group_metrics.csv` | 根据训练频数定义的头/尾三类平均召回率、Macro-F1及类别列表 |
| 最终模型与基线错误交集 | `results/final_baseline_error_overlap.csv` | 同一样本上共同正确、改正、新增错误和共同错误计数 |
| 集成 | `results/ensemble/` | 成员、逐样本预测、互补性、指标和图表 |
| 推理计时 | `runs/<id>/inference_timing.json` | 全部测量值、预热次数、设备与批量 |
| 完整预测器计时 | `results/predictor_timing.csv`、`predictor_timing_raw.csv` | batch1/128，含预处理、传输、TTA、集成和融合 |
| 最终汇总图 | `results/final_summary_figures/` | 种子均值/标准差、准确率与端到端延迟权衡 |
| 最终数据审计 | `results/final_integrity_audit.json`、`final_integrity_audit.csv` | 逐样本对齐、重算指标与冻结校验 |
| 本地归档核验 | `results/delivery_audit.json` | 上传前本地核验记录；仓库核查使用 `python scripts/verify_saved_results.py` |
| 选择修订与冻结 | `results/selection_amendment.json`、`freeze.json` | 验证反馈、原方案归档及测试前冻结证据 |
| 学生校准协议补充 | `results/calibration_protocol_amendment.json` | 正式测试前记录的验证依据、校准对象和固定样本数 |
| 数据来源说明 | 各图目录 `data_sources.json` | 图与数据文件的对应关系 |
| 权重与恢复文件 | `runs/<id>/checkpoints/best.pt`、`last.pt` | 最佳推理权重、完整恢复状态 |

## 读取NPZ示例

```python
import numpy as np
data = np.load('runs/A01_cnn/test_predictions.npz')
logits = data['logits']
labels = data['labels']
source_indices = data['source_indices']
predicted_labels = logits.argmax(axis=1)
```

CSV采用UTF-8 BOM以方便Excel直接打开。主要图表使用英文类别和轴标题以避免服务器中文字体缺失；中文解释与图注写入报告。
训练/验证/校准索引属于官方训练集，测试索引属于官方测试集；跨split合并数据时使用“split+source_index”联合标识。
正式报告为根目录的 `李昕芮lab3.pdf`。数据和图表按实验ID组织，移动时应保留目录结构。CIFAR-10原始图像与训练权重未纳入Git；归档指标和绘图数据可直接核查，权重由重新训练生成。

## 报告新增结果图

七项结果可视化位于 `results/report_figures/`，涵盖预训练、增强、消融、错误交集、扰动鲁棒性、标签噪声和种子配对。每幅图均保存300dpi PNG、SVG及同名 `_data.csv`；源文件映射见 `results/report_figures/data_sources.json`。重绘命令：`python scripts/plot_report_extensions.py`。
