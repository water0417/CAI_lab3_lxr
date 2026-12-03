# 当代人工智能 Lab3：图像分类模型的设计与实现

李昕芮，10243330406。

本实验使用 PyTorch 完成 CIFAR-10 十分类。在自定义 CNN 的基础上，对比网络架构、预训练、注意力、数据增强、损失函数和训练策略，并通过消融、多种子复验及扰动测试分析改进是否有效。

**实验报告：[李昕芮lab3.pdf](李昕芮lab3.pdf)**

## 实验内容与结果

基础部分包括数据划分、CNN 设计与训练、Loss/Accuracy 曲线、混淆矩阵、每类准确率及误分类分析。提升部分包括 ResNet18/MobileNetV3-small、ImageNet 微调、SE/CBAM、增强与损失对比、学习率调度、warmup、早停、EMA 和 Grad-CAM。扩展实验还记录了蒸馏、TTA、集成、校准、数据条件及计算成本。

| 方案 | 测试准确率 |
|---|---:|
| 自定义 CNN，60 轮 | 92.12% |
| ResNet18 基线，60 轮 | 94.29% |
| ResNet18 基线，180 轮 | 95.22% |
| 最终单模型，180 轮 | 95.32% |
| 最终单模型 + TTA | 95.75% |
| 四模型概率集成 | 96.24% |
| 集成 + TTA | 96.47% |

最终单模型为 CIFAR ResNet18 + CBAM + RandAugment + EMA，使用交叉熵。模型由验证集选择，测试结果不参与重新选型。它相对180轮基线仅提高0.10个百分点，配对检验未达到统计显著；独立种子复验也包含下降情况。最高准确率来自集成与TTA，推理成本相应增加，详细分析见报告。

## 文件说明

```text
├── 李昕芮lab3.pdf              实验报告
├── lab3/                      数据、模型、训练、评价与绘图代码
├── configs/                   各组实验的固定配置
├── data/                      划分索引、归一化统计与数据检查
├── runs/<实验ID>/              训练历史、逐样本预测、指标与图表
├── results/                   跨实验汇总、统计与测试前冻结记录
├── reports/                   绘图素材及训练过程使用的报告模板
├── scripts/                   复现、结果核查与绘图脚本
├── tests/                     数据、损失、模型及流程检查
├── requirements.txt           训练源码对应的依赖范围
├── requirements-reproduce.txt 本次训练所用的主要依赖版本
└── DATA_INDEX.md              原始结果与重绘文件索引
```

共保存65组正式训练结果、4组短预算搜索及6组工程试跑。结果中的 `purpose` 区分正式实验和试跑；报告性能以正式结果为准。全部配置与预算见 `results/full_experiment_plan.csv`，结果入口见 `results/run_registry.csv`。

仓库包含配置、历史、预测数组和图表。CIFAR-10原始图像、下载缓存及训练权重未纳入Git：原始数据由程序下载，权重可在从头训练后生成。本地权重的哈希清单见 `results/checkpoint_inventory.json`。仅克隆仓库可以核查指标和重绘图表；重新执行模型推理还需要对应权重。

## 环境安装

正式训练使用AutoDL RTX4090 24GB、16核CPU配额和120GiB内存。Python为3.10.8，PyTorch为2.1.2+cu118，torchvision为0.16.2+cu118。完整训练需要支持CUDA的NVIDIA GPU；核查结果、绘图和单元检查可使用CPU。

以下命令在仓库根目录执行，以Linux为例：

```bash
git clone https://github.com/water0417/CAI_lab3_lxr.git
cd CAI_lab3_lxr
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-reproduce.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

Windows使用Python3.10创建环境后，激活命令为 `.venv\Scripts\Activate.ps1`。已有匹配的PyTorch环境也可使用。`requirements.txt` 保留原实验版本，参与训练源码哈希核验；精确主要依赖见 `requirements-reproduce.txt`。

## 核查已保存结果

不需要重新下载数据或加载模型权重：

```bash
python -m unittest discover -s tests -v
python scripts/verify_saved_results.py
```

核查脚本对65组正式实验检查配置哈希、训练核心哈希、测试样本索引及标签一致性，并从保存的logits重算准确率、Macro-F1、NLL、ECE、AURC和混淆矩阵。它不读取未上传的权重，也不替代原始图像与训练过程的检查。

## 重新绘图

```bash
# 单组训练曲线、混淆矩阵及已有解释结果
python -m lab3.cli plot A01_cnn

# 重绘全部已保存的实验图表
python -m lab3.cli plot all

# 预训练、增强、消融、错误交集、鲁棒性、标签噪声和种子配对图
python scripts/plot_report_extensions.py

# 准确率—推理延迟与种子统计汇总图
python scripts/plot_final_summaries.py

# 分类流程和自定义CNN结构图
python scripts/plot_principles.py
```

绘图读取已有CSV/NPZ，不重新训练。输出包括300dpi PNG、SVG和绘图数据，`data_sources.json` 记录来源。报告新增结果图位于 `results/report_figures/`，更多路径见 [DATA_INDEX.md](DATA_INDEX.md)。中文图使用微软雅黑或黑体；Linux重绘时需安装中文字体，并将字体名加入脚本的 `font.sans-serif` 设置。

## 从头训练

已保存的 `runs/` 含完成状态，直接使用 `--resume` 会跳过完成项。因此先建立独立目录，避免覆盖本次结果：

```bash
python scripts/create_reproduction.py ../CAI_lab3_reproduce
cd ../CAI_lab3_reproduce
python -m lab3.cli doctor
python -m lab3.cli prepare
python -m lab3.cli audit-data
```

初始化脚本复制源码、固定配置、划分索引和已选方案，不复制已完成运行、预测、权重或测试冻结文件。`prepare` 下载官方CIFAR-10并准备数据；预训练模型在首次使用时下载ImageNet权重。

官方50,000张训练图像按类别划为45,000张训练、3,000张验证和2,000张校准图像，划分种子为20261201；官方10,000张测试图像保持独立。归一化统计仅由训练子集计算。

先复现自定义CNN：

```bash
python -m lab3.cli train configs/screen/A01_cnn.json --resume
```

该实验训练60轮，batch size为128，采用SGD、momentum=0.9、Nesterov、初始学习率0.1、权重衰减0.0005、余弦调度和裁剪/翻转增强，结果输出到 `runs/A01_cnn/`。单组训练结束后保存验证结果，正式测试须在完整流程冻结后执行。

复现完整固定实验矩阵：

```bash
python -u scripts/run_complete.py --jobs 2
```

程序依次完成筛选、180轮确认、消融、独立种子复验、蒸馏和限时训练，随后冻结本次权重并统一测试。普通训练最多两项并行，限时实验与最终推理计时串行独占GPU。中断后重跑同一命令，从最近完整轮次恢复，已完成项会跳过；恢复状态包含优化器、调度器、GradScaler、EMA和随机数状态。

这里复现已归档的固定方案：初次实验的验证选型与修订见 `results/combination_selection.json`、`results/final_selection.json`、`results/selection_amendment.json`。不需要运行 `plan` 或选型守护进程。不同硬件、软件与非确定性算子可能造成数值差异。

种子42用于选型，43/44/45用于独立复验。测试前冻结模型、集成成员、TTA和扰动协议，校准集只拟合温度。共享GPU训练时间不作为独占加速结论，同时间预算与推理延迟另行测量。
