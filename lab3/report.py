"""Incremental Markdown report. Only owned LAB3 markers are replaced."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from contextlib import contextmanager


@contextmanager
def report_lock():
    path = ROOT / "results" / ".report.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if __import__("os").name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if __import__("os").name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

from .common import ROOT, write_csv, write_json


def inject(text, heading, key, content):
    start, end = f"<!-- LAB3:{key}:BEGIN -->", f"<!-- LAB3:{key}:END -->"
    block = f"{start}\n{content.strip()}\n{end}"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text)
    match = re.search(r"^#{2,4} " + re.escape(heading) + r"[^\n]*$", text, re.M)
    if match:
        return text[:match.end()] + "\n\n" + block + "\n" + text[match.end():]
    return text


PRINCIPLES = {
"2.1 ": "卷积层通过局部连接和参数共享提取空间特征；BatchNorm 对批内特征进行标准化，ReLU 引入非线性，池化缩小空间尺寸。全局平均池化将各通道响应聚合为分类特征，减少全连接层参数。",
"2.2 ": "ResNet 使用 y=F(x)+x 的残差连接改善深层网络优化。MobileNetV3 结合深度可分离卷积、倒残差及轻量注意力，降低计算量。轻量化收益需在相同设备上实测，而不能只由参数量推断。",
"2.3 ": "迁移学习以 ImageNet 预训练权重初始化骨干，替换为十分类头；先训练分类头，再以较小骨干学习率微调。对照组使用相同输入尺寸和网络适配，仅改变初始化与预先声明的微调策略。",
"2.4 ": "SE 由全局平均池化和瓶颈映射产生通道权重。CBAM 先融合平均/最大池化得到通道权重，再由通道聚合图产生空间权重。本实验将模块插入残差分支末端、残差相加之前。",
"2.5 ": "基础增强使用反射填充后的随机裁剪和水平翻转。Random Erasing 随机遮挡；RandAugment 随机组合图像变换；Mixup 对图像与标签做凸组合；CutMix 替换局部矩形，并按实际区域面积混合标签。Dropout、权重衰减用于控制过拟合。",
"2.6 ": "交叉熵为 -Σ y_k log p_k。标签平滑使用 y'=(1-ε)y+ε/K。Focal Loss 为 -Σ y_k(1-p_k)^γ log p_k。混合增强采用软标签损失，不将混合标签强制转回单一类别。长尾实验另比较类别加权交叉熵。",
"2.7 ": "余弦调度逐步降低学习率，warmup 在初期逐步提升学习率；早停依据验证集停止训练。EMA 对模型浮点状态进行指数平均，整数计数直接复制。AMP 在设备支持时使用低精度计算及必要的梯度缩放，其主要评价维度是效率和稳定性。",
"2.8 ": "令教师、学生logits分别为z_t、z_s，温度分布为p_t^T=softmax(z_t/T)、p_s^T=softmax(z_s/T)。蒸馏损失为L=(1-α)L_sup+αT² KL(p_t^T || p_s^T)。教师固定参数，学生与独立训练对照保持训练数据和预算一致。本实验T=4、α=0.5；温度用于缩放logits后再归一化。",
"2.9 ": "TTA 对原图与水平翻转图的预测概率求平均。集成对验证集预先选定成员的概率求平均。集成成员、融合权重和变换在最终测试前冻结；准确率与增加的推理成本同时报告。",
"2.10 ": "Grad-CAM 对目标类别分数求特征图梯度，以空间平均梯度加权激活，再经过 ReLU 生成热图。热图用于辅助观察关注区域，不能证明因果解释或预测正确性。",
"2.11 ": "温度缩放在独立校准集最小化 NLL，用 logits/T 修正置信度。正温度不会改变单模型 argmax 类别。ECE 使用固定等宽置信度分箱；选择性预测按置信度排序，报告覆盖率和保留样本错误率。",
"2.12 ": "鲁棒性通过固定类型、强度和随机种子的图像扰动评估。多训练种子标准差衡量训练随机性；配对 bootstrap 置信区间反映固定模型在测试样本上的不确定性；McNemar 检验比较同一样本上的正确/错误配对。两类不确定性分别呈现。",
}


def initialize_report():
    report = ROOT / "Lab3报告.md"
    backup = ROOT / "reports" / "report_template.md"
    backup.parent.mkdir(exist_ok=True)
    if not report.exists() and backup.exists():
        shutil.copy2(backup, report)
    if not backup.exists():
        shutil.copy2(report, backup)
    text = report.read_text(encoding="utf-8")
    content = {
        "1.1 ": "CIFAR-10 图像分类要求在低分辨率彩色图像上识别十类目标。本实验研究网络结构、训练方法、迁移学习及预测可靠性，并通过对照、消融和统计分析验证改进。",
        "1.2 ": "完成自定义 CNN、训练/验证划分、独立测试、Loss/Accuracy 曲线、混淆矩阵、每类及总准确率和误分类分析；覆盖预训练、架构对比、注意力、学习率调度、早停、增强、损失改进和可解释性，进一步研究效率、蒸馏、集成、校准和数据条件变化。",
        "1.3 ": "研究问题包括：哪些改进稳定有效；收益是否依赖数据量与分布；改进是否来自额外计算；预测是否可靠且可解释。基础要求和全部提升方向的完成依据在5.1逐项核查。",
        "1.4 ": "数据检查与固定划分 → 基线、架构、单项及数据专题筛选 → 完整确认与组合消融 → 验证反馈选择最终方案 → 三独立种子复验与蒸馏 → 独占时间预算 → 冻结模型、集成、TTA、解释及扰动协议 → 统一官方测试 → 解释、可靠性、鲁棒性和统计分析。",
        "3.2 ": "使用官方 CIFAR-10：50,000 张开发图像、10,000 张官方测试图像，尺寸32×32，10类。下载由 torchvision 校验官方 MD5；记录本地数据 SHA-256、标签范围、类别数量及划分互斥性。",
        "3.3 ": "按类别分层、固定种子20261201，将官方训练集划分为45,000训练、3,000验证、2,000校准。归一化均值和标准差仅从45,000训练图像估计。索引见 data/split_manifest.csv，元数据见 data/metadata.json。",
        "3.4 ": "自定义 CNN 含三个双卷积块，通道64/128/256，每块后最大池化，再全局平均池化、Dropout与十分类层。CIFAR ResNet18 使用3×3步长1首层并移除最大池化；迁移对照保留7×7预训练系数、首层步长改为1且移除最大池化。MobileNetV3-small首层步长改为1。ResNet18/MobileNetV3-small预训练权重来自 torchvision 的 ImageNet-1K DEFAULT 权重；确切配置和来源由运行文件记录。",
        "3.5 ": "初始固定矩阵保存在 configs/manifest.json 和 results/experiment_plan.csv；验证选型后生成的确认、消融、重复、蒸馏及限时配置一并列入 results/full_experiment_plan.csv。单因素实验固定其余配置；组合方案和集成成员由验证集选择。pilot/verification 是工程验证，不作为正式性能结论。",
        "3.6 ": "采用SGD、momentum=0.9、Nesterov和权重衰减。各组配置独立保存；筛选、完整训练和多种子复验使用不同实验编号。预训练骨干与分类头采用分组学习率，初期仅训练分类头。具体预算见各实验config.json，不将短训练筛选结果表述为充分收敛结果。",
        "3.7 ": "总准确率为正确样本数/总样本数；每类准确率为该类正确数/该类总数（召回率）。另报告Macro-F1、NLL、15等宽箱ECE、AURC。混淆矩阵的行为真实类别，列为预测类别，并提供计数及按行归一化两个版本。准确率在数据文件中保存为0—1比例，报告表格转换为百分数。",
        "3.8 ": "同时比较相同epoch上限和预先固定的训练时间预算。根据先导吞吐测量，分类筛选、确认和重复训练最多两个任务共享GPU，保持各自样本、更新次数和配置，显式记录资源共享。共享GPU的运行耗时不能用于独占速度或因果效率结论。相同时间预算实验、硬件微基准和最终推理计时使用独占GPU；按时间预算的学习率采用时间进度余弦衰减。推理计时在同设备、同输入尺寸与批量下预热后重复测量，CUDA前后同步。参数量、推理权重大小与含优化器的恢复文件大小分别记录。",
        "3.9 ": "训练与选型仅访问训练/验证集；校准集只拟合温度。完成模型选择后由 freeze 命令记录权重和配置哈希、集成成员、TTA、解释与扰动方案。evaluate命令要求有效freeze.json，测试结果不得用于继续选型。",
        "3.10 ": "单项筛选后组合有效方法并逐项消融，另做CutMix×Label Smoothing交互。扩展专题含10%/25%/50%/100%嵌套训练子集、受控长尾和0%/10%/20%对称错误标签。只修改训练子集，验证/校准/测试保持原始标签与固定划分。",
        "3.11 ": "探索使用单种子；正式核心比较至少3个训练种子，资源允许时5个。数据划分固定而训练种子变化。报告均值、样本标准差及固定模型配对bootstrap区间；必要时对预先规定比较进行McNemar检验和Holm校正。",
        "3.12 ": "每组实验保存config.json、environment.json、training_manifest.csv、history.csv、summary.json、状态文件及best/last权重。原始预测保存NPZ，包含logits、标签和源索引。图表保存300dpi PNG和SVG，旁边保留绘图CSV和data_sources.json。每组完成后自动更新本报告中的生成区域，未完成项目明确标记。",
        "5.2 ": "正式实验尚未完成，暂不填写模型性能或总体优劣结论。",
        "6.3 ": "控制架构、输入尺寸、增强、训练预算及调参预算等混杂因素；单次小幅提升不能视为稳定结论。预训练使用外部ImageNet数据，需与从零训练区分。Grad-CAM不提供因果解释。低分辨率、有限验证样本和多项探索可能限制结论的外推性。",
        "6.4 ": "初始化检查发现本机为CPU版PyTorch，CUDA不可用；正式配置要求CUDA并拒绝静默降级。AutoDL GPU用于完整训练，本机承担数据准备和工程验证，二者环境分别归档。",
        "6.5 ": "在完成当前预注册矩阵后，可进一步研究更大规模数据与跨数据集泛化。新增方向应另建配置与测试协议，不依据当前测试集反复优化。",
        "附录 A：": "运行说明见 README.md；代码入口为 python -m lab3.cli。",
        "附录 B：": "初始筛选矩阵见 configs/manifest.json，含自适应阶段的全部已生成配置见 results/full_experiment_plan.csv；执行参数并列表见 results/configuration_overview.csv，各次运行的完整配置见 runs/<id>/config.json。",
        "附录 C：": "结果索引见 results/run_registry.csv；逐轮指标见 runs/<id>/history.csv；每个指标保留来源实验ID。",
        "附录 D：": "图表与对应CSV位于 runs/<id>/figures/；数据来源见 data_sources.json；原始预测见 *_predictions.npz。",
        "附录 E：": "最佳推理权重和恢复状态见 runs/<id>/checkpoints/；环境见 environment.json；测试冻结记录见 results/freeze.json。",
    }
    content.update(PRINCIPLES)
    for heading, body in content.items():
        text = inject(text, heading, "section_" + heading.strip().replace(" ", "_"), body)
    text = inject(text, "参考文献", "references", "1. Krizhevsky. Learning Multiple Layers of Features from Tiny Images, 2009.\n2. He et al. Deep Residual Learning for Image Recognition, 2016.\n3. Hu et al. Squeeze-and-Excitation Networks, 2018.\n4. Woo et al. CBAM, 2018.\n5. Howard et al. Searching for MobileNetV3, 2019.\n6. Zhang et al. mixup, 2018.\n7. Yun et al. CutMix, 2019.\n8. Lin et al. Focal Loss, 2017.\n9. Selvaraju et al. Grad-CAM, 2017.\n10. Guo et al. On Calibration of Modern Neural Networks, 2017.\n11. Hinton et al. Distilling the Knowledge in a Neural Network, 2015.\n12. Cubuk et al. RandAugment, 2020.\n13. Zhong et al. Random Erasing Data Augmentation, 2020.\n14. Szegedy et al. Rethinking the Inception Architecture for Computer Vision, 2016.\n15. Loshchilov and Hutter. SGDR, 2017.")
    report.write_text(text, encoding="utf-8")


def refresh():
    with report_lock():
        compact = ROOT / "reports" / "compact_mode.json"
        archive = ROOT / "Lab3报告_完整存档.md"
        if compact.exists() and archive.exists():
            shutil.copy2(archive, ROOT / "Lab3报告.md")
            _refresh_unlocked()
            shutil.copy2(ROOT / "Lab3报告.md", archive)
            from scripts.compact_report import build
            return build()
        return _refresh_unlocked()


def _refresh_unlocked():
    initialize_report()
    report = ROOT / "Lab3报告.md"
    text = report.read_text(encoding="utf-8")
    rows, sections = [], {}
    for path in sorted((ROOT / "runs").glob("*")):
        if not (path / "summary.json").exists():
            continue
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        test = json.loads((path / "test_metrics.json").read_text(encoding="utf-8")) if (path / "test_metrics.json").exists() else None
        row = {"id": config["id"], "group": config.get("group", "verification"),
               "purpose": config.get("purpose", "formal"), "seed": config["seed"],
               "epochs": summary["completed_epochs"], "best_epoch": summary["best_epoch"],
               "validation_accuracy": summary["validation"]["accuracy"],
               "test_accuracy": test["accuracy"] if test else None,
               "parameters": summary["parameters"], "elapsed_seconds": summary["elapsed_seconds"],
               "config": f"runs/{path.name}/config.json", "history": f"runs/{path.name}/history.csv",
               "predictions": f"runs/{path.name}/validation_predictions.npz"}
        rows.append(row)
        if config.get("purpose", "formal") in ["formal", "screening"]:
            sections.setdefault(config.get("report_section", "4.15.1 "), []).append(row)
        note = (f"# {path.name}\n\n状态：已完成；用途：{row['purpose']}。\n\n"
                f"训练 {row['epochs']} 轮，最佳第 {row['best_epoch']} 轮；验证准确率 {100*row['validation_accuracy']:.2f}%。"
                f"测试准确率：{100*test['accuracy']:.2f}%。\n" if test else
                f"# {path.name}\n\n状态：已完成；用途：{row['purpose']}。\n\n"
                f"训练 {row['epochs']} 轮，最佳第 {row['best_epoch']} 轮；验证准确率 {100*row['validation_accuracy']:.2f}%。"
                "测试尚未运行，该验证结果不能替代官方测试结果。\n")
        note += (f"\n参数量：{row['parameters']:,}；耗时：{row['elapsed_seconds']:.1f}秒。\n\n"
                 f"配置：[config.json](../../runs/{path.name}/config.json)；"
                 f"逐轮数据：[history.csv](../../runs/{path.name}/history.csv)。\n\n"
                 f"![训练曲线](../../runs/{path.name}/figures/training_curves.png)\n\n"
                 "本条记录由实际运行文件生成；方法效果须与匹配对照比较后判定。\n")
        if row["purpose"] == "screening":
            note=note.replace("测试尚未运行，该验证结果不能替代官方测试结果。", "短预算筛选只使用验证集，按协议不运行官方测试；不将其当作最终性能。")
        note_path = ROOT / "reports" / "experiments" / f"{path.name}.md"
        note_path.parent.mkdir(exist_ok=True)
        note_path.write_text(note, encoding="utf-8")
    write_csv(ROOT / "results" / "run_registry.csv", rows,
              ["id", "group", "purpose", "seed", "epochs", "best_epoch", "validation_accuracy", "test_accuracy",
               "parameters", "elapsed_seconds", "config", "history", "predictions"])
    manifest_path = ROOT / "configs" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"experiments": []}
    for experiment in manifest["experiments"]:
        sections.setdefault(experiment.get("report_section", "4.15.1 "), [])
    for section, records in sections.items():
        if records:
            body = "| 实验ID | 用途 | 轮数 | 最佳轮 | 验证准确率 | 测试准确率 | 参数量 | 耗时(s) |\n|---|---|---:|---:|---:|---:|---:|---:|\n"
            for row in records:
                test_string = (f"{row['test_accuracy']*100:.2f}%" if row["test_accuracy"] is not None else
                               "不测试（短预算筛选）" if row["purpose"] == "screening" else "待统一测试")
                body += f"| [{row['id']}](reports/experiments/{row['id']}.md) | {row['purpose']} | {row['epochs']} | {row['best_epoch']} | {row['validation_accuracy']*100:.2f}% | {test_string} | {row['parameters']:,} | {row['elapsed_seconds']:.1f} |\n"
            body += "\n以下曲线来自已完成运行；完整数据和图表见实验记录链接。\n"
            body += f"\n![{records[-1]['id']}训练曲线](runs/{records[-1]['id']}/figures/training_curves.png)\n"
            body += ("\n验证结果用于选择，测试结果仅作冻结方案的最终报告。" if all(r['test_accuracy'] is not None or r['purpose']=='screening' for r in records)
                     else "\n分项解释随匹配实验完成而更新；验证结果用于选型，不能替代最终测试。")
            comparisons = []
            for row in records:
                config = json.loads((ROOT / row["config"]).read_text(encoding="utf-8"))
                reference = next((r for r in rows if r["id"] == config.get("comparison")), None)
                if reference:
                    delta = 100 * (row["validation_accuracy"] - reference["validation_accuracy"])
                    sentence = f"- {row['id']} 相对 {reference['id']}：验证准确率变化 {delta:+.2f} 个百分点"
                    if row["test_accuracy"] is not None and reference["test_accuracy"] is not None:
                        sentence += f"，测试准确率变化 {100*(row['test_accuracy']-reference['test_accuracy']):+.2f} 个百分点"
                    sentence += f"；记录总耗时分别为 {row['elapsed_seconds']:.1f}s 和 {reference['elapsed_seconds']:.1f}s。"
                    comparisons.append(sentence)
            if comparisons:
                body += "\n\n匹配对照的描述性结果：\n\n" + "\n".join(comparisons)
                body += "\n\n以上差异需结合重复种子、设备环境与预算解释，不由单次变化认定显著性或因果关系。"
        else:
            body = "**状态：待运行。** 已纳入实验矩阵，尚无实际结果；不填写推测数据。"
        text = inject(text, section, "results_" + section.strip(), body)
    completed_formal = [row for row in rows if row["purpose"] == "formal"]
    completed_pilot = [row for row in rows if row["purpose"] != "formal"]
    screening_count=sum(row['purpose']=='screening' for row in completed_pilot)
    engineering_count=len(completed_pilot)-screening_count
    progress = f"正式训练完成 {len(completed_formal)} 组；短预算超参数筛选完成 {screening_count} 组；工程验证/预实验完成 {engineering_count} 组。各组状态与配置见 results/run_registry.csv 和 configs/manifest.json。"
    text = inject(text, "5.1 ", "progress", progress)
    env = ROOT / "results" / "environment.json"
    if env.exists():
        e = json.loads(env.read_text(encoding="utf-8"))
        text = inject(text, "3.1 ", "environment", f"当前记录环境：Python {e['python'].split()[0]}，PyTorch {e['torch']}，torchvision {e['torchvision']}；CUDA可用：{e['cuda_available']}。GPU：{', '.join(e['cuda_devices']) or '未检测到'}。各运行环境单独保存在 runs/<id>/environment.json，跨设备结果不合并计时比较。")
    metadata = ROOT / "data" / "metadata.json"
    if metadata.exists():
        m = json.loads(metadata.read_text(encoding="utf-8"))
        if "counts" in m:
            text = inject(text, "3.3 ", "actual_split", f"实际数据量：{m['counts']}。训练子集逐通道均值为{[round(x,6) for x in m['normalization']['mean']]}，标准差为{[round(x,6) for x in m['normalization']['std']]}；划分SHA-256为 `{m['split_sha256']}`。")
    audit = ROOT / "data" / "audit.json"
    if audit.exists():
        a = json.loads(audit.read_text(encoding="utf-8"))
        text = inject(text, "3.2 ", "actual_audit", f"实际检查：形状、数据类型和标签检查均通过；三个开发子集源索引互斥。开发集完全相同图像的重复组数为{a['development_duplicate_image_groups']}；官方训练与测试共享完全相同图像哈希数为{a['official_train_test_shared_image_hashes']}。此检查不覆盖近似重复。类别数量见 data/class_counts.csv。\n\n![训练集分层样本](results/data_figures/training_samples.png)")
    verification = ROOT / "results" / "verification.json"
    if verification.exists():
        v = json.loads(verification.read_text(encoding="utf-8"))
        text = inject(text, "4.14.5 ", "restart_verification", f"合成数据工程验证：不中断训练2轮与训练1轮后恢复1轮对比，模型状态完全相同：{v['model_state_exact_equal']}，EMA完全相同：{v['ema_state_exact_equal']}，逐轮指标相同：{v['history_metrics_exact_equal']}。本验证不属于CIFAR-10性能实验；原始验证记录见 results/verification.json。")
    if completed_pilot:
        actual_pilots = [r for r in completed_pilot if r["purpose"] == "pilot"]
        if actual_pilots:
            body = "真实CIFAR-10工程预实验（不作为正式模型性能结论）：\n\n"
            for r in actual_pilots:
                s = json.loads((ROOT / "runs" / r["id"] / "summary.json").read_text(encoding="utf-8"))
                body += f"- [{r['id']}](reports/experiments/{r['id']}.md)：训练样本{s['training_samples']}张，训练{r['epochs']}轮，最佳验证准确率{100*r['validation_accuracy']:.2f}%，未访问测试集。\n"
            body += "\n小样本、极短预算结果仅检查数据、训练、保存和绘图流程，不能外推为完整训练效果。完整训练前应结合GPU先导实验检查学习率、收敛与数值稳定性。"
            text = inject(text, "4.14.5 ", "actual_pilot", body)
    text = append_post_test(text)
    from .report_sections import enrich
    text = enrich(text, rows, inject)
    report.write_text(text, encoding="utf-8")
    pending = []
    for config_path in (ROOT / "configs").glob("*/*.json"):
        c = json.loads(config_path.read_text(encoding="utf-8"))
        run = ROOT / "runs" / c["id"]
        state_path = run / "status.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))["state"] if state_path.exists() else "pending"
        pending.append({"id": c["id"], "purpose": c["purpose"], "state": state,
                        "config": str(config_path.relative_to(ROOT)).replace("\\", "/")})
    write_json(ROOT / "results" / "progress.json", {"experiments": pending,
               "formal_completed": len(completed_formal), "engineering_or_screening_completed": len(completed_pilot),
               "test_frozen": (ROOT / "results" / "freeze.json").exists()})
    status = ("# 实验进度\n\n" + progress + "\n\n"
              "| 实验ID | 用途 | 状态 | 配置 |\n|---|---|---|---|\n")
    for item in pending:
        status += f"| {item['id']} | {item['purpose']} | {item['state']} | [{item['config']}]({item['config']}) |\n"
    status += "\n验证选型后生成确认、消融、重复种子、蒸馏和时间预算配置；当前未生成不表示取消。\n"
    (ROOT / "EXPERIMENT_STATUS.md").write_text(status, encoding="utf-8")


def append_post_test(text):
    freeze = ROOT / "results" / "freeze.json"
    if not freeze.exists():
        return text
    protocol = json.loads(freeze.read_text(encoding="utf-8"))
    final = ROOT / "runs" / protocol["final_run"]
    if not (final / "test_metrics.json").exists():
        return text
    final_metrics = json.loads((final / "test_metrics.json").read_text(encoding="utf-8"))
    figure_path = str(final.relative_to(ROOT)).replace("\\", "/")
    per_class="| 类别 | 测试样本数 | 正确数 | 每类准确率 |\n|---|---:|---:|---:|\n"
    from .common import CLASSES
    for i,name in enumerate(CLASSES):
        matrix=final_metrics["confusion_matrix"]
        per_class+=f"| {name} | {sum(matrix[i])} | {matrix[i][i]} | {100*final_metrics['per_class_accuracy'][i]:.2f}% |\n"
    per_class+=f"| 总体 | {final_metrics['n']} | {sum(final_metrics['confusion_matrix'][i][i] for i in range(10))} | {100*final_metrics['accuracy']:.2f}% |\n"
    text = inject(text, "4.10.1 ", "test_confusion", f"最终单模型 {final.name} 测试总准确率为 {100*final_metrics['accuracy']:.2f}%，Macro-F1为{final_metrics['macro_f1']:.4f}。每类准确率定义为该类召回率。\n\n"+per_class+f"\n![测试混淆矩阵]({figure_path}/figures/test_confusion_normalized.png)\n\n![每类准确率]({figure_path}/figures/test_per_class_accuracy.png)\n\n计数矩阵与每类原始数值见 {figure_path}/figures/test_confusion.csv 和 test_per_class.csv。")
    explanation = final / "explanations" / "gradcam_data.npz"
    if explanation.exists():
        text = inject(text, "4.10.4 ", "gradcam", f"热图目标为预测类别；样本包括正确案例和高置信度错误。\n\n![Grad-CAM]({figure_path}/explanations/gradcam_examples.png)\n\n![中间特征]({figure_path}/explanations/featuremaps_example.png)\n\n原始图像、热图、特征及索引见 {figure_path}/explanations/gradcam_data.npz；解释仅作定性辅助。")
        text = inject(text, "4.10.2 ", "errors", f"![正确与错误案例]({figure_path}/explanations/correct_and_error_examples.png)\n\n选择方式与逐样本标签见 {figure_path}/explanations/sample_manifest.csv。展示样本为确定性挑选，不代表随机错误比例。")
    calibrated = final / "test_calibrated_metrics.json"
    if calibrated.exists():
        metrics = json.loads(calibrated.read_text(encoding="utf-8"))
        temperature = json.loads((final / "temperature.json").read_text(encoding="utf-8"))["temperature"]
        text = inject(text, "4.11.2 ", "calibration", f"校准集拟合温度T={temperature:.4f}。测试ECE由{final_metrics['ece']:.4f}变为{metrics['ece']:.4f}，NLL由{final_metrics['nll']:.4f}变为{metrics['nll']:.4f}。温度缩放不改变argmax分类；其作用是调整置信度，是否改善以实际指标判断。\n\n![校准可靠性图]({figure_path}/figures/test_calibrated_reliability_risk.png)")
        text = inject(text, "4.11.3 ", "risk", f"校准前AURC={final_metrics['aurc']:.4f}，校准后AURC={metrics['aurc']:.4f}；具体覆盖率—风险数据见 {figure_path}/figures/test_risk_coverage.csv 与 test_calibrated_risk_coverage.csv。正温度保留类别argmax，但不同样本的置信度排序仍可能变化。")
    if (final / "robustness" / "robustness.csv").exists():
        text = inject(text, "4.12.2 ", "corruption", f"![图像扰动性能]({figure_path}/robustness/robustness_curves.png)\n\n原始统计见 {figure_path}/robustness/robustness.csv，每个条件的预测单独保存。本实验为自定义确定性扰动，不表述为标准CIFAR-10-C成绩。")
    ensemble_metrics = ROOT / "results" / "ensemble" / "test_metrics.json"
    if ensemble_metrics.exists():
        em = json.loads(ensemble_metrics.read_text(encoding="utf-8"))
        text = inject(text, "4.9.3 ", "ensemble", f"验证集预先确定的集成成员为 {', '.join(protocol['ensemble_members'])}，采用等权概率平均。测试准确率{em['accuracy']*100:.2f}%，相对最终单模型变化{100*(em['accuracy']-final_metrics['accuracy']):+.2f}个百分点。成员互补性和原始预测见 results/ensemble/。")
    tta_path = final / "test_tta_metrics.json"
    if tta_path.exists():
        tta = json.loads(tta_path.read_text(encoding="utf-8"))
        text = inject(text, "4.9.1 ", "tta", f"原图与水平翻转概率平均后，测试准确率{100*tta['accuracy']:.2f}%，相对无TTA变化{100*(tta['accuracy']-final_metrics['accuracy']):+.2f}个百分点；前向次数为两次，实际总延迟需要另行计量。")
    statistics = ROOT / "results" / "paired_statistics.json"
    if statistics.exists():
        values = json.loads(statistics.read_text(encoding="utf-8"))
        body = "| 对照A | 方法B | 准确率差(B−A,百分点) | 配对bootstrap 95%区间(百分点) | McNemar Holm p |\n|---|---|---:|---|---:|\n"
        for row in values:
            ci = [100*x for x in row["paired_bootstrap_95_ci"]]
            body += f"| {row['a']} | {row['b']} | {100*row['accuracy_difference_b_minus_a']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {row['mcnemar_holm_p']:.4g} |\n"
        body += "\n固定模型的测试样本不确定性见此表；训练随机性另见 results/seed_statistics.csv，两者不相互替代。"
        text = inject(text, "4.15.3 ", "statistics", body)
    summary = f"验证集选定最终单模型 {final.name}；其官方测试准确率{100*final_metrics['accuracy']:.2f}%，Macro-F1={final_metrics['macro_f1']:.4f}。单模型、TTA与集成分开报告。实际结论以完整对照、种子统计和计算成本共同判断。"
    baseline_metrics_path = ROOT / "runs" / "F00_baseline" / "test_metrics.json"
    if baseline_metrics_path.exists():
        baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
        text = inject(text, "4.15.2 ", "final_comparison", f"最终单模型 {final.name} 的测试准确率为{100*final_metrics['accuracy']:.2f}%，180轮ResNet18基线为{100*baseline_metrics['accuracy']:.2f}%，差值{100*(final_metrics['accuracy']-baseline_metrics['accuracy']):+.2f}个百分点。Macro-F1分别为{final_metrics['macro_f1']:.4f}和{baseline_metrics['macro_f1']:.4f}。该组使用选型种子42；独立确认种子43/44/45统计另列，避免将选型结果等同独立重复证据。")
    core = []
    for identifier in dict.fromkeys(["A01_cnn", "A02_resnet", "A07_mobile_pretrained", "F00_baseline", final.name, "I_student_standalone", "I_student_kd"]):
        run = ROOT / "runs" / identifier
        if not (run / "test_metrics.json").exists():
            continue
        metric = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))
        run_summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        core.append({"id": identifier, "epochs": run_summary["completed_epochs"], "accuracy": metric["accuracy"],
                     "macro_f1": metric["macro_f1"], "parameters": run_summary["parameters"],
                     "training_seconds": run_summary["elapsed_seconds"]})
    if core:
        write_csv(ROOT / "results" / "core_results.csv", core)
        body = "| 模型 | 轮数 | 测试准确率 | Macro-F1 | 参数量 | 训练时间(s) |\n|---|---:|---:|---:|---:|---:|\n"
        for row in core:
            body += f"| {row['id']} | {row['epochs']} | {100*row['accuracy']:.2f}% | {row['macro_f1']:.4f} | {row['parameters']:,} | {row['training_seconds']:.1f} |\n"
        body += "\n表中不同阶段的轮数明确列出；不同预算模型的差异不能仅归因于架构。原始汇总见 results/core_results.csv。"
        text = inject(text, "4.15.1 ", "core_results", body)
    text = inject(text, "5.2 ", "section_5.2", summary)
    return text


if __name__ == "__main__":
    refresh()
