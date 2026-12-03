"""Evidence-based report interpretation, plus separately editable authored notes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import CLASSES, ROOT, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def enrich(text, records, inject):
    for path in sorted((ROOT / "reports" / "notes").glob("*.md")):
        text = inject(text, path.stem + " ", "authored_" + path.stem, path.read_text(encoding="utf-8"))
    configurations = {r["id"]: read_json(ROOT / "runs" / r["id"] / "config.json") for r in records}
    summaries = {r["id"]: read_json(ROOT / "runs" / r["id"] / "summary.json") for r in records}
    if "A01_cnn" in summaries:
        summary = summaries["A01_cnn"]
        with (ROOT / "runs" / "A01_cnn" / "history.csv").open(encoding="utf-8-sig") as handle:
            history = list(csv.DictReader(handle))
        best = history[summary["best_epoch"]-1]
        first, last = history[0], history[-1]
        gap = 100*(float(best["train_accuracy"])-float(best["validation_accuracy"]))
        cm = summary["validation"]["confusion_matrix"]
        errors = summary["validation"]["n"] - sum(cm[i][i] for i in range(10))
        pair = cm[3][5] + cm[5][3]
        body = (f"基线在第{summary['best_epoch']}轮达到最佳验证准确率{100*summary['validation']['accuracy']:.2f}%，"
                f"对应验证NLL={summary['validation']['nll']:.4f}、Macro-F1={summary['validation']['macro_f1']:.4f}。"
                f"首轮验证准确率{100*float(first['validation_accuracy']):.2f}%，最后一轮为{100*float(last['validation_accuracy']):.2f}%。"
                "因此最终保存验证最优权重，而不是简单使用最后一轮权重。\n\n"
                f"最佳轮训练在线准确率为{100*float(best['train_accuracy']):.2f}%，与验证集相差{gap:.2f}个百分点。"
                "在线训练指标包含随机增强、Dropout及逐批更新，和固定权重评估不能完全等同；差距及末期验证平台提示需要进一步研究泛化，而不是继续追求训练集拟合。\n\n"
                f"验证集共{errors}个错误，其中cat→dog为{cm[3][5]}个，dog→cat为{cm[5][3]}个，"
                f"合计占错误的{100*pair/max(1,errors):.2f}%。这说明猫狗混淆是值得检查的具体问题，"
                "但不能仅凭混淆矩阵断言背景干扰或局部特征缺失；后续结合样本与Grad-CAM验证。"
                "以上为验证集诊断，官方测试结果在配置冻结后单独报告。")
        text = inject(text, "4.1.4 ", "cnn_interpretation", body)
    families = {
        "attention": ("4.3.3 ", "注意力"),
        "augmentation": ("4.4.5 ", "数据增强"),
        "loss": ("4.5.3 ", "损失函数"),
    }
    for family, (section, title) in families.items():
        subset = [r for r in records if r["group"] == family and r["purpose"] == "formal"]
        baseline = next((r for r in records if r["id"] == "A02_resnet"), None)
        if not subset or baseline is None:
            continue
        all_records = [baseline] + subset
        ranked = sorted(all_records, key=lambda r: r["validation_accuracy"], reverse=True)
        best = ranked[0]
        delta = 100*(best["validation_accuracy"]-baseline["validation_accuracy"])
        body = (f"目前已完成的{title}对照中，验证准确率最高的是{best['id']}（{100*best['validation_accuracy']:.2f}%），"
                f"相对共同基线变化{delta:+.2f}个百分点。这里只描述已完成结果，未完成组不参与排名；"
                "是否稳定有效仍需结合最终配置的独立种子与测试结果判断。\n\n")
        if family == "attention":
            body += "注意力实验保持数据、训练轮数、优化器和骨干不变，同时记录参数增量。结构更复杂不保证准确率提高，单次差异不能证明注意力提供了因果解释。"
        elif family == "augmentation":
            body += "增强比较以验证集为统一尺度。Mixup/CutMix的训练目标为软标签，训练曲线中的目标准确率和损失不能直接与硬标签方案比较。基础裁剪/翻转叠加额外增强属于组合；CutMix与标签平滑的交互另由四组对照验证。"
        else:
            body += "交叉熵、标签平滑和Focal的训练目标不同，不依据训练Loss绝对大小判优。CIFAR-10均衡数据上的结果与长尾专题分别解释；难例加权可能同时放大噪声样本的影响。"
        text = inject(text, section, "family_interpretation_"+family, body)
    selection = read_json(ROOT / "results" / "combination_selection.json")
    if selection:
        text = inject(text, "4.7.1 ", "combination_rationale",
            f"组合候选的注意力来源为{selection['attention_source']}，增强来源为{selection['augmentation_source']}，"
            f"损失来源为{selection['loss_source']}，调度来源为{selection['schedule_source']}；均依据验证集。"
            "基线、最佳单项方案和组合方案分别完整训练180轮，不能把单项增益相加后当成组合结果。"
            "实际配置和选择依据见 results/combination_selection.json。")
    final_selection = read_json(ROOT / "results" / "final_selection.json")
    if final_selection:
        skipped = final_selection.get("skipped_duplicate_ablations", [])
        text = inject(text, "4.7.2 ", "ablation_policy", "对最终模型逐项去除实际存在的改进，其余设置和训练预算保持不变。"
                      + (f"与最终配置完全相同的消融不重复训练，复用原结果；跳过记录为：{skipped}。" if skipped else "所有计划消融均有独立配置。"))
        text = inject(text, "4.14.2 ", "wall_clock_policy",
            f"两组共同主循环时间预算为{final_selection['wall_clock_budget_seconds']}秒。"
            f"预算依据：{final_selection.get('wall_clock_budget_basis','已记录的预先固定预算')}。"
            "使用独占GPU，学习率按已用时间比例进行余弦衰减（前2%时间warmup），"
            "避免把相同时间预算误写为相同epoch；记录实际完成轮数和样本更新量。"
            "预算包括主循环中的训练、验证与中间保存，初始化、下载和最终作图不计入。")
    image_sections = {"architecture": "4.2.4 ", "transfer": "4.2.4 ", "attention": "4.3.3 ",
                      "augmentation": "4.4.5 ", "augmentation_strength": "4.4.4 ", "loss": "4.5.3 ",
                      "schedule": "4.6.1 ", "earlystop": "4.6.2 ", "ema": "4.6.3 ", "precision": "4.6.4 ",
                      "hpo": "4.6.5 ", "confirm": "4.7.1 ", "ablation": "4.7.4 ",
                      "interaction": "4.7.3 ", "distillation": "4.8.4 ", "wall_clock": "4.14.2 ",
                      "data_efficiency_curves": "4.13.1 ", "label_noise_curves": "4.13.4 ", "longtail": "4.13.3 "}
    for name, section in image_sections.items():
        relative = f"results/comparison_figures/{name}.png"
        if (ROOT / relative).exists():
            text = inject(text, section, "comparison_figure_"+name,
                          f"![{name}对照结果]({relative})\n\n绘图数据及源文件对应关系见 results/comparison_figures/data_sources.json。共享GPU下的记录耗时不作独占速度结论。")
    if (ROOT / "results" / "resolution_precision_benchmark.json").exists():
        rows = read_json(ROOT / "results" / "resolution_precision_benchmark.json")
        body = "| 输入尺寸 | 精度 | 批量 | 训练步中位时间(ms) | 峰值分配显存(MiB) |\n|---|---|---:|---:|---:|\n"
        for row in rows:
            body += f"| {row['image_size']}×{row['image_size']} | {'AMP' if row['amp'] else 'FP32'} | {row['batch_size']} | {1000*row['median_train_step_seconds']:.2f} | {row['peak_memory_bytes']/1024**2:.1f} |\n"
        body += "\n该独占GPU微基准使用合成输入，只评价计算与显存，不代表分类性能，也不包含数据增强、验证或保存。32像素与96像素的结果分别解释，不将AMP预设为总能加速。原始数据见 results/resolution_precision_benchmark.json。"
        text = inject(text, "4.6.4 ", "precision_evidence", body)
    write_json(ROOT / "results" / "report_generation.json", {
        "source_ids": [r["id"] for r in records], "mode": "actual saved results only",
        "test_policy": "Validation guides selection; test is final reporting; incomplete groups remain pending."})
    return text
