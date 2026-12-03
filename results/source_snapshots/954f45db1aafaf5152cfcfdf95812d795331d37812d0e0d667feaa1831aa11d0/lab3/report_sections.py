"""Evidence-based report interpretation, plus separately editable authored notes."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import CLASSES, ROOT, write_csv, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def enrich(text, records, inject):
    for path in sorted((ROOT / "reports" / "notes").glob("*.md")):
        text = inject(text, path.stem + " ", "authored_" + path.stem, path.read_text(encoding="utf-8"))
    configurations = {r["id"]: read_json(ROOT / "runs" / r["id"] / "config.json") for r in records}
    summaries = {r["id"]: read_json(ROOT / "runs" / r["id"] / "summary.json") for r in records}
    lookup = {r["id"]: r for r in records}
    budgets=[]
    for identifier,summary in summaries.items():
        history_path=ROOT/"runs"/identifier/"history.csv"
        if not history_path.exists():
            continue
        with history_path.open(encoding="utf-8-sig") as handle:
            history=list(csv.DictReader(handle))
        counts=[round(float(row["train_images_per_second"])*float(row["train_seconds"])) for row in history]
        training_count=summary["training_samples"]
        batch_size=configurations[identifier]["batch_size"]
        budgets.append({"id":identifier,"history_rows":len(history),
                        "complete_data_passes":sum(n==training_count for n in counts),
                        "partial_data_passes":sum(n!=training_count for n in counts),
                        "training_images_seen":sum(counts),"effective_full_epochs":sum(counts)/training_count,
                        "batch_step_attempts":sum((n+batch_size-1)//batch_size for n in counts),
                        "count_derivation":"round(train_images_per_second × train_seconds) per history row",
                        "source":f"runs/{identifier}/history.csv"})
    if budgets:
        write_csv(ROOT/"results/compute_budget.csv",budgets)
    architecture_ids = ["A01_cnn", "A02_resnet", "A03_mobile"]
    if all(identifier in lookup for identifier in architecture_ids):
        subset = [lookup[identifier] for identifier in architecture_ids]
        metric = "test_accuracy" if all(r["test_accuracy"] is not None for r in subset) else "validation_accuracy"
        metric_name = "测试" if metric == "test_accuracy" else "验证"
        ordered = sorted(subset, key=lambda r:r[metric], reverse=True)
        body = "共同60轮流程下：" + "；".join(f"{r['id']}的{metric_name}准确率为{100*r[metric]:.2f}%，参数量{r['parameters']:,}" for r in ordered) + "。\n\n"
        cnn, resnet, mobile = subset
        body += (f"ResNet参数量约为自定义CNN的{resnet['parameters']/cnn['parameters']:.2f}倍，"
                 f"MobileNet约为ResNet的{100*mobile['parameters']/resnet['parameters']:.2f}%。"
                 "此处的轻量化是相对ResNet而言，MobileNet并不必然比自定义CNN更小或更快。"
                 "统一配置下的准确率不能代替各架构分别充分调优后的上限；GPU训练时间还受共享资源影响，独占推理结果另列。")
        text = inject(text,"4.2.4 ","architecture_interpretation",body)
    transfer_rows=[]
    for size in [32,96]:
        a,b=f"A04_transfer_scratch_{size}",f"A05_transfer_pretrained_{size}"
        if a in lookup and b in lookup:
            first,second=lookup[a],lookup[b]
            metric="test_accuracy" if first["test_accuracy"] is not None and second["test_accuracy"] is not None else "validation_accuracy"
            name="测试" if metric=="test_accuracy" else "验证"
            transfer_rows.append(f"- {size}像素匹配对照：随机初始化{name}准确率{100*first[metric]:.2f}%，预训练{100*second[metric]:.2f}%，差值{100*(second[metric]-first[metric]):+.2f}个百分点。")
    if transfer_rows:
        body="\n".join(transfer_rows)+"\n\n这些对照隔离相同低骨干学习率与冻结策略下的初始化收益。常规从零训练A02采用更高学习率及CIFAR首层，必须同时参考它，不能将匹配迁移组中的随机初始化成绩当成随机训练方法的极限。"
        text=inject(text,"4.2.2 ","transfer_interpretation",body)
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
        amendment=read_json(ROOT/"results/selection_amendment.json")
        if amendment:
            text=inject(text,"4.7.2 ","ablation_policy","消融统一以初始完整组合F02_combination为参照，各G组只改变一个组成。完成消融后再用验证反馈精简最终方案；这些对照不应误写为对精简后方案的全部单因素消融。原组合与所有负结果均保留。")
            body=(f"初始完整组合F02_combination的验证准确率为{100*summaries['F02_combination']['validation']['accuracy']:.2f}%；"
                  f"完成全部消融后，按验证准确率及预先记录的平局规则选择{amendment['selected_run']}，"
                  f"验证准确率{100*amendment['validation_accuracy']:.2f}%。只有尚未开始的独立复验、蒸馏教师和时间预算配置随之更新，已开始实验未改变。\n\n"
                  "调整发生在任何官方测试之前，原选择记录与原待运行配置保存于 results/initial_final_selection.json 和 protocol_amendment_original_configs/。"
                  "小幅验证差异属于探索性结果；三独立种子确认最终方案与基线的差异，并不能替代对每个模块的重复验证。")
            text=inject(text,"4.7.4 ","validation_refinement",body)
        text = inject(text, "4.14.2 ", "wall_clock_policy",
            f"两组共同主循环时间预算为{final_selection['wall_clock_budget_seconds']}秒。"
            f"预算依据：{final_selection.get('wall_clock_budget_basis','已记录的预先固定预算')}。"
            "使用独占GPU，学习率按已用时间比例进行余弦衰减（前2%时间warmup），"
            "避免把相同时间预算误写为相同epoch；记录实际完成轮数和样本更新量。"
            "预算包括主循环中的训练、验证与中间保存，初始化、下载和最终作图不计入。")
        timed=[row for row in budgets if row["id"].startswith("M_time_")]
        if timed:
            body="| 时间预算实验 | 完整遍历 | 部分遍历 | 实际处理图像数 | 等效完整轮数 | 批次更新尝试 |\n|---|---:|---:|---:|---:|---:|\n"
            for row in timed:
                body+=f"| {row['id']} | {row['complete_data_passes']} | {row['partial_data_passes']} | {row['training_images_seen']:,} | {row['effective_full_epochs']:.3f} | {row['batch_step_attempts']:,} |\n"
            body+="\n时间上限可在批次边界结束，最后一条history记录可能是部分epoch。处理样本数由原始吞吐与训练时间之积四舍五入恢复，不把部分轮次当成完整遍历；原始及派生数据见 results/compute_budget.csv。AMP的批次尝试数不等同于保证每次均通过梯度缩放检查的参数更新数。"
            text=inject(text,"4.14.2 ","actual_compute_budget",body)
    negative=[]
    for row in records:
        cfg=configurations[row["id"]]
        reference=lookup.get(cfg.get("comparison"))
        if row["group"] in ["attention","augmentation","augmentation_strength","loss","schedule","ema","precision","interaction"] and reference and row["id"]!="C_none":
            delta=100*(row["validation_accuracy"]-reference["validation_accuracy"])
            if delta<=0:
                negative.append((delta,row["id"],reference["id"]))
    if negative:
        body="已完成探索中，以下方法未超过其对应对照的验证准确率：\n\n"
        body+="\n".join(f"- {identifier}相对{reference}：{delta:+.2f}个百分点。" for delta,identifier,reference in sorted(negative))
        body+="\n\n这不等于证明方法普遍无效。可能因素包括预算不足、正则化强度、数据条件和训练随机性；不同目标的训练Loss不能直接判优。小幅差异尤其需要重复实验，负结果应保留而非删除或事后换用测试集挑选。"
        text=inject(text,"6.2 ","negative_results",body)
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
    seed_path=ROOT/"results/seed_statistics.csv"
    if seed_path.exists():
        with seed_path.open(encoding="utf-8-sig") as handle:
            seed_rows=list(csv.DictReader(handle))
        body="| 方案 | 独立种子 | 测试准确率均值 | 样本标准差(百分点) | 训练种子均值t区间 |\n|---|---|---:|---:|---|\n"
        for row in seed_rows:
            body+=f"| {row['model']} | {row['seeds']} | {100*float(row['mean_accuracy']):.2f}% | {100*float(row['sample_std']):.3f} | [{100*float(row['training_seed_mean_ci_lower']):.2f}%, {100*float(row['training_seed_mean_ci_upper']):.2f}%] |\n"
        body+="\n以上为固定测试集条件下三个独立训练种子的变异，小样本t区间需谨慎解释；与固定权重的测试样本配对bootstrap不是同一种不确定性。选型种子42不纳入此独立确认均值。"
        image="results/final_summary_figures/independent_seeds.png"
        if (ROOT/image).exists():
            body+=f"\n\n![独立种子均值与标准差]({image})"
        text=inject(text,"4.15.3 ","seed_variability",body)
    timing_path=ROOT/"results/predictor_timing.csv"
    if timing_path.exists():
        with timing_path.open(encoding="utf-8-sig") as handle:
            timing_rows=list(csv.DictReader(handle))
        body="| 预测器 | 测试准确率 | batch1中位延迟(ms) | batch128摊销延迟(ms/图) |\n|---|---:|---:|---:|\n"
        for row in [r for r in timing_rows if int(r['batch_size'])==1]:
            batched=next(r for r in timing_rows if r['mode']==row['mode'] and int(r['batch_size'])==128)
            body+=f"| {row['mode']} | {100*float(row['test_accuracy']):.2f}% | {float(row['median_batch_ms']):.3f} | {float(batched['median_amortized_ms_per_image']):.4f} |\n"
        body+="\n独占GPU预热10次、测量50次，包含CPU uint8输入到GPU概率的预处理、传输、全部成员、TTA及融合。批量摊销延迟不等同单图交互延迟；原始逐次记录见 results/predictor_timing_raw.csv。"
        image="results/final_summary_figures/accuracy_latency.png"
        if (ROOT/image).exists():
            body+=f"\n\n![准确率与预测延迟权衡]({image})"
        text=inject(text,"4.9.5 ","predictor_cost",body)
    final_id=final_selection["selected_run"] if final_selection else None
    final_dir=ROOT/"runs"/final_id if final_id else None
    requirements=[
        ("自定义CNN与完整训练","A01_cnn" in summaries,"runs/A01_cnn/config.json;history.csv;model_structure.csv"),
        ("训练/验证/校准划分",(ROOT/"data/splits.npz").exists(),"data/split_manifest.csv;metadata.json"),
        ("独立测试总准确率",bool(final_dir and (final_dir/"test_metrics.json").exists()),"runs/<final>/test_metrics.json"),
        ("Loss/Accuracy曲线",(ROOT/"runs/A01_cnn/figures/training_curves.png").exists(),"runs/A01_cnn/history.csv;figures/"),
        ("混淆矩阵与每类测试准确率",bool(final_dir and (final_dir/"figures/test_per_class.csv").exists()),"runs/<final>/figures/test_confusion.csv;test_per_class.csv"),
        ("误分类与Grad-CAM",bool(final_dir and (final_dir/"explanations/gradcam_data.npz").exists()),"runs/<final>/explanations/"),
        ("架构对比",all(identifier in summaries for identifier in architecture_ids),"A01_cnn;A02_resnet;A03_mobile"),
        ("预训练微调",all(identifier in summaries for identifier in ["A04_transfer_scratch_32","A05_transfer_pretrained_32","A04_transfer_scratch_96","A05_transfer_pretrained_96","A06_mobile_transfer_scratch","A07_mobile_pretrained"]),"A04/A05/A06/A07配置与结果"),
        ("注意力",all(identifier in summaries for identifier in ["B_se","B_cbam"]),"B_se;B_cbam"),
        ("调度与早停",all(identifier in summaries for identifier in ["E_constant","E_warmup","E_earlystop"]),"E_constant;E_warmup;E_earlystop"),
        ("增强对比",all(identifier in summaries for identifier in ["C_none","C_basic_erasing","C_basic_randaugment","C_basic_mixup","C_basic_cutmix"]),"C系列"),
        ("损失改进",all(identifier in summaries for identifier in ["D_smooth","D_focal"]),"D_smooth;D_focal"),
        ("README与复现记录",(ROOT/"README.md").exists() and bool((read_json(ROOT/"results/verification.json") or {}).get("all_passed")),"README.md;results/verification.json;source_snapshots/"),
        ("完整组合与逐项消融",all(n in summaries for n in ["F00_baseline","F01_best_single","F02_combination","G_basic_augmentation","G_ce_loss","G_constant_lr","G_no_attention","G_no_ema"]),"F00/F01/F02与G系列"),
        ("短预算超参数搜索",all(n in summaries for n in ["H_search_lr0.03_wd0.0001","H_search_lr0.03_wd0.0005","H_search_lr0.1_wd0.0001","H_search_lr0.1_wd0.0005"]),"H系列；20轮候选与完整确认分开报告"),
        ("知识蒸馏",all(n in summaries for n in ["I_student_standalone","I_student_kd"]),"I_student_standalone;I_student_kd"),
        ("TTA与概率集成",(ROOT/"results/ensemble/test_tta_metrics.json").exists(),"freeze.json;results/ensemble/"),
        ("独立校准与拒识",bool(final_dir and (final_dir/"test_calibrated_metrics.json").exists()),"temperature.json;test_calibrated_predictions.npz;risk_coverage.csv"),
        ("扰动鲁棒性",bool(final_dir and (final_dir/"robustness/robustness.csv").exists()),"robustness.csv;各条件逐样本预测"),
        ("数据量、长尾、标签噪声专题",all(n in summaries for n in ["J_data_scratch_10","J_data_scratch_25","J_data_scratch_50","J_data_pretrained_10","J_data_pretrained_25","J_data_pretrained_50","J_data_aug_10","J_data_aug_25","J_data_aug_50","J_data_aug_100","K_longtail_ce","K_longtail_focal","K_longtail_weighted","L_noise10_ce","L_noise10_cutmix","L_noise10_smooth","L_noise10_earlystop","L_noise20_ce","L_noise20_cutmix","L_noise20_smooth","L_noise20_earlystop"]),"J/K/L系列；固定验证与测试划分"),
        ("三独立种子与配对统计",(ROOT/"results/seed_paired_summary.json").exists() and (ROOT/"results/paired_statistics.json").exists(),"seed_statistics.csv;seed_paired_differences.csv;paired_statistics.json"),
        ("同时间预算与独占推理计时",all(n in summaries for n in ["M_time_baseline","M_time_final"]) and (ROOT/"results/predictor_timing_raw.csv").exists(),"M系列;predictor_timing_raw.csv"),
        ("最终预测与哈希审计",bool((read_json(ROOT/"results/final_integrity_audit.json") or {}).get("all_passed")),"final_integrity_audit.json;final_integrity_audit.csv"),
    ]
    body="| 要求 | 当前状态 | 结果依据 |\n|---|---|---|\n"
    for name,complete,evidence in requirements:
        body+=f"| {name} | {'已完成' if complete else '待完成'} | {evidence} |\n"
    text=inject(text,"5.1 ","requirements_coverage",body)
    write_json(ROOT/"results/requirements_coverage.json",[{"requirement":name,"complete":complete,"evidence":evidence} for name,complete,evidence in requirements])
    write_json(ROOT / "results" / "report_generation.json", {
        "source_ids": [r["id"] for r in records], "mode": "actual saved results only",
        "test_policy": "Validation guides selection; test is final reporting; incomplete groups remain pending."})
    from .report_synthesis import synthesize
    return synthesize(text,records,inject)
