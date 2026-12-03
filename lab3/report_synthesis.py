"""Complete report tables from recorded evidence, without further model selection."""
from __future__ import annotations

import csv
import json

import numpy as np
from scipy.special import softmax

from .common import CLASSES, ROOT, write_csv


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def synthesize(text, records, inject):
    lookup={r["id"]:r for r in records if r["purpose"] in ["formal","screening"]}
    configs={name:read(ROOT/"runs"/name/"config.json") for name in lookup}
    summaries={name:read(ROOT/"runs"/name/"summary.json") for name in lookup}
    plan=[]
    for path in sorted((ROOT/"configs").rglob("*.json")):
        config=read(path)
        if not isinstance(config,dict) or "id" not in config:
            continue
        status=read(ROOT/"runs"/config["id"]/"status.json") or {}
        plan.append({"id":config["id"],"stage":path.parent.name,"purpose":config.get("purpose"),
                     "group":config.get("group"),"epochs":config.get("epochs"),
                     "max_seconds":config.get("max_seconds"),"seed":config.get("seed"),
                     "report_section":config.get("report_section","" ).strip(),
                     "comparison":config.get("comparison"),"state":status.get("state","pending"),
                     "config":str(path.relative_to(ROOT)).replace("\\","/")})
    if plan:
        write_csv(ROOT/"results/full_experiment_plan.csv",plan)

    def put(section,key,body):
        nonlocal text
        text=inject(text,section+" ","synthesis_"+key,body)

    def metric(name):
        return read(ROOT/"runs"/name/"test_metrics.json") or summaries[name]["validation"]

    def split(names):
        return "测试" if all((ROOT/"runs"/name/"test_metrics.json").exists() for name in names) else "验证"

    def matched_metrics(names):
        testing=split(names)=="测试"
        return [read(ROOT/"runs"/name/"test_metrics.json") if testing else summaries[name]["validation"] for name in names]

    if "A01_cnn" in lookup:
        structure=[]
        for block,channels,size in [(1,64,16),(2,128,8),(3,256,4)]:
            structure.append(f"| 卷积块{block} | 两次3×3 Conv+BN+ReLU，2×2 MaxPool | {channels}×{size}×{size} |")
        put("4.1.1","cnn_structure","| 阶段 | 运算 | 单样本输出 |\n|---|---|---|\n| 输入 | RGB图像 | 3×32×32 |\n"+"\n".join(structure)+f"\n| 分类 | 全局平均池化→Dropout(0.3)→Linear | 10 |\n\n总参数量{summaries['A01_cnn']['parameters']:,}；逐层输出和直接参数计数见 runs/A01_cnn/model_structure.csv（探测批量为2）。卷积不带bias，BatchNorm保留可学习缩放与平移。")

    config_rows=[]
    keys=["model","stem","pretrained","attention","image_size","epochs","batch_size","lr","weight_decay","scheduler","warmup","augmentation","loss","ema","amp","seed","fraction","noise","imbalance","patience","teacher"]
    for name,c in configs.items():
        config_rows.append({"id":name,**{key:c.get(key) for key in keys},"source":f"runs/{name}/config.json"})
    if config_rows:
        write_csv(ROOT/"results/configuration_overview.csv",config_rows)
        put("3.5","configuration_index","已执行配置的关键变量并列保存在 results/configuration_overview.csv，完整配置保存在各run目录。相同ID不覆盖，筛选、确认、消融、独立种子和限时实验分别保留；因预算或初始化不同而无法隔离单因素的比较只作条件性解释。")

    attention=[n for n in ["A02_resnet","B_se","B_cbam"] if n in lookup]
    if len(attention)==3:
        values=matched_metrics(attention)
        body=f"| 网络 | {split(attention)}准确率 | 参数量 | 相对原网络参数增量 |\n|---|---:|---:|---:|\n"
        base=summaries[attention[0]]["parameters"]
        for name,m in zip(attention,values):
            size=summaries[name]["parameters"]
            body+=f"| {name} | {100*m['accuracy']:.2f}% | {size:,} | {100*(size/base-1):+.2f}% |\n"
        put("4.3.2","attention_table",body+"\n三个网络采用共同60轮预算，精度和参数增量分别记录；新增的池化、卷积和逐元素运算会影响实际延迟，参数增量本身不能代替计时。")

    cost=[]
    for name in ["A01_cnn","A02_resnet","A03_mobile","F00_baseline","F02_combination"]:
        if name not in lookup:
            continue
        with (ROOT/"runs"/name/"history.csv").open(encoding="utf-8-sig") as f:
            history=list(csv.DictReader(f))
        speeds=[float(row["train_images_per_second"]) for row in history]
        memory=[float(row["peak_cuda_memory_bytes"]) for row in history if row.get("peak_cuda_memory_bytes")]
        cost.append({"id":name,"median_observed_train_images_per_second":float(np.median(speeds)),
                     "peak_allocated_cuda_bytes":max(memory,default=0.),
                     "observed_main_loop_seconds":summaries[name]["elapsed_seconds"],
                     "scope":"Shared GPU training; observed throughput is not isolated hardware performance"})
    if cost:
        write_csv(ROOT/"results/training_resource_summary.csv",cost)
        body="| 模型 | 逐轮训练吞吐中位数(图/s) | 峰值分配显存(MiB) | 记录主循环时间(s) |\n|---|---:|---:|---:|\n"
        for row in cost:
            body+=f"| {row['id']} | {row['median_observed_train_images_per_second']:.1f} | {row['peak_allocated_cuda_bytes']/1024**2:.1f} | {row['observed_main_loop_seconds']:.1f} |\n"
        put("4.14.3","training_resources",body+"\n显存为进程内PyTorch峰值已分配量，不是整卡占用或峰值预留量；训练吞吐只覆盖训练阶段，主循环时间包含验证及此前中间保存。共享GPU竞争与不同轮数影响上述观测值，不将它们用作独占训练速度排名。源数据见 results/training_resource_summary.csv 和各run/history.csv。")

    names=[n for n in ["A02_resnet","D_smooth","D_focal"] if n in lookup]
    if len(names)==3:
        values=matched_metrics(names)
        body=f"以下为共同60轮下的{split(names)}集每类召回率，分母为该类样本数。\n\n| 类别 | CE | Label Smoothing | Focal |\n|---|---:|---:|---:|\n"
        for i,label in enumerate(CLASSES):
            body+=f"| {label} | "+" | ".join(f"{100*m['per_class_accuracy'][i]:.2f}%" for m in values)+" |\n"
        put("4.5.2","loss_classes",body+"\n总体的微小差异可能由不同类别的涨跌抵消，不能仅凭总体准确率推断少数类改善。原始混淆矩阵保存在对应run的figures目录。")

    if "F_cutmix_smooth" in lookup:
        names=["A02_resnet","C_basic_cutmix","D_smooth","F_cutmix_smooth"]
        if all(n in lookup for n in names):
            values=matched_metrics(names)
            a,b,c,d=[m["accuracy"] for m in values]
            interaction=d-b-c+a
            put("4.7.3","interaction",f"四组{split(names)}准确率依次为：CE基线{100*a:.2f}%、仅CutMix {100*b:.2f}%、仅平滑{100*c:.2f}%、二者组合{100*d:.2f}%。以准确率百分点作描述性交互量，组合−CutMix−平滑+基线={100*interaction:+.2f}个百分点。此量依赖所选尺度；单种子四组结果不构成正式交互显著性检验，也不能推出两种方法普遍相斥。")

    early=[n for n,c in configs.items() if c.get("patience",0)>0]
    if early:
        rows=[]
        for name in early:
            c,s=configs[name],summaries[name]
            rows.append(f"| {name} | {c['patience']} | {s['completed_epochs']}/{c['epochs']} | {'是' if s['completed_epochs']<c['epochs'] else '否'} |")
        put("4.6.2","early_stop_actual","| 组别 | patience | 完成轮数/上限 | 提前结束 |\n|---|---:|---:|---|\n"+"\n".join(rows)+"\n\n达到轮数上限表示本次没有观察到早停节省计算的证据；即使验证曲线波动，也不能事后缩短patience后宣称节省。是否有效依赖验证准则、容忍度和训练上限。")
    put("4.6.6","training_stability","各组逐轮数据同时记录验证NLL、准确率、学习率、训练吞吐和峰值分配显存。比较训练曲线时区分硬标签与软标签目标，EMA组同时允许原始/EMA权重按验证表现选择，最终实际权重类型由summary.best_variant记录。AMP节省显存或加速需依据独占微基准，不能将两任务共享时的耗时差当成精度模式的固有效应。")

    selection=read(ROOT/"results/final_selection.json")
    final=selection["selected_run"] if selection else None
    if final in lookup:
        c=configs[final]
        put("4.7.1","final_recipe",f"当前验证选择的单模型为{final}：{c['model']}，attention={c.get('attention','none')}，输入{c.get('image_size',32)}×{c.get('image_size',32)}，增强{c.get('augmentation','basic')}，损失{c.get('loss','ce')}，EMA={c.get('ema',False)}；SGD初始lr={c['lr']}，weight_decay={c['weight_decay']}，{c['scheduler']}调度，warmup={c.get('warmup',0)}轮，batch={c['batch_size']}，180轮。验证最优权重用于后续评估；最终选择修订和初始组合分别保留，不追溯改写旧实验。")

    names=[n for n in [final,"I_student_standalone","I_student_kd"] if n and n in lookup]
    if len(names)==3:
        values=matched_metrics(names)
        body=f"| 模型 | {split(names)}准确率 | 参数量 | 验证最优权重 |\n|---|---:|---:|---|\n"
        for name,m in zip(names,values):
            body+=f"| {name} | {100*m['accuracy']:.2f}% | {summaries[name]['parameters']:,} | {summaries[name]['best_variant']} |\n"
        ratio=summaries[final]["parameters"]/summaries["I_student_kd"]["parameters"]
        body+=f"\n教师/学生参数比约{ratio:.2f}，蒸馏学生相对同结构独立学生准确率变化{100*(values[2]['accuracy']-values[1]['accuracy']):+.2f}个百分点。蒸馏训练需要教师前向，部署仅保存学生；训练成本与推理成本分开解释。"
        put("4.8.3","teacher_student",body)
        put("4.8.4","student_cost_scope","学生独立训练与蒸馏训练部署结构相同，因此参数量相同；蒸馏改变训练监督，不会直接增加推理网络。模型文件大小和独占推理延迟见效率章节；是否选择学生还需同时考虑其相对教师的精度损失。")
        calibrated=[read(ROOT/"runs"/n/"test_calibrated_metrics.json") for n in names[1:]]
        if all(calibrated):
            body="两个学生均在同一独立2000张校准集拟合正温度，并在冻结测试上报告结果。\n\n| 学生 | 原始ECE | 校准ECE | 原始NLL | 校准NLL | 温度T |\n|---|---:|---:|---:|---:|---:|\n"
            for n,raw,cal in zip(names[1:],values[1:],calibrated):
                temperature=read(ROOT/"runs"/n/"temperature.json")["temperature"]
                body+=f"| {n} | {raw['ece']:.4f} | {cal['ece']:.4f} | {raw['nll']:.4f} | {cal['nll']:.4f} | {temperature:.4f} |\n"
            put("4.8.4","student_calibration",body+"\n学生校准对照在任何官方测试前，依据验证集上蒸馏学生ECE/NLL较差的现象加入；预先记录见 results/calibration_protocol_amendment.json。温度不改变预测类别、分类器结构与权重，额外保存一个温度标量，其部署成本是一项标量缩放；改善程度依实际数据判断，不假定蒸馏必然改善可靠性。")

    longtail=[n for n in ["K_longtail_ce","K_longtail_focal","K_longtail_weighted"] if n in lookup]
    if len(longtail)==3:
        values=matched_metrics(longtail)
        manifests=[]
        for name in longtail:
            with (ROOT/"runs"/name/"training_manifest.csv").open(encoding="utf-8-sig") as f:
                manifests.append(list(csv.DictReader(f)))
        label_key="training_label" if "training_label" in manifests[0][0] else "train_label"
        if label_key not in manifests[0][0]:
            label_key=next(k for k in manifests[0][0] if "label" in k and "clean" not in k)
        counts=np.bincount([int(row[label_key]) for row in manifests[0]],minlength=10)
        body=f"固定均衡{split(longtail)}集上的召回率如下；训练频数按官方类别顺序下降，未随机打乱类别与频数的对应。\n\n| 类别 | 训练数量 | CE | Focal | 类别加权CE |\n|---|---:|---:|---:|---:|\n"
        for i,label in enumerate(CLASSES):
            body+=f"| {label} | {counts[i]} | "+" | ".join(f"{100*m['per_class_accuracy'][i]:.2f}%" for m in values)+" |\n"
        head=np.argsort(-counts)[:3]; tail=np.argsort(counts)[:3]
        grouped=[]
        body+="\n按训练频数预先定义最多三类为头部、最少三类为尾部，分别计算非加权平均召回率：\n\n| 方法 | Macro-F1 | 头部三类召回率均值 | 尾部三类召回率均值 |\n|---|---:|---:|---:|\n"
        for name,m in zip(longtail,values):
            recalls=np.asarray(m['per_class_accuracy'])
            row={"id":name,"evaluation_split":split(longtail),"macro_f1":m['macro_f1'],
                 "head_mean_recall":float(recalls[head].mean()),"tail_mean_recall":float(recalls[tail].mean()),
                 "head_classes":";".join(CLASSES[i] for i in head),"tail_classes":";".join(CLASSES[i] for i in tail)}
            grouped.append(row)
            body+=f"| {name} | {m['macro_f1']:.4f} | {100*row['head_mean_recall']:.2f}% | {100*row['tail_mean_recall']:.2f}% |\n"
        write_csv(ROOT/"results/longtail_group_metrics.csv",grouped)
        body+="\n头部与尾部的具体类别和原始比例见 results/longtail_group_metrics.csv。分组仅依据训练频数，不依据测试表现挑选。"
        put("4.13.3","longtail_classes",body+"\n少样本类识别需结合逐类数据判断；加权损失增加稀少类别贡献，也可能提高估计方差。当前结果不能推出Focal或类别加权在所有不平衡条件下都有效。")

    put("4.13.2","small_data_scope","数据效率分支使用相同transfer7网络、分类头/骨干低学习率及冻结策略。分别比较预训练、随机初始化和随机初始化+CutMix；完整数据点复用匹配的A04/A05。CutMix组在当前少数据/低学习率/固定轮数条件下可能收敛不足，结果不能代表常规高学习率从零训练或充分调优增强的上限。")
    put("4.13.5","data_conditions","数据量、类别频率和标签噪声改变了优化与泛化难度，需要分别回答。预训练引入外部监督，Mixup/CutMix改变标签目标，类别加权改变每类梯度贡献；它们并非可互换的万能策略。本文保留表现下降的组，并将当前单种子专题作为条件性证据。")

    protocol=read(ROOT/"results/freeze.json")
    if not protocol or final not in lookup or not (ROOT/"runs"/final/"test_metrics.json").exists():
        return text
    fm=read(ROOT/"runs"/final/"test_metrics.json")
    directory=ROOT/"runs"/final
    sizes=[]
    for name in dict.fromkeys(["A01_cnn","F00_baseline",final,"I_student_standalone","I_student_kd"]):
        if name not in lookup:
            continue
        run=ROOT/"runs"/name
        sizes.append({"id":name,"parameters":summaries[name]["parameters"],
                      "best_checkpoint_bytes":(run/"checkpoints/best.pt").stat().st_size,
                      "resume_checkpoint_bytes":(run/"checkpoints/last.pt").stat().st_size})
    write_csv(ROOT/"results/model_storage_summary.csv",sizes)
    body="| 模型 | 参数量 | 最佳推理文件(MiB) | 完整恢复文件(MiB) |\n|---|---:|---:|---:|\n"
    for row in sizes:
        body+=f"| {row['id']} | {row['parameters']:,} | {row['best_checkpoint_bytes']/1024**2:.2f} | {row['resume_checkpoint_bytes']/1024**2:.2f} |\n"
    put("4.14.4","storage",body+"\n最佳文件包含模型张量与少量配置元数据；恢复文件还包括优化器、调度、EMA、随机数状态和历史，不能用恢复文件大小估计纯推理模型大小。独占batch1与batch128端到端延迟见4.9.5，原始文件字节数见 results/model_storage_summary.csv。")
    cm=np.array(fm["confusion_matrix"])
    errors=int(cm.sum()-np.trace(cm))
    pairs=sorted([(int(cm[i,j]+cm[j,i]),i,j) for i in range(10) for j in range(i+1,10)],reverse=True)[:5]
    body=f"测试集共{errors}个误分类。双向混淆最多的类别对为：\n\n| 类别对 | A→B | B→A | 合计 | 占全部错误 |\n|---|---:|---:|---:|---:|\n"
    for count,i,j in pairs:
        body+=f"| {CLASSES[i]} / {CLASSES[j]} | {cm[i,j]} | {cm[j,i]} | {count} | {100*count/max(errors,1):.2f}% |\n"
    put("4.10.2","error_pairs",body+"\n这些统计确定需要查看的类别，视觉原因仍需结合原图判断。32像素图像中的目标尺寸、纹理和背景难以完全分离，不能仅凭类别名称解释每个错误。")
    with np.load(directory/"test_predictions.npz") as source:
        probabilities=softmax(np.asarray(source["logits"],dtype=np.float64),axis=1)
        correct=probabilities.argmax(1)==source["labels"]
        confidence=probabilities.max(1)
        labels,indices=source["labels"].copy(),source["source_indices"].copy()
    baseline_path=ROOT/"runs/F00_baseline/test_predictions.npz"
    if baseline_path.exists():
        with np.load(baseline_path) as source:
            assert np.array_equal(source["labels"],labels) and np.array_equal(source["source_indices"],indices)
            baseline_correct=source["logits"].argmax(1)==labels
        both=int((baseline_correct & correct).sum())
        fixed=int((~baseline_correct & correct).sum())
        regressed=int((baseline_correct & ~correct).sum())
        neither=int((~baseline_correct & ~correct).sum())
        overlap=[{"baseline_correct":a,"final_correct":b,"count":count} for a,b,count in [(True,True,both),(False,True,fixed),(True,False,regressed),(False,False,neither)]]
        write_csv(ROOT/"results/final_baseline_error_overlap.csv",overlap)
        body=f"同一10,000张测试图像上，两者均正确{both}张；基线错误而最终模型正确{fixed}张；基线正确而最终模型错误{regressed}张；两者均错误{neither}张。净变化为{fixed-regressed:+d}张，不能只展示改正的案例而忽略新增错误。原始配对计数见 results/final_baseline_error_overlap.csv。"
        image="runs/F00_baseline/matched_explanations/gradcam_examples.png"
        if (ROOT/image).exists():
            body+=f"\n\n![基线在最终模型所选相同图像上的Grad-CAM]({image})\n\n上图与4.10.4最终模型图使用完全相同的源索引和排列。每个模型的CAM目标为其自身预测类别，类别不同会改变梯度目标；颜色逐图归一化，不可定量比较绝对强度。共同样本热图与全部梯度另存matched_explanations/，原始独立选例仍保留。"
        put("4.10.5","matched_error_analysis",body)
    body="| 置信度下限 | 达到阈值样本 | 错误数 | 该子集错误率 |\n|---|---:|---:|---:|\n"
    for threshold in [.9,.95,.99]:
        mask=confidence>=threshold
        n=int(mask.sum()); wrong=int((mask & ~correct).sum())
        body+=f"| {threshold:.2f} | {n} | {wrong} | {100*wrong/max(n,1):.2f}% |\n"
    put("4.10.3","confident_errors",body+"\nsoftmax高置信度不能等同于正确保证；解释图中的高置信度错误是确定性挑选的案例，错误发生频率以全体测试统计为准。")
    body="| 保留覆盖率 | 校准前风险 | 温度缩放后风险 |\n|---|---:|---:|\n"
    curves=[]
    for prefix in ["test","test_calibrated"]:
        path=directory/"figures"/(prefix+"_risk_coverage.csv")
        if path.exists():
            with path.open(encoding="utf-8-sig") as f:
                curves.append(list(csv.DictReader(f)))
    if len(curves)==2:
        for target in [.5,.8,.9,1.]:
            rows=[min(curve,key=lambda r:abs(float(r["coverage"])-target)) for curve in curves]
            body+=f"| {100*target:.0f}% | {100*float(rows[0]['risk']):.2f}% | {100*float(rows[1]['risk']):.2f}% |\n"
        put("4.11.3","risk_operating_points",body+"\n覆盖率按置信度排序保留的样本比例，风险为保留样本错误率。以上为冻结模型的事后评价，不在测试集选择部署阈值；实际应用阈值应另用验证或校准数据确定。")
    ensemble=read(ROOT/"results/ensemble/test_tta_metrics.json")
    decisions=protocol.get("ensemble_selection",[])
    if decisions:
        body="| 候选新增成员 | 当前候选集成的验证准确率 | 是否接受 |\n|---|---:|---|\n"
        for row in decisions:
            body+=f"| {row['candidate']} | {100*row['validation_accuracy']:.2f}% | {'是' if row['accepted'] else '否'} |\n"
        put("4.9.2","ensemble_selection_trace",body+"\n按预先规定的流程先形成两模型集成，再只保留进一步提高验证准确率的新增成员。上表为测试前冻结的选择轨迹，不依据测试结果重选成员。")
    complement=ROOT/"results/ensemble/test_complementarity.csv"
    if complement.exists():
        with complement.open(encoding="utf-8-sig") as f:
            pairs=list(csv.DictReader(f))
        body="| 成员A / 成员B | 预测分歧率 | 两者均错误 | 仅A正确(张) | 仅B正确(张) |\n|---|---:|---:|---:|---:|\n"
        for row in pairs:
            body+=f"| {row['member_a']} / {row['member_b']} | {100*float(row['disagreement_rate']):.2f}% | {100*float(row['both_wrong_rate']):.2f}% | {row['a_only_correct']} | {row['b_only_correct']} |\n"
        put("4.9.2","ensemble_complementarity",body+"\n预测分歧和各自独有正确样本刻画互补性，但高分歧也可能来自错误；不能仅用分歧率判优。集成采用完整概率分布平均，其实际效果以冻结集成测试指标为准，未把上述描述性分析用于重新调整成员。")
    if ensemble:
        plain=read(ROOT/"results/ensemble/test_metrics.json")
        put("4.9.4","ensemble_tta",f"冻结成员的等权概率集成叠加水平翻转TTA后，测试准确率{100*ensemble['accuracy']:.2f}%，相对无TTA集成{100*(ensemble['accuracy']-plain['accuracy']):+.2f}个百分点。若成员数为M，该预测器每批需2M次前向；端到端实测延迟另列，不以理论倍数代替计时。")
    robustness=[]
    for name in protocol["robustness_models"]:
        path=ROOT/"runs"/name/"robustness/robustness.csv"
        if path.exists():
            with path.open(encoding="utf-8-sig") as f:
                robustness.append((name,list(csv.DictReader(f))))
    if len(robustness)==2:
        body="| 扰动 | 强度等级 | 基线准确率 | 最终模型准确率 | 差值(百分点) |\n|---|---:|---:|---:|---:|\n"
        first,second=robustness
        for a,b in zip(first[1],second[1]):
            assert (a['corruption'],a['severity'])==(b['corruption'],b['severity'])
            av,bv=float(a['accuracy']),float(b['accuracy'])
            body+=f"| {a['corruption']} | {a['severity']} | {100*av:.2f}% | {100*bv:.2f}% | {100*(bv-av):+.2f} |\n"
        put("4.12.3","robustness_comparison",body+"\n不同扰动的等级只是各自强度索引，不能解释为相等感知距离。干净准确率与扰动下降幅度共同报告；本次测试不包含对抗攻击，也不等同于真实分布迁移。")
    paired=read(ROOT/"results/seed_paired_summary.json")
    if paired:
        lo,hi=paired["training_seed_difference_t95_ci"]
        put("4.15.3","paired_seed_delta",f"按相同训练种子配对，最终方案减基线的准确率差均值为{100*paired['mean_difference']:+.2f}个百分点，三个种子差值的样本标准差为{100*paired['sample_sd']:.3f}个百分点，描述性t95%区间为[{100*lo:+.2f}, {100*hi:+.2f}]个百分点。各种子的原始差值见 results/seed_paired_differences.csv。三个种子的区间很不稳定，不将其当成跨所有训练环境的保证。")
    gains=[]
    for name in ["B_se","B_cbam","C_basic_erasing","C_basic_randaugment","C_basic_mixup","C_basic_cutmix","D_smooth","D_focal","E_warmup","E_ema","E_fp32"]:
        if name not in lookup:
            continue
        reference=configs[name].get("comparison")
        if reference not in lookup:
            continue
        a,b=matched_metrics([reference,name])
        gains.append({"id":name,"reference":reference,"evaluation_split":split([reference,name]),
                      "accuracy_difference_pp":100*(b["accuracy"]-a["accuracy"]),
                      "additional_parameters":summaries[name]["parameters"]-summaries[reference]["parameters"],
                      "observed_training_seconds":summaries[name]["elapsed_seconds"]})
    if gains:
        write_csv(ROOT/"results/optimization_gain_cost.csv",gains)
        body="| 方法 | 匹配对照 | 评价集 | 准确率差(百分点) | 新增参数 | 观测训练时间(s) |\n|---|---|---|---:|---:|---:|\n"
        for row in gains:
            body+=f"| {row['id']} | {row['reference']} | {row['evaluation_split']} | {row['accuracy_difference_pp']:+.2f} | {row['additional_parameters']:+,} | {row['observed_training_seconds']:.1f} |\n"
        put("4.15.4","gain_cost",body+"\n各方法按其原始匹配对照计算，不将完整组合与60轮单项混用。上述训练时间来自共享GPU，不能换算独占速度增益；参数增量为零也不表示没有增强、教师或双权重评估开销。完整数据见 results/optimization_gain_cost.csv。")
    trade=[]
    for name in ["F00_baseline",final]:
        test=read(ROOT/"runs"/name/"test_metrics.json")
        if not test:
            continue
        corrupt_path=ROOT/"runs"/name/"robustness/robustness.csv"
        corrupt_mean=None
        if corrupt_path.exists():
            with corrupt_path.open(encoding="utf-8-sig") as f:
                conditions=[r for r in csv.DictReader(f) if r["corruption"]!="clean"]
            corrupt_mean=float(np.mean([float(r["accuracy"]) for r in conditions]))
        trade.append((name,test,corrupt_mean))
    if len(trade)==2 and all(row[2] is not None for row in trade):
        body="| 模型 | 干净测试准确率 | 原始ECE | 原始NLL | 12种扰动条件平均准确率 |\n|---|---:|---:|---:|---:|\n"
        for name,m,mean in trade:
            body+=f"| {name} | {100*m['accuracy']:.2f}% | {m['ece']:.4f} | {m['nll']:.4f} | {100*mean:.2f}% |\n"
        put("4.15.5","tradeoffs",body+"\n12条件简单平均仅用于本实验汇总，不是标准mCE或CIFAR-10-C指标；每种扰动仍需分别查看。高准确率不自动意味着校准更好；温度缩放可改变置信度而不增加分类参数。部署时结合4.9.5的独占延迟选择单模型、学生、TTA或集成，不按单一指标排序所有方案。")
    completed_audit=read(ROOT/"results/final_integrity_audit.json")
    if completed_audit and completed_audit.get("all_passed"):
        bm=read(ROOT/"runs/F00_baseline/test_metrics.json")
        answers=[f"**结构与整体优化。** 自定义CNN满足完整设计与评估要求；统一60轮结构比较和180轮最终确认分别回答不同预算下的问题。验证选择的最终单模型{final}测试准确率{100*fm['accuracy']:.2f}%，180轮ResNet基线{100*bm['accuracy']:.2f}%，变化{100*(fm['accuracy']-bm['accuracy']):+.2f}个百分点。"]
        if paired:
            answers.append(f"**稳定性。** 独立种子43/44/45的配对平均变化{100*paired['mean_difference']:+.2f}个百分点，原始种子差值及小样本区间完整报告。选型种子42与独立确认分开；不能据三种子证明每个单独模块都有效。")
        names=["A04_transfer_scratch_32","A05_transfer_pretrained_32"]
        if all(n in lookup for n in names):
            a,b=matched_metrics(names)
            answers.append(f"**迁移与数据条件。** 32像素匹配迁移组的预训练测试准确率{100*b['accuracy']:.2f}%，随机初始化{100*a['accuracy']:.2f}%。该增益限于相同低骨干学习率、冻结和结构的对照；常规高学习率从零训练另列。数据比例、长尾和噪声专题表明适用条件必须单独分析。")
        names=["M_time_baseline","M_time_final"]
        if all(n in lookup for n in names):
            a,b=matched_metrics(names)
            answers.append(f"**计算预算。** 独占GPU共同{selection['wall_clock_budget_seconds']}秒预算下，基线与最终方案测试准确率分别为{100*a['accuracy']:.2f}%和{100*b['accuracy']:.2f}%，变化{100*(b['accuracy']-a['accuracy']):+.2f}个百分点；实际处理图像数和完整/部分轮次另列。同轮数收益与同时间收益不能互相代替。")
        calibration=read(directory/"test_calibrated_metrics.json")
        if calibration:
            answers.append(f"**可靠性与解释。** 温度缩放后ECE为{calibration['ece']:.4f}（原始{fm['ece']:.4f}），NLL为{calibration['nll']:.4f}（原始{fm['nll']:.4f}）；分类argmax不变。高置信度错误仍存在，风险—覆盖率用于评价拒识；CAM与共同样本对照仅提供定性解释，鲁棒性结论以各扰动数据为准。")
        kd=read(ROOT/"runs/I_student_kd/test_metrics.json")
        standalone=read(ROOT/"runs/I_student_standalone/test_metrics.json")
        if kd and standalone:
            answers.append(f"**部署取舍。** 蒸馏学生测试准确率{100*kd['accuracy']:.2f}%，相对同结构独立训练变化{100*(kd['accuracy']-standalone['accuracy']):+.2f}个百分点。学生、最终单模型、TTA和集成具有不同性能与延迟，应按实际预算选择，不将额外前向带来的收益表述为免费改进。")
        put("4.15.6","research_answers","\n\n".join(answers))
        put("5.2","evidence_conclusions","本实验完成自定义CNN及全部计划对照，并将正式训练、短预算筛选和工程验证分开归档。核心结论由冻结测试、独立训练种子、同时间预算和预测核查共同支撑。\n\n"+"\n\n".join(answers[:2])+"\n\n单项验证收益不能直接相加，完整消融后允许在测试前精简方案；方法失效、早停未触发及不利数据条件均保留，不因结果不符合预期而删除。")
        put("6.1","conditional_mechanisms","从本次受控对照可以提出以下解释：残差连接有助于更深特征的优化；适当的图像增强增加训练变化，迁移初始化提供外部数据学得的表征，余弦调度帮助训练后期细化参数。它们的实际收益仍受数据量、学习率与训练预算制约。\n\n标签平滑、混合增强和蒸馏都改变监督分布，叠加后可能产生过强正则化；注意力增加表达能力也增加优化负担。本文以单项、交互和完整组合消融区分这些情况。机制解释是与结果相容的假设，未通过专门的表示、梯度或因果实验逐一证明。")
    put("5.3","deliverables",f"最终单模型：{final}；配置与权重在 runs/{final}/config.json、checkpoints/best.pt；测试逐样本输出在 test_predictions.npz。完整实验结果见 results/run_registry.csv，最终审计见 results/final_integrity_audit.json，配置选择和冻结证据见 results/selection_amendment.json、freeze.json。数据重绘导航见 DATA_INDEX.md；所有图均保留PNG、SVG及原始数据，训练恢复状态与最佳推理权重分别归档。")
    return text
