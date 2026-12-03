"""Use completed ablations before independent confirmation; never change started runs."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from lab3.common import write_json


def read(path,default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def event(state,**fields):
    row={"at":datetime.now().astimezone().isoformat(),"state":state,**fields}
    write_json(ROOT/"results/refinement_guard_status.json",row)
    print(json.dumps(row,ensure_ascii=False),flush=True)


def controller(pid,sig):
    command=(Path("/proc")/str(pid)/"cmdline").read_bytes()
    if b"scripts/run_complete.py" not in command:
        raise RuntimeError("Controller PID no longer refers to this experiment")
    os.kill(pid,sig)


def wait_completed(identifiers,timeout=7200):
    started=time.monotonic()
    while True:
        if all((read(ROOT/"runs"/name/"status.json",{}) or {}).get("state")=="completed" for name in identifiers):
            return
        active={item["id"]:item["pid"] for item in (read(ROOT/"results/orchestrator_status.json",{}) or {}).get("active",[])}
        for name in identifiers:
            if name in active and (read(ROOT/"runs"/name/"status.json",{}) or {}).get("state")!="completed":
                stat=Path("/proc")/str(active[name])/"stat"
                if not stat.exists() or stat.read_text().split()[2]=="Z":
                    raise RuntimeError(f"Active worker exited before completion: {name}; resume controller for recovery")
        if time.monotonic()-started>timeout:
            raise TimeoutError("Waiting for active workers to finish exceeded timeout")
        time.sleep(10)


def amend_selection():
    if (ROOT/"results/freeze.json").exists() or list((ROOT/"runs").glob("*/test_metrics.json")):
        raise RuntimeError("Test access already occurred; no selection amendment allowed")
    candidates=["F00_baseline","F01_best_single","F02_combination","G_basic_augmentation","G_ce_loss",
                "G_constant_lr","G_no_attention","G_no_ema"]
    wait_completed(candidates)
    choices=[]
    for identifier in candidates:
        config=read(ROOT/"runs"/identifier/"config.json")
        summary=read(ROOT/"runs"/identifier/"summary.json")
        augmentation_cost=int(config.get("augmentation","basic") not in ["none","basic"])
        loss_cost=int(config.get("loss","ce")!="ce")
        key=(-summary["validation"]["accuracy"],summary["parameters"],augmentation_cost,
             int(config.get("ema",False)),loss_cost,identifier)
        choices.append((key,identifier,config,summary))
    _,winner,source,summary=min(choices,key=lambda value:value[0])
    selection_path=ROOT/"results/final_selection.json"
    original=read(selection_path)
    write_json(ROOT/"results/initial_final_selection.json",original)
    changed=[]
    prepared=[]
    pending_ids=[f"R_final_seed{s}" for s in [43,44,45]]+["I_student_standalone","I_student_kd","M_time_final"]
    if any((ROOT/"runs"/identifier).exists() for identifier in pending_ids):
        raise RuntimeError("Some downstream experiment has already started; keeping original selection")

    def update_pending(stage,identifier,config):
        path=ROOT/"configs"/stage/(identifier+".json")
        if (ROOT/"runs"/identifier).exists():
            raise RuntimeError(f"Refusing to change any started experiment: {identifier}")
        archive=ROOT/"results/protocol_amendment_original_configs"/stage/path.name
        archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.exists():
            shutil.copy2(path,archive)
        prepared.append((path,config,path.read_bytes()))
        changed.append(str(path.relative_to(ROOT)))

    for seed in [43,44,45]:
        identifier=f"R_final_seed{seed}"
        config={**deepcopy(source),"id":identifier,"seed":seed,"epochs":180,"patience":0,
                "group":"repeat","report_section":"4.15.3 ","comparison":f"R_baseline_seed{seed}"}
        update_pending("repeat",identifier,config)
    for identifier in ["I_student_standalone","I_student_kd"]:
        path=ROOT/"configs/distillation"/(identifier+".json")
        config=read(path)
        config["image_size"]=source.get("image_size",32)
        if identifier.endswith("kd"):
            config["teacher"]=winner
        update_pending("distillation",identifier,config)
    time_identifier="M_time_final"
    old_time=read(ROOT/"configs/wall_clock"/(time_identifier+".json"))
    time_config={**deepcopy(source),"id":time_identifier,"epochs":10000,"patience":0,
                 "scheduler":"time_cosine","warmup":0,"time_warmup_fraction":.02,
                 "max_seconds":old_time["max_seconds"],"group":"wall_clock","report_section":"4.14.2 ",
                 "comparison":"M_time_baseline"}
    update_pending("wall_clock",time_identifier,time_config)
    amendment={"basis":"validation only; all candidates trained 180 epochs with seed42",
               "reason":"Use ablation feedback before independent-seed confirmation; no test metrics accessed",
               "candidate_ids":candidates,"initial_combination":"F02_combination",
               "ablation_reference":"F02_combination","selected_run":winner,
               "validation_accuracy":summary["validation"]["accuracy"],
               "tie_break":"fewer parameters, fewer extra augmentation operations, no EMA, CE, lexical ID",
               "original_selection_preserved":"results/initial_final_selection.json",
               "pending_configs_revised":changed,
               "candidate_results":[{"id":name,"validation_accuracy":s["validation"]["accuracy"],"parameters":s["parameters"]}
                                    for _,name,_,s in sorted(choices,key=lambda value:value[0])],
               "uncertainty":"Small validation gains are exploratory; independent seeds43/44/45 confirm final-vs-baseline, not every module effect"}
    updated={**original,"selected_run":winner,"validation_accuracy":summary["validation"]["accuracy"],
             "basis":"validation-only refinement after complete ablation; prior selection retained",
             "ablation_reference":"F02_combination","selection_amendment":"results/selection_amendment.json"}
    original_selection_bytes=selection_path.read_bytes()
    try:
        for path,config,_ in prepared:
            write_json(path,config)
        write_json(selection_path,updated)
        write_json(ROOT/"results/selection_amendment.json",amendment)
    except Exception:
        for path,_,old_bytes in prepared:
            temporary=path.with_suffix(".rollback")
            temporary.write_bytes(old_bytes)
            temporary.replace(path)
        selection_path.write_bytes(original_selection_bytes)
        raise
    return winner


def main():
    pid=int(sys.argv[1])
    event("waiting_for_remaining_ablation")
    if not (ROOT/"results/selection_amendment.json").exists():
        while True:
            status=read(ROOT/"runs/G_no_ema/status.json",{})
            if (ROOT/"runs/R_final_seed43").exists():
                raise RuntimeError("Independent final confirmation already started; original protocol retained")
            # Stop before the final repeat queue can start even on faster hardware.
            finished_baselines=sum((read(ROOT/"runs"/f"R_baseline_seed{s}"/"status.json",{}) or {}).get("state")=="completed" for s in [43,44,45])
            if status.get("state")=="completed" or status.get("completed_epochs",0)>=150 or finished_baselines>=2:
                break
            time.sleep(15)
        controller(pid,signal.SIGSTOP)
        event("controller_paused_workers_continue",purpose="finish ablations before final confirmation")
        try:
            winner=amend_selection()
            event("validation_refinement_completed",winner=winner)
        finally:
            controller(pid,signal.SIGCONT)
    else:
        winner=read(ROOT/"results/selection_amendment.json")["selected_run"]
    event("waiting_for_exclusive_time_budget",winner=winner)
    while True:
        if (ROOT/"results/freeze.json").exists():
            event("freeze_already_present_no_changes")
            return
        path=ROOT/"runs/M_time_final/history.csv"
        try:
            with path.open(encoding="utf-8-sig") as file:
                rows=list(csv.DictReader(file))
            elapsed=float(rows[-1]["cumulative_seconds"]) if rows else 0.
        except (FileNotFoundError,ValueError,KeyError,TypeError,IndexError):
            elapsed=0.
        config=read(ROOT/"configs/wall_clock/M_time_final.json")
        if elapsed>=config["max_seconds"]-180:
            break
        time.sleep(15)
    controller(pid,signal.SIGSTOP)
    event("controller_paused_workers_continue",purpose="freeze full validation-selected predictor pool before test")
    handoff=False
    try:
        wait_completed(["M_time_final"],timeout=1200)
        subprocess.run([sys.executable,"-m","lab3.cli","audit"],cwd=ROOT,check=True)
        subprocess.run([sys.executable,"scripts/snapshot_code.py"],cwd=ROOT,check=True)
        subprocess.run([sys.executable,"-m","lab3.cli","freeze"],cwd=ROOT,check=True)
        event("protocol_frozen_before_test",winner=winner)
        # All training is finished. A fresh evaluation process uses the audited source,
        # rather than functions cached in the original long-running controller.
        controller(pid,signal.SIGTERM)
        try:
            os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:
            pass
        handoff=True
        write_json(ROOT/"results/orchestrator_status.json",{"state":"evaluating","gpu_shared":False,
                   "controller":"refinement_guard_fresh_evaluation"})
        event("fresh_evaluation_handoff",winner=winner)
    finally:
        if not handoff:
            controller(pid,signal.SIGCONT)
    subprocess.run([sys.executable,"-u","-m","lab3.cli","evaluate"],cwd=ROOT,check=True)
    write_json(ROOT/"results/orchestrator_status.json",{"state":"postprocessing","step":"exclusive_predictor_timing","gpu_shared":False})
    for script in ["benchmark_predictors.py","finalize_results.py","plot_final_summaries.py"]:
        event("postprocessing",script=script)
        subprocess.run([sys.executable,"-u","scripts/"+script],cwd=ROOT,check=True)
    subprocess.run([sys.executable,"-m","lab3.cli","report"],cwd=ROOT,check=True)
    subprocess.run([sys.executable,"-m","lab3.cli","audit"],cwd=ROOT,check=True)
    write_json(ROOT/"results/orchestrator_status.json",{"state":"completed","controller":"refinement_guard_fresh_evaluation"})
    event("completed")


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        event("failed",error=str(error))
        current=read(ROOT/"results/orchestrator_status.json",{})
        if current.get("controller")=="refinement_guard_fresh_evaluation" or current.get("state")=="postprocessing":
            write_json(ROOT/"results/orchestrator_status.json",{"state":"failed","error":str(error),"controller":"refinement_guard"})
        raise
