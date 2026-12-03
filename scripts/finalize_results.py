"""Validate final saved predictions and consolidate truthful result metadata."""
from pathlib import Path
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import softmax
from scipy.stats import t as student_t
from lab3.common import write_csv,write_json
from lab3.evaluate import validated_protocol
from lab3.metrics import classification
from lab3.report import refresh


def main():
    protocol=validated_protocol()
    with np.load(ROOT/"data/cifar10.npz") as data:
        true_labels=data["test_labels"]
    rows=[]
    for record in protocol["runs"]:
        identifier=record["id"]
        directory=ROOT/"runs"/identifier
        with np.load(directory/"test_predictions.npz") as source:
            logits,labels,ids=source["logits"],source["labels"],source["source_indices"]
        assert logits.shape==(10000,10)
        assert np.array_equal(ids,np.arange(10000)) and np.array_equal(labels,true_labels)
        expected=classification(logits,labels)
        saved=json.loads((directory/"test_metrics.json").read_text(encoding="utf-8"))
        for metric in ["accuracy","macro_f1","nll","ece","aurc"]:
            assert abs(expected[metric]-saved[metric])<1e-10,(identifier,metric)
        assert sum(map(sum,saved["confusion_matrix"]))==10000
        with (directory/"figures/test_risk_coverage.csv").open(encoding="utf-8-sig") as file:
            risk_rows=list(csv.DictReader(file))
        assert len(risk_rows)==10000
        assert abs(float(np.mean([float(r["risk"]) for r in risk_rows]))-saved["aurc"])<1e-10,(identifier,"risk curve vs AURC")
        with (directory/"history.csv").open(encoding="utf-8-sig") as file:
            history=list(csv.DictReader(file))
        summary=json.loads((directory/"summary.json").read_text(encoding="utf-8"))
        assert len(history)==summary["completed_epochs"]
        assert summary["best_epoch"]<=len(history)
        summary["test_evaluated"]=True
        summary["test"]=saved
        write_json(directory/"summary.json",summary)
        status=json.loads((directory/"status.json").read_text(encoding="utf-8"))
        status["test_evaluated"]=True
        write_json(directory/"status.json",status)
        rows.append({"id":identifier,"test_samples":10000,"prediction_alignment":True,
                     "metrics_recomputed_match":True,"risk_curve_matches_aurc":True,"history_rows_match":True,
                     "accuracy":saved["accuracy"],"macro_f1":saved["macro_f1"]})
    for identifier in sorted(set(protocol.get("calibration_models",[protocol["final_run"],"F00_baseline"]))):
        directory=ROOT/"runs"/identifier
        with np.load(directory/"test_predictions.npz") as first,np.load(directory/"test_calibrated_predictions.npz") as second:
            assert np.array_equal(first["logits"].argmax(1),second["logits"].argmax(1))
    for split in ["test","test_tta"]:
        probabilities=[]
        for identifier in protocol["ensemble_members"]:
            with np.load(ROOT/"runs"/identifier/f"{split}_predictions.npz") as source:
                probabilities.append(softmax(source["logits"],axis=1))
        expected=np.log(np.maximum(np.mean(probabilities,axis=0),1e-12))
        with np.load(ROOT/"results/ensemble"/f"{split}_predictions.npz") as source:
            assert np.allclose(expected,source["logits"],atol=1e-6)
    write_csv(ROOT/"results/final_integrity_audit.csv",rows)
    paired_seeds=[]
    for seed in [43,44,45]:
        baseline=json.loads((ROOT/"runs"/f"R_baseline_seed{seed}"/"test_metrics.json").read_text())
        final=json.loads((ROOT/"runs"/f"R_final_seed{seed}"/"test_metrics.json").read_text())
        paired_seeds.append({"seed":seed,"baseline_accuracy":baseline["accuracy"],"final_accuracy":final["accuracy"],
                             "difference_final_minus_baseline":final["accuracy"]-baseline["accuracy"]})
    differences=np.array([r["difference_final_minus_baseline"] for r in paired_seeds])
    mean=float(differences.mean())
    sd=float(differences.std(ddof=1))
    margin=float(student_t.ppf(.975,2)*sd/np.sqrt(3))
    write_csv(ROOT/"results/seed_paired_differences.csv",paired_seeds)
    write_json(ROOT/"results/seed_paired_summary.json",{"seeds":[43,44,45],"mean_difference":mean,"sample_sd":sd,
               "training_seed_difference_t95_ci":[mean-margin,mean+margin],
               "interpretation":"Small-n descriptive t interval across training seeds, conditional on the fixed test set; separate from paired test-sample bootstrap."})
    write_json(ROOT/"results/final_integrity_audit.json",{
        "all_passed":True,"formal_runs":len(rows),"test_samples_per_run":10000,
        "prediction_alignment":True,"metrics_recomputed":True,"calibration_preserves_argmax":True,
        "ensemble_probability_recomputed":True,"config_and_checkpoint_hashes":True,
        "source":"Frozen stored predictions; no new training or test-driven selection"})
    refresh()
    print(json.dumps({"all_passed":True,"formal_runs":len(rows)}),flush=True)


if __name__=="__main__":
    main()
