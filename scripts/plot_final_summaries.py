"""Redraw final timing and seed summaries directly from saved tables."""
from pathlib import Path
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lab3.plot import save_figure
from lab3.common import write_json


def main():
    directory=ROOT/"results/final_summary_figures"
    directory.mkdir(exist_ok=True)
    sources={}
    path=ROOT/"results/predictor_timing.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig") as file:
            records=list(csv.DictReader(file))
        names={"custom_cnn":"Custom CNN","baseline_resnet":"Baseline ResNet","final_single":"Final single",
               "distilled_student":"Distilled student","final_tta":"Final + TTA","ensemble":"Ensemble","ensemble_tta":"Ensemble + TTA"}
        modes=list(names)
        colors=["#4477AA","#EE6677","#228833","#CCBB44","#66CCEE","#AA3377","#555555"]
        markers=["o","s","^","D","P","X","v"]
        fig,axes=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
        for ax,batch in zip(axes,[1,128]):
            for mode,color,marker in zip(modes,colors,markers):
                row=next(r for r in records if r["mode"]==mode and int(r["batch_size"])==batch)
                ax.scatter(float(row["median_amortized_ms_per_image"]),100*float(row["test_accuracy"]),
                           c=color,marker=marker,s=65,label=names[mode])
            ax.set_xscale("log")
            ax.set(xlabel="Median ms/image (log scale)",ylabel="Frozen test accuracy (%)",title=f"End-to-end predictor, batch={batch}")
            ax.grid(alpha=.2)
        axes[1].legend(fontsize=8,loc="best")
        save_figure(fig,directory/"accuracy_latency")
        sources["accuracy_latency"]={"input":"../predictor_timing.csv","raw_repetitions":"../predictor_timing_raw.csv",
                   "scope":"Exclusive GPU; preprocessing,H2D,all members,TTA,fusion included; batch128 is amortized latency."}
    path=ROOT/"results/seed_statistics.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig") as file:
            records=list(csv.DictReader(file))
        x=np.arange(len(records))
        fig,ax=plt.subplots(figsize=(6.5,4.3),constrained_layout=True)
        means=[100*float(row["mean_accuracy"]) for row in records]
        deviations=[100*float(row["sample_std"]) for row in records]
        ax.errorbar(x,means,yerr=deviations,fmt="o",capsize=7,markersize=8,color="#4477AA")
        ax.set(xticks=x,xticklabels=[row["model"] for row in records],ylabel="Test accuracy (%)",
               title="Independent training seeds: mean ± sample SD")
        for i,(mean,sd) in enumerate(zip(means,deviations)):
            ax.annotate(f"{mean:.2f} ± {sd:.2f}",(i,mean),xytext=(8,8),textcoords="offset points",fontsize=9)
        ax.margins(x=.3,y=.35)
        ax.grid(axis="y",alpha=.2)
        save_figure(fig,directory/"independent_seeds")
        sources["independent_seeds"]={"input":"../seed_statistics.csv","error_bars":"sample SD across seeds43/44/45, not test bootstrap CI"}
    write_json(directory/"data_sources.json",sources)
    print(json.dumps({"figures":list(sources)}),flush=True)


if __name__=="__main__":
    main()
