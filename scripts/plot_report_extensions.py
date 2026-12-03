"""Seven result figures from archived data; exports PNG, SVG, CSV and provenance."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'report_figures'
BLUE, ORANGE, GREEN = '#2878ad', '#dd8540', '#329071'
SOURCES = {}


def readcsv(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(name, fig, rows, sources):
    fig.tight_layout(pad=1.5)
    for ext in ['png', 'svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    with (OUT / f'{name}_data.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    SOURCES[name] = {'sources': sources, 'plot_data': f'{name}_data.csv',
                     'script': 'scripts/plot_report_extensions.py'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                         'axes.unicode_minus':False, 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none'})
    source = 'results/comparison_data.csv'
    registry = {r['id']:r for r in readcsv(source)}

    def acc(identifier, split='test'):
        return 100 * float(registry[identifier][split + '_accuracy'])

    groups=[('ResNet / 32px','A04_transfer_scratch_32','A05_transfer_pretrained_32'),
            ('ResNet / 96px','A04_transfer_scratch_96','A05_transfer_pretrained_96'),
            ('MobileNet / 32px','A06_mobile_transfer_scratch','A07_mobile_pretrained')]
    fig, ax=plt.subplots(figsize=(8.5,4.3)); data=[]
    for j,(label, ids, color) in enumerate([('随机初始化',[g[1] for g in groups],BLUE),('ImageNet预训练',[g[2] for g in groups],ORANGE)]):
        v=[acc(i) for i in ids]; bars=ax.bar(np.arange(3)+(j-.5)*.34,v,.34,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
        data.extend({'id':i,'setting':label,'test_accuracy_percent':acc(i)} for i in ids)
    ax.set(xticks=range(3),xticklabels=[g[0] for g in groups],ylabel='测试准确率 / %',ylim=(0,115))
    ax.legend(loc='upper center',ncol=2); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    save('transfer_comparison',fig,data,[source])

    ids=['C_none','A02_resnet','C_basic_erasing','C_basic_randaugment','C_basic_mixup','C_basic_cutmix']
    names=['无增强','基础增强','随机擦除','RandAugment','Mixup','CutMix']
    fig,ax=plt.subplots(figsize=(8,4.5)); data=[]
    for y,(i,name) in enumerate(zip(ids,names)):
        a,b=acc(i,'validation'),acc(i)
        ax.plot([a,b],[y,y],color='#aebbc4',lw=2)
        ax.scatter(a,y,marker='o',color=BLUE,label='验证集' if y==0 else None,zorder=3)
        ax.scatter(b,y,marker='D',color=ORANGE,label='测试集' if y==0 else None,zorder=3)
        ax.text(max(a,b)+.12,y,f'{a:.2f} / {b:.2f}',va='center',fontsize=9)
        data.append({'id':i,'augmentation':name,'validation_percent':a,'test_percent':b})
    ax.set(yticks=range(6),yticklabels=names,xlabel='准确率 / %（旁注：验证 / 测试）',xlim=(87,97.1))
    ax.invert_yaxis();ax.legend(loc='lower left');ax.grid(axis='x',alpha=.2)
    save('augmentation_validation_test',fig,data,[source])

    ids=['G_basic_augmentation','G_ce_loss','G_constant_lr','G_no_attention','G_no_ema']
    names=['改为基础增强','移除标签平滑（最终）','改为恒定学习率','移除注意力','移除EMA']
    fig,ax=plt.subplots(figsize=(9,4.4)); data=[]; y=np.arange(5)
    for split,offset,color,label in [('validation',-.17,BLUE,'验证差值'),('test',.17,ORANGE,'测试差值')]:
        values=[acc(i,split)-acc('F02_combination',split) for i in ids]
        bars=ax.barh(y+offset,values,height=.3,color=color,label=label)
        for bar,v in zip(bars,values):
            ax.text(v+(.025 if v>=0 else -.025),bar.get_y()+.15,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=9)
        data.extend({'id':i,'change':n,'split':split,'accuracy_percent':acc(i,split),'reference_accuracy_percent':acc('F02_combination',split),'delta_pp':v} for i,n,v in zip(ids,names,values))
    ax.axvline(0,color='#4b5660',lw=1);ax.set(yticks=y,yticklabels=names,xlabel='相对F02完整组合的准确率差 / 百分点')
    ax.set_xlim(min(r['delta_pp'] for r in data)-.3,max(r['delta_pp'] for r in data)+.35)
    ax.invert_yaxis();ax.legend(loc='lower left');ax.grid(axis='x',alpha=.2)
    save('ablation_differences',fig,data,[source])

    path='results/final_baseline_error_overlap.csv'; data=readcsv(path)
    counts={(r['baseline_correct']=='True',r['final_correct']=='True'):int(r['count']) for r in data}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.1),gridspec_kw={'width_ratios':[1.1,1]})
    cells=[['共同正确\n'+str(counts[True,True]),'新增错误\n'+str(counts[True,False])],
           ['修正错误\n'+str(counts[False,True]),'共同错误\n'+str(counts[False,False])]]
    ax.imshow(np.array([[0,1],[2,3]]),cmap=matplotlib.colors.ListedColormap(['#e8eff7','#fbe4d4','#dcefe6','#e9e9ed']))
    for y in range(2):
        for x in range(2):ax.text(x,y,cells[y][x],ha='center',va='center',fontsize=13)
    ax.set(xticks=[0,1],xticklabels=['最终正确','最终错误'],yticks=[0,1],yticklabels=['基线正确','基线错误'])
    ax.tick_params(length=0);ax.set_title('10,000张测试样本的配对结果')
    values=[counts[False,True],-counts[True,False],counts[False,True]-counts[True,False]]
    bars=bx.bar(['修正错误','新增错误','净增加正确'],values,color=[GREEN,ORANGE,BLUE],width=.6)
    bx.bar_label(bars,labels=[f'{v:+d}' for v in values],padding=4);bx.axhline(0,color='#505b64',lw=1)
    bx.set(ylabel='正确样本数变化',ylim=(-245,255));bx.grid(axis='y',alpha=.2)
    save('paired_error_changes',fig,data,[path])

    paths=[f'runs/{i}/robustness/robustness.csv' for i in ['F00_baseline','G_ce_loss']]
    robust=[readcsv(p) for p in paths]; data=[]
    fig,axes=plt.subplots(2,2,figsize=(10,6.5))
    kinds=[('gaussian_noise','高斯噪声 σ'),('gaussian_blur','模糊半径'),('brightness','亮度系数'),('contrast','对比度系数')]
    # The stored name is authoritative (blur may be named blur).
    stored={r['corruption'] for r in robust[0]}
    kinds=[('blur' if k=='gaussian_blur' and 'blur' in stored else k,t) for k,t in kinds]
    for ax,(kind,title) in zip(axes.flat,kinds):
        for rows,label,color in zip(robust,['基线','最终'],[BLUE,ORANGE]):
            clean=next(x for x in rows if x['corruption']=='clean')
            subset=sorted([x for x in rows if x['corruption']==kind],key=lambda r:int(r['severity']))
            assert len(subset)==3,(kind,stored)
            values=[100*float(x['accuracy']) for x in [clean]+subset]
            ax.plot(range(4),values,'o-',label=label,color=color,lw=1.8)
            for x in [clean]+subset:data.append({'model':label,**x})
            ticks=['干净']+[str(float(x['strength'])) for x in subset]
        ax.set(xticks=range(4),xticklabels=ticks,xlabel=title,ylabel='测试准确率 / %',ylim=(0,102))
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    save('robustness_comparison',fig,data,paths)

    fig,ax=plt.subplots(figsize=(8,4.5));data=[]
    for label,ids,color in [('CE',['A02_resnet','L_noise10_ce','L_noise20_ce'],BLUE),('标签平滑',['D_smooth','L_noise10_smooth','L_noise20_smooth'],ORANGE),('CutMix',['C_basic_cutmix','L_noise10_cutmix','L_noise20_cutmix'],GREEN)]:
        values=[acc(i) for i in ids];ax.plot([0,10,20],values,'o-',label=label,color=color,lw=2)
        for noise,i,v in zip([0,10,20],ids,values):
            data.append({'id':i,'method':label,'noise_percent':noise,'test_accuracy_percent':v})
        dy = -7 if label=='CE' else (7 if label=='标签平滑' else 0)
        ax.annotate(f'{values[-1]:.2f}',(20,values[-1]),(7,dy),textcoords='offset points',va='center',color=color)
    ax.set(xticks=[0,10,20],xlabel='训练标签噪声比例 / %',ylabel='测试准确率 / %',xlim=(-1,23),ylim=(85,97))
    ax.grid(alpha=.2);ax.legend()
    save('label_noise_comparison',fig,data,[source])

    path='results/seed_paired_differences.csv';data=readcsv(path)
    summary=json.loads((ROOT/'results/seed_paired_summary.json').read_text())
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.4),gridspec_kw={'width_ratios':[1,1.25]})
    for row,color in zip(data,[BLUE,ORANGE,GREEN]):
        values=[100*float(row[k]) for k in ['baseline_accuracy','final_accuracy']]
        ax.plot([0,1],values,'o-',color=color,label='种子'+row['seed'])
    ax.set(xticks=[0,1],xticklabels=['基线','最终'],ylabel='测试准确率 / %',ylim=(94.95,95.7))
    ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3)
    ax.grid(axis='y',alpha=.2)
    deltas=[100*float(r['difference_final_minus_baseline']) for r in data]
    bx.scatter(deltas,[0,1,2],c=[BLUE,ORANGE,GREEN],s=45)
    lo,hi=[100*x for x in summary['training_seed_difference_t95_ci']];mean=100*summary['mean_difference']
    bx.errorbar(mean,3,xerr=[[mean-lo],[hi-mean]],fmt='D',color='#394b5a',capsize=5)
    bx.axvline(0,color='#6a747d',ls='--',lw=1)
    bx.set(yticks=[0,1,2,3],yticklabels=['种子43','种子44','种子45','均值及t95%区间'],xlabel='最终 − 基线 / 百分点',xlim=(-.7,1.1),ylim=(-.5,3.7))
    bx.invert_yaxis();bx.grid(axis='x',alpha=.2)
    save('independent_seed_pairs',fig,data,[path,'results/seed_paired_summary.json'])
    (OUT/'data_sources.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Exported seven figures with PNG/SVG/CSV and source index.')


if __name__=='__main__':
    main()
