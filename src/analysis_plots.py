"""Plots derived from measured results. Keep raw class counts and statistics next to each figure."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.ticker import PercentFormatter
from src.plot import names
INK='#132d42'
GRAY='#64768a'
TEAL='#007e79'
ORANGE='#b84a29'
def draw(out,rows,before,after):
    zh=any(f.name=='Microsoft YaHei' for f in fm.fontManager.ttflist)
    if zh: plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                         'axes.unicode_minus':False,'text.color':INK,'xtick.color':GRAY,'ytick.color':INK})
    labels='飞机 汽车 鸟 猫 鹿 狗 青蛙 马 船 卡车'.split() if zh else names
    keys=['ACC','NMI','ARI']
    groups={}
    for r in rows: groups.setdefault(r['method'],[]).append(r)
    summary={}
    for method,g in groups.items():
        s=dict(method=method,candidates=g[0]['candidates'],selected=g[0]['selected'],text_weight=g[0]['text_weight'],n_seeds=len(g))
        for k in keys:
            s[k]=float(np.mean([r[k] for r in g]))
            s[k+'_sd']=float(np.std([r[k] for r in g],ddof=1)) if len(g)>1 else 0
        summary[method]=s
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(s))
        w.writeheader()
        w.writerows(summary.values())
    with (out/'classes_s42.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['class','n','baseline_correct','tac_correct','delta_correct'])
        w.writerows(zip(names,before.sum(1),before.diagonal(),after.diagonal(),after.diagonal()-before.diagonal()))
    fig=plt.figure(figsize=(11.8,7.6))
    a=next(r for r in rows if r['method']=='baseline' and r['seed']==42)
    b=next(r for r in rows if r['method']=='tac' and r['seed']==42)
    fig.text(.065,.925,'CIFAR-10 图像聚类对照实验' if zh else 'CIFAR-10 clustering',fontsize=21,weight='bold')
    fig.text(.065,.867,'CLIP ViT-B/32    /    10,000 test images    /    K-means, K = 10    /    Seed 42',color=GRAY,fontsize=11)
    fig.text(.065,.77,'聚类指标' if zh else 'Clustering scores',size=14,weight='bold')
    fig.text(.47,.77,'每类匹配正确的图片数（共 1,000 张）' if zh else 'Matched samples per class (out of 1,000)',size=14,weight='bold')
    ax=fig.add_axes([.545,.14,.375,.56])
    yy=np.arange(10)
    x0,x1=before.diagonal(),after.diagonal()
    ax.grid(axis='x',color='#e3e9ef',lw=.75,zorder=0)
    ax.hlines(yy,x0,x1,color='#bccbd4',lw=2.6,zorder=2)
    ax.scatter(x0,yy,s=58,color=GRAY,zorder=3)
    ax.scatter(x1,yy,s=58,color=TEAL,zorder=4)
    ax.set(yticks=yy,yticklabels=labels,xlim=(0,1015),xticks=range(0,1001,200))
    ax.invert_yaxis()
    ax.tick_params(length=0,pad=7)
    for j,d in enumerate(x1-x0):
        ax.text(1050,j,f'{d:+d}',va='center',size=10,color=TEAL if d>=0 else ORANGE)
    for j,(k,x) in enumerate([('Metric',.065),('CLIP',.146),('TAC',.237),('Δ (pp)',.329)]):
        fig.text(x,.686,k,size=11,weight='bold',color=[INK,GRAY,TEAL,INK][j])
    for j,k in enumerate(keys):
        pos=.595-j*.09
        delta=(b[k]-a[k])*100
        for x,text,c in [(.065,k,INK),(.146,f"{a[k]:.2%}",GRAY),(.237,f"{b[k]:.2%}",TEAL),(.329,f"{delta:+.2f}",TEAL if delta>=0 else ORANGE)]:
            fig.text(x,pos,text,fontsize=11.4,color=c)
    fig.text(.065,.29,'匹配正确的图片数' if zh else 'Correct after alignment',color=GRAY,size=12)
    fig.text(.065,.204,f"{a['correct']:,}  →  {b['correct']:,}",fontsize=22,weight='bold')
    fig.text(.065,.056,'CLIP = 仅图像特征     TAC = 图像与检索到的文本特征等权拼接     Δ 为百分点差' if zh else 'CLIP image only vs TAC no-train with equal weights. Δ in percentage points.',color=GRAY,size=10)
    fig.savefig(out/'comparison.png',dpi=160)
    plt.close(fig)
    if len(groups)==2: return
    fig,axs=plt.subplots(1,2,figsize=(12,5.6))
    fig.subplots_adjust(left=.07,right=.975,top=.72,bottom=.22,wspace=.24)
    fig.text(.06,.89,'词库规模与图文融合权重对聚类准确率的影响' if zh else 'Vocabulary size and text weight',fontsize=18,weight='bold')
    fig.text(.06,.812,'CIFAR-10   /   10,000 test images   /   K-means seeds 42, 123, 2026   /   mean ± SD',color=GRAY,size=11)
    for idx,(ax,series) in enumerate(zip(axs,[['vocab100','vocab500','vocab1000','vocab5000','vocab10000','tac'],
                                     ['baseline','weight20','weight40','tac','weight60','weight80','weight100']])):
        g=[summary[m] for m in series]
        x=np.array([r['candidates'] if idx==0 else r['text_weight'] for r in g])
        if idx==0: ax.set_xscale('log')
        ax.axhline(summary['baseline']['ACC'],ls='--',lw=1.2,color=GRAY)
        ax.errorbar(x,[r['ACC'] for r in g],yerr=[r['ACC_sd'] for r in g],color=TEAL,capsize=4,marker='o',lw=2)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.set_xticks(x,labels=[f"{r['candidates']:,}" if idx==0 else f"{r['text_weight']:.0%}" for r in g])
        ax.set_xlabel((['候选名词行数（对数轴，等权拼接）','文本权重（完整词库）'] if zh else ['Candidate rows, equal weights','Text weight, full vocabulary'])[idx],labelpad=10)
        ax.set_ylabel('ACC')
        ax.grid(axis='y',color='#e3e9ef',lw=.75)
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.margins(y=.16,x=.075)
        if idx==0: ax.set_xlim(76,248000)
        ax.minorticks_off()
    lo,hi=min(ax.get_ylim()[0] for ax in axs),max(ax.get_ylim()[1] for ax in axs)
    for ax in axs: ax.set_ylim(lo,hi)
    fig.text(.06,.045,'虚线为纯图像基准。误差棒只表示最终聚类随机初始化的波动。' if zh else 'Dashed line: image baseline. Error bars reflect final clustering initialization only.',color=GRAY,size=10)
    fig.savefig(out/'sensitivity.png',dpi=160)
    plt.close(fig)
