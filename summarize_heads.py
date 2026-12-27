"""Create a checked summary of TAC head training without picking a best test epoch."""
import argparse,sys,json,csv
sys.dont_write_bytecode=True
from check_heads import read,verify,latest
from src.core import ROOT,np,dataset
from train_heads import table,score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter, MaxNLocator

C=['#a35233','#54749b','#12a78c','#12344a']
DARK=C[-1]
B=[64,128,256,512]
METRICS=['ACC','NMI','ARI']

def series(rows,key):
    return np.array([float(r[key]) for r in rows])

def stats(rows,kind,batch):
    result=dict(method=kind,batch=batch,seeds=len(rows))
    for k in METRICS:
        a=series(rows,k)
        result[k]=a.mean()
        result[k+'_sd']=a.std(ddof=1)
    return result

def template():
    plt.rcParams.update({'font.family':'Microsoft YaHei' if any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans',
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.bottom':False,'axes.spines.left':False,'axes.grid':True,
        'axes.grid.axis':'y','axes.axisbelow':True,'grid.color':'#DBE4E9',
        'text.color':DARK,'xtick.color':DARK,'ytick.color':DARK,'axes.labelcolor':DARK,
        'font.size':11,'xtick.major.size':0,'ytick.major.size':0})

def curves(out,hist):
    fig,axes=plt.subplots(1,2,figsize=(13,5.9))
    fig.subplots_adjust(left=.075,right=.975,top=.69,bottom=.21,wspace=.26)
    fig.text(.05,.895,'TAC 双分支聚类头的训练过程',fontsize=20,weight='bold')
    fig.text(.05,.82,'CIFAR-10    /    20 轮训练    /    随机种子 42、123、2026    /    曲线为三次均值',color='#4d6879')
    for j,(key,label) in enumerate([('loss','每轮平均训练损失'),('ACC','测试集聚类准确率')]):
        ax=axes[j]
        for b,col in zip(B,C):
            vals=np.stack([series(h,key) for h in hist[b]])
            ax.plot(range(1,21),vals.mean(0),lw=2,color=col,marker='o',ms=3,label=f'Batch {b}')
        ax.set_title(label,loc='left',fontsize=13,pad=12,weight='bold')
        ax.set_xticks([1,5,10,15,20])
        ax.set_xlabel('训练轮次',labelpad=7)
        ax.tick_params(pad=6)
        if j: ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    axes[0].legend(loc='upper right',ncol=2,fontsize=9,frameon=False)
    fig.text(.05,.05,'总损失 = 双向蒸馏损失 + 一致性损失 − 5 × 两个模态的边际熵之和。测试指标仅用于训练后的分析。',fontsize=10,color='#4d6879')
    fig.savefig(out/'training.png',dpi=160)
    plt.close(fig)

def panels(out,main,matched):
    fig,axs=plt.subplots(1,2,figsize=(12.8,6.1),sharey=True)
    fig.subplots_adjust(left=.088,right=.97,top=.69,bottom=.25,wspace=.09)
    fig.text(.05,.895,'训练轮数与更新次数对批量大小比较的影响',fontsize=19,weight='bold')
    fig.text(.05,.82,'CIFAR-10    /    圆点为单次运行，深色横线为三个种子的均值    /    纵轴为测试集 ACC',color='#4d6879')
    for i,(ax,data,title) in enumerate(zip(axs,[main,matched],['固定 20 轮','固定 1,940 次参数更新'])):
        for pos,b in enumerate(B):
            v=series([r for r in data if int(r['batch'])==b],'ACC')
            ax.scatter(pos+np.array([-.13,0,.13]),v,color=C[pos],s=38,alpha=.85,zorder=3)
            ax.hlines(v.mean(),pos-.3,pos+.3,color=DARK,lw=2,zorder=4)
            ax.annotate(f'{v.mean():.2%}',(pos,max(v)),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
        ax.set_title(title,loc='left',fontsize=14,weight='bold',pad=13)
        ax.set_xticks(range(4),[str(b) for b in B])
        ax.set_xlim(-.48,3.48)
        ax.margins(y=.23)
        ax.set_xlabel('批量大小',labelpad=7)
        ax.tick_params(pad=6)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    fig.text(.05,.08,'固定轮数时，批量越小，参数更新越频繁。固定更新次数时，批量越大，累计见到的训练样本越多。',fontsize=10,color='#4d6879')
    fig.savefig(out/'batch_comparison.png',dpi=160)
    plt.close(fig)

def run(out,other):
    cfg=json.loads((out/'settings.json').read_text(encoding='utf8'))
    seeds=cfg['seeds']
    assert set(cfg['batches'])==set(B) and len(seeds)==3
    verify(out)
    main=read(out/'scores.csv')
    matched=read(out/'matched_steps.csv')
    assert {(r['batch'],r['seed']) for r in main}=={(r['batch'],r['seed']) for r in matched} and len(matched)==12
    _,_,y=dataset(10000,42)
    for r in matched:
        b=int(r['batch'])
        assert int(r['steps'])==1940 and int(r['anchor_exposures'])==1940*b
        assert int(r['verified_epochs'])==1940//(50000//b)
        case=out/f"b{b}_s{r['seed']}"
        pred=np.load(case/'step1940.npy')
        assert pred.shape==(10000,)
        values,_,_=score(y,pred)
        np.testing.assert_allclose([values[k] for k in METRICS],[float(r[k]) for k in METRICS],atol=1e-10)
    src=ROOT/cfg['source']
    base=read(src/'scores.csv')
    summary=[]
    for name in ['baseline','tac']:
        rows=[r for r in base if r['method']==name and int(r['seed']) in seeds]
        if len(rows)==len(seeds): summary.append(stats(rows,name,0))
    hist={}
    for b in B:
        for rows,kind in [(main,'epoch20'),(matched,'step1940')]:
            summary.append(stats([r for r in rows if int(r['batch'])==b],kind,b))
        hist[b]=[read(out/f'b{b}_s{s}'/'epochs.csv') for s in seeds]
    if other:
        alt=json.loads((other/'settings.json').read_text(encoding='utf8'))
        for field in ['source','seeds','lr','betas','epochs','topk','tau','alpha','drop_last']:
            assert alt[field]==cfg[field]
        assert alt['batches']==[64] and alt['objective']=='CrossOnly'
        verify(other)
        summary.append(stats(read(other/'scores.csv'),'cross_only_epoch20',64))
    table(out/'summary.csv',summary)
    classes='airplane car bird cat deer dog frog horse ship truck'.split()
    ref=np.loadtxt(src/'tac_confusion.csv',delimiter=',',dtype=int)
    full=np.loadtxt(out/'b512_s42'/'confusion.csv',delimiter=',',dtype=int)
    table(out/'class_delta_s42.csv',[dict(category=classes[i],total=int(ref[i].sum()),no_train=int(ref[i,i]),
        trained=int(full[i,i]),change=int(full[i,i]-ref[i,i])) for i in range(10)])
    template()
    curves(out,hist)
    panels(out,main,matched)
    print('PASS: matched-step review and all figures',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    p.add_argument('--other')
    a=p.parse_args()
    primary=ROOT/a.run if a.run else latest()
    link=primary/'ablation_source.txt'
    other=ROOT/a.other if a.other else (ROOT/link.read_text(encoding='utf8').strip() if link.exists() else None)
    run(primary,other)
    if other: link.write_text(str(other.relative_to(ROOT)),encoding='utf8')
