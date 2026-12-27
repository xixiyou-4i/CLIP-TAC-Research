"""Visual checks for the saved run."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

names=['airplane','car','bird','cat','deer','dog','frog','horse','ship','truck']
def report(run,images,y,p,info):
    zh=any(f.name=='Microsoft YaHei' for f in font_manager.fontManager.ttflist)
    if zh:
        plt.rcParams['font.family']='Microsoft YaHei'
    labels=list('飞机 汽车 鸟 猫 鹿 狗 青蛙 马 船 卡车'.split()) if zh else names
    navy='#152e44'
    cm=np.zeros((10,10),dtype=int)
    np.add.at(cm,(y,p),1)
    np.savetxt(run/'confusion.csv',cm,fmt='%d',delimiter=',',header=','.join(names),comments='')
    fig=plt.figure(figsize=(10,8.3),facecolor='white')
    fig.text(.07,.927,'CIFAR-10    /    CLIP ViT-B/32   +   K-means',color=navy,fontsize=20,weight='bold')
    fig.text(.07,.875,f"Test subset    n = {len(y):,}      |      Seed {info['seed']}      |      {info['device'].upper()}      |      {info['started'][:10]}",color='#53677a',fontsize=11)
    ax=fig.add_axes([.105,.117,.56,.66])
    colors=LinearSegmentedColormap.from_list('a',['#eef5f7','#88d1c9','#117c80','#123853'])
    ax.imshow(cm,cmap=colors,vmin=0,vmax=cm.max())
    ax.set(xticks=range(10),yticks=range(10),xticklabels=labels,yticklabels=labels,
           ylabel='真实类别' if zh else 'Ground truth',xlabel='对齐后的聚类类别' if zh else 'Aligned cluster')
    if not zh: ax.tick_params(axis='x',labelrotation=45,labelsize=9)
    ax.tick_params(length=0,pad=7,colors=navy)
    for s in ax.spines.values(): s.set_visible(False)
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v) if v else '·',ha='center',va='center',size=10,
                color='white' if v>cm.max()*.5 else navy if v else '#91a8b6')
    for i,k in enumerate(['ACC','NMI','ARI']):
        fig.text(.72,.731-.166*i,k,color='#53677a',fontsize=12)
        fig.text(.72,.675-.166*i,f'{info[k]:.2%}',size=24,color=navy,weight='bold')
    fig.text(.72,.212,f"{info['correct']:,} / {len(y):,}",size=16,color='#117c80',weight='bold')
    fig.text(.72,.172,'匹配正确的样本数' if zh else 'Correct after matching',color=navy,size=10)
    fig.savefig(run/'baseline.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(11,5),layout='constrained')
    for i,ax in enumerate(axes.flat):
        idx=np.where(y==i)[0]
        if idx.size: ax.imshow(images[idx[0]],interpolation='nearest')
        ax.set_title(f'{labels[i]}  (n={len(idx)})',color=navy)
        ax.axis('off')
    fig.suptitle(f'CIFAR-10   /   n = {len(y):,}',size=16,color=navy)
    fig.savefig(run/'samples.png',dpi=150)
    plt.close(fig)
