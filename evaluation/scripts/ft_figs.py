import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if 'NotoSansCJK' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Noto Sans CJK KR','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.edgecolor':'#9c9c9c'})
D={'LR':{'b':[0.604,0.658,0.676],'f':[0.665,0.744,0.769]},
   'SVM':{'b':[0.625,0.687,0.700],'f':[0.703,0.797,0.817]},
   'RF':{'b':[0.612,0.668,0.682],'f':[0.713,0.776,0.810]}}
NM={'LR':'Logistic Regression','SVM':'Support Vector Machine','RF':'Random Forest'}
for m in D:
    fig,ax=plt.subplots(figsize=(6.4,4.4)); x=np.arange(3); w=0.36
    for j,(key,lab,col) in enumerate([('b','Baseline (91개, 기본 설정)','#c9cfd8'),('f','Fine-tuned (364개, 교차검증 튜닝)','#1f3a5f')]):
        xs=x+(j-0.5)*(w+0.03); vals=D[m][key]
        ax.bar(xs,vals,width=w,color=col,label=lab,edgecolor='white',lw=1.5)
        for xx,v in zip(xs,vals): ax.text(xx,v+0.006,f'{v:.3f}',ha='center',va='bottom',fontsize=10,color='#222')
    ax.set_xticks(x); ax.set_xticklabels([f'{n}\n(+{D[m]["f"][i]-D[m]["b"][i]:.3f})' for i,n in enumerate(['18개 행동','15개 행동','14개 행동'])])
    ax.set_ylim(0.5,0.9); ax.set_ylabel('Test Macro F1'); ax.yaxis.grid(True,color='#e6e6e6'); ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=9.5,loc='upper left')
    ax.set_title(NM[m],fontsize=13,color='#222',loc='left',fontweight='bold')
    plt.tight_layout(); plt.savefig(f'evaluation/figures/fig_ft_{m}.png',dpi=200); plt.close()
