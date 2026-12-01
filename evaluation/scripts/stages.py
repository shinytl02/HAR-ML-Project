import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if 'NotoSansCJK' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Noto Sans CJK KR','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.edgecolor':'#9c9c9c'})
D={18:{'LR':[0.604,0.665,0.713],'SVM':[0.625,0.703,0.780],'RF':[0.612,0.713,0.783]},
   15:{'LR':[0.658,0.744,0.796],'SVM':[0.687,0.797,0.853],'RF':[0.668,0.776,0.849]},
   14:{'LR':[0.676,0.769,0.823],'SVM':[0.700,0.817,0.871],'RF':[0.682,0.810,0.903]}}
NM={'LR':'Logistic\nRegression','SVM':'Support Vector\nMachine','RF':'Random\nForest'}
ST=['Baseline (91개, 기본 설정)','Fine-tuned (364개, 교차검증 튜닝)','Final (+ 시간 맥락 + HMM)']
COL=['#c9cfd8','#6f9bd1','#1f3a5f']
TT={18:'18개 행동',15:'15개 행동 (먹기 4개 통합)',14:'14개 행동 (먹기 + 마시기 통합)'}
for mode in (18,15,14):
    fig,ax=plt.subplots(figsize=(8,4.6)); x=np.arange(3); w=0.26
    for j in range(3):
        vals=[D[mode][m][j] for m in ['LR','SVM','RF']]; xs=x+(j-1)*(w+0.02)
        ax.bar(xs,vals,width=w,color=COL[j],label=ST[j],edgecolor='white',lw=1.5)
        for xx,v in zip(xs,vals): ax.text(xx,v+0.006,f'{v:.3f}',ha='center',va='bottom',fontsize=9,color='#222')
    ax.set_xticks(x); ax.set_xticklabels([NM[m] for m in ['LR','SVM','RF']],fontsize=10.5)
    ax.set_ylim(0.5,0.97); ax.set_ylabel('Test Macro F1'); ax.yaxis.grid(True,color='#e6e6e6'); ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=9.5,loc='upper left',ncol=1)
    ax.set_title(TT[mode],fontsize=13,color='#222',loc='left',fontweight='bold')
    plt.tight_layout(); plt.savefig(f'evaluation/figures/fig_stages{mode}.png',dpi=200); plt.close()
