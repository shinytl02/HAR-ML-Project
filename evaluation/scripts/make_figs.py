import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.metrics import f1_score, confusion_matrix
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f or 'NotoSansCJK-Bold' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Noto Sans CJK KR','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'axes.edgecolor':'#9c9c9c','axes.labelcolor':'#333333','xtick.color':'#555555','ytick.color':'#555555'})
C={'Logistic Regression':'#257de0','Support Vector Machine':'#f47230','Random Forest':'#00b894'}
TXT='#222222'; SUB='#666666'; GRID='#e6e6e6'
M=list(C)
def bars(ax,groups,vals,ylim,fmt='{:.3f}'):
    n=len(M); wd=0.26; x=np.arange(len(groups))
    for i,m in enumerate(M):
        xs=x+(i-1)*(wd+0.02)
        ax.bar(xs,vals[m],width=wd,color=C[m],label=m,edgecolor='white',linewidth=1.5)
        for xx,v in zip(xs,vals[m]): ax.text(xx,v+0.006,fmt.format(v),ha='center',va='bottom',fontsize=8.5,color=TXT)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(*ylim); ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True)
    ax.set_ylabel('Test Macro F1')
# 1. 18개 행동 단계별
fig,ax=plt.subplots(figsize=(9,4.6))
bars(ax,['① 기본\n(워치 가속도 91개)','② 센서 4종 364개\n+ 교차검증','③ + 시간 맥락','④ + HMM 스무딩\n(최종)'],
     {'Logistic Regression':[0.604,0.665,0.691,0.713],'Support Vector Machine':[0.625,0.703,0.739,0.780],'Random Forest':[0.612,0.713,0.733,0.783]},(0.5,0.84))
ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=9.5); ax.set_title('18개 행동: 단계별 성능 (참가자 분할, 순서 섞기 3회 평균)',fontsize=12,color=TXT,loc='left')
plt.tight_layout(); plt.savefig('evaluation/figures/fig_progress18.png',dpi=200); plt.close()
# 2. 행동 수별 최종
fig,ax=plt.subplots(figsize=(9,4.6))
bars(ax,['18개 행동\n(원래 과제)','15개 행동\n(먹기 4개 통합)','14개 행동\n(먹기 + 마시기 통합)'],
     {'Logistic Regression':[0.713,0.796,0.823],'Support Vector Machine':[0.780,0.853,0.871],'Random Forest':[0.783,0.849,0.903]},(0.6,0.96))
ax.axhline(0.90,color='#999999',lw=1,ls='--'); ax.text(2.45,0.903,'0.90',color=SUB,fontsize=9,va='bottom')
ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=9.5); ax.set_title('행동 수별 최종 성능 (시간 맥락 + HMM 스무딩)',fontsize=12,color=TXT,loc='left')
plt.tight_layout(); plt.savefig('evaluation/figures/fig_classes.png',dpi=200); plt.close()
# 3. 실험 2 보완: 특징 선택 효과 Δ
fig,ax=plt.subplots(figsize=(7.6,4.4)); pct=[25,50,100]
D={'Logistic Regression':[0.061,0.040,0.016],'Support Vector Machine':[0.012,0.003,0.028],'Random Forest':[-0.023,-0.023,-0.034]}
mk={'Logistic Regression':'o','Support Vector Machine':'s','Random Forest':'^'}
ax.axhline(0,color='#888888',lw=1)
for m in M:
    ax.plot(pct,D[m],marker=mk[m],ms=8,lw=2,color=C[m],label=m)
    for x,v in zip(pct,D[m]): ax.text(x,v+(0.004 if v>=0 else -0.004),f'{v:+.3f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=8.5,color=TXT)
ax.set_xticks(pct); ax.set_xticklabels(['25%\n(10명)','50%\n(21명)','100%\n(42명)']); ax.set_xlim(15,110); ax.set_ylim(-0.05,0.08)
ax.set_xlabel('학습 데이터 양 (참가자 단위)'); ax.set_ylabel('특징 선택 효과 Δ F1\n(선택 − 전체 364개)')
ax.text(16,0.002,'특징 선택이 유리',color=SUB,fontsize=9,va='bottom'); ax.text(16,-0.002,'특징 선택이 불리',color=SUB,fontsize=9,va='top')
ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=9.5,loc='upper right')
ax.set_title('실험 2: 학습 데이터 양에 따른 특징 선택 효과 (18개 행동)',fontsize=12,color=TXT,loc='left')
plt.tight_layout(); plt.savefig('evaluation/figures/fig_exp2_delta.png',dpi=200); plt.close()
# 4. 순서 검증
fig,ax=plt.subplots(figsize=(7.6,4.4)); ws=['맥락 없음','9개 (90초)','31개 (310초)']
orig=[0.808,0.871,0.910]; shuf=[0.813,0.861,0.848]
ax.plot(ws,orig,marker='o',ms=8,lw=2,ls='--',color='#9c9c9c',label='원래 순서 (모든 참가자 동일)')
ax.plot(ws,shuf,marker='s',ms=8,lw=2,color='#1b64be',label='행동 순서 무작위로 섞음')
for i,(a,b) in enumerate(zip(orig,shuf)):
    up,dn=(a,b) if a>=b else (b,a)
    ax.text(i,up+0.006,f'{up:.3f}',ha='center',fontsize=9,color=SUB if up==a else TXT)
    ax.text(i,dn-0.006,f'{dn:.3f}',ha='center',va='top',fontsize=9,color=SUB if dn==a else TXT)
ax.annotate('순서를 외워서\n부풀려진 점수',xy=(2,0.905),xytext=(1.25,0.93),fontsize=9,color=SUB,arrowprops=dict(arrowstyle='->',color='#9c9c9c'))
ax.set_ylim(0.78,0.95); ax.set_xlabel('시간 맥락 범위'); ax.set_ylabel('Test Macro F1'); ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=9.5,loc='upper left'); ax.set_title('행동 순서 검증 (Random Forest, 14개 행동)',fontsize=12,color=TXT,loc='left')
plt.tight_layout(); plt.savefig('evaluation/figures/fig_order_check.png',dpi=200); plt.close()
# 5,6. 혼동 행렬 + 행동별 F1
KO={'Walking':'걷기','Jogging':'조깅','Stairs':'계단','Sitting':'앉기','Standing':'서기','Typing':'타이핑','Brushing Teeth':'양치','Eating Soup':'수프 먹기','Eating Chips':'칩 먹기','Eating Pasta':'파스타 먹기','Drinking':'마시기','Eating Sandwich':'샌드위치 먹기','Kicking':'공 차기','Playing Catch':'공 주고받기','Dribbling':'드리블','Writing':'글쓰기','Clapping':'박수','Folding Clothes':'옷 개기','Eating/Drinking':'먹기/마시기'}
base=['Walking','Jogging','Stairs','Sitting','Standing','Kicking','Dribbling','Playing Catch','Clapping','Folding Clothes','Typing','Writing','Brushing Teeth']
EAT=['Drinking','Eating Soup','Eating Chips','Eating Pasta','Eating Sandwich']
for mode,order in [(18,base+EAT),(14,base+['Eating/Drinking'])]:
    R=pickle.load(open(f'evaluation/results/preds_{mode}.pkl','rb'))
    yall=np.concatenate([r['y'] for r in R]); pall=np.concatenate([r['hmm'] for r in R])
    cm=confusion_matrix(yall,pall,labels=order,normalize='true'); n=len(order)
    fig,ax=plt.subplots(figsize=(8.6,7.4) if mode==18 else (7.6,6.6))
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
    lab=[KO[o] for o in order]
    ax.set_xticks(range(n)); ax.set_xticklabels(lab,rotation=60,ha='right',fontsize=9); ax.set_yticks(range(n)); ax.set_yticklabels(lab,fontsize=9)
    for i in range(n):
        for j in range(n):
            if cm[i,j]>=0.05: ax.text(j,i,f'{cm[i,j]:.2f}'.lstrip('0'),ha='center',va='center',fontsize=7.5,color='white' if cm[i,j]>0.55 else TXT)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel('예측'); ax.set_ylabel('실제')
    f1s=[f1_score(r['y'],r['hmm'],average='macro') for r in R]
    ax.set_title(f'Random Forest 혼동 행렬 ({mode}개 행동, 최종) · F1 {np.mean(f1s):.3f}',fontsize=12,color=TXT,loc='left')
    plt.tight_layout(); plt.savefig(f'evaluation/figures/fig_cm{mode}.png',dpi=200); plt.close()
    # per-class F1 (3회 평균), before/after HMM
    rows=[]
    for c in order:
        rows.append(dict(c=c,raw=np.mean([f1_score(r['y']==c,r['raw']==c) for r in R]),hmm=np.mean([f1_score(r['y']==c,r['hmm']==c) for r in R])))
    df=pd.DataFrame(rows).sort_values('hmm'); df.to_csv(f'evaluation/results/perclass_{mode}.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,0.36*n+1.4)); yy=np.arange(n)
    ax.barh(yy,df.hmm,height=0.62,color=['#f47230' if c in EAT+['Eating/Drinking'] else '#1b64be' for c in df.c],edgecolor='white')
    ax.scatter(df.raw,yy,marker='|',s=140,color='#333333',zorder=3,label='HMM 적용 전')
    for y_,v,r_ in zip(yy,df.hmm,df.raw): ax.text(max(v,r_)+0.012,y_,f'{v:.2f}',va='center',fontsize=8.5,color=TXT)
    ax.set_yticks(yy); ax.set_yticklabels([KO[c] for c in df.c],fontsize=9.5); ax.set_xlim(0,1.08); ax.set_xlabel('F1 (순서 섞기 3회 평균)')
    ax.xaxis.grid(True,color=GRID); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#1b64be',label='일반 행동'),Patch(color='#f47230',label='먹기·마시기 계열'),
                       plt.Line2D([],[],marker='|',ls='',color='#333333',ms=12,label='HMM 적용 전')],frameon=False,fontsize=9,loc='lower right')
    ax.set_title(f'행동별 F1 ({mode}개 행동, Random Forest 최종)',fontsize=12,color=TXT,loc='left')
    plt.tight_layout(); plt.savefig(f'evaluation/figures/fig_perclass{mode}.png',dpi=200); plt.close()
    print(mode,'meanF1',round(np.mean(f1s),4)); print(df.round(3).to_string(index=False))
