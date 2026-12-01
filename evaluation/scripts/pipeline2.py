import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch
for f in fm.findSystemFonts():
    if 'NotoSansCJK' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Noto Sans CJK KR','axes.unicode_minus':False})
K='#222222'; G='#7a7a7a'; ACC='#1f3a5f'
fig=plt.figure(figsize=(16,6)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,160); ax.set_ylim(1,61); ax.axis('off')
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,color=K,lw=1.3,shrinkA=0,shrinkB=0))
def box(x,yc,w,h,title,sub=None,fill=False):
    ax.add_patch(Rectangle((x,yc-h/2),w,h,fc=ACC if fill else 'white',ec=ACC if fill else K,lw=1.3))
    c='white' if fill else K
    if sub:
        ax.text(x+w/2,yc+1.7,title,ha='center',va='center',fontsize=13,color=c,fontweight='bold' if fill else 'normal')
        ax.text(x+w/2,yc-2.4,sub,ha='center',va='center',fontsize=10.5,color='#dfe6ef' if fill else G)
    else:
        ax.text(x+w/2,yc,title,ha='center',va='center',fontsize=12,color=c)
W=13; WM=21; gap=3.4; yc=42; h=11
cols=[('WISDM','센서 4종, 50명'),('특징 결합','364개'),('참가자 분할','42명 / 8명'),('시간 맥락','앞뒤 윈도우'),
      ('표준화','결측값 대체'),('특징 선택','SelectKBest'),None,('HMM 스무딩','시간 순서 정리'),('평가','Macro F1')]
x=3.6; xs=[]
for i,c in enumerate(cols):
    w=WM if c is None else W; xs.append((x,w)); x+=w+gap
for i,c in enumerate(cols):
    x0,w=xs[i]
    if c is None:   # 모델 3개를 나란히 (각각 독립 학습)
        names=['Logistic Regression','Support Vector Machine','Random Forest']; ys=[yc+11,yc,yc-11]
        for nm,yy in zip(names,ys): box(x0,yy,w,8,nm)
        px,pw=xs[i-1]; nx,nw=xs[i+1]
        for yy in ys:
            arrow(px+pw,yc,x0,yy) if yy!=yc else arrow(px+pw,yc,x0,yc)
            arrow(x0+w,yy,nx,yc) if yy!=yc else arrow(x0+w,yc,nx,yc)
    else:
        box(x0,yc,w,h,c[0],c[1],fill=(c[0]=='특징 선택'))
        if i+1<len(cols) and cols[i+1] is not None and cols[i] is not None:
            nx,_=xs[i+1]; arrow(x0+w,yc,nx,yc)
# 그룹 괄호
def bracket(a,b,label):
    x1=xs[a][0]; x2=xs[b][0]+xs[b][1]; y=19
    ax.plot([x1,x1,x2,x2],[y+1.6,y,y,y+1.6],color=G,lw=1)
    ax.text((x1+x2)/2,y-3,label,ha='center',va='center',fontsize=12,color=K)
bracket(0,2,'데이터 준비'); bracket(3,6,'학습'); bracket(7,8,'후처리 · 평가')
ax.text(80,6,'설정 선택: Train+Val 42명, 참가자 단위 5-fold 교차검증          최종 평가: Test 8명, 1회',ha='center',va='center',fontsize=11,color=G)
plt.savefig('evaluation/figures/fig_pipeline_v2.png',dpi=160,facecolor='white'); plt.close()
