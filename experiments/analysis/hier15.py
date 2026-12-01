exec(open('experiments/analysis/run15.py').read().split("W=[1,3,5,9]")[0])   # MODE=15 labels: Ytv/Yte 15-class
w=9
Xtr=add_context(X_tv,s_tv,w); Xte=add_context(X['test'],s['test'],w)
G={'Eating','Drinking'}
Y14tv=np.where(np.isin(Ytv,list(G)),'ED',Ytv); Y14te=np.where(np.isin(Yte,list(G)),'ED',Yte)
def rf(n=300,cw=None,j=2): return make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=n,max_features='log2',class_weight=cw,n_jobs=j,random_state=42,min_samples_leaf=1))
# --- stage-2 CV on group windows only (choose class_weight & threshold) ---
gi=np.where(np.isin(Ytv,list(G)))[0]
Xg=Xtr.iloc[gi]; yg=(Ytv[gi]=='Drinking').astype(int); sg=s_tv[gi]
oof={}
for cw in [None,'balanced']:
    pr=np.zeros(len(gi))
    for tr,va in GroupKFold(5).split(Xg,yg,sg):
        m=rf(300,cw).fit(Xg.iloc[tr],yg[tr]); pr[va]=m.predict_proba(Xg.iloc[va])[:,1]
    oof[cw]=pr
    for th in [0.2,0.3,0.4,0.5]:
        pd_=(pr>=th).astype(int)
        print('cw',cw,'th',th,'CV drinkF1',round(f1_score(yg,pd_),3),'binary macroF1',round(f1_score(yg,pd_,average='macro'),3))
best=max([(cw,th) for cw in oof for th in [0.2,0.3,0.4,0.5]],key=lambda t:f1_score(yg,(oof[t[0]]>=t[1]).astype(int),average='macro'))
print('CV best',best)
# --- final ---
m1=rf(500).fit(Xtr,Y14tv); p1=m1.predict(Xte)
m2=rf(500,best[0]).fit(Xg,yg)
p=p1.copy(); idx=np.where(p1=='ED')[0]
pp=m2.predict_proba(Xte.iloc[idx])[:,1]
p[idx]=np.where(pp>=best[1],'Drinking','Eating')
print('14-class stage1 test F1',round(f1_score(Y14te,p1,average='macro'),4))
print('HIER 15-class test F1',round(f1_score(Yte,p,average='macro'),4),'acc',round(accuracy_score(Yte,p),4))
rep=classification_report(Yte,p,output_dict=True)
print('Drinking',{k:round(v,3) for k,v in rep['Drinking'].items()},'Eating',{k:round(v,3) for k,v in rep['Eating'].items()})
# oracle: stage2 only on true group windows
ti=np.where(np.isin(Yte,list(G)))[0]
po=(m2.predict_proba(Xte.iloc[ti])[:,1]>=best[1]).astype(int); yt=(Yte[ti]=='Drinking').astype(int)
print('stage2 on true group test: drinkF1',round(f1_score(yt,po),3),'recall',round(po[yt==1].mean(),3))
st=s['test'][ti]
print({int(k):round(float(po[(yt==1)&(st==k)].mean()),2) for k in np.unique(st[yt==1])})
