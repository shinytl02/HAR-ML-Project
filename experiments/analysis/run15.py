import numpy as np, pandas as pd, time, sys
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report
from joblib import Parallel, delayed
DATA='data/WISDM_Processed_AllSensors'
X={k:pd.read_csv(f'{DATA}/X_{k}.csv') for k in ('train','val','test')}
y={k:pd.read_csv(f'{DATA}/y_{k}.csv').iloc[:,0].values for k in ('train','val','test')}
s={k:pd.read_csv(f'{DATA}/subject_{k}.csv').iloc[:,0].values for k in ('train','val','test')}
X_tv=pd.concat([X['train'],X['val']],ignore_index=True); y_tv=np.concatenate([y['train'],y['val']]); s_tv=np.concatenate([s['train'],s['val']])
def add_context(Xk,sk,w):
    Xk=Xk.reset_index(drop=True)
    if w==1: return Xk
    parts=[]
    for subj in pd.unique(sk):
        d=Xk[sk==subj]; r=d.rolling(w,center=True,min_periods=1)
        parts.append(pd.concat([d,r.mean().add_prefix(f'm{w}_'),r.std().fillna(0).add_prefix(f's{w}_')],axis=1))
    return pd.concat(parts).loc[Xk.index]
MODE=sys.argv[1]
EAT4={'Eating Soup','Eating Chips','Eating Pasta','Eating Sandwich'}
EAT5=EAT4|{'Drinking'}
grp = EAT4 if MODE=='15' else (EAT5 if MODE=='14' else set())
merge=np.vectorize(lambda c:'Eating' if c in grp else c)
Ytv=merge(y_tv); Yte=merge(y['test'])
print('classes',len(np.unique(Ytv)))
W=[1,3,5,9]
XC={w:(add_context(X_tv,s_tv,w),add_context(X['test'],s['test'],w)) for w in W}
folds=list(GroupKFold(5).split(X_tv,Ytv,s_tv))
def mk(n=300,j=1): return make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=n,max_features='log2',n_jobs=j,random_state=42))
def cv_one(w,f):
    tr,va=folds[f]; Xw=XC[w][0]
    m=mk().fit(Xw.iloc[tr],Ytv[tr]); return w,f,f1_score(Ytv[va],m.predict(Xw.iloc[va]),average='macro')
t=time.time()
res=Parallel(n_jobs=2)(delayed(cv_one)(w,f) for w in W for f in range(5))
cv=pd.DataFrame(res,columns=['w','f','f1']).groupby('w').f1.agg(['mean','std']).round(4); print(cv); print('cv time',round(time.time()-t))
for tag,w in [('no ctx',1),('cv best',int(cv['mean'].idxmax()))]:
    m=mk(500,2).fit(XC[w][0],Ytv); p=m.predict(XC[w][1])
    print(tag,'w',w,'test f1',round(f1_score(Yte,p,average='macro'),4),'acc',round(accuracy_score(Yte,p),4))
    if tag=='cv best':
        rep=pd.DataFrame(classification_report(Yte,p,output_dict=True)).T
        print(rep.iloc[:-3].sort_values('f1-score')[['precision','recall','f1-score']].round(3).head(6))
