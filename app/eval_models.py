import pandas as pd, numpy as np, warnings, time; warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import sys
df=pd.read_csv(sys.argv[1]); X=df.drop(columns=['subject','label']); y=df.label.values; g=df.subject.values
models={'LR':lambda: make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000)),
        'RF(60 trees, depth 12)':lambda: RandomForestClassifier(n_estimators=60,max_depth=12,n_jobs=-1,random_state=42),
        'RF(300 trees, full)':lambda: RandomForestClassifier(n_estimators=300,n_jobs=-1,random_state=42)}
gkf=GroupKFold(n_splits=10)
for n,mk in models.items():
    P=np.empty(len(y),dtype=object)
    for tr,te in gkf.split(X,y,g):
        P[te]=mk().fit(X.iloc[tr],y[tr]).predict(X.iloc[te])
    print(f'{n:24s} Acc %.3f  F1 %.3f'%(accuracy_score(y,P),f1_score(y,P,average='macro')))
labs=['Walking','Jogging','Stairs','Sitting','Standing']
print(pd.DataFrame(confusion_matrix(y,P,labels=labs,normalize='true'),index=labs,columns=labs).round(2))
