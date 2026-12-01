import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier
df=pd.read_csv('phone5_w100.csv'); X=df.drop(columns=['subject','label']); y=df.label.values
m=RandomForestClassifier(n_estimators=40,max_depth=10,min_samples_leaf=5,n_jobs=-1,random_state=42).fit(X,y)
trees=[]
for e in m.estimators_:
    t=e.tree_; leaf=t.children_left==-1
    vals=t.value[:,0,:]; vals=vals/vals.sum(1,keepdims=True)
    trees.append({'f':t.feature.tolist(),'t':[float(np.float32(v)) for v in t.threshold],
                  'l':t.children_left.tolist(),'r':t.children_right.tolist(),
                  'v':[[round(float(p),4) for p in vals[i]] if leaf[i] else 0 for i in range(t.node_count)]})
model={'features':list(X.columns),'classes':m.classes_.tolist(),'trees':trees,'fs':20,'window':100}
json.dump(model,open('model.json','w'),separators=(',',':'))
import os; print('classes',m.classes_,'| model.json %.0f KB'%(os.path.getsize('model.json')/1024))
# parity fixtures: a few raw windows + python features + python proba
import sys; sys.path.insert(0,'.')
from features import window_features
from build_dataset import load, resample   # noqa
