import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from joblib import Parallel, delayed
D='data/WISDM_Processed_AllSensors'
X={k:pd.read_csv(f'{D}/X_{k}.csv') for k in ('train','val','test')}
y={k:pd.read_csv(f'{D}/y_{k}.csv').iloc[:,0].values for k in ('train','val','test')}
Xtv=pd.concat([X['train'],X['val']],ignore_index=True); ytv=np.concatenate([y['train'],y['val']])
EAT4={'Eating Soup','Eating Chips','Eating Pasta','Eating Sandwich'}; EAT5=EAT4|{'Drinking'}
def lab(v,mode):
    if mode==18: return v
    g=EAT4 if mode==15 else EAT5
    return np.array(['Eating' if c in g else c for c in v])
imp=lambda: SimpleImputer(strategy='median')
M={'LR':lambda: make_pipeline(imp(),StandardScaler(),SelectKBest(f_classif,k=250),LogisticRegression(C=1,max_iter=3000)),
   'SVM':lambda: make_pipeline(imp(),StandardScaler(),SelectKBest(f_classif,k=250),SVC(C=30,gamma=0.001,random_state=42)),
   'RF':lambda: make_pipeline(imp(),RandomForestClassifier(n_estimators=500,max_features='log2',min_samples_leaf=1,random_state=42,n_jobs=1))}
def run(mode,name):
    m=M[name]().fit(Xtv,lab(ytv,mode)); p=m.predict(X['test'])
    return mode,name,round(f1_score(lab(y['test'],mode),p,average='macro'),4),round(accuracy_score(lab(y['test'],mode),p),4)
R=Parallel(n_jobs=2)(delayed(run)(md,n) for md in (18,15,14) for n in ['SVM','RF','LR'])
for r in R: print('FINETUNED',r,flush=True)
pd.DataFrame(R,columns=['classes','model','test_macro_f1','test_acc']).to_csv('evaluation/results/finetuned_364feat.csv',index=False)
