import numpy as np, pandas as pd, warnings, time; warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from joblib import Parallel, delayed
D='data/WISDM_Processed'
Xtr=pd.read_csv(f'{D}/X_train.csv'); ytr=pd.read_csv(f'{D}/y_train.csv').iloc[:,0].values
Xte=pd.read_csv(f'{D}/X_test.csv'); yte=pd.read_csv(f'{D}/y_test.csv').iloc[:,0].values
EAT4={'Eating Soup','Eating Chips','Eating Pasta','Eating Sandwich'}; EAT5=EAT4|{'Drinking'}
def lab(y,mode):
    if mode==18: return y
    g=EAT4 if mode==15 else EAT5
    return np.array(['Eating' if c in g else c for c in y])
M={'LR':lambda: make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000)),
   'SVM':lambda: make_pipeline(StandardScaler(),SVC(C=1,gamma='scale',random_state=42)),
   'RF':lambda: RandomForestClassifier(n_estimators=100,max_features='sqrt',random_state=42,n_jobs=1)}
def run(mode,name):
    m=M[name]().fit(Xtr,lab(ytr,mode)); p=m.predict(Xte)
    return mode,name,round(f1_score(lab(yte,mode),p,average='macro'),4),round(accuracy_score(lab(yte,mode),p),4)
R=Parallel(n_jobs=2)(delayed(run)(md,n) for md in (18,15,14) for n in M)
for r in R: print('BASELINE',r)
pd.DataFrame(R,columns=['classes','model','test_macro_f1','test_acc']).to_csv('evaluation/results/baseline_91feat.csv',index=False)
