# 3번 슬라이드: 무작위 분할(같은 사람이 학습·평가에 섞임) vs 참가자 단위 분할, Random Forest, 364개 특징, 18개 행동
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
D='data/WISDM_Processed_AllSensors'
X={k:pd.read_csv(f'{D}/X_{k}.csv') for k in ('train','val','test')}
y={k:pd.read_csv(f'{D}/y_{k}.csv').iloc[:,0].values for k in ('train','val','test')}
rf=lambda: make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=500,max_features='log2',random_state=42,n_jobs=2))
rows=[]
# (a) 참가자 단위 분할: Train+Val 42명 학습 → Test 8명
Xtv=pd.concat([X['train'],X['val']],ignore_index=True); ytv=np.concatenate([y['train'],y['val']])
p=rf().fit(Xtv,ytv).predict(X['test']); rows.append(('참가자 단위 분할 (42명 → 처음 보는 8명)',len(ytv),len(p),f1_score(y['test'],p,average='macro'),accuracy_score(y['test'],p)))
# (b) 무작위 분할: 전체 50명 윈도우를 섞어 80/20 (같은 사람이 양쪽에 존재)
Xall=pd.concat([X[k] for k in X],ignore_index=True); yall=np.concatenate([y[k] for k in y])
Xa,Xb,ya,yb=train_test_split(Xall,yall,test_size=0.2,stratify=yall,random_state=42)
p=rf().fit(Xa,ya).predict(Xb); rows.append(('무작위 분할 80/20 (같은 사람이 학습·평가에 섞임)',len(ya),len(yb),f1_score(yb,p,average='macro'),accuracy_score(yb,p)))
df=pd.DataFrame(rows,columns=['split','n_train','n_test','test_macro_f1','test_acc']).round(4)
print(df.to_string(index=False)); df.to_csv('evaluation/results/random_vs_subject_split.csv',index=False)
