import sys, json, numpy as np, pandas as pd, warnings, os; warnings.filterwarnings('ignore')
sys.path.insert(0,'.')
from sklearn.ensemble import RandomForestClassifier
from features import window_features
from build_dataset import load, resample, ACTS
DEMO_SUBJ = 1637                                    # 데모용: 학습에서 제외한 '처음 보는 사람'
df=pd.read_csv('phone5_w100.csv'); tr=df[df.subject!=DEMO_SUBJ]
X=tr.drop(columns=['subject','label']); y=tr.label.values
m=RandomForestClassifier(n_estimators=40,max_depth=10,min_samples_leaf=5,n_jobs=-1,random_state=42).fit(X,y)
trees=[]
for e in m.estimators_:
    t=e.tree_; leaf=t.children_left==-1; v=t.value[:,0,:]; v=v/v.sum(1,keepdims=True)
    trees.append({'f':t.feature.tolist(),'t':[float(np.float32(x)) for x in t.threshold],'l':t.children_left.tolist(),'r':t.children_right.tolist(),
                  'v':[[round(float(p),4) for p in v[i]] if leaf[i] else 0 for i in range(t.node_count)]})
model={'features':list(X.columns),'classes':m.classes_.tolist(),'trees':trees}
json.dump(model,open('model.json','w'),separators=(',',':'))
# 데모 시퀀스: 1650번의 실제 기록, 행동별로 연속 8초 (1초 간격 슬라이딩 5초 윈도우)
A=load(f'../raw/{DEMO_SUBJ}_accel.txt'); G=load(f'../raw/{DEMO_SUBJ}_gyro.txt'); demo=[]; held=[]
for a in ['A','C','B','E','D']:
    da,dg=A[A.a==a],G[G.a==a]; t0=max(da.t.min(),dg.t.min()); t1=min(da.t.max(),dg.t.max())
    ra,rg=resample(da,t0,t1),resample(dg,t0,t1); st=len(ra)//3
    for k in range(8):
        i=st+k*20; demo.append({'label':ACTS[a],'acc':np.round(ra[i:i+100],3).tolist(),'gyr':np.round(rg[i:i+100],3).tolist()})
    for i in range(0,len(ra)-100,50):                # 1650 전체로 '처음 보는 사람' 정확도 확인
        held.append((ACTS[a],window_features(ra[i:i+100],rg[i:i+100])))
hp=m.predict(pd.DataFrame([f for _,f in held])[X.columns]); print('데모 참가자(학습 제외) 정확도: %.3f'%np.mean(hp==np.array([l for l,_ in held])))
json.dump(demo,open('demo.json','w'),separators=(',',':'))
html=open('template.html').read().replace('/*__HAR_JS__*/',open('har.js').read()).replace('/*__MODEL__*/',json.dumps(model,separators=(',',':'))).replace('/*__DEMO__*/',json.dumps(demo,separators=(',',':')))
os.makedirs('dist',exist_ok=True); open('dist/index.html','w').write(html)
print('dist/index.html %.0f KB'%(os.path.getsize('dist/index.html')/1024))
# 패리티 테스트용: 데모 윈도우의 sklearn 확률 저장
fx=[{'acc':d['acc'],'gyr':d['gyr'],'feat':window_features(np.array(d['acc']),np.array(d['gyr'])),
     'proba':m.predict_proba(pd.DataFrame([window_features(np.array(d['acc']),np.array(d['gyr']))])[X.columns])[0].tolist(),'label':d['label']} for d in demo]
json.dump(fx,open('parity_fixtures.json','w'))
print('demo 윈도우 sklearn 예측:', ''.join('O' if m.classes_[np.argmax(f['proba'])]==f['label'] else 'x' for f in fx))
