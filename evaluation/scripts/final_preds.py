import sys, pickle
src=open('experiments/temporal_context_hmm/colab_hmm_order_shuffle.py').read().replace("/content/WISDM_Processed_AllSensors","data/WISDM_Processed_AllSensors")
exec(src.split("# ===== 셀 3")[0])
exec(src.split("# ===== 셀 3: 실험 함수 =====")[1].split("def run(")[0])   # prepare()
mode=int(sys.argv[1]); w,ps={18:(5,0.7),14:(9,0.9)}[mode]   # Colab 교차검증으로 선택된 값
out=[]
for seed in (1,2,3):
    Xtv,Ytv,stv,Xte,Yte,ste=prepare(mode,seed)
    m=make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=500,max_features='log2',n_jobs=2,random_state=42)).fit(add_context(Xtv,stv,w),Ytv)
    P=m.predict_proba(add_context(Xte,ste,w)); cls=m.classes_
    praw=cls[P.argmax(1)]; phmm=cls[smooth(P,ste,ps)]
    print(mode,seed,'ctx',round(f1_score(Yte,praw,average='macro'),4),'hmm',round(f1_score(Yte,phmm,average='macro'),4),flush=True)
    out.append(dict(seed=seed,y=Yte,raw=praw,hmm=phmm,subj=ste))
pickle.dump(out,open(f'evaluation/results/preds_{mode}.pkl','wb'))
