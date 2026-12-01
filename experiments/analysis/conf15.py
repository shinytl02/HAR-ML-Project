exec(open('experiments/analysis/run15.py').read().split("W=[1,3,5,9]")[0])
w=9
Xtr=add_context(X_tv,s_tv,w); Xte=add_context(X['test'],s['test'],w)
m=make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=500,max_features='log2',n_jobs=2,random_state=42)).fit(Xtr,Ytv)
p=m.predict(Xte)
print('train counts:', pd.Series(Ytv).value_counts()[['Eating','Drinking']].to_dict())
print('test true Drinking ->', pd.Series(p[Yte=='Drinking']).value_counts().to_dict())
print('pred Drinking <- true', pd.Series(Yte[p=='Drinking']).value_counts().to_dict())
pr=m.predict_proba(Xte); cls=list(m.classes_)
d=Yte=='Drinking'
print('mean prob on true drinking: Drinking',pr[d,cls.index('Drinking')].mean().round(3),'Eating',pr[d,cls.index('Eating')].mean().round(3))
# per subject drinking recall
st=s['test']
print({int(k):round(float((p[(Yte=='Drinking')&(st==k)]=='Drinking').mean()),2) for k in np.unique(st[d])})
