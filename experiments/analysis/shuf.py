exec(open('experiments/analysis/run15.py').read().split("W=[1,3,5,9]")[0])   # MODE given
def shuffle_blocks(Xk,yk,sk,seed):
    rng=np.random.default_rng(seed); idx=[]
    for subj in pd.unique(sk):
        ii=np.where(sk==subj)[0]; ys=yk[ii]
        starts=[0]+[i for i in range(1,len(ii)) if ys[i]!=ys[i-1]]+[len(ii)]
        blocks=[ii[starts[b]:starts[b+1]] for b in range(len(starts)-1)]
        for b in rng.permutation(len(blocks)): idx.extend(blocks[b])
    return np.array(idx)
W_RUN=[int(v) for v in sys.argv[2].split(',')]; ROWS=[]
yraw_tv=y_tv; yraw_te=y['test']
def mk(n=300): return make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=n,max_features='log2',n_jobs=2,random_state=42))
for order in ['original','shuffled']:
    if order=='original':
        itv=np.arange(len(Ytv)); ite=np.arange(len(Yte))
    else:
        itv=shuffle_blocks(X_tv,yraw_tv,s_tv,1); ite=shuffle_blocks(X['test'].reset_index(drop=True),yraw_te,s['test'],2)
    for w in W_RUN:
        Xtr=add_context(X_tv.iloc[itv].reset_index(drop=True),s_tv[itv],w)
        Xte=add_context(X['test'].reset_index(drop=True).iloc[ite].reset_index(drop=True),s['test'][ite],w)
        m=mk().fit(Xtr,Ytv[itv]); p=m.predict(Xte)
        f=round(f1_score(Yte[ite],p,average='macro'),4); ROWS.append((MODE,order,w,f)); print(MODE,order,'w',w,'test F1',f,flush=True)

pd.DataFrame(ROWS,columns=['classes','activity_order','context_windows','test_macro_f1']).to_csv(f'evaluation/results/order_check_{MODE}class.csv',index=False)
