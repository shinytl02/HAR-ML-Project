import pandas as pd, numpy as np, sys, json
sys.path.insert(0,'preprocessing/sensor_fusion'); from parse import load
D='data/WISDM_Processed'
X={k:pd.read_csv(f'{D}/X_{k}.csv') for k in ('train','val','test')}
S={k:pd.read_csv(f'{D}/s_{k}.csv').iloc[:,0].values for k in ('train','val','test')}
Y={k:pd.read_csv(f'{D}/y_{k}.csv').iloc[:,0].values for k in ('train','val','test')}
feat=list(X['train'].columns)
acc_all,gyr_all=[],[]
for s in sorted(set(np.concatenate(list(S.values())))):
    a=load(f'arff/{s}_accel.arff'); g=load(f'arff/{s}_gyro.arff')
    a['_i']=a.groupby('ACTIVITY').cumcount(); g['_i']=g.groupby('ACTIVITY').cumcount()
    na=a.ACTIVITY.map(a.ACTIVITY.value_counts()); ng=a.ACTIVITY.map(g.ACTIVITY.value_counts()).fillna(0).astype(int)
    a['_gi']=(a._i*ng//na).astype(int)
    gm=g.set_index(['ACTIVITY','_i'])[feat].add_prefix('G_')
    m=a.join(gm,on=['ACTIVITY','_gi'])
    m['subject']=int(s); acc_all.append(m)
M=pd.concat(acc_all,ignore_index=True)
print('merged',M.shape,'gyro NaN rows',M.filter(like='G_').isna().any(axis=1).sum())
out={}
for k in ('train','val','test'):
    sub=M[M.subject.isin(np.unique(S[k]))].reset_index(drop=True)
    # verify identical to team data in same order
    ok_len=len(sub)==len(X[k]); ok_s=(sub.subject.values==S[k]).all() if ok_len else False
    diff=np.abs(sub[feat].values.astype(float)-X[k].values.astype(float)).max() if ok_len else None
    print(k,len(sub),len(X[k]),'subject order same',ok_s,'max accel diff',diff)
    out[k]=sub
json.dump({},open('/dev/null','w'))
import pickle; pickle.dump(out,open('merged.pkl','wb'))
