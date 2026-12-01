import pandas as pd, numpy as np, os, sys
sys.path.insert(0,'.'); from features import window_features, FS
ACTS={'A':'Walking','B':'Jogging','C':'Stairs','D':'Sitting','E':'Standing'}
def load(p):
    d=pd.read_csv(p,header=None,names=['s','a','t','x','y','z'],lineterminator=';',skipinitialspace=True).dropna()
    d['a']=d.a.str.strip(); d['s']=d.s.astype(int); return d[d.a.isin(ACTS)]
def resample(d,t0,t1):
    d=d.sort_values('t').drop_duplicates('t'); grid=np.arange(t0,t1,1e9/FS)
    return np.column_stack([np.interp(grid,d.t.values,d[c].values) for c in 'xyz'])
WIN=int(sys.argv[1]) if len(sys.argv)>1 else 100   # samples (100 = 5s)
HOP=WIN//2
if __name__=="__main__":
    rows=[]; info=[]
    for s in sorted({f[:4] for f in os.listdir('../raw')}):
        A=load(f'../raw/{s}_accel.txt'); G=load(f'../raw/{s}_gyro.txt')
        for a in ACTS:
            da,dg=A[A.a==a],G[G.a==a]
            if len(da)<WIN or len(dg)<WIN: continue
            t0=max(da.t.min(),dg.t.min()); t1=min(da.t.max(),dg.t.max())
            if t1-t0 < WIN/FS*1e9: info.append((s,a,'no overlap',(da.t.min()-dg.t.min())/1e9)); continue
            ra,rg=resample(da,t0,t1),resample(dg,t0,t1)
            for i in range(0,len(ra)-WIN+1,HOP):
                f=window_features(ra[i:i+WIN],rg[i:i+WIN]); f['subject']=int(s); f['label']=ACTS[a]; rows.append(f)
    df=pd.DataFrame(rows); df.to_csv(f'phone5_w{WIN}.csv',index=False)
    print(df.shape, df.label.value_counts().to_dict(), 'subjects',df.subject.nunique())
    print('skipped',info[:10],len(info))
