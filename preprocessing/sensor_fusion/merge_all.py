import pandas as pd, numpy as np, sys, pickle, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'preprocessing/sensor_fusion'); from parse import load
o=pickle.load(open('merged.pkl','rb'))
FEAT=[c for c in o['train'].columns if c not in('ACTIVITY','class','_i','_gi','subject') and not c.startswith('G_')]
BAD_PHONE_ACC={1611,1612,1613,1615,1616,1617}   # copies of subject 1610's file
def attach(base, path, prefix, s):
    d=load(path); d['_j']=d.groupby('ACTIVITY').cumcount()
    na=base.ACTIVITY.map(base.ACTIVITY.value_counts()); nd=base.ACTIVITY.map(d.ACTIVITY.value_counts()).fillna(0).astype(int)
    idx=(base._i*nd//na).astype(int)
    t=d.set_index(['ACTIVITY','_j'])[FEAT].add_prefix(prefix)
    return t.reindex(pd.MultiIndex.from_arrays([base.ACTIVITY,idx])).reset_index(drop=True)
out={}
for k in o:
    parts=[]
    for s,b in o[k].groupby('subject',sort=False):
        b=b.reset_index(drop=True)
        pa=attach(b,f'parff/{s}_accel.arff','PA_',s)
        if s in BAD_PHONE_ACC: pa[:]=np.nan
        pg=attach(b,f'parff/{s}_gyro.arff','PG_',s)
        parts.append(pd.concat([b,pa,pg],axis=1))
    out[k]=pd.concat(parts,ignore_index=True)
    assert (out[k].subject.values==o[k].subject.values).all() and (out[k].ACTIVITY.values==o[k].ACTIVITY.values).all()
    print(k,out[k].shape,'PA NaN rows',out[k].filter(like='PA_').isna().any(axis=1).sum(),'PG NaN rows',out[k].filter(like='PG_').isna().any(axis=1).sum())
pickle.dump(out,open('merged_all.pkl','wb'))
