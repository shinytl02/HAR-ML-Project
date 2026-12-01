import pandas as pd, io, sys, glob, os
def load(p):
    txt=open(p).read(); hdr,data=txt.split('@data',1)
    cols=[l.split('"')[1] for l in hdr.splitlines() if l.startswith('@attribute')]
    df=pd.read_csv(io.StringIO(data.strip()),header=None,names=cols)
    return df
if __name__=='__main__':
    for s in ['1600','1605','1611']:
        a=load(f'arff/{s}_accel.arff'); g=load(f'arff/{s}_gyro.arff')
        print(s, a.shape, g.shape, list(a.columns[-3:]))
        print(pd.concat([a.ACTIVITY.value_counts().rename('acc'),g.ACTIVITY.value_counts().rename('gyr')],axis=1).T.to_string())
