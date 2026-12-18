import numpy as np, warnings, time, lear
warnings.filterwarnings('ignore')
from lear.moments import pair_stats
obs,truth,info=lear.load_example()
het=lear.add_noise(truth,sigma=100,sigma_spread=0.6,seed=3)
o3,t3=lear.simulate(n_traces=1200,n_loci=40,n_dims=1,sigma=80,sigma_spread=0.5,domains=[(5,18),(22,36)],seed=11)
CASES={'homo':(obs,truth),'het':(het,truth),'sim':(o3,t3)}
def prep(o):
    X=o.positions[:,:,0]; S2=o.sigma[:,:,0]**2; keep=(~np.isnan(X)).sum(0)>=20
    return X[:,keep],S2[:,keep],keep
def score(name,C,keep):
    o,t=CASES[name]; T=t.positions[:,keep,0]; X=o.positions[:,keep,0]
    e=lear.evaluate(C,T); r=lear.localization_error(X,T)['mae']
    return f"{100*(1-e['mae']/r):5.1f}% c={e['contact_error']:.4f} v={e['variance_ratio']:.3f}"
def bench(fn,label,cases=('homo','het','sim')):
    out=[]
    for c in cases:
        X,S2,keep=prep(CASES[c][0]); t=time.time(); C=fn(X,S2); out.append(f"{c}: {score(c,C,keep)} ({time.time()-t:.1f}s)")
    print(f"{label:28s}", " | ".join(out), flush=True)
