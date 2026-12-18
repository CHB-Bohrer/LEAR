from deconvolution_prior import *
def xd_scaled(X,S2,K=4,shrink=0.3,scales=np.geomspace(0.3,3,17),iters=40):
    # fit XD components, then let each trace also pick a compaction scale for each component (EM over weights)
    n,L=X.shape; ok=~np.isnan(X); M=ok.astype(float); S=np.where(ok,S2,1.)
    mu,C=structure_model(X,S2); P=np.eye(L)-1./L
    off=np.where(ok,X-mu,0).sum(1)/np.maximum(M.sum(1),1); R=np.where(ok,X-off[:,None],0.)
    kap=1e2*np.mean(np.diag(C))
    # reuse xd internals by refitting (copy of loop)
    rng=np.random.default_rng(0); sc0=np.geomspace(0.6,1.6,K) if K>1 else np.ones(1)
    ms=[mu+(0 if K==1 else 0.3*np.sqrt(np.diag(C))*rng.standard_normal(L)) for k in range(K)]; Vs=[s*s*C for s in sc0]; al=np.ones(K)/K
    for it in range(iters):
        outs=[comp_post(ms[k],Vs[k],kap,M,S,R) for k in range(K)]
        ll=np.stack([o[2] for o in outs],1)+np.log(al); ll-=ll.max(1,keepdims=True); r=np.exp(ll); r/=r.sum(1,keepdims=True)
        al=r.mean(0)+1e-8; al/=al.sum()
        for k in range(K):
            b,B,_=outs[k]; w=r[:,k]; sw=w.sum(); m=(w[:,None]*b).sum(0)/sw; dev=b-m
            V=(np.einsum('n,ni,nj->ij',w,dev,dev)+np.einsum('n,nij->ij',w,B))/sw; V=P@V@P
            ms[k]=m-m.mean()+mu.mean(); Vs[k]=(1-shrink)*V+shrink*C
    # normalise each component to unit mean-square scale then scale grid
    comps=[(k,s) for k in range(K) for s in scales]
    outs=[comp_post(ms[k],s*s*Vs[k],kap,M,S,R) for k,s in comps]
    ll=np.stack([o[2] for o in outs],1); pi=np.ones(len(comps))/len(comps)
    for _ in range(300):
        lr=ll+np.log(pi+1e-300); lr-=lr.max(1,keepdims=True); r=np.exp(lr); r/=r.sum(1,keepdims=True); pi=r.mean(0)
    pm=sum(r[:,[i]]*outs[i][0] for i in range(len(comps)))
    return np.where(ok,pm+off[:,None],np.nan)
for K,sh in ((1,0.3),(4,0.3),(4,0.1)):
    res=[];resc=[];resh=[]
    for c in cs:
        X,S2,keep=prep(CASES[c][0]); Y=xd_scaled(X,S2,K=K,shrink=sh)
        D=np.where(np.isnan(X),0,Y-X); a=solve_gradient(X,S2,optimizer='sign',lr=0.025)[0]; b=calibrate(X,S2,D)[0]
        res.append(f"{c}: {score(c,Y,keep)}"); resc.append(f"{c}: {score(c,X+b,keep)}"); resh.append(f"{c}: {score(c,X+0.5*a+0.5*b,keep)}")
    print(f"XDxScale K={K} sh={sh} raw   "," | ".join(res)); print(f"XDxScale K={K} sh={sh} calib "," | ".join(resc)); print(f"XDxScale K={K} sh={sh} hybrid"," | ".join(resh),flush=True)
