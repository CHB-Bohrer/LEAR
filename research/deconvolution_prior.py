from harness import *
from lear.solvers.bayes import structure_model, solve_gebm
from lear.solvers.calibrated import calibrate
from lear.solvers.gradient import solve_gradient
o4,t4=lear.simulate(n_traces=1200,n_loci=40,n_dims=1,sigma=80,sigma_spread=0.5,domains=[(5,18),(22,36)],compaction_spread=0.4,seed=11)
CASES['simc']=(o4,t4)

def comp_post(m,V,kap,M,S,R):
    # R: observed positions (0 where missing); returns mean, full cov diag, cov mats, loglik
    n,L=M.shape; Vf=V+kap
    A=M[:,:,None]*Vf[None]*M[:,None,:]+np.einsum('ni,ij->nij',S,np.eye(L))
    Lc=np.linalg.cholesky(A); res=(R-m[None])*M
    z=np.linalg.solve(Lc,res[:,:,None])[:,:,0]
    ll=-0.5*(z**2).sum(1)-np.log(np.diagonal(Lc,axis1=1,axis2=2)).sum(1)
    w=np.linalg.solve(A,res[:,:,None])[:,:,0]
    b=m[None]+(M*w)@Vf.T
    K=Vf[None]*M[:,None,:]
    B=Vf[None]-K@np.linalg.solve(A,np.transpose(K,(0,2,1)))
    return b,B,ll

def xd(X,S2,K=4,iters=40,shrink=0.3,seed=0,ret=False):
    n,L=X.shape; ok=~np.isnan(X); M=ok.astype(float); S=np.where(ok,S2,1.)
    mu,C=structure_model(X,S2); P=np.eye(L)-1./L
    off=np.where(ok,X-mu,0).sum(1)/np.maximum(M.sum(1),1)
    R=np.where(ok,X-off[:,None],0.)   # roughly centered
    kap=1e2*np.mean(np.diag(C))
    rng=np.random.default_rng(seed)
    scales=np.geomspace(0.6,1.6,K) if K>1 else np.ones(1)
    ms=[mu+ (0 if K==1 else 0.3*np.sqrt(np.diag(C))*rng.standard_normal(L)) for k in range(K)]
    Vs=[s*s*C for s in scales]; al=np.ones(K)/K
    for it in range(iters):
        outs=[comp_post(ms[k],Vs[k],kap,M,S,R) for k in range(K)]
        ll=np.stack([o[2] for o in outs],1)+np.log(al)
        ll-=ll.max(1,keepdims=True); r=np.exp(ll); r/=r.sum(1,keepdims=True)
        al=r.mean(0)+1e-8; al/=al.sum()
        for k in range(K):
            b,B,_=outs[k]; w=r[:,k]; sw=w.sum()
            m=(w[:,None]*b).sum(0)/sw
            dev=b-m
            V=(np.einsum('n,ni,nj->ij',w,dev,dev)+np.einsum('n,nij->ij',w,B))/sw
            V=P@V@P; m=m-m.mean()+mu.mean()
            ms[k]=m; Vs[k]=(1-shrink)*V+shrink*C
    outs=[comp_post(ms[k],Vs[k],kap,M,S,R) for k in range(K)]
    ll=np.stack([o[2] for o in outs],1)+np.log(al); ll-=ll.max(1,keepdims=True); r=np.exp(ll); r/=r.sum(1,keepdims=True)
    pm=sum(r[:,[k]]*outs[k][0] for k in range(K))
    out=pm+off[:,None]
    if ret: return out,al
    return np.where(ok,out,np.nan)

cs=('homo','het','sim','simc')
if __name__=="__main__":
    import sys
    for K in (1,4,8):
        res=[];resc=[];resh=[]
        for c in cs:
            X,S2,keep=prep(CASES[c][0]); t=time.time(); Y=xd(X,S2,K=K)
            D=np.where(np.isnan(X),0,Y-X); a=solve_gradient(X,S2,optimizer='sign',lr=0.025)[0]
            b=calibrate(X,S2,D)[0]
            res.append(f"{c}: {score(c,Y,keep)} ({time.time()-t:.0f}s)"); resc.append(f"{c}: {score(c,X+b,keep)}"); resh.append(f"{c}: {score(c,X+0.5*a+0.5*b,keep)}")
        print(f"XD K={K} raw    "," | ".join(res)); print(f"XD K={K} calib  "," | ".join(resc)); print(f"XD K={K} hybrid "," | ".join(resh),flush=True)
