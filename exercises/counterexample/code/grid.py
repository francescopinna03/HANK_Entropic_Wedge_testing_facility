"""Midpoint Euler residuals and fixed-kernel grid checks, using commit 33a4886.
Keep beta and Q fixed. Recompute the stationary distribution, labels and
unrestricted equilibrium at each grid. The baseline uses 40 quarters.
"""
import numpy as np
from pathlib import Path
import sys,os,hashlib,argparse,csv
from unittest.mock import patch

def equilibrium(m,ge,ss,Q,orig,shock,detail=False):
    T=m.T
    weights=np.array([v.sum() for v in orig])
    P=m.PI0
    # Mean efficiency is independent of saving for the fixed-cohort process.
    v=np.stack([a.sum(axis=0) for a in orig])
    E=np.empty(T)
    for t in range(T):
        E[t]=np.sum(v @ m.Y)
        v=np.einsum('gi,gij->gj',v,Q[:,t])
    def households(r,x,verify=False):
        C,A=np.zeros((2,2,T))
        tests=[]
        for j in [0,1]:
            cs,gs=[None]*T,[None]*T
            cn=ss['c']
            for t in reversed(range(T)):
                rn=r[t+1] if t+1<T else m.R_SS
                c,g=m.egm_step(cn,np.broadcast_to(Q[j,t],ss['Pi'].shape),r[t],rn,x_t=x[t])
                assert c.min()>0 and g.min()>=m.A_MIN-1.e-10
                cs[t],gs[t],cn=c,g,c
            mu=orig[j].copy()
            for t in range(T):
                c,g=cs[t],gs[t]
                C[j,t]=(c*mu).sum()
                A[j,t]=(g*mu).sum()
                if verify:
                    cn=cs[t+1] if t+1<T else ss['c']
                    rn=r[t+1] if t+1<T else m.R_SS
                    saving=.5*(g[1:]+g[:-1])
                    mid=.5*(m.AGRID[1:]+m.AGRID[:-1])
                    resources=(1+r[t])*mid[:,None]+x[t]*m.Y
                    cons=resources-saving
                    ix,w=m.young_weights(saving)
                    ev=sum(m.U_PRIME((1-w)*cn[ix,z]+w*cn[ix+1,z])*Q[j,t,:,z] for z in range(m.NZ))
                    ce=m.U_PRIME_INV(m.BETA*(1+rn)*ev)
                    err=np.where(saving>m.A_MIN+1e-10,abs(ce/cons-1),np.maximum(cons/ce-1,0.))
                    tests.append(np.stack([.5*(mu[1:]+mu[:-1]),err,(g[1:]>=m.A_MAX-1.e-10)*1.]).reshape(3,-1))
                mu=m.forward_step(mu,g,np.broadcast_to(Q[j,t],ss['Pi'].shape))[0]
        return C,A,tests
    def adapter(_ss,dr,dx,*unused,**kw):
        C,A,_=households(m.R_SS+dr,1+dx)
        cons=C.sum(axis=0)
        return 100*(cons[:m.H]/ss['C']-1),A.sum(0),cons,E
    if np.max(abs(shock))==0.:
        dr=np.zeros(T)
        Y=np.full(T,ss['C'])
    else:
        with patch.object(ge,'hank_outputs',adapter):
            _,dr,_,Y,_,res=ge.hank_transition(ss,shock,None,None,ge.jc,tol=1.e-11)
        assert res<1e-9
    r=m.R_SS+dr
    x=(Y-r*ss['A'])/E
    C,A,tests=households(r,x,True)
    check=np.max(abs(A.sum(0)-ss['A']))
    assert check<1.e-7 and np.max(abs(Y-C.sum(0)))<1.e-8
    prob,primary,cap=np.concatenate(tests,axis=1)
    prob/=prob.sum()
    def summary(v):
        order=np.argsort(v)
        q=v[order][np.searchsorted(np.cumsum(prob[order]),[.95,.99,.999])]
        return [v@prob,*q,v.max()]
    result=(C,Y,summary(primary)+[cap@prob,check])
    return result+(x,r) if detail else result


