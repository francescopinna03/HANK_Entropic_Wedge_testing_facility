"""Model discrimination for IID quarterly-state histories, known groups.
Equal priors, simple hypotheses, reference P and the named Q.
We use inversion of the tilted characteristic function, not an asymptotic
normal model. Report quadrature and truncation checks separately.
"""
import argparse
import numpy as np
from pathlib import Path
from scipy.special import ndtri
from verify import headline,derive
BASE=Path(__file__).resolve().parents[1]
def cf(P,Q,mu,u):
    v=np.broadcast_to(mu,(len(u),)+mu.shape).astype(complex).copy()
    f=.5+1j*u
    for t in range(Q.shape[1]):
        A=P*np.exp(np.log(Q[:,t]/P)[None,:,:,:]*f[:,None,None,None])
        v=np.einsum('ugi,ugij->ugj',v,A)
    return v.sum((1,2))

def estimate(d,last,m=12):
    P,Q,mu=d['P'],d['Q'][:,:last],d['masses']
    cuts=np.r_[np.arange(0,5,.25),np.arange(5,257)]
    xx,ww=np.polynomial.legendre.leggauss(m)
    dx=np.diff(cuts)[:,None]*.5
    u=(cuts[:-1,None]+dx*(1+xx)).ravel()
    w=(dx*ww).ravel()/(2*np.pi*(u*u+.25))
    v=cf(P,Q,mu,u)
    h=cf(P,Q,mu,np.zeros(1))[0].real
    assert h<1. and max(abs(v))<=h+1e-12
    def loss(n):return w@np.real(v**n)
    def tail(n):return h**n*np.arctan(.5/256.)/np.pi
    def limit(sign):
        a,b=1,2
        while loss(b)+sign*tail(b)>.05: a,b=b,2*b
        while b>a+1:
            mid=(a+b)//2
            if loss(mid)+sign*tail(mid)>.05:a=mid
            else:b=mid
        return b
    n=limit(0)
    return n,limit(-1),limit(1),tail(n),loss(n)
def cont_cost(d):
    # KL for the unobserved continuous-time jump record via quadrature.
    from scipy.linalg import expm
    _,G=derive(d['r'])
    _,G0=derive(np.zeros(12))
    L=(G0>0)
    loss=np.zeros_like(G)
    loss[...,L]=G[...,L]*np.log(G[...,L]/G0[L])-G[...,L]+G0[L]
    v=d['masses'].copy()
    u,w=np.polynomial.legendre.leggauss(10)
    flow=sum(.5*wt*expm((s+1)*.5*G) for s,wt in zip(u,w))
    K=0.
    for t in range(G.shape[1]):
        K+=np.sum(v[:,:,None]*flow[:,t]*loss[:,t].sum(-1)[:,None,:])
        v=np.einsum('gi,gij->gj',v,d['Q'][:,t])
    return K
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'outputs')
    a=p.parse_args()
    for cal in ('liquid','total'):
        d=np.load(a.out/f'{cal}_64_{headline(cal)}.npz')
        print(cal,'KL state histories',d['K'],'KL continuous jump record',cont_cost(d),'normal N',2*ndtri(.95)**2/d['K'])
        for t in (64,63):
            r1=estimate(d,t,8)
            r2=estimate(d,t,14)
            print('transitions',t,'two quadratures',r1[0],r2[0],'truncation sensitivity N',r2[1:3],'abs tail bound',r2[3],'risk',r2[4])
            assert abs(r1[0]-r2[0])<=1
