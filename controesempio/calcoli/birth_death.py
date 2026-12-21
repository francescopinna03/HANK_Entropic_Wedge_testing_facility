"""Finite 7-state birth-death alternatives in a HANK with fixed initial groups.
No microdata. Run separately for each calibration, see README.
"""
from pathlib import Path
import numpy as np
import argparse
from scipy.linalg import expm,expm_frechet,svd,solve
from scipy.optimize import linprog
from moments import setup,Experiment,earnings,extra_events
def create(a):
    m,ge=setup(a.repo,a.calibration,120)
    if a.fine:
        m.T=64
        m.NA=480
        m.AGRID=m.A_MIN+(m.A_MAX-m.A_MIN)*np.linspace(0,1,m.NA)**2.5
        from importlib import reload
        ge=reload(ge)
    return Experiment(m,ge)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--calibration',choices=['liquid','total'],required=True)
    p.add_argument('--fine',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    return p

def directions():
    n=7
    edges=[(i,j) for i in range(n) for j in (i-1,i+1) if 0<=j<n]
    basis=np.zeros((12,n,n))
    for k,(i,j) in enumerate(edges):
        rate=-.5*np.log(.966)*(i if j<i else 6-i)
        basis[k,i,j]=rate
        basis[k,i,i]=-rate
    return np.array(edges),basis

def right_inverse(A):
    scale=np.linalg.norm(A,axis=1)
    U,s,V=svd(A/scale[:,None],full_matrices=False)
    assert s[-1]>s[0]*1.e-10
    return ((V.T/s)@U.T)/scale[None,:]

def local_linf(A,dist):
    # Max displacement subject to a unit relative-rate envelope.
    E=np.linalg.qr(A[:-1].T,mode='reduced')[0].T
    c=A[-1]-(A[-1]@E.T)@E
    norm=np.linalg.norm(c)
    c=c/norm
    result=linprog(-c,A_eq=E,b_eq=np.zeros(len(E)),bounds=(-1.,1.),method='highs',
        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert result.success
    upper=np.abs(c+result.eqlin.marginals@E).sum()
    assert abs(-result.fun-upper)<1.e-6
    rho=abs(dist)/(-result.fun*norm)
    return rho,np.sign(dist)*rho*result.x,abs(dist)/(upper*norm)

class Lab:
    def __init__(self,e,out):
        self.e=e
        self.out=out
        self.edges,self.basis=directions()
        self.G=G=self.basis.sum(0)
        np.testing.assert_allclose(expm(G),e.P,atol=2.e-15,rtol=2.e-12)
        self.D=D=np.stack([expm_frechet(G,v,compute_expm=False) for v in self.basis])
        # Each local metric block is defined on relative intensity moves.
        weights=(e.masses[...,None]/e.P).reshape(-1,49)
        self.M=D.reshape(12,49)@(weights[:,:,None]*D.reshape(12,49).T)
        self.L=np.linalg.inv(np.linalg.cholesky(self.M)).transpose(0,2,1)
        self.mrows,self.mean=earnings(e,1)
        self.prows,self.prob=extra_events(e)
        self.h=np.average(e.low[:4],axis=0,weights=e.quiet[0,:4])
        self.dist=e.dist[-1]
        R=np.vstack((e.goods,self.h)).reshape((-1,)+e.Q0.shape)
        H=((R-(R*e.P).sum(-1,keepdims=True))*np.sqrt(e.P/e.masses[...,None])).reshape((len(R),-1))
        self.K0=.5*self.dist**2*np.sum(right_inverse(H)[:,-1]**2)
        self.pre=np.array([e.response(e.base,g,4) for g in range(2)])
        self.name=e.m.CALIBRATION+'_'+str(e.T)
    def prepare(self,full=True):
        self.full=full
        e=self.e
        A=np.vstack([e.goods,e.down,self.prows,self.mrows[1:],self.h] if full else [e.goods,self.h])
        J=(A.reshape(-1,49)@self.D.reshape(12,49).T).reshape(len(A),-1)
        self.J=J
        self.rho,self.mini,self.dual=local_linf(J,self.dist)
        W=(J.reshape(len(J),-1,12).transpose(1,0,2)@self.L).transpose(1,0,2).reshape(len(J),-1)
        pinv=right_inverse(W)
        self.Tinv=(self.L@pinv.reshape(-1,12,len(J))).reshape(-1,len(J))
        np.testing.assert_allclose(J@self.Tinv,np.eye(len(J)),atol=3e-9)
        self.tie=self.Tinv[:,-1]*self.dist
        self.tieK=.5*self.dist**2*(pinv[:,-1]@pinv[:,-1])
        print('full',full,'K0',self.K0,'local tie ratio',self.tieK/self.K0,'max rate move at local KL tie',abs(self.tie).max(),'local rho primal/dual',self.rho,self.dual,flush=True)
    def matrices(self,r):
        rates=r.reshape(2,self.e.T,12)
        return expm(self.G+(rates@self.basis.reshape(12,49)).reshape(self.e.Q0.shape))
    def residual(self,q,fraction,resolve=False):
        e=self.e
        out=e.evaluate(q,resolve=resolve)
        err=e.response(out,0,4)-e.agg[:4].mean()+fraction*(self.pre[0]-e.agg[:4].mean())
        if self.full:
            return np.r_[out[0],out[3]-e.base[3],self.prob(q),self.mean(q)[1:],err],out
        return np.r_[out[0],err],out
    def save(self,r,fraction,label):
        e=self.e
        Q=self.matrices(r)
        err,out=self.residual(Q,fraction,True)
        post=np.array([e.response(out,g,4) for g in range(2)])
        assert np.max(abs(err))<1e-7 and abs(post[0]-post[1]+fraction*(self.pre[0]-self.pre[1]))<1e-7
        r=r.reshape(2,e.T,12)
        assert np.min(r)>-1
        w=e.masses[:,:,self.edges[:,0]]
        rms=np.sqrt((w*r*r).sum()/w.sum())
        print(label,'post',post,'error',abs(err).max(),'full K/K0',out[4]/self.K0,'max rel rate',abs(r).max(),'rms',rms,'max rel cell',abs(Q/e.P-1).max(),'max pp',100*abs(Q-e.P).max(),flush=True)
        np.savez(self.out/(self.name+'_'+label+'.npz'),Q=Q,r=r,edges=self.edges,basis=self.basis,
                P=e.P,masses=e.masses[:,0],levels=e.m.Y,K0=self.K0,K=out[4],pre=self.pre,
                post=post,err=err,rho=self.rho,Ktie=self.tieK,full=self.full,fraction=fraction)
    def simple(self,fraction=1/3,label='plain'):
        r=self.tie*(1+fraction)
        for it in range(50):
            if np.min(r)<-.99: break
            err,_=self.residual(self.matrices(r),fraction)
            if np.max(abs(err))<1.e-10:
                self.save(r,fraction,label)
                return True
            r-=self.Tinv@err
        print('no simple solution',label,'max rate',abs(r).max(),flush=True)
        return False
