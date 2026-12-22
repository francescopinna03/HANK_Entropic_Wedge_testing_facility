"""Helper functions for the HANK incidence experiments."""


import argparse
import hashlib
from pathlib import Path
import os
import sys
from unittest.mock import patch
import numpy as np
from scipy.special import ndtri
from scipy.optimize import linprog
import hank_information as info
import hank_incidence as h

TARGET = 2*ndtri(.95)**2


def setup(repo,calibration,assets):
    for name in ['model.py','closure.py']:
        source=(repo/name).read_bytes()
        if hashlib.sha1(f'blob {len(source)}\0'.encode()+source).hexdigest()!=h.BLOBS[name]:
            raise ValueError(f'Use commit 33a4886 for {name}')
    sys.path.insert(0,str(repo.resolve()))
    os.environ['HANK_CALIBRATION']=calibration
    import model as m
    if assets!=m.NA:
        m.NA=assets
        m.AGRID=m.A_MIN+(m.A_MAX-m.A_MIN)*np.linspace(0,1,assets)**2.5
        m.BETA=m.calibrate_beta(m.CALIBRATIONS[calibration]['wealth_target'])
    import closure as ge
    return m,ge


class Experiment:
    def __init__(self,m,ge):
        self.m,self.ge=m,ge
        ss=self.ss=m.steady_state()
        masks,_=m.liquidity_regions(ss['mu_end'])
        self.masks=masks
        self.orig=[ss['mu']*mask[:,None] for mask in masks]
        self.c0=np.array([(ss['c']*x).sum() for x in self.orig])
        self.weights=np.array([x.sum() for x in self.orig])
        T=self.T=m.T
        self.shock=-.0025*.8**np.arange(T)
        self.jc,ref=h.monetary_reference(m,ge,ss,masks,self.shock)
        _,self.dr,_,self.Y,_,_=ref
        x=self.Y-(self.dr+m.R_SS)*ss['A']
        self.P=P=m.PI0
        self.Q0=np.broadcast_to(P,(2,T,*P.shape))
        self.agg=100*(self.Y/ss['C']-1)
        # A fixed cohort has a changing path even with zero aggregate news.
        quiet=self.run_hh(self.Q0,np.zeros(T),np.ones(T))[0]
        np.testing.assert_allclose(quiet.sum(axis=0),ss['C'],atol=2.e-10,rtol=0.)
        self.quiet=quiet
        self.base=self.evaluate(self.Q0)
        self.low0=self.base[1]
        self.wc=self.c0[0]/ss['C']
        self.dist=np.array([self.agg[:k].mean()-self.response(self.base,0,k) for k in (1,4)])
        hhs=[info.household_derivatives(m,ss,o,self.dr+m.R_SS,x) for o in self.orig]
        self.masses=np.array([hh[3] for hh in hhs])
        # Holding aggregate consumption fixed also fixes output and prices.
        # Eliminate mean earnings, which can move under a change in P.
        size=self.Q0.shape
        self.power=power=[np.linalg.matrix_power(P,k) for k in range(T+1)]
        E=np.zeros((T,)+size)
        for t in range(T):
            for s in range(t):
                E[t,:,s]=self.masses[:,s,:,None]*(power[t-s-1]@m.Y)
        direct=[]
        for j,(_,cx,cp,_,_) in enumerate(hhs):
            temp=np.zeros_like(E)
            temp[:,j]=cp
            direct.append(temp.reshape(T,-1)-(cx*x)@E.reshape(T,-1))
        self.goods=sum(direct)*100/ss['C']
        self.low=direct[0]*100/self.quiet[0,:,None]
        # Derivative of the low cohort's mean model earnings in quarters 0:3.
        # Under macro matching the high cohort's mean follows by adding up.
        g0=self.masses[0]@m.Y
        F=np.zeros_like(E[:4])
        F[:,0]=E[:4,0]
        self.earn=100*np.sum(x[:4,None]*(F.reshape(4,-1)-
                      g0[:4,None]*E[:4].reshape(4,-1)),axis=0)/(x[:4]@g0[:4])
        self.down=[]
        for k in range(1,5):
            H=np.zeros(size)
            event=(x[k]/x[0]*m.Y[None,:]/m.Y[:,None])<=.92
            assert np.array_equal(event,np.tril(np.ones_like(P),-1))
            for g in range(2):
                v=(1-2*g)*100*self.masses[g,0]/self.weights[g]
                for t in range(k):
                    H[g,t]=power[t].T@(v[:,None]*event)@power[k-t-1].T
            self.down.append(H.ravel())
        self.down=np.array(self.down)
        # Exact two-direction family for positive up/down off-diagonal scales.
        # Each scale may vary by date and fixed cohort.
        self.D=D=np.stack([np.triu(P,1),np.tril(P,-1)])
        for d in D:
            np.fill_diagonal(d,-d.sum(axis=1))
        self.J=self.reduce(np.vstack([self.goods,self.down,self.low]))

    def response(self,run,g,k):
        return np.average(run[1+g][:k],weights=self.quiet[g,:k])

    def reduce(self,A):
        return np.einsum('hgtij,kij->hgtk',A.reshape((-1,)+self.Q0.shape),
                         self.D,optimize=True).reshape(len(A),-1)

    def kernel(self,theta):
        return self.P+np.einsum('gtk,kij->gtij',theta.reshape(2,self.T,2),self.D)

    def run_hh(self,Q,dr,x):
        m,ss,T=self.m,self.ss,self.T
        Cs=np.zeros((2,T))
        E,A=np.zeros((2,T))
        r=m.R_SS+dr
        cost=0.
        for j in (0,1):
            mu=self.orig[j].copy()
            c,g=[None]*T,[None]*T
            cn=ss['c']
            for t in reversed(range(T)):
                rn=r[t+1] if t+1<T else m.R_SS
                ce=m.U_PRIME_INV(m.BETA*(1+rn)*(m.U_PRIME(cn) @ Q[j,t].T))
                if np.min(np.diff(ce+m.AGRID[:,None],axis=0))<=0:
                    raise ArithmeticError('Non-monotone EGM grid')
                c[t],g[t]=m.egm_step(cn,np.broadcast_to(Q[j,t],ss['Pi'].shape),r[t],rn,x_t=x[t])
                cn=c[t]
            for t in range(T):
                E[t]+=(mu*m.Y).sum()
                Cs[j,t]=(mu*c[t]).sum()
                A[t]+=(mu*g[t]).sum()
                cost+=mu.sum(0)@(Q[j,t]*np.log(Q[j,t]/self.P)).sum(1)
                mu=m.forward_step(mu,g[t],np.broadcast_to(Q[j,t],ss['Pi'].shape))[0]
        return Cs,E,A,cost

    def evaluate(self,Q,resolve=False):
        m,ss,T=self.m,self.ss,self.T
        assert Q.min()>0 and np.max(np.abs(Q.sum(3)-1))<1e-12
        if resolve:
            def adapter(_ss,dr,dx,*unused,**kw):
                Cs,E,A,_=self.run_hh(Q,dr,1+dx)
                C=Cs.sum(axis=0)
                return 100*(C[:m.H]/ss['C']-1),A,C,E
            with patch.object(self.ge,'hank_outputs',adapter):
                result=self.ge.hank_transition(ss,self.shock,np.zeros((2,T)),self.masks,self.jc,tol=1.e-11)
            _,dr,_,Y,_,resid=result
            assert resid<1.e-9
        else:
            dr,Y=self.dr,self.Y
        v=np.array([mu.sum(0) for mu in self.orig])
        v0=v.copy()
        e,earns=[],[]
        for t in range(T):
            e.append(np.sum(v@m.Y))
            earns.append(v[0]@m.Y)
            v=np.einsum('gi,gij->gj',v,Q[:,t])
        x=(Y-(m.R_SS+dr)*ss['A'])/np.array(e)
        Cs,E,A,cost=self.run_hh(Q,dr,x)
        if resolve:
            assert np.max(abs(A-ss['A']))<1e-8
        down=[]
        mat=np.broadcast_to(np.eye(len(self.P)),Q[:,0].shape)
        for k in range(1,5):
            mat=mat@Q[:,k-1]
            event=(x[k]/x[0]*m.Y[None,:]/m.Y[:,None])<=.92
            d=(v0[:,:,None]*mat*event).sum(axis=(1,2))/self.weights
            down.append(100*(d[0]-d[1]))
        C=100*(Cs/self.quiet-1)
        return 100*(Cs.sum(axis=0)-self.Y)/ss['C'],C[0],C[1],np.array(down),cost,x[:4]@earns[:4]
