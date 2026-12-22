"""Moment derivatives for fixed cohorts. The aggregate path is held fixed."""
import numpy as np
from hank_annual_audit import setup,Experiment
def earnings(e,period=4):
    v=e.masses@e.m.Y
    x=e.Y-(e.dr+e.m.R_SS)*e.ss['A']
    # Under fixed aggregates: total earnings x[t] and low share v0/(v0+v1).
    base=(x*v[0]).reshape(-1,period).sum(1)
    A=np.zeros((e.T//period,)+e.Q0.shape)
    for t in range(e.T):
        for s in range(t):
            for g in (0,1):
                coef=x[t]*((g==0)-v[0,t])*100/base[t//period]
                A[t//period,g,s]+=coef*e.masses[g,s,:,None]*(e.power[t-1-s]@e.m.Y)
    if period==4: np.testing.assert_allclose(A[0].ravel(),e.earn,atol=1.e-10)
    def calc(q):
        u=e.masses[:,0].copy()
        low=[]
        for t in range(e.T):
            raw=u@e.m.Y
            low.append(x[t]*raw[0]/raw.sum())
            u=np.einsum('gi,gij->gj',u,q[:,t])
        return 100*(np.array(low).reshape(-1,period).sum(1)/base-1)
    np.testing.assert_allclose(calc(e.Q0),0.,atol=1.e-10)
    return A.reshape((e.T//period,-1)),calc

def extra_events(e):
    m0=e.masses[:,0]/e.weights[:,None]
    A=[]
    ev=[(0,np.tril(np.ones_like(e.P),-1)),(0,np.triu(np.ones_like(e.P),1)),(1,np.triu(np.ones_like(e.P),1))]
    for g,M in ev:
        for k in range(1,5):
            H=np.zeros_like(e.Q0)
            for t in range(k):
                H[g,t]=e.power[t].T@(100*m0[g,:,None]*M)@e.power[k-t-1].T
            A.append(H.ravel())
    def change(q):
        prod=np.stack([np.eye(len(e.P))]*2)
        d=np.zeros((3,4))
        for t in range(4):
            prod=prod@q[:,t]
            for j,(g,M) in enumerate(ev):
                d[j,t]=100*np.sum(m0[g,:,None]*M*(prod[g]-e.power[t+1]))
        return d.ravel()
    return np.array(A),change

