"""Finite witness with simultaneous rate and cell envelopes.
A local metric adapted to the available slack preconditions equality corrections.
The output is a feasible point, not a certificate of global optimality.
"""
from birth_death import Lab,create,parser,np
def solve(l,ratecap,cellcap,fraction=1/3,freeze=0):
    J=l.J.copy()
    p=l.e.P
    r=np.zeros(J.shape[1])
    D=(l.D/p).reshape(12,-1).T
    # Positive diagonal weights with a floor for very infrequent states.
    costs=np.diagonal(l.M,axis1=-2,axis2=-1).copy()
    costs/=costs.mean()
    active=np.ones((2,l.e.T,12))
    if freeze:active[:,-freeze:]=0.
    active=active.reshape(-1,12)
    J=J*active.ravel()
    H,R=np.linalg.qr(J.T,mode='reduced')
    def target(r):
        q=l.matrices(r)
        s=(q/p-1).reshape(-1,49)
        err,out=l.residual(q,fraction)
        return err,np.linalg.solve(R.T,err),s
    def slack(u):
        return (u**2)/np.maximum(1.-u**2,1.e-8)**2
    raw,y,s=target(r)
    for it in range(110):
        if max(abs(raw))<1.e-10:
            print('joint solved',ratecap,cellcap,'iterations',it,'freeze',freeze,flush=True)
            label=f'joint_{ratecap}_{cellcap}_{freeze}'
            l.save(r,fraction,label)
            return True
        W=costs+.008+.08*slack(r.reshape(-1,12)/ratecap)
        B=np.eye(12)*W[:,None,:]+.03*(D.T@(slack(s/cellcap)[:,:,None]*D))
        L=np.linalg.inv(np.linalg.cholesky(B)).transpose(0,2,1)
        V=(L.transpose(0,2,1)@H.reshape(-1,12,len(raw))).reshape(-1,len(raw))
        U,sv,Vt=np.linalg.svd(V,full_matrices=False)
        dr=(L@((U@((Vt@y)/sv)).reshape(-1,12,1))).ravel()*active.ravel()
        step=1.
        for _ in range(25):
            z=r-dr*step
            if max(abs(z))<ratecap:
                v,b,w=target(z)
                if np.max(abs(w))<cellcap and np.linalg.norm(b)<np.linalg.norm(y)*(1-.001*step):
                    r,raw,y,s=z,v,b,w
                    break
            step*=.5
        else:break
    print('joint not converged',ratecap,cellcap,'freeze',freeze,'it',it,'resid',max(abs(raw)),'max rate and cell',max(abs(r)),np.max(abs(s)),flush=True)
    return False
if __name__=='__main__':
    a=parser().parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    l=Lab(create(a),a.out)
    l.prepare(True)
    ratecap,cellcap=(.025,.10) if a.calibration=='liquid' else (.10,.30)
    if not solve(l,ratecap,cellcap):
        raise SystemExit(1)
