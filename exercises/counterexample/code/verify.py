"""Recompute GE, income levels and interval probabilities with a second
driver using the pinned household and equilibrium core. Reconstruct the
kernels directly from the relative moves by uniformization, without expm.
"""
import numpy as np
from pathlib import Path
import os,sys,hashlib,argparse
from itertools import combinations
from grid import equilibrium
import hank_incidence as h
BASE=Path(__file__).resolve().parents[1]

def headline(c):
    return 'joint_0.025_0.1_0' if c=='liquid' else 'joint_0.1_0.3_0'

def derive(r):
    n=7
    a=-.5*np.log(.966)
    G=np.zeros(r.shape[:-1]+(n,n))
    for k,(i,j) in enumerate((i,j) for i in range(n) for j in range(n) if abs(i-j)==1):
        G[...,i,j]=a*(1+r[...,k])*(i if i>j else 6-i)
    ids=np.arange(7)
    G[...,ids,ids]=-G.sum(-1)
    # Uniformization rate one is larger than every exit rate.
    U=G+np.eye(n)
    assert np.min(U)>=0
    M=np.broadcast_to(np.eye(n),G.shape).copy()
    total=M.copy()
    for j in range(1,28):
        M=(M@U)/j
        total+=M
    return total/np.e,G

def check_minors(Q):
    small=[]
    A=Q.reshape(-1,7,7)
    count=0
    for k in range(1,8):
        choices=np.array(list(combinations(range(7),k)))
        vals=[]
        for i in choices:
            vals.append(np.linalg.det(A[:,i,:][:,:,choices].transpose(0,2,1,3)).min())
        small.append(min(vals))
        count+=len(choices)**2
    assert min(small)>0 and count==3431
    return min(small)

def files_only(folder):
    files=sorted(folder.glob('*_*.npz'))
    for f in files:
        d=np.load(f)
        q,g=derive(d['r'])
        assert np.min(d['r'])>-1
        assert np.max(abs(q-d['Q']))<3.e-14
        assert np.max(abs(q.sum(-1)-1))<3.e-14
        v=d['masses'].copy()
        cost=0.
        for t in range(q.shape[1]):
            cost+=np.sum(v[:,:,None]*q[:,t]*np.log(q[:,t]/d['P']))
            v=np.einsum('gi,gij->gj',v,q[:,t])
        assert abs(cost-d['K'])<1.e-10
        if headline(f.name.split('_')[0]) in f.name:
            print(f.name,'all 3431 minors of each kernel positive, min float det',check_minors(q))
    assert files
    print(len(files),'saved witnesses passed uniformization and path KL checks.')

def run(a):
    for name in ['model.py','closure.py']:
        source=(a.repo/name).read_bytes()
        if hashlib.sha1(f'blob {len(source)}\0'.encode()+source).hexdigest()!=h.BLOBS[name]:
            raise ValueError(f'Use commit 33a4886 for {name}')
    os.environ['HANK_CALIBRATION']=a.calibration
    sys.path.insert(0,str(a.repo.resolve()))
    import model as m
    if a.fine:
        m.T=64
        m.NA=480
        m.AGRID=m.A_MIN+(m.A_MAX-m.A_MIN)*np.linspace(0,1,m.NA)**2.5
    import closure as ge
    ss=m.steady_state()
    masks,_=m.liquidity_regions(ss['mu_end'])
    orig=ss['mu'][None,:,:]*masks[:,:,None]
    shock=-.0025*.8**np.arange(m.T)
    ge.jc,_=h.monetary_reference(m,ge,ss,masks,shock)
    Q0=np.broadcast_to(m.PI0,(2,m.T,7,7))
    quiet=equilibrium(m,ge,ss,Q0,orig,0*shock,True)
    wt=orig.sum((1,2))
    def stats(q):
        C,Y,diag,x,r=equilibrium(m,ge,ss,q,orig,shock,True)
        annual=100*(C[:,:4].sum(1)/quiet[0][:,:4].sum(1)-1)
        v=orig.sum(axis=1)
        start=v/wt[:,None]
        dist=start.copy()
        mean=[]; prob=[]; joint=[]; mass=[]; kl=0.
        H=np.array([np.eye(7)]*2)
        for t in range(m.T):
            mass.append(dist)
            mean.append(x[t]*(dist@m.Y))
            if t in (1,2,3,4):
                ratio=(x[t]*m.Y[None,:])/(x[0]*m.Y[:,None])
                F=start[:,:,None]*H
                joint.append(F)
                prob.append(np.stack([(F*(ratio<=.92)).sum((1,2)),(F*(ratio>=1.08)).sum((1,2))]))
                assert np.array_equal(ratio<=.92,np.tril(np.ones_like(ratio),-1))
                assert np.array_equal(ratio>=1.08,np.triu(np.ones_like(ratio),1))
            kl+=np.sum(wt[:,None,None]*dist[:,:,None]*q[:,t]*np.log(q[:,t]/m.PI0))
            H=H@q[:,t]
            dist=np.einsum('gi,gij->gj',dist,q[:,t])
        return annual,Y,np.array(mean),100*np.array(prob),np.array(joint),kl,diag,np.array(mass),x
    ref=stats(Q0)
    print(a.calibration,m.T,'ref',ref[0], 'masses',wt, flush=True)
    tag=headline(a.calibration)
    cases=[(tag,m.T)]
    for variant,T in cases:
        print('source',T,variant,flush=True)
        data=np.load(a.out/f'{a.calibration}_{T}_{variant}.npz')
        z=np.zeros((2,m.T,12)); z[:,:T]=data['r']
        q,G=derive(z)
        assert np.max(abs(q[:,:T]-data['Q']))<3e-14
        alt=stats(q)
        errs=[100*np.max(abs(alt[1]-ref[1]))/ss['C'],100*np.max(abs(alt[2]/ref[2]-1)),np.max(abs(alt[3]-ref[3]))]
        print('year responses (%)',alt[0],'gap pp',alt[0][0]-alt[0][1],'KL',alt[5])
        print('max errors: macro pp, earnings %, up/down pp',*errs)
        print('midpoint Euler p99',alt[-3][2],'max',alt[-3][4],'bond residual',alt[-3][-1])
        print('max abs change in transition probability, pp',100*np.max(abs(q-Q0)))
        print('max relative change in intensity and transition',abs(z).max(),abs(q/Q0-1).max())
        if variant==tag:
            ratecap,probcap=(.025,.10) if a.calibration=='liquid' else (.10,.30)
            assert abs(z).max()<=ratecap+1e-10 and abs(q/Q0-1).max()<=probcap+1e-10
        if T==m.T:
            assert errs[0]<1.e-7 and abs(alt[5]-data['K'])<1.e-10
            if data['full']:assert max(errs)<1.e-7
            assert np.max(abs(alt[0]-data['post']))<1.e-7
            assert abs(np.diff(alt[0]+ref[0]/3)[0])<1e-7
        assert alt[0][0]<alt[0][1] and ref[0][0]>ref[0][1]
        if variant==tag and T==m.T:
            for j in (0,3):
                a0,b=ref[4][j],alt[4][j]
                diff=b-a0
                print('horizon',j+1,'conditional fall probability changes pp by state')
                print(100*np.tril(diff,-1).sum(-1)/a0.sum(-1))
                print('conditional rise probability changes pp by state')
                print(100*np.triu(diff,1).sum(-1)/a0.sum(-1))
                print('conditional earnings changes %',100*((b@m.Y)*alt[8][j+1]/((a0@m.Y)*ref[8][j+1])-1))
                print('conditional contributions bottom three states to cohort P(fall), pp',100*np.tril(diff,-1)[:,:3].sum((1,2)))
            print('change in P(down >=2 steps), pp',100*np.tril(diff,-2).sum((1,2)))
            print('change in P(up >=2 steps), pp',100*np.triu(diff,2).sum((1,2)))
            src,dst=data['edges'].T
            for g in (0,1):
                for event,idx in [('up',src<dst),('down',src>dst)]:
                    # Reference beginning-of-quarter exposure to active edges.
                    weight=ref[7][:4,g][:,src[idx]]
                    s=z[g,:4][:,idx]
                    print('g',g,event,'year 1 exposure-avg signed %',np.average(100*s,weights=weight),'abs %',np.average(100*abs(s),weights=weight),'max %',100*abs(s).max())
            x=np.unravel_index(abs(q/Q0-1).argmax(),q.shape)
            print('cell with largest relative change',x,'P,Q',Q0[x],q[x])
            np.savez(a.out/f'audit-{a.calibration}-{T}.npz',base_mean=ref[2],alt_mean=alt[2],base_prob=ref[3],alt_prob=alt[3],base_joint=ref[4],alt_joint=alt[4],base_C=ref[1],alt_C=alt[1],base_x=ref[8],alt_x=alt[8],errors=errs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path)
    p.add_argument('--calibration',choices=['liquid','total'])
    p.add_argument('--fine',action='store_true')
    p.add_argument('--out',type=Path,default=BASE/'outputs')
    a=p.parse_args()
    if a.repo is None:files_only(a.out)
    else:run(a)
