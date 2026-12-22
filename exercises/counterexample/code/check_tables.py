"""Recompute the finite table and the two pairs of bars from saved arrays."""
import argparse
from pathlib import Path
import numpy as np
from verify import headline
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'outputs')
base=p.parse_args().out
for c in ('liquid','total'):
    d=np.load(base/f'{c}_64_{headline(c)}.npz')
    a=np.load(base/f'audit-{c}-64.npz')
    pre,post=d['pre'],d['post']
    print(c,'pre, post, gaps',pre,post,pre[0]-pre[1],post[0]-post[1])
    assert abs(np.diff(post+pre/3)[0])<1.e-7 and a['errors'].max()<1.e-8
    ref=a['base_joint'][-1,0]
    joint=a['alt_joint'][-1,0]
    change=np.tril(joint-ref,-1).sum(axis=1)
    weight=ref.sum(axis=1)
    print('low cohort, mass of each initial state',weight)
    first=weight[:3].sum()
    delta=np.array([100*change[:3].sum()/first,100*change[3:].sum()/(1-first)])
    assert abs(delta@np.array([first,1-first]))<1.e-8
    bars=[-.169,.198] if c=='liquid' else [-.258,1.065]
    np.testing.assert_allclose(delta,bars,atol=.0005,rtol=0.)
    print('low cohort, bottom-three mass',first,'conditional P(fall) changes, pp',delta)
    print('K/K0',d['K']/d['K0'])
