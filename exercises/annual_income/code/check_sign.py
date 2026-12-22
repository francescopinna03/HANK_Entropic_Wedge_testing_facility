"""Second check for the annual loss sign experiment. Only model inputs are used.
Adaptation of segno_nonlineare_spec3.py. The model path and output folder are explicit.
The script reconstructs the historical distribution, including ties at the tercile,
and the local problem from the model. The macro path is verified again at every
reported candidate. See README.md for the transition specifications.
"""
import argparse,hashlib
import sys, os, time, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.linalg import logm, expm_frechet

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('cal',choices=['liquid','total'])
p.add_argument('law',choices=['bd','two','free'])
p.add_argument('--repo',type=Path,required=True)
p.add_argument('--out',type=Path,default=Path('outputs'))
p.add_argument('--fine',action='store_true',help='480 assets, 64 quarters')
p.add_argument('--local',action='store_true',help='only compute local comparisons')
p.add_argument('--dynamic',action='store_true',help='reclassify threshold events during optimization')
p.add_argument('--verbose',action='store_true')
p.add_argument('--threshold',type=float,default=8.,help='fall of relative income, percent')
p.add_argument('--quarter',type=int,choices=[2,4],default=2,help='quarter of the base year in which the groups are assigned')
p.add_argument('--deltas',action='store_true',help='parameters of the main README for the law two')
p.add_argument('--restarts',type=int,default=0,help='random initial values for each problem and amplitude')
p.add_argument('--seed',type=int,default=0)
args=p.parse_args()
if args.law=='free' and not args.local or args.deltas and args.law!='two':
    p.error('free requires --local, --deltas requires two')
cal=args.cal
NAg,Tg=(480,64) if args.fine else (120,40)
repo=args.repo.resolve()
base=args.out.resolve()
base.mkdir(parents=True,exist_ok=True)
tag=f"{args.law}_{cal}_{NAg}_{Tg}"+('_dynamic' if args.dynamic else '')
tag+=('_deltas' if args.deltas else '')+('' if args.threshold==8 else f'_t{args.threshold:g}')+('' if args.quarter==2 else f'_q{args.quarter}')
BLOBS = {
    "model.py": "5583912cc7ae1b01f82603d780bd0252aa99caf7",
    "closure.py": "90499d27ce820ab588299739a658a07759d83aa9",
}



for name in ['model.py','closure.py']:
    raw=(repo/name).read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()
    if blob!=BLOBS[name]:
        raise ValueError(f"{name} differs from commit 33a4886")
def monetary_reference(m, ge, ss, masks, shock):
    # The GE solver needs two blocks of the consumption Jacobian only.
    zero = np.zeros(m.T)
    no_tilt = np.zeros((2, m.T))
    jc = {}
    step = 1e-5
    for name in ("r", "x"):
        cols = []
        for bump in step * np.eye(m.T):
            rate = bump if name == "r" else zero
            income = bump if name == "x" else zero
            consumption = ge.hank_outputs(ss, rate, income, zero, no_tilt, masks)[2]
            cols.append((consumption - ss["C"]) / step)
        jc[name] = np.stack(cols, axis=1)
    result = ge.hank_transition(ss, shock, no_tilt, masks, jc, tol=1e-11)
    if not result[-1] < 1e-9:
        raise ArithmeticError("Reference did not converge")
    return jc, result

os.environ["HANK_CALIBRATION"] = cal
sys.path.insert(0, str(repo))
import model as m
m.T = Tg
m.NA = NAg
m.AGRID = m.A_MIN + (m.A_MAX - m.A_MIN) * np.linspace(0, 1, NAg) ** 2.5
import closure as ge

np.set_printoptions(linewidth=220, precision=5, suppress=True)
t0 = time.time()
T, NA, NZ = m.T, m.NA, m.NZ
A, Yz, P = m.AGRID, m.Y, m.PI0
ss = m.steady_state()
masks, _ = m.liquidity_regions(ss["mu_end"])
shock = -.0025 * .8 ** np.arange(T)
jc, reference = monetary_reference(m, ge, ss, masks, shock)
_, rate, inflation, output, _, _ = reference
rates = m.R_SS + rate
X = output - rates * ss["A"]
cols = np.broadcast_to(np.arange(NZ), (NA, NZ))
gss = ss["g"]

# Each historical earnings path is a quadruple. The liquidity mask is applied
# at the end of the second quarter, after saving and before the transition.
def make_history():
    z=np.indices((7,)*4).reshape(4,-1)
    i,j,k,l=z
    yh=m.Y[z].sum(0)
    W=np.zeros((2,7,7))
    for h in range(7):
        d=ss['mu'].copy()
        d[:,np.arange(7)!=h]=0
        q=m.forward_step(m.forward_step(d,ss['g'],ss['Pi'])[0],ss['g'],ss['Pi'])[1]
        W[:,h,:]=masks@q
    W=W[:,i,j]*P[j,k]*P[k,l]
    if args.quarter==4:
        W=np.zeros((2,7**4))
        for n,h in enumerate(z.T):
            d=ss['mu'].copy()
            for s in h:
                d[:,np.arange(7)!=s]=0
                d,q=m.forward_step(d,ss['g'],ss['Pi'])
            W[:,n]=(masks@q).sum(1)
    W=W[:,:,None]*P[l][None,:,:]
    d=W.sum((0,2))
    cut=yh[np.argsort(yh)[np.searchsorted(np.cumsum(d[np.argsort(yh)]),1/3)]]
    fr=(1/3-d[yh<cut-1.e-9].sum())/d[np.abs(yh-cut)<1.e-9].sum()
    o=(yh<cut-1.e-9).astype(float)+fr*(abs(yh-cut)<1.e-9)
    assert abs(d@o-1/3)<1e-10
    return dict(W_2=W,omega_low=o,x_model=100*(X[:4].mean()-1),mass_2=W.sum(1)[:,None])
S=make_history()

def egm(c_next, Q, r_t, r_next, x_t):
    W = m.BETA * (1 + r_next) * (c_next ** (-m.GAMMA)) @ Q.T
    c_end = W ** (-1 / m.GAMMA)
    a_end = (c_end + A[:, None] - x_t * Yz[None, :]) / (1 + r_t)
    g = np.empty((NA, NZ))
    for z in range(NZ):
        g[:, z] = np.interp(A, a_end[:, z], A)
    return (1 + r_t) * A[:, None] + x_t * Yz[None, :] - g, g


def forward(mu, g, Q):
    idx = np.clip(np.searchsorted(A, g, side="right") - 1, 0, NA - 2)
    wt = np.clip((g - A[idx]) / (A[idx + 1] - A[idx]), 0., 1.)
    flat = (idx * NZ + cols).ravel()
    v = mu.ravel()
    end = (np.bincount(flat, weights=v * (1 - wt).ravel(), minlength=NA * NZ) + np.bincount(flat + NZ, weights=v * wt.ravel(), minlength=NA * NZ)).reshape(NA, NZ)
    return end @ Q, float((mu * g).sum())


D0 = []
for mask in masks:
    d = ss["mu"] * mask[:, None]
    for _ in range(4-args.quarter):
        d = forward(d, gss, P)[0]
    D0.append(d)
init = np.stack([d.sum(axis=0) for d in D0])
assert np.abs(init - S["mass_2"][:, 0]).max() < 1e-12


def policy_path(Qg, r, x):
    cs, gs = [None] * T, [None] * T
    cn = ss["c"]
    for t in reversed(range(T)):
        rn = r[t + 1] if t + 1 < T else m.R_SS
        cs[t], gs[t] = egm(cn, Qg[t], r[t], rn, x[t])
        cn = cs[t]
    return cs, gs


def cons(g, cs, gs, Qg):
    mu = D0[g].copy()
    C, B = np.empty(T), np.empty(T)
    for t in range(T):
        C[t] = (mu * cs[t]).sum()
        mu, B[t] = forward(mu, gs[t], Qg[t])
    return C, B


Pref = np.broadcast_to(P, (T, NZ, NZ))
Cns4 = np.array([cons(g, [ss["c"]] * T, [gss] * T, Pref)[0][:4].sum() for g in range(2)])
unit = lambda i, j: np.eye(NZ)[i][:, None] * (np.eye(NZ)[j] - np.eye(NZ)[i])[None, :]
pairs = [(i, j) for i in range(NZ) for j in (i - 1, i + 1) if 0 <= j < NZ]
units = np.array([unit(i, j) for i, j in pairs])
ND = len(units)
G0 = logm(P).real
rates0 = np.array([G0[i, j] for i, j in pairs])
dP = np.array([expm_frechet(G0, u, compute_expm=False) for u in units])

hist = np.indices((NZ,) * 4).reshape(4, -1)
fut = hist.copy()
yh = Yz[hist].sum(axis=0)
omega = S["omega_low"]
Wg, mc = [], []
for g in range(2):
    for om in (omega, 1 - omega):
        Wb = S["W_2"][g] * om[:, None]
        Wg.append(Wb[:, fut[0]])
        mc.append(Wb.sum())
mc = np.array(mc)
cm = mc.reshape(2, 2)
Pq = np.zeros((2, 4))
Pq[0, :2] = cm[0] / cm[0].sum()
Pq[1, 2:] = cm[1] / cm[1].sum()
xi = X[:4] / X[:4].sum()


def indicator(e4):
    num = ((xi / e4)[:, None] * Yz[fut]).sum(axis=0)
    return (num[None, :] / (yh[:, None] / 4.0)) <= (100-args.threshold)/100


ind_ref = indicator(np.ones(4))
E_ref = np.array([np.einsum("hf,hf->f", Wg[c], ind_ref) for c in range(4)])
pf0 = P[fut[0], fut[1]] * P[fut[1], fut[2]] * P[fut[2], fut[3]]
F_ref = 100 * E_ref @ pf0 / mc



def birth_death_kernels(theta):
    Q = np.empty((2, T, NZ, NZ))
    dQ = np.empty((2, T, ND, NZ, NZ))
    for g in range(2):
        for t in range(T):
            if not theta[g, t].any():
                Q[g, t], dQ[g, t] = P, dP
            else:
                Gt = G0 + np.tensordot(theta[g, t], units, axes=1)
                for k in range(ND):
                    Q[g, t], dQ[g, t, k] = expm_frechet(Gt, units[k])
    if np.min(Q)<=0:raise ValueError("Nonpositive probability")
    return Q, dQ


kernels=birth_death_kernels
if args.law!='bd':
    up,down=np.triu(P,1),np.tril(P,-1)
    dP=np.stack([up-np.diag(up.sum(1)),down-np.diag(down.sum(1))])
    if args.law=='free':
        dP=np.array([unit(i,j) for i in range(NZ) for j in range(NZ) if i!=j])
    ND=len(dP)
    def factors(theta):
        if not args.deltas:return theta
        r,d=theta[:,:,0],theta[:,:,1]
        return np.stack([(1+r)*(1+d)-1,(1+r)*(1-d)-1],axis=-1)
    def kernels(theta):
        dQ=np.broadcast_to(dP,(2,T,ND,7,7))
        if args.deltas:
            r,d=theta[:,:,0,None,None],theta[:,:,1,None,None]
            dQ=np.stack([(1+d)*dP[0]+(1-d)*dP[1],(1+r)*(dP[0]-dP[1])],axis=2)
        Q=P+np.einsum("gtp,pij->gtij",factors(theta),dP)
        if np.min(Q)<=0:raise ValueError("Nonpositive probability")
        return Q,dQ
    
def masses(Q):
    v = np.empty((2, T + 1, NZ))
    v[:, 0] = init
    for t in range(T):
        v[:, t + 1] = np.einsum("gi,gij->gj", v[:, t], Q[:, t])
    return v


def evaluate(theta, derivs=True):
    Q, dQ = kernels(theta)
    v = masses(Q)
    e = (v[:, :T] @ Yz).sum(axis=0)
    x = X / e
    E_work=E_ref
    if args.dynamic:
        # The indicator is piecewise constant. Recompute it at each evaluation,
        # including after a move across a discontinuity.
        flags=indicator(e[:4])
        E_work=np.array([np.einsum("hf,hf->f",Wg[c],flags) for c in range(4)])
    pol = [policy_path(Q[g], rates, x) for g in range(2)]
    C = np.array([cons(g, pol[g][0], pol[g][1], Q[g])[0] for g in range(2)])
    resp = 100 * (C[:, :4].sum(axis=1) / Cns4 - 1)
    kq = (Q * np.log(Q / P)).sum(axis=3)
    out = dict(Q=Q, e=e, C=C, resp=resp, KL=float((v[:, :T] * kq).sum()), c_agg=100 * (C.sum(axis=0) - output) / ss["C"])
    F = np.empty(4)
    DF = np.zeros((4, 2, 3, NZ, NZ))
    for c in range(4):
        g = c // 2
        pfQ = Q[g, 0][fut[0], fut[1]] * Q[g, 1][fut[1], fut[2]] * Q[g, 2][fut[2], fut[3]]
        F[c] = 100 * E_work[c] @ pfQ / mc[c]
        for q in range(3):
            np.add.at(DF[c, g, q], (fut[q], fut[q + 1]), 100 * E_work[c] * pfQ / Q[g, q][fut[q], fut[q + 1]] / mc[c])
    out["F"] = F
    if not derivs:
        return out
    cont = np.zeros((2, T + 1, NZ))
    for t in reversed(range(T)):
        cont[:, t] = kq[:, t] + np.einsum("gij,gj->gi", Q[:, t], cont[:, t + 1])
    dKL = v[:, :T, :, None] * (np.log(Q / P) + 1 + cont[:, 1:, None, :])
    out["grad"] = np.einsum("gtij,gtkij->gtk", dKL, dQ)
    sq = dQ / np.sqrt(Q)[:, :, None]
    out["H"] = np.einsum("gti,gtkij,gtlij->gtkl", v[:, :T], sq, sq)
    h = 1e-6
    dC = np.zeros((2, T, 2, T, ND))
    Cx = np.zeros((2, T, T))
    for g in range(2):
        cs0, gs0 = pol[g]

        def redo(s, Qs, xs):
            cs, gs = list(cs0), list(gs0)
            cn = cs0[s + 1] if s + 1 < T else ss["c"]
            for t in range(s, -1, -1):
                rn = rates[t + 1] if t + 1 < T else m.R_SS
                cs[t], gs[t] = egm(cn, Qs if t == s else Q[g, t], rates[t], rn, xs if t == s else x[t])
                cn = cs[t]
            Qg = Q[g].copy()
            Qg[s] = Qs
            return cons(g, cs, gs, Qg)[0]

        for s in range(T):
            Cx[g, :, s] = (redo(s, Q[g, s], x[s] + h) - redo(s, Q[g, s], x[s] - h)) / (2 * h)
            for k in range(ND):
                dC[g, :, g, s, k] = (redo(s, Q[g, s] + h * dQ[g, s, k], x[s]) - redo(s, Q[g, s] - h * dQ[g, s, k], x[s])) / (2 * h)
    de = np.zeros((T, 2, T, ND))
    for g in range(2):
        for t in range(1, T):
            y = Yz.copy()
            for u in range(t - 1, -1, -1):
                de[t, g, u] = (v[g, u] @ dQ[g, u]) @ y
                y = Q[g, u] @ y
    dx = -(X / e ** 2)[:, None, None, None] * de
    tot = dC + np.einsum("gts,sabk->gtabk", Cx, dx)
    n = 2 * T * ND
    J_agg = (100 / ss["C"] * tot.sum(axis=0)).reshape(T, n)
    J_gap = (100 * (tot[0, :4].sum(axis=0) / Cns4[0] - tot[1, :4].sum(axis=0) / Cns4[1])).reshape(n)
    J_obs = np.zeros((4, 2, T, ND))
    for c in range(4):
        J_obs[c, :, :3] = np.einsum("gqij,gqkij->gqk", DF[c], dQ[:, :3])
    out.update(J_agg=J_agg, J_gap=J_gap, J_obs=J_obs.reshape(4, n))
    return out


ref = evaluate(np.zeros((2, T, ND)), derivs=False)
gap_ref = ref["resp"][0] - ref["resp"][1]
def solve_ge(Q):
    v = masses(Q)
    e = (v[:, :T] @ Yz).sum(axis=0)

    def run(r, x):
        parts = [cons(g, *policy_path(Q[g], r, x), Q[g]) for g in range(2)]
        return parts[0][0] + parts[1][0], parts[0][1] + parts[1][1]

    def adapter(_ss, dr, dx, *a, **k):
        C, B = run(m.R_SS + dr, 1 + dx)
        return 100 * (C[:m.H] / ss["C"] - 1), B, C, e

    with patch.object(ge, "hank_outputs", adapter):
        sol = ge.hank_transition(ss, shock, np.zeros((2, T)), masks, jc, tol=1e-11)
    return float(100 * np.abs(sol[3] - output).max() / ss["C"]), float(np.abs(sol[1] - rate).max()), float(sol[5])


import itertools
f=float(S['x_model'])
start=evaluate(np.zeros((2,T,ND)))
root=np.linalg.cholesky(start['H'])
C=np.vstack([start['J_agg'],start['J_gap'],start['J_obs']])
F=np.linalg.solve(root,C.T.reshape(2,T,ND,T+5)).reshape(-1,T+5).T
_,ssv,Vh=np.linalg.svd(F[:T],full_matrices=False)
Rr=Vh[ssv>ssv[0]*1.e-11]
F=F[T:]-(F[T:]@Rr.T)@Rr
gg=F[0]
v0=-gap_ref*gg/(gg@gg)
A_loc=v0@v0/2
x_loc=F[1:]@v0/f
L_loc=np.linalg.norm(v0)/f*(F[1:]-np.outer(F[1:]@gg,gg)/(gg@gg))
S_loc=L_loc@L_loc.T
print('Independently constructed cell masses',mc,'baseline',ref['resp'],F_ref,'gap_ref',gap_ref,flush=True)
VERBOSE = args.verbose
RESTRICTIONS = {"upper two thirds": np.array([[0., 1., 0., -1.]]), "bottom third": np.array([[1., 0., -1., 0.]]),
                "each band": np.array([[1., 0., -1., 0.], [0., 1., 0., -1.]]), "common weights": np.array([[1., 2., -1., -2.]]) / 3}


def k_local(C):
    best = None
    for r in range(C.shape[0] + 1):
        for ids in itertools.combinations(range(C.shape[0]), r):
            if r == 0:
                z, lam = np.zeros(4), np.zeros(0)
            else:
                Ci = C[list(ids)]
                lam = np.linalg.solve(Ci @ S_loc @ Ci.T, Ci @ x_loc)
                z = -S_loc @ Ci.T @ lam
            if (lam >= -1e-12).all() and (C @ (x_loc + z) <= 1e-10).all():
                k = float(z @ np.linalg.pinv(S_loc) @ z)
                best = k if best is None or k < best else best
    return best


def newton_step(ev, phi, limits):
    c = np.r_[ev["c_agg"], ev["resp"][0] - ev["resp"][1] - (1 - phi) * gap_ref, [r @ (ev["F"] - F_ref) - h * f for r, h in limits]]
    J = np.vstack([ev["J_agg"], ev["J_gap"][None]] + [(r @ ev["J_obs"])[None] for r, h in limits])
    Hinv = np.linalg.inv(ev["H"]).reshape(2 * T, ND, ND)
    grad = ev["grad"].reshape(2 * T, ND)
    HiJt = np.einsum("bkl,rbl->rbk", Hinv, J.reshape(len(J), 2 * T, ND)).reshape(len(J), -1)
    Hig = np.einsum("bkl,bl->bk", Hinv, grad).reshape(-1)
    Sm = J @ HiJt.T
    sc = 1 / np.sqrt(np.diag(Sm))
    lam = sc * np.linalg.lstsq(Sm * sc[:, None] * sc[None, :], sc * (c - J @ Hig), rcond=1e-12)[0]
    p = -(Hig + HiJt.T @ lam)
    red = float(np.sqrt(p @ (ev["H"].reshape(2 * T, ND, ND) @ p.reshape(2 * T, ND, 1)).reshape(-1)))
    return c, p, red, lam


def solve_restricted(theta, phi, limits, label):
    for it in range(60):
        ev = evaluate(theta)
        c, p, red, lam = newton_step(ev, phi, limits)
        if VERBOSE:
            print(f"      iteration {it}: KL {ev['KL'] / A_loc:.8f}; constraints {np.abs(c).max():.1e}; step {red:.1e}; multipliers {np.round(lam[T + 1:], 8).tolist()}", flush=True)
        if np.abs(c).max() < 1e-9 and red < 1e-8:
            break
        theta = theta + p.reshape(2, T, ND)
    else:
        raise SystemExit("No convergence: %s, closed share %.6f" % (label, phi))
    mult = lam[T + 1:].tolist()
    print(f"   {label}: closed share {phi:.6f}, limits {[round(h, 6) for _, h in limits]}; KL {ev['KL'] / A_loc:.6f} times the local equalisation with aggregates only; largest constraint error {np.abs(c).max():.1e}; iterations {it + 1}; multipliers of the sign restrictions {np.round(mult, 6).tolist()}; {time.time() - t0:.0f}s", flush=True)
    return theta, ev, mult


def describe(theta, ev, label):
    Q = ev["Q"]
    ind = indicator(ev["e"][:4])
    moved = ind != ind_ref
    pall = (S["W_2"][0] + S["W_2"][1])[:, fut[0]] * pf0[None, :]
    F_true = np.array([100 * np.einsum("hf,hf->f", Wg[cc], ind) @ (Q[cc // 2, 0][fut[0], fut[1]] * Q[cc // 2, 1][fut[1], fut[2]] * Q[cc // 2, 2][fut[2], fut[3]]) / mc[cc] for cc in range(4)])
    out = dict(KL=float(ev["KL"]), KL_over_A_local=float(ev["KL"] / A_loc), gap=float(ev["resp"][0] - ev["resp"][1]), closed_share=float(1 - (ev["resp"][0] - ev["resp"][1]) / gap_ref),
               cells=ev["F"].tolist(), loadings=((ev["F"] - F_ref) / f).tolist(), loadings_reclassified=((F_true - F_ref) / f).tolist(),
               reclassified_mass_pp=float(100 * pall[moved].sum()), aggregate_consumption_pp=float(np.abs(ev["c_agg"]).max()),
               max_relative_probability_change=float(np.abs(Q / P - 1).max()))
    if args.law=='bd':
        out['minimum_rate']=float((theta+rates0).min())
        out['max_intensity_change']=float(abs(theta/rates0).max())
        assert out['minimum_rate']>0
    else:
        out['minimum_multiplier']=float((factors(theta)+1).min())
        out['max_multiplier_change']=float(abs(factors(theta)).max())
        assert out['minimum_multiplier']>0
    out['max_abs_delta_pp']=float(100*np.abs(Q-P).max())
    g=solve_ge(Q)
    out.update(equilibrium_output_pp=g[0], equilibrium_rate=g[1], equilibrium_residual=g[2])
    if g[0]>1.e-7 or g[2]>1.e-9: raise ValueError('GE check failed')
    print(label, 'KL',out['KL'],'gap',out['gap'],'GE output discrepancy',g[0],flush=True)
    return out


def restart():
    rng=np.random.default_rng(args.seed)
    scale=rates0 if args.law=='bd' else np.ones(ND)
    amp=float(np.abs(th_free/scale).max())
    rows=[]
    for name in ["equalisation with aggregates only"]+[b+c for b in ("bottom third","upper two thirds") for c in (", gap closed","")]:
        ev_b,phi,limits=problems[name]
        for size in (1.,3.):
            for n in range(args.restarts):
                row=dict(problem=name,amplitude=size,start=n)
                try:
                    ev=solve_restricted(size*amp*scale*rng.standard_normal((2,T,ND)),phi,limits,name+", random start")[1]
                    row.update(KL_ratio=float(ev["KL"]/ev_b["KL"]),largest_probability_difference=float(np.abs(ev["Q"]-ev_b["Q"]).max()))
                except (ValueError,ArithmeticError,SystemExit) as e:
                    row.update(error=str(e))
                rows.append(row)
    print(f"   => random starts: {len(rows)}; without error {sum('error' not in r for r in rows)}; at the reported solution {sum(abs(r.get('KL_ratio',0)-1)<=1e-7 for r in rows)}",flush=True)
    return dict(seed=args.seed,starts=rows)


R = {"calibration": cal, "grid": NA, "quarters": T, "income_growth": f, "reference_gap": float(gap_ref), "A_local": A_loc, "loadings_local_equalisation": x_loc.tolist(), "restrictions": {}}
print(f"local equalisation with aggregates only: A {A_loc:.6e}; loadings per 1% {np.round(x_loc, 4).tolist()}", flush=True)
R.update(law=args.law,dynamic=args.dynamic,cell_masses=mc.tolist(),baseline=ref['resp'].tolist(),F_ref=F_ref.tolist())
if args.local:
    for name,C in RESTRICTIONS.items():
        k=k_local(C)
        R['restrictions'][name]=dict(additional_cost_local=k,remaining_share_local=1-1/np.sqrt(1+k))
    (base/(tag+'_local.json')).write_text(json.dumps(R,indent=2))
    sys.exit(0)
thetas={}
th0 = np.zeros((2, T, ND))
th_free, ev, _ = solve_restricted(th0, 1.0, [], "equalisation with aggregates only")
B = float(ev["KL"])
R["unrestricted_equalisation"] = describe(th_free, ev, "equalisation with aggregates only")
R["unrestricted_equalisation"]["ratio_to_local"] = B / A_loc
problems={"equalisation with aggregates only":(ev,1.0,[])}
for label, C in RESTRICTIONS.items():
    if args.law=="two" and label not in ("bottom third","upper two thirds"):continue
    k_loc = k_local(C)
    limits = [(r, 0.0) for r in C]
    th1, ev1, mult_closed = solve_restricted(th_free, 1.0, limits, label + ", gap closed")
    pts, th = [], th1
    phi = float(np.sqrt(B / ev1["KL"]))
    for step in range(10):
        th, ev, mult = solve_restricted(th, phi, limits, label + ", cost of the unrestricted equalisation")
        pts.append((phi, float(ev["KL"])))
        if abs(ev["KL"] / B - 1) < 1e-7:
            break
        if len(pts) == 1:
            phi = phi * np.sqrt(B / ev["KL"])
        else:
            (p0, k0), (p1, k1) = pts[-2], pts[-1]
            g0, g1 = np.sqrt(k0) - np.sqrt(B), np.sqrt(k1) - np.sqrt(B)
            if g1 == g0:
                break
            phi = p1 - g1 * (p1 - p0) / (g1 - g0)
    if abs(ev["KL"]/B-1)>1.e-7 or min(mult+mult_closed)<-1.e-10:raise ValueError("Check budget or active sets")
    key="case"+str(len(thetas)//2)
    thetas[key+"_tie"]=th1
    thetas[key+"_budget"]=th
    problems.update({label+", gap closed":(ev1,1.0,limits),label:(ev,phi,limits)})
    d = describe(th, ev, label)
    R["restrictions"][label] = dict(additional_cost_nonlinear=float(ev1["KL"] / B - 1), additional_cost_local=k_loc, remaining_share_nonlinear=float(1 - phi), remaining_share_local=float(1 - 1 / np.sqrt(1 + k_loc)),
                                    multipliers_gap_closed=mult_closed, multipliers=mult, steps=len(pts), solution=d, solution_gap_closed=describe(th1, ev1, label + ", gap closed"))
    print(f"   => {label}: additional cost to close the whole gap {100 * R['restrictions'][label]['additional_cost_nonlinear']:.3f}% (local {100 * k_loc:.3f}%); remaining share at fixed cost {100 * (1 - phi):.4f}% (local {100 * R['restrictions'][label]['remaining_share_local']:.4f}%)", flush=True)

    if label == "upper two thirds":
        th_upper = th
if args.restarts:R['restarts']=restart()
other=base/(tag.replace('_deltas','')+'.npz')
if args.deltas and other.exists():
    z=np.load(other)
    R['largest_probability_difference']=max(float(np.abs(kernels(v)[0]-P-np.einsum("gtp,pij->gtij",z[k],dP)).max()) for k,v in dict(thetas,unrestricted=th_free).items())
    print('largest difference of the quarterly probabilities from the solutions with the two factors',R['largest_probability_difference'],flush=True)
if args.law=='two':
    (base/(tag+'.json')).write_text(json.dumps(R,indent=2))
    np.savez(base/(tag+'.npz'),unrestricted=th_free,**thetas)
    sys.exit(0)
c = RESTRICTIONS["upper two thirds"][0]
m_, s_ = float(c @ x_loc), float(np.sqrt(c @ S_loc @ c))
h_loc = 0.9 * m_ - np.sqrt(0.19) * s_
pts, h, th = [], h_loc, th_upper
for step in range(10):
    th, ev, mult = solve_restricted(th, 0.9, [(c, h)], "90% threshold")
    pts.append((h, float(ev["KL"])))
    if abs(ev["KL"] / B - 1) < 1e-7:
        break
    if len(pts) == 1:
        dk = 2 * (0.9 * m_ - h) / s_ ** 2 * A_loc
        h = h + (ev["KL"] - B) / dk
    else:
        (h0, k0), (h1, k1) = pts[-2], pts[-1]
        if k1 == k0:
            break
        h = h1 - (k1 - B) * (h1 - h0) / (k1 - k0)
if abs(ev["KL"]/B-1)>1.e-7: raise ValueError('90 percent budget mismatch')
d = describe(th, ev, "90% threshold")
R["threshold_90"] = dict(nonlinear=float(h), local=float(h_loc), m=m_, s=s_, steps=len(pts), multipliers=mult, solution=d)
print(f"   => 90% threshold on the differential of the upper two thirds: {h:.5f} points per 1% (local {h_loc:.5f}); total time {time.time() - t0:.0f}s", flush=True)
(base/(tag+'.json')).write_text(json.dumps(R,indent=2))
np.savez(base/(tag+'.npz'),unrestricted=th_free,threshold_90=th,**thetas)
