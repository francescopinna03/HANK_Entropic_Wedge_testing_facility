"""Helper functions for the HANK incidence experiments."""
import numpy as np

def household_derivatives(m, ss, initial, rates, x):
    """Adjoints of the EGM and lottery recursions, with x and r independent.

    Each row corresponds to one date of unnormalised cohort consumption.
    Columns correspond to r, x and the cohort's row-stochastic transition path.
    Kernel derivatives are later projected onto feasible tangent spaces.
    """
    P, A, Z = m.PI0, m.AGRID, m.Y
    T, n, k = len(rates), len(A), len(Z)
    shape = T, n, k
    c, g, mu, post = [np.zeros(shape) for _ in range(4)]
    mu[0] = initial
    for t in reversed(range(T)):
        cn = c[t+1] if t+1 < T else ss['c']
        rn = rates[t+1] if t+1 < T else m.R_SS
        c[t], g[t] = m.egm_step(cn, ss['Pi'], rates[t], rn, x_t=x[t])
    for t in range(T):
        nxt, post[t] = m.forward_step(mu[t], g[t], ss['Pi'])
        if t+1 < T:
            mu[t+1] = nxt
    # Value at t of each future consumption date, holding the policies fixed.
    idx = np.arange(k)
    Pbar = np.zeros((T, T, k, k))
    v = np.zeros(shape)
    gbar = np.zeros((T, T, n, k))
    for t in reversed(range(T)):
        Pbar[:, t] = np.einsum('ai,haj->hij', post[t], v, optimize=True)
        expval = v @ P.T
        lo, w = m.young_weights(g[t])
        delta = expval[:, lo+1, idx] - expval[:, lo, idx]
        gbar[t] = mu[t] * delta / (A[lo+1]-A[lo])
        v = expval[:, lo, idx] + delta*w
        v[t] += c[t]

    rbar, xbar = np.zeros((T,T)), np.zeros((T,T))
    cbar = np.zeros(shape)
    for t in range(T):
        cn = c[t+1] if t+1 < T else ss['c']
        rn = rates[t+1] if t+1 < T else m.R_SS
        up = m.U_PRIME(cn)
        ev = up @ P.T
        ce = m.U_PRIME_INV(m.BETA*(1+rn)*ev)
        endog = (ce+A[:,None]-x[t]*Z)/(1+rates[t])
        if np.min(np.diff(endog,axis=0)) <= 0:
            raise ValueError('Non-monotone EGM grid')
        cbar[t] += mu[t]
        # np.interp is locally affine in the inverse-grid knots, with the
        # input slope evaluated on the current cell. Clipped policies are fixed.
        lo, w = m.young_weights(g[t])
        slope = (A[lo+1]-A[lo])/(endog[lo+1,idx]-endog[lo,idx])
        active = (g[t]>A[0]) & (g[t]<A[-1])
        adj = (cbar-gbar[t]) * slope * active
        gridbar = np.zeros_like(cbar)
        for z in range(k):
            # Histogram accumulation on the two neighbouring knots.
            for off, weight in ((0,1-w[:,z]), (1,w[:,z])):
                pos = (np.arange(T)[:,None]*n + lo[:,z]+off).ravel()
                gridbar[:,:,z] += np.bincount(pos,(adj[:,:,z]*weight).ravel(),
                                               minlength=T*n).reshape(T,n)
        cebar = gridbar/(1+rates[t])
        rbar[:,t] += (cbar*A[:,None]-cebar*endog).sum((1,2))
        xbar[:,t] += ((cbar-cebar)*Z).sum((1,2))
        evbar = -cebar*ce/m.GAMMA
        if t+1<T:
            rbar[:,t+1] += evbar.sum((1,2))/(1+rn)
        evbar /= ev
        Pbar[:,t] += np.einsum('hai,aj->hij',evbar,up,optimize=True)
        cbar = (evbar @ P)*(-m.GAMMA*up/cn)
    return rbar, xbar, Pbar, mu.sum(axis=1), float(np.sum(c[0]*mu[0]))
