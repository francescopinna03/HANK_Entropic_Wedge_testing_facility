import numpy as np, json, warnings, time, sys
warnings.filterwarnings('ignore')
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from model import *
from entropic import *
from closure import ge_transition, consumption_jacobians, aggregate_consumption
from channels import *

RESULTS = ROOT / 'results'

CLOSURE = sys.argv[sys.argv.index('--closure') + 1] if '--closure' in sys.argv else 'aiyagari'
HANK = CLOSURE == 'hank'
EXPECT = '--expectations' in sys.argv
GROUPS = sys.argv[sys.argv.index('--groups') + 1] if '--groups' in sys.argv else 'wealth'
SIGMA_DATA = [float(v) for v in sys.argv[sys.argv.index('--sigma') + 1].split(',')] if '--sigma' in sys.argv else None
AGGREGATE = '--aggregate' in sys.argv
SUFFIX = '' if CALIBRATION == 'lab' else '_' + CALIBRATION

NE = int(sys.argv[sys.argv.index('--households') + 1]) if '--households' in sys.argv else 8000
SIGMA = 0.0025
DEC = 0.85
AMP = 0.15
HB = 12
DR_INJ = -0.005 * 0.8 ** np.arange(T)
DB_INJ = 0.005 * 0.8 ** np.arange(T)
PATH = AMP * DEC ** np.arange(T)

t_all = time.time()
ss = steady_state()
mu_a = ss['mu'].sum(1)
em = np.cumsum(mu_a) <= 0.5 + 1e-12
EM = None if AGGREGATE else em
NB = 0 if AGGREGATE else HB
masks8, _ = make_regions(ss['mu_end'], 8)
qs8 = qbar_states(ss['mu_end'], masks8)
qb8 = qbar(ss['mu_end'], masks8)
EPS_INJ = -0.0025 * 0.8 ** np.arange(T)


if not HANK:
    t0 = time.time()
    Jy8, JA8, y0, A0 = pe_jacobians_states(ss, masks8, extra_mask=em, Hb=HB)
    print('state-specific Jacobians at K=8 built in %.1fs, %d columns' % (time.time() - t0, Jy8['d'].shape[1] + 2 * T))
    results = dict(NE=NE, sigma=SIGMA, amp=AMP, dec=DEC, baseline_gap=float(np.abs(y0).max()))

    masks4, _ = make_regions(ss['mu_end'], 4)
    d2 = np.zeros((4, T)); d2[1] = PATH
    d3 = np.zeros((4, NZ, T)); d3[1, 0] = PATH; d3[1, 1] = PATH
    results['symmetric_reconstruction_gap'] = float(np.abs(solve_path(ss, np.zeros(T), d2, masks4) - solve_path(ss, np.zeros(T), d3, masks4)).max())
    Jy4, _ = aggregate_states(Jy8, JA8, 4)
    sym_cols = sum(Jy4['d'][:H, (1*NZ+z)*T:(1*NZ+z+1)*T] for z in range(NZ))
    d2c = np.zeros((4, T)); d2c[1, 5] = 1e-4
    ref = (solve_path(ss, np.zeros(T), d2c, masks4) - solve_path(ss, np.zeros(T), np.zeros((4, T)), masks4)) / 1e-4
    results['symmetric_column_gap'] = float(np.abs(sym_cols[:, 5] - ref).max() / np.abs(ref).max())
    print('symmetric deformation reconstructed: path gap %.1e, Jacobian column gap %.1e'
          % (results['symmetric_reconstruction_gap'], results['symmetric_column_gap']))


def injections(masksK, blocks, closure, with_micro):
    Kc = masksK.shape[0]
    extra = em if with_micro else None
    def run(dr_or_db, dd):
        if closure == 'pe':
            return solve_path(ss, dr_or_db, dd, masksK, extra_mask=extra, Hb=HB)
        return ge_transition(ss, dr_or_db, dd, masksK, JA8['r'], extra_mask=extra, Hb=HB)[0]
    agg = DR_INJ if closure == 'pe' else DB_INJ
    out = [run(agg, np.zeros((Kc, NZ, T)))]
    for (k, z) in blocks:
        dd = np.zeros((Kc, NZ, T)); dd[k, z] = PATH
        out.append(run(np.zeros(T), dd))
    chan = []
    for k in range(Kc):
        if sum(1 for (kk, z) in blocks if kk == k) < NZ:
            continue
        for name, sign in [('persistence', 1.0), ('mean', -1.0)]:
            dd = np.zeros((Kc, NZ, T)); dd[k, 0] = PATH; dd[k, 1] = sign * PATH
            chan.append((k, name, run(np.zeros(T), dd)))
    return np.array(out), chan


def calibrate_rho(J, oinv, res):
    lo, hi = -4.0, 10.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        M = projection_matrix(J, oinv, 10 ** mid)
        f = np.mean([1 - np.linalg.norm(r - J @ (M @ r)) / np.linalg.norm(r) for r in res])
        if f < 0.95: lo = mid
        else: hi = mid
    return 10 ** hi


def attribution(res, Qs, Qt):
    caps = np.array([capacity(Q, Qt)[1] for Q in Qs])
    U = np.array([[(r @ Q @ r) / (r @ Qt @ r) for Q in Qs] for r in res]) / caps
    att = U.argmax(1)
    margin = np.array([np.sort(u)[-1] - np.sort(u)[-2] for u in U])
    return caps, U, att, margin


if HANK:
    t0 = time.time()
    EXP = dict(groups=income_groups(ss) if GROUPS == 'income' else list(make_regions(ss['mu_end'], 4)[0]), He=HB, h=4) if EXPECT else None
    Jy8h, JC8h, y0h, C0h = consumption_jacobians(ss, masks8, extra_mask=EM, Hb=HB, with_drift=True, expect=EXP)
    print('HANK consumption Jacobians with drift at K=8 built in %.1fs' % (time.time() - t0))
    results = dict(closure=CLOSURE, calibration=CALIBRATION, NE=NE, sigma=SIGMA, amp=AMP, dec=DEC, expectations=EXPECT, groups=GROUPS, sigma_data=SIGMA_DATA, aggregate=AGGREGATE)

    def data_precision(ny):
        s_c, s_e, phi = SIGMA_DATA
        n_c = H + NB
        Sig = np.zeros((ny, ny))
        Sig[:H, :H] = s_c ** 2 * horizon_correlation(H, phi)
        Sig[H:n_c, H:n_c] = s_c ** 2 * horizon_correlation(NB, phi)
        for g in range((ny - n_c) // HB):
            Sig[n_c + g * HB:n_c + (g + 1) * HB, n_c + g * HB:n_c + (g + 1) * HB] = s_e ** 2 * horizon_correlation(HB, phi)
        return np.linalg.inv(Sig)

    def approximation_error(res, lin, labels):
        nC = H + NB
        parts = dict(aggregate=list(range(H)))
        if NB:
            parts['poorer_half'] = list(range(H, nC))
        for g in range((res.shape[1] - nC) // (2 * HB)):
            parts.setdefault('expected_income', []).extend(range(nC + 2 * g * HB, nC + (2 * g + 1) * HB))
            parts.setdefault('expected_income_sd', []).extend(range(nC + (2 * g + 1) * HB, nC + (2 * g + 2) * HB))
        return {p: {s: float(np.linalg.norm(res[l][i] - lin[l][i]) / np.linalg.norm(res[l][i])) for l, s in enumerate(labels)} for p, i in parts.items()}

    def hank_level(Kc, cond, agg):
        g = 8 // Kc
        masksK = np.array([masks8[g*k:g*(k+1)].any(0) for k in range(Kc)])
        qbK = np.array([qb8[g*k:g*(k+1)].sum() for k in range(Kc)])
        JyK, JCK = aggregate_consumption(Jy8h, JC8h, Kc)
        J, Gr = hank_channel_matrix(ss, JyK, JCK, cond, agg)
        return masksK, np.concatenate([qbK, qbK]), J, JCK, Gr

    def naming_design(Kc, s_cons=0.2, power=0.80, alpha=0.05):
        from scipy.stats import norm
        masksK, _ = make_regions(ss['mu_end'], Kc)
        JyK, JCK = aggregate_consumption(Jy8h, JC8h, Kc)
        Jt, op, maps = hank_jacobian(ss, JyK, JCK, True)
        Gr = JyK['r']
        nC = H + NB
        nE = Jt.shape[0] - nC
        zpow = norm.ppf(1 - alpha) + norm.ppf(power)
        sig = {}
        for chan in ['p', 'd']:
            for k in range(Kc):
                dd = np.zeros((Kc, T)); dm = None
                if chan == 'p':
                    dd[k] = PATH
                else:
                    dm = np.zeros((Kc, T)); dm[k] = PATH
                m, dr, pi, Yp, it, res = hank_transition(ss, np.zeros(T), dd, masksK, JCK, extra_mask=EM, Hb=HB, drift=dm, expect=EXP)
                sig[(chan, k)] = m - Gr @ dr

        def dist(sp, sds, sE):
            w = np.concatenate([np.full(nC, 1 / s_cons), np.full(nE, 1 / sE) if sE else np.zeros(nE)])
            A = np.array(sds).T * w[:, None]
            b = sp * w
            coef = np.linalg.lstsq(A, b, rcond=None)[0]
            r = b - A @ coef
            return float(np.sqrt(r @ r))

        grid = np.logspace(-2, 1, 91)[::-1]
        out = []
        for k in range(Kc):
            sp = sig[('p', k)]
            sds = [sig[('d', j)] for j in range(Kc)]
            d0 = dist(sp, sds, None)
            se = next((float(x) for x in grid if dist(sp, sds, x) >= zpow), None)
            out.append(dict(region=k + 1, distance_consumption_only=d0, required_se_expectations=se,
                            impact_dE_persistence=sp[nC:nC + nE:2 * HB].tolist(), impact_dE_drift=sig[('d', k)][nC:nC + nE:2 * HB].tolist()))
            print('[naming] K=%d region %d: distance with consumption only (SE %.1f) %.2f | required SE on expectation moments for %d%% power: %s'
                  % (Kc, k + 1, s_cons, d0, int(100 * power), ('%.2f%%' % se) if se else 'none in grid'))
        return out

    def hank_analyze(Kc, cond, agg, rho):
        masksK, qbK, J, JCK, Gr = hank_level(Kc, cond, agg)
        agg_path = DB_INJ if agg == 'beta' else EPS_INJ
        res, labels = hank_channel_injections(ss, masksK, JCK, Gr, cond, agg, agg_path, PATH, extra_mask=EM, Hb=HB, expect=EXP)
        lin = [J[:, l * T:(l + 1) * T] @ (PATH if l else agg_path) for l in range(len(labels))]
        oinv = omega_inv_diag(qbK, SIGMA, NE)
        M = projection_matrix(J, oinv, data_precision(J.shape[0]) if SIGMA_DATA else rho)
        Qs, Qt = quad_forms(M, oinv, 2 * Kc)
        caps = np.array([capacity(Q, Qt)[1] for Q in Qs])
        U = np.array([[(r @ Q @ r) / (r @ Qt @ r) for Q in Qs] for r in res]) / caps
        out = channel_attribution(U, Kc, labels)
        out.update(K=Kc, conditioned=cond, aggregate=agg, rho=float(rho), labels=labels, caps=caps.tolist(), approximation=approximation_error(res, lin, labels),
                   info=[dict(I=float(0.5 * r @ Qt @ r), dep=dep(0.5 * r @ Qt @ r)) for r in res])
        return out

    for agg in ['eps', 'beta']:
        for cond in [False, True]:
            tag = '%s_%s' % (agg, 'conditioned' if cond else 'raw')
            masks4, qb4, J4, JC4, Gr4 = hank_level(4, cond, agg)
            res4, _ = hank_channel_injections(ss, masks4, JC4, Gr4, cond, agg, DB_INJ if agg == 'beta' else EPS_INJ, PATH, extra_mask=EM, Hb=HB, expect=EXP)
            rho = float('nan') if SIGMA_DATA else calibrate_rho(J4, omega_inv_diag(qb4, SIGMA, NE), res4)
            results[tag] = {}
            for Kc in [1, 2, 4]:
                t0 = time.time()
                L = hank_analyze(Kc, cond, agg, rho)
                results[tag][str(Kc)] = L
                print('[%s] K=%d rho=%.1f | block ok=%s region ok=%s channel ok=%s margin %.3f | errors %s [%.1fs]'
                      % (tag, Kc, rho, L['ok_block'], L['ok_region'], L['ok_channel'], L['margin'], L['errors'] if L['errors'] else '-', time.time() - t0))
                print('    linear approximation error (agg, P, D) | ' + ' | '.join('%s %s' % (p, ' '.join('%.3f' % max(v for s, v in e.items() if s[0] == c) for c in 'aPD')) for p, e in L['approximation'].items()))
    if EXPECT:
        results['naming'] = {str(Kc): naming_design(Kc) for Kc in [1, 2, 4]}
    json.dump(results, open(RESULTS / ('results_channels_hank%s%s%s%s%s.json' % (SUFFIX, '_expectations' if EXPECT else '', '_income' if GROUPS == 'income' else '', '_aggregate' if AGGREGATE else '', '_n%d' % NE if '--households' in sys.argv else '')), 'w'), indent=1)
    print('TOTAL %.1fs' % (time.time() - t_all))
    sys.exit(0)


def analyze(Kc, closure, with_micro):
    JyK, JAK = aggregate_states(Jy8, JA8, Kc)
    g = 8 // Kc
    masksK = np.array([masks8[g*k:g*(k+1)].any(0) for k in range(Kc)])
    qsK = np.array([qs8[g*k:g*(k+1)].sum(0) for k in range(Kc)])
    blocks = kept_blocks(qsK)
    if closure == 'pe':
        J = pe_matrix(JyK, blocks)
    else:
        J = ge_matrix(JyK, JAK, blocks, with_micro)
    if not with_micro:
        J = J[:H]
    nb = len(blocks)
    oinv = omega_inv_diag(np.array([qsK[k, z] for (k, z) in blocks]), SIGMA, NE)
    res, chan = injections(masksK, blocks, closure, with_micro)
    rho = calibrate_rho(J, oinv, res)
    M = projection_matrix(J, oinv, rho)
    Qs, Qt = quad_forms(M, oinv, nb)
    assert np.allclose(sum(Qs), Qt)
    caps, U, att, margin = attribution(res, Qs, Qt)
    groups = region_groups(blocks, Kc)
    Qr = [Qs[0]] + [sum(Qs[b] for b in grp) for grp in groups]
    target_region = [0] + [1 + k for (k, z) in blocks]
    capr, Ur, attr, marginr = attribution(res, Qr, Qt)
    chan_res = np.array([c[2] for c in chan]) if chan else np.zeros((0, J.shape[0]))
    chan_out = []
    if len(chan):
        _, Uc, attc, marginc = attribution(chan_res, Qr, Qt)
        for i, (k, name, r) in enumerate(chan):
            u = M @ r
            share_mean = channel_split(u, blocks, Kc)[k]
            I_tot = 0.5 * r @ Qt @ r
            chan_out.append(dict(region=int(k), channel=name, att_region=int(attc[i]), ok=bool(attc[i] == 1 + k),
                                 margin=float(marginc[i]), mean_share_of_correction=share_mean,
                                 I=float(I_tot), dep=dep(I_tot)))
    info = [dict(I=float(0.5 * r @ Qt @ r), dep=dep(0.5 * r @ Qt @ r)) for r in res]
    return dict(K=Kc, closure=closure, with_micro=with_micro, rho=float(rho),
                blocks=[[int(k), int(z)] for (k, z) in blocks], qb=[float(qsK[k, z]) for (k, z) in blocks],
                state_caps=caps.tolist(), state_att=att.tolist(), state_ok=bool(np.all(att == np.arange(nb + 1))),
                state_margin=margin.tolist(),
                region_caps=capr.tolist(), region_att=attr.tolist(),
                region_ok=bool(np.all(attr == np.array(target_region))), region_margin=marginr.tolist(),
                channels=chan_out, info=info)


for closure in ['pe', 'ge']:
    for with_micro in [False, True]:
        tag = '%s_%s' % (closure, 'augmented' if with_micro else 'aggregate')
        results[tag] = {}
        for Kc in [1, 2, 4, 8]:
            t0 = time.time()
            L = analyze(Kc, closure, with_micro)
            results[tag][str(Kc)] = L
            ch = ' '.join('%d%s:%s' % (c['region'] + 1, c['channel'][0], 'ok' if c['ok'] else 'X') for c in L['channels'])
            print('[%s] K=%d blocks=%d | state ok=%s min margin %.3g | region ok=%s min margin %.3g | channels %s [%.1fs]'
                  % (tag, Kc, len(L['blocks']), L['state_ok'], min(L['state_margin']), L['region_ok'],
                     min(L['region_margin']), ch, time.time() - t0))

json.dump(results, open(RESULTS / 'results_channels.json', 'w'), indent=1)
print('TOTAL %.1fs' % (time.time() - t_all))
