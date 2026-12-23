# Economic descriptors of the toy economy, used in the note on the code.

import json, os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from scipy.stats import norm
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from model import *
from exact import *
from plotstyle import BLU, GRI, ROS, legend_below, save

RESULTS = ROOT / 'results'

DEC, AMP, HB = 0.85, 0.15, 12
DR_INJ = -0.005 * 0.8 ** np.arange(T)

if '--incidence' in sys.argv:
    inc = CALIBRATIONS[CALIBRATION]['incidence']
    nu, points = inc['curvature'], np.array(inc['points'])
    OUT, STEP = RESULTS / 'results_incidence.json', 2.0
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ss = steady_state()
    y0 = incidence_moments(ss, nu)
    ref = np.array(results[inc['reference']]['covariances']) if 'reference' in inc else y0[:3]
    a = points / ref
    res = dict(beta=BETA, discount_rate=float(-4.0 * np.log(BETA)), interest_rate=float(4.0 * np.log(1.0 + R_SS)), covariances=y0[:3].tolist(),
               incidence=float(a @ y0[:3]), components=(a * y0[:3]).tolist(), assets=float(y0[3]), limit_share=float(y0[4]),
               debt_share=float(ss['mu'][AGRID < 0.0].sum()), mpc=float(y0[5]), durations=[], accounts={})
    print('%s | beta %.6f, annual discount rate %.2f%%, interest rate %.2f%% | assets %.4f, at the limit %.3f, in debt %.3f, quarterly MPC %.3f'
          % (CALIBRATION, BETA, 100 * res['discount_rate'], 100 * res['interest_rate'], y0[3], y0[4], res['debt_share'], y0[5]))
    print('covariances with marginal utility (prices, returns, wages) %s | incidence %.2f points %s' % (np.round(y0[:3], 5), res['incidence'], np.round(a * y0[:3], 2)))
    p0 = 1.0 - PI0[0, 0]
    for years in [2.0, 2.5, 3.5, 4.0, 5.0]:
        Pi = tilted_Pi(np.full(NA, 1.0 / (4.0 * years * p0) - 1.0))
        yf = incidence_moments(steady_state(Pi_ss=Pi, policy=(ss['c'], ss['g'])), nu)
        yr = incidence_moments(steady_state(Pi_ss=Pi), nu)
        b = calibrate_beta(ss['A'], lo=0.95, hi=1.0 / (1.0 + R_SS) - 1e-4, tol=1e-8, Pi_ss=Pi)
        yc = incidence_moments(steady_state(beta=b, Pi_ss=Pi), nu)
        res['durations'].append(dict(years=years, frozen=float(a @ yf[:3]), reopt=float(a @ yr[:3]), recalibrated=float(a @ yc[:3]),
                                     components_reopt=(a * yr[:3]).tolist(), components_recalibrated=(a * yc[:3]).tolist(),
                                     discount_rate_recalibrated=float(-4.0 * np.log(b))))
        print('duration %.1f years | incidence: frozen %.2f, reopt %.2f, recalibrated %.2f %s (discount rate %.2f%%)'
              % (years, a @ yf[:3], a @ yr[:3], a @ yc[:3], np.round(a * yc[:3], 2), -400.0 * np.log(b)))
    for K in [1, 2, 4]:
        masks, _ = make_regions(ss['mu_end'], K)
        w = second_order_weights(masks, ss)
        blocks = [(k, z) for k in range(K) for z in range(NZ) if w[k, z] > 1e-12]
        wv = np.array([w[k, z] for (k, z) in blocks])
        res['accounts'][str(K)] = {}
        for name, reopt in [('frozen', False), ('reopt', True)]:
            J = stationary_jacobian(ss, masks, blocks, nu, reopt)
            S = a @ J[:3]
            acc = conclusion_account(S, J[3:], wv, blocks, K)
            cost = STEP ** 2 / (2.0 * acc['G'])
            acc.update(sensitivities=S.tolist(), cost=float(cost), household_years=float(2.0 * norm.ppf(0.9) ** 2 / (4.0 * cost)))
            res['accounts'][str(K)][name] = acc
            print('K=%d %-6s | G %.0f | cost of %.0f points %.2e per household and quarter, %.0f household-years | region shares %s | R2 on assets, limit share, MPC %.3f %s'
                  % (K, name, acc['G'], STEP, cost, acc['household_years'], np.round(acc['region_shares'], 3), acc['r2'], np.round(acc['r2_single'], 3)))
    results[CALIBRATION] = res
    json.dump(results, open(OUT, 'w'), indent=1)
    sys.exit(0)

if '--survey' in sys.argv:
    from itertools import product
    from scipy.optimize import least_squares
    from data import table
    AREA, FIRST, SKIP, HORIZON, EDGE, OWN, OUT = 'EA11', 31, [40], 4, 0.08, 40, RESULTS / 'results_survey.json'
    NAMES = dict(all='all households', l0='without sufficient liquidity', l1='with sufficient liquidity')
    ss = steady_state()
    end = ss['mu_end']
    masks, shares = liquidity_regions(end)
    states = dict(all=end.sum(0), l0=end[masks[0]].sum(0) / shares[0], l1=end[masks[1]].sum(0) / shares[1])
    ratio = Y[None, :] / Y[:, None]
    fall, rise = ratio <= 1.0 - EDGE, ratio >= 1.0 + EDGE
    years = lambda D: float(2.0 * norm.ppf(0.9) ** 2 / (4.0 * D))
    binary = lambda a, b: float(a * np.log(a / b) + (1.0 - a) * np.log((1.0 - a) / (1.0 - b)))

    def matrix(risk, mean):
        return tilted_Pi(np.full(NA, risk), np.full(NA, mean))[0]

    def tails(Q, w):
        Qh = np.linalg.matrix_power(Q, HORIZON)
        return np.array([100.0 * w @ (Qh * fall).sum(1), 100.0 * w @ (Qh * rise).sum(1)])

    def entropy(Q, w):
        return float(w @ np.sum(np.where(Q > 0.0, Q * np.log(np.where(Q > 0.0, Q, 1.0) / PI0), 0.0), axis=1))

    def coordinates(down, up, down_base, up_base):
        odds = (up / up_base) / (down / down_base)
        mean = (odds - 1.0) / (odds + 1.0)
        return float((down / down_base) / (1.0 - mean) - 1.0), float(mean)

    M, L = table('survey_microdata'), table('survey_labour')
    area, group, wave = np.array(M['area']), np.array(M['group']), M['wave']
    res = dict(calibration=CALIBRATION, area=AREA, first_wave=FIRST, skipped=SKIP, liquidity_share=float(shares[0]), limit_share=float(end[0].sum()), near_limit_share=float(end[(AGRID > A_MIN) & (AGRID - A_MIN < 0.005)].sum()), groups={}, labour={})
    print('%s | households with assets below one month of average income %.3f, at the borrowing limit %.3f, with positive assets below 0.5 percent of average quarterly income %.3f | survey %s from wave %d without %s'
          % (CALIBRATION, res['liquidity_share'], res['limit_share'], res['near_limit_share'], AREA, FIRST, SKIP))
    for g in ['all', 'l0', 'l1']:
        m = (area == AREA) & (group == g) & (wave >= FIRST) & ~np.isin(wave, SKIP)
        stated = np.array([M['down_8'][m].mean(), M['up_8'][m].mean()])
        w = states[g]
        fit = least_squares(lambda x: tails(matrix(x[0], x[1]), w) - stated, [0.0, 0.0], bounds=([-0.99, -0.99], [2.0, 0.99]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        risk, mean = fit.x
        D = entropy(matrix(risk, mean), w)
        res['groups'][g] = dict(waves=int(m.sum()), share=float(M['share'][m].mean()), stated=stated.tolist(), reference=tails(PI0, w).tolist(), risk=float(risk), mean=float(mean), residual=float(np.abs(fit.fun).max()),
                                entropy=D, quadratic=float(0.5 * w @ (1.0 - np.diag(PI0)) * (risk ** 2 + mean ** 2)), household_years=years(D))
        print('%-28s | share in the survey %.3f | fall and rise of %d percent or more over a year: reference %.1f %.1f, stated %.1f %.1f | to coincide: all changes of state times %.2f, rises times %.2f, falls times %.2f | relative entropy %.4f per household and quarter (quadratic %.4f) | %.0f household-years'
              % (NAMES[g], res['groups'][g]['share'], round(100 * EDGE), *res['groups'][g]['reference'], *stated, 1.0 + risk, 1.0 + mean, 1.0 - mean, D, res['groups'][g]['quadratic'], years(D)))
    quintile = np.array([q[0] for q in income_groups(ss)])
    bands = [('q%d' % (j + 1), quintile[j]) for j in range(5)] + [('low', quintile[:2].sum(0)), ('high', quintile[2:].sum(0))]
    res['cells'] = {}
    for g, mask in zip(['without', 'with'], masks):
        for name, band in bands:
            w = end[mask].sum(0) * band
            res['cells'][g + '_' + name] = dict(share=float(w.sum()), reference=tails(PI0, w / w.sum()).tolist())
    print('fall and rise of %d percent or more over a year in the reference, by liquidity and by quintile of earnings, with the two lowest and the three highest quintiles | %s'
          % (round(100 * EDGE), ' | '.join('%s %.1f %.1f' % (k, *v['reference']) for k, v in res['cells'].items())))
    paths = np.array(list(product(range(NZ), repeat=4)))
    income = Y[paths].sum(1)
    past = states['all'][paths[:, 0]] * PI0[paths[:, 0], paths[:, 1]] * PI0[paths[:, 1], paths[:, 2]] * PI0[paths[:, 2], paths[:, 3]]

    def annual(Q):
        out = np.zeros(2)
        for z in range(NZ):
            here = paths[:, 3] == z
            ahead = Q[z, paths[:, 0]] * Q[paths[:, 0], paths[:, 1]] * Q[paths[:, 1], paths[:, 2]] * Q[paths[:, 2], paths[:, 3]]
            growth = income[None, :] / income[here][:, None]
            mass = past[here][:, None] * ahead[None, :]
            out += 100.0 * np.array([mass[growth <= 1.0 - EDGE].sum(), mass[growth >= 1.0 + EDGE].sum()])
        return out

    res['annual'] = dict(reference=annual(PI0).tolist(), no_change=annual(np.eye(NZ)).tolist())
    print('income of the next four quarters over the last four, all households | reference %.1f %.1f | with no change of state expected %.1f %.1f | stated %.1f %.1f'
          % (*res['annual']['reference'], *res['annual']['no_change'], *res['groups']['all']['stated']))
    larea, lgroup, lwave = np.array(L['area']), np.array(L['group']), L['wave']
    use = (larea == AREA) & (lwave >= FIRST) & ~np.isnan(L['loss_stated']) & ~np.isnan(L['loss_within_3']) & ~np.isnan(L['finding_within_3'])
    rate = {g: {k: float(L[k][use & (lgroup == g)].mean()) / 100.0 for k in ['unemployment', 'loss_stated', 'finding_stated', 'loss_3', 'loss_within_3', 'exit_within_3', 'finding_3', 'finding_within_3']} for g in NAMES}
    res['labour'] = dict(waves=sorted(int(t) for t in lwave[use & (lgroup == 'all')]), groups={})
    print('employment and unemployment over three months, %s, %d quarterly waves from %d to %d' % (AREA, len(res['labour']['waves']), res['labour']['waves'][0], res['labour']['waves'][-1]))
    for g in NAMES:
        r, a = rate[g], rate['all']
        out = dict(r)
        for name, down, up in [('within', 'loss_within_3', 'finding_within_3'), ('after', 'loss_3', 'finding_3')]:
            risk, mean = coordinates(r[down], r[up], a[down], a[up])
            D = (1.0 - r['unemployment']) * binary(r[down], a[down]) + r['unemployment'] * binary(r[up], a[up])
            out['common_' + name] = dict(risk=risk, mean=mean, entropy=D, household_years=years(D) if D > 0.0 else None)
        for name, down in [('stated', 'loss_within_3'), ('stated_wide', 'exit_within_3')]:
            risk, mean = coordinates(r['loss_stated'], r['finding_stated'], r[down], r['finding_within_3'])
            D = (1.0 - r['unemployment']) * binary(r[down], r['loss_stated']) + r['unemployment'] * binary(r['finding_within_3'], r['finding_stated'])
            out[name] = dict(risk=risk, mean=mean, entropy=D, detection_error=float(norm.cdf(-np.sqrt(OWN * D / 2.0))))
        res['labour']['groups'][g] = out
        c = out['common_within']
        print('%-28s | unemployed in the labour force %.1f | job loss within three months: stated %.1f, unemployed %.2f, unemployed or out of the labour force %.2f | job finding within three months: stated %.1f, employed %.1f'
              % (NAMES[g], 100 * r['unemployment'], 100 * r['loss_stated'], 100 * r['loss_within_3'], 100 * r['exit_within_3'], 100 * r['finding_stated'], 100 * r['finding_within_3']))
        if g != 'all':
            print('%-28s | realised against a process common to all households: all changes of state times %.2f, rises times %.2f, falls times %.2f | relative entropy %.4f per household and quarter | %.0f household-years'
                  % ('', 1.0 + c['risk'], 1.0 + c['mean'], 1.0 - c['mean'], c['entropy'], c['household_years']))
        for name, label in [('stated', 'stated against realised'), ('stated_wide', 'stated against realised with the exits from the labour force')]:
            q = out[name]
            print('%-28s | %s: all changes of state times %.2f, rises times %.2f, falls times %.2f | relative entropy %.4f per household and quarter | detection error with %d quarters of one household %.2f'
                  % ('', label, 1.0 + q['risk'], 1.0 + q['mean'], 1.0 - q['mean'], q['entropy'], OWN, q['detection_error']))
    pairs = dict(reference_income={g: res['groups'][g]['reference'] for g in NAMES}, stated_income={g: res['groups'][g]['stated'] for g in NAMES},
                 stated_employment={g: [rate[g]['loss_stated'], rate[g]['finding_stated']] for g in NAMES}, realised_employment={g: [rate[g]['loss_within_3'], rate[g]['finding_within_3']] for g in NAMES})
    res['relative'] = {k: {g: coordinates(*v[g], *v['all']) for g in ['l0', 'l1']} for k, v in pairs.items()}
    print('each group against all households, change of risk and of expected income growth')
    for k, v in res['relative'].items():
        print('%-28s | without sufficient liquidity %+.2f %+.2f | with sufficient liquidity %+.2f %+.2f' % (k.replace('_', ', '), *v['l0'], *v['l1']))
    HE, STEP, LATER = 4, 1e-4, 3
    path = DEC ** np.arange(T)
    CHANGES = ['income risk, without liquidity', 'income risk, with liquidity', 'expected income growth, without liquidity', 'expected income growth, with liquidity']

    def readings(regions, c, size, perceived_only=False):
        d = np.zeros((2, 2, T))
        d[c // 2, c % 2] = size * path
        x = solve_path(ss, np.zeros(T), d[0], regions, drift_paths=d[1], expect=dict(groups=list(regions), He=HE, h=HORIZON, edge=EDGE), perceived_only=perceived_only)
        return x[H:].reshape(2, 4, HE) / size

    def approximation(regions, c):
        linear = readings(regions, c, STEP)
        exact = [readings(regions, c, size) for size in [AMP, -AMP]]
        return [max(float(np.linalg.norm((x - linear)[:, rows]) / np.linalg.norm(x[:, rows])) for x in exact) for rows in [[0, 1], [2], [3]]]

    res['responses'] = dict(decay=DEC, quarters=[0, LATER], changes=CHANGES, rows=['risk', 'expected income', 'point forecast', 'share'], known={}, perceived={}, approximation={})
    print('stated probabilities in the model by liquidity, response in quarters 0 and %d to a change of 1 percent that decays by %d percent per quarter | readings of risk and of expected income in percent, point forecast and share of the group in points' % (LATER, round(100 * (1.0 - DEC))))
    for c, change in enumerate(CHANGES):
        for name, label, only in [('known', 'perceived and actual', False), ('perceived', 'perceived only', True)]:
            x = 0.01 * readings(masks, c, STEP, only)[:, :, [0, LATER]]
            res['responses'][name][change] = x.tolist()
            print('%-42s | %-20s | %s' % (change if not only else '', label, ' | '.join('%s: risk %+.2f %+.2f, expected income %+.2f %+.2f, forecast %+.3f %+.3f, share %+.3f %+.3f' % (g, *x[j].ravel()) for j, g in enumerate(['without', 'with']))))
    for name, label, regions in [('one_month', 'one month of average income', masks), ('limit', 'the borrowing limit', liquidity_regions(end, 0.0)[0])]:
        res['responses']['approximation'][name] = {change: approximation(regions, c) for c, change in enumerate(CHANGES)}
        print('error of the linear approximation for changes of %d percent in either direction, groups divided at %s | on the two readings, the point forecast and the share | %s'
              % (round(100 * AMP), label, ' | '.join('%s %.2f %.2f %.2f' % (change, *res['responses']['approximation'][name][change]) for change in CHANGES)))
    json.dump(res, open(OUT, 'w'), indent=1)
    sys.exit(0)

ss = steady_state()
mu, c, mu_end = ss['mu'], ss['c'], ss['mu_end']
out = {}

# steady state
eps = 1e-4
mpc = np.empty_like(c)
for z in range(NZ):
    # a transfer eps raises cash on hand by eps, i.e. assets by eps/(1+r)
    mpc[:, z] = (np.interp(AGRID + eps / (1.0 + R_SS), AGRID, c[:, z])
                 - c[:, z]) / eps
out['steady_state'] = dict(
    C=ss['C'], A=ss['A'], A_over_quarterly_income=ss['A'] / float(Y.mean()),
    mass_constraint=float(mu[0].sum()),
    mass_constraint_low_high=[float(x) for x in mu[0]],
    avg_quarterly_mpc=float(np.sum(mu * mpc)))

# quartiles
# beginning-of-period quartiles for MPC and wealth shares

ma = mu.sum(1); cum = np.cumsum(ma)
cuts = [0] + [int(np.searchsorted(cum, q)) + 1 for q in (0.25, 0.5, 0.75)] + [NA]
W = float(np.sum(mu * AGRID[:, None]))
m4, _ = make_regions(mu_end, 4)
qb4 = qbar(mu_end, m4)
quart = []
for k in range(4):
    sl = slice(cuts[k], cuts[k + 1])
    mk = float(mu[sl].sum())
    ek = mu_end[m4[k]]
    idx = np.where(m4[k])[0]
    quart.append(dict(
        mass_bop=mk,
        mpc=float(np.sum(mu[sl] * mpc[sl]) / mk),
        wealth_share=float(np.sum(mu[sl] * AGRID[sl, None]) / W),
        mass_eop=float(ek.sum()),
        high_state_share_eop=float(ek[:, 1].sum() / ek.sum()),
        a_range_eop=[float(AGRID[idx[0]]), float(AGRID[idx[-1]])],
        qbar=float(qb4[k])))
out['quartiles'] = quart

# responses to the injections
resp = {}
for k in range(4):
    dd = np.zeros((4, T)); dd[k] = AMP * DEC ** np.arange(T)
    resp['tilt_A%d' % (k + 1)] = solve_path(ss, np.zeros(T), dd, m4)
resp['rate_cut'] = solve_path(ss, DR_INJ, np.zeros((4, T)), m4)
out['responses_pp'] = {key: v.tolist() for key, v in resp.items()}

# rate / uniform churn confounding
m1, _ = make_regions(mu_end, 1)
em = np.cumsum(ma) <= 0.5 + 1e-12   # bottom-50% as in run_micro.py
rr = solve_path(ss, DR_INJ, np.zeros((1, T)), m1, extra_mask=em, Hb=HB)
dd = np.zeros((1, T)); dd[0] = AMP * DEC ** np.arange(T)
ru = solve_path(ss, np.zeros(T), dd, m1, extra_mask=em, Hb=HB)
cosang = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
out['confounding'] = dict(
    cos_aggregate_only=cosang(rr[:H], ru[:H]),
    cos_bottom50_block=cosang(rr[H:], ru[H:]),
    cos_augmented=cosang(rr, ru),
    rate_cut_aggregate=rr[:H].tolist(), uniform_churn_aggregate=ru[:H].tolist(),
    rate_cut_bottom50=rr[H:].tolist(), uniform_churn_bottom50=ru[H:].tolist())

json.dump(out, open(RESULTS / 'results_economics.json', 'w'), indent=1)

# figure F0
tq = np.arange(H)
fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.1))
styles = [BLU, '#4f81bd', ROS, '#d99694']
for k in range(4):
    hs = quart[k]['high_state_share_eop']
    ax[0].plot(tq, resp['tilt_A%d' % (k + 1)][:H], color=styles[k],
               label='$Q_%d$, %d%% high income' % (k + 1, round(100 * hs)))
ax[0].axhline(0, color='k', lw=0.5)
ax[0].set_xlabel('quarters'); ax[0].set_ylabel('aggregate consumption, pp')
ax[0].set_title('(a) churn in one wealth quartile')
legend_below(ax[0], ncol=2, gap=0.27)
ax[1].plot(tq, rr[:H], color=GRI, ls='--', label='rate cut')
ax[1].plot(tq, ru[:H], color=BLU, label='uniform increase in churn')
ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_xlabel('quarters'); ax[1].set_ylabel('aggregate consumption, pp')
ax[1].set_title('(b) rate cut and uniform churn')
legend_below(ax[1], ncol=1, gap=0.27)
fig.tight_layout(w_pad=2.0)
save(fig, 'F0_economy')

print(json.dumps(out['steady_state'], indent=1))
for k, q in enumerate(quart):
    print('Q%d' % (k + 1), {a: (round(b, 3) if isinstance(b, float) else
                               [round(x, 3) for x in b]) for a, b in q.items()})
print({a: round(b, 3) for a, b in out['confounding'].items()
       if a.startswith('cos')})
