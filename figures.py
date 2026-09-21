"""Four figures for the numerical appendix. Sober working-paper style."""
import numpy as np, json, warnings, os
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from model import *
from entropic import *

os.makedirs('figs', exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9, 'axes.titlesize': 9.5,
    'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.dpi': 150,
    'axes.linewidth': 0.7, 'lines.linewidth': 1.4})
BLU, GRI, ROS, VER = '#1f4e79', '#7f7f7f', '#a63d40', '#2e6e4e'

R = json.load(open('results.json'))
Rm = json.load(open('results_micro.json'))
RHO, NE, SR = R['rho'], R['NE'], R['sigma_r']
ss = steady_state()
masks8, _ = make_regions(ss['mu_end'], 8)
qb8 = qbar(ss['mu_end'], masks8)
J8 = np.load('J8.npy')

def level(Kc):
    g = 8 // Kc
    masksK = np.array([masks8[g*k:g*(k+1)].any(0) for k in range(Kc)])
    qbK = np.array([qb8[g*k:g*(k+1)].sum() for k in range(Kc)])
    JK = np.empty((H, T * (1 + Kc)))
    JK[:, :T] = J8[:, :T]
    for k in range(Kc):
        cols = sum(J8[:, T*(1+j):T*(2+j)] for j in range(g*k, g*(k+1)))
        JK[:, T*(1+k):T*(2+k)] = cols
    return masksK, qbK, JK

m4, qb4, J4 = level(4)
res4 = np.load('res4_final.npy')
tq = np.arange(H)

# ===================== F1: fake-news columns & confounding ================
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
cols = [J4[:, 0]] + [J4[:, T*(1+k)] for k in range(4)]
labs = ['$r$ (tasso)', '$\\delta_{A_1}$', '$\\delta_{A_2}$',
        '$\\delta_{A_3}$', '$\\delta_{A_4}$']
palette = [GRI, BLU, '#4f81bd', ROS, '#d99694']
for c, lb, co in zip(cols, labs, palette):
    cn = c / np.max(np.abs(c))
    ax[0].plot(tq, cn, label=lb, color=co,
               ls='--' if lb.startswith('$r$') else '-')
ax[0].axhline(0, color='k', lw=0.5)
ax[0].set_xlabel('trimestri'); ax[0].set_ylabel('risposta normalizzata')
ax[0].set_title('(a) colonne fake news, impulso in $t=0$')
ax[0].legend(ncol=2, frameon=False, loc='lower right')

# uniform tilt (K=1 injection) vs rate injection, both nonlinear paths
m1, _, _ = level(1)
r_agg = solve_path(ss, -0.005 * 0.8 ** np.arange(T), np.zeros((1, T)), m1)
dd = np.zeros((1, T)); dd[0] = 0.15 * 0.85 ** np.arange(T)
r_uni = solve_path(ss, np.zeros(T), dd, m1)
ca = float(r_agg @ r_uni / np.linalg.norm(r_agg) / np.linalg.norm(r_uni))
sgn = -1.0 if ca < 0 else 1.0
ax[1].plot(tq, r_agg / np.max(np.abs(r_agg)), color=GRI, ls='--',
           label='iniezione $r$')
ax[1].plot(tq, sgn * r_uni / np.max(np.abs(r_uni)), color=BLU,
           label='tilt uniforme ($K{=}1$), segno invertito')
ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_xlabel('trimestri'); ax[1].set_ylabel('residuo normalizzato')
ax[1].set_title('(b) confondimento sui soli momenti aggregati')
ax[1].annotate('$|\\cos\\angle| = %.3f$' % abs(ca), xy=(0.62, 0.86),
               xycoords='axes fraction', fontsize=9)
ax[1].legend(frameon=False, loc='lower right', fontsize=7.2)
fig.tight_layout()
fig.savefig('figs/F1_fakenews.pdf', bbox_inches='tight')
fig.savefig('figs/F1_fakenews.png', bbox_inches='tight')
plt.close(fig)
print('F1 done; cos(r, uniform tilt) =', round(ca, 4))

# ===================== F2: Imhof law vs Monte Carlo ========================
oinv4 = omega_inv_diag(qb4, SR, NE)
M4 = projection_matrix(J4, oinv4, RHO)
Qs4, Qt4 = quad_forms(M4, oinv4, 4)
b = 3
r0 = res4[0]
s_obs = float(r0 @ Qs4[b] @ r0 / (r0 @ Qt4 @ r0))
lmin_b, lmax_b, _ = capacity(Qs4[b], Qt4)
sg = np.linspace(1e-4, lmax_b * 0.999, 80)
p_curve = np.array([p_value(s, Qs4[b], Qt4) for s in sg])
p_obs = p_value(s_obs, Qs4[b], Qt4)
_, draws = mc_tail(s_obs, Qs4[b], Qt4, n_draws=400_000)
ds = np.sort(draws)
emp_s = ds
emp_p = 1.0 - np.arange(1, len(ds) + 1) / len(ds)

fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.plot(sg, p_curve, color=BLU, label='legge esatta (Imhof)')
sub = slice(0, len(emp_s), 400)
ax.plot(emp_s[sub], np.maximum(emp_p[sub], 1/len(ds)), color=ROS, ls=':',
        lw=1.2, label='coda empirica MC ($4{\\times}10^5$)')
ax.axvline(s_obs, color=GRI, lw=0.8, ls='--')
ax.scatter([s_obs], [p_obs], color='k', zorder=5, s=14)
ax.annotate('$s_{oss}=%.4f$\n$p=%.4f$' % (s_obs, p_obs),
            xy=(s_obs, p_obs), xytext=(s_obs * 1.6, p_obs * 2.0), fontsize=8)
ax.set_yscale('log'); ax.set_ylim(1e-7, 1.6)
ax.set_xlabel('quota $s$'); ax.set_ylabel('$p_k(s)=\\Pr(s_k(\\hat r)\\geq s)$')
ax.set_title('null direzionale, blocco $A_3$, iniezione aggregata ($K{=}4$)')
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig('figs/F2_imhof.pdf', bbox_inches='tight')
fig.savefig('figs/F2_imhof.png', bbox_inches='tight')
plt.close(fig)
print('F2 done; s_obs=%.4f p=%.5f' % (s_obs, p_obs))

# ===================== F3: confusion matrices S and P (K=4, agg) ==========
S = np.array(R['levels']['4']['S']); P = np.array(R['levels']['4']['P'])
labs5 = ['agg', '$A_1$', '$A_2$', '$A_3$', '$A_4$']
cmap = LinearSegmentedColormap.from_list('w2b', ['#ffffff', BLU])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
im0 = ax[0].imshow(S, cmap=cmap, vmin=0, vmax=1)
ax[0].set_title('(a) quote $S_{\\ell k}=s_k(r^{(\\ell)})$')
Plog = np.maximum(P, 1e-16)
im1 = ax[1].imshow(-np.log10(Plog), cmap=cmap, vmin=0, vmax=16)
ax[1].set_title('(b) $-\\log_{10}$ p-value $P_{\\ell k}$')
for a, Mx, fmt in [(ax[0], S, '%.2f'), (ax[1], P, None)]:
    a.set_xticks(range(5)); a.set_xticklabels(labs5)
    a.set_yticks(range(5)); a.set_yticklabels(labs5)
    a.set_xlabel('blocco $k$'); a.set_ylabel('iniezione $\\ell$')
    for i in range(5):
        a.add_patch(plt.Rectangle((i-.5, i-.5), 1, 1, fill=False,
                                  edgecolor=ROS, lw=1.4))
        for j in range(5):
            v = Mx[i, j]
            if fmt:
                txt = '%.2f' % v
            elif v < 1e-12:
                txt = '$<\\!10^{-12}$'
            elif v < 1e-3:
                txt = '%.0e' % v
            else:
                txt = '%.3f' % v
            dark = (S[i, j] if fmt else min(-np.log10(max(v, 1e-16))/16, 1)) > 0.55
            a.text(j, i, txt, ha='center', va='center', fontsize=6.5,
                   color='white' if dark else 'black')
fig.suptitle('matrice di confusione pre-dati, $K=4$, soli momenti aggregati',
             fontsize=9.5, y=1.0)
fig.tight_layout()
fig.savefig('figs/F3_confusione.pdf', bbox_inches='tight')
fig.savefig('figs/F3_confusione.png', bbox_inches='tight')
plt.close(fig)
print('F3 done')

# ===================== F4: resolution vs moment set ========================
Ks = [1, 2, 4, 8]
agg_m = [R['levels'][str(k)] for k in Ks]
mic_m = [Rm['levels'][str(k)] for k in Ks]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
x = np.arange(len(Ks)); w = 0.36
for off, src, lab, hatch in [(-w/2, agg_m, 'soli aggregati', ''),
                             (w/2, mic_m, 'aggregati + bottom 50%', '//')]:
    h = [max(min(m['margin']), 1e-6) for m in src]
    col = [VER if m['ok_u'] else ROS for m in src]
    bars = ax.bar(x + off, h, w, color=col, hatch=hatch, alpha=0.85,
                  edgecolor='white', label=lab)
    for xi, m, hh in zip(x + off, src, h):
        ax.text(xi, hh * 1.25, 'OK' if m['ok_u'] else 'NO', ha='center',
                fontsize=7, color=VER if m['ok_u'] else ROS, weight='bold')
ax.set_yscale('log'); ax.set_ylim(5e-7, 4)
ax.set_xticks(x); ax.set_xticklabels(['$K=%d$' % k for k in Ks])
ax.set_ylabel('margine minimo di attribuzione')
ax.set_title('risoluzione della famiglia annidata vs insieme dei momenti')
from matplotlib.patches import Patch
leg = [Patch(facecolor=GRI, alpha=.85, label='soli aggregati ($H{=}24$)'),
       Patch(facecolor=GRI, alpha=.85, hatch='//',
             label='aumentati ($H{=}24{+}12$)'),
       Patch(facecolor=VER, label='partizione risolta'),
       Patch(facecolor=ROS, label='attribuzione errata')]
ax.legend(handles=leg, frameon=False, fontsize=6.8, loc='upper right', ncol=2)
fig.tight_layout()
fig.savefig('figs/F4_risoluzione.pdf', bbox_inches='tight')
fig.savefig('figs/F4_risoluzione.png', bbox_inches='tight')
plt.close(fig)
print('F4 done')
print('all figures in figs/')
