"""Agrega resultados, estadística pareada, latencia, redundancia de Q y figuras."""
import json, glob, pickle, time
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ddalib import *

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150,
                     'axes.grid': True, 'grid.alpha': .25, 'font.family': 'DejaVu Sans'})
R = [json.load(open(f)) for f in sorted(glob.glob('results/seed*.json'))]
M = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob('cache/seed*.pkl'))]
NS = len(R); names = list(R[0]['nominal'].keys())
COL = {'Static-Sunny': '#bdbdbd', 'Static-Rain': '#9e9e9e', 'Static-Storm': '#757575', 'Random': '#d9d9d9',
       'Paper replica (Q+fuzzy)': '#d62728', 'Fuzzy-only (paper rules)': '#ff9896', 'Hand-tuned fuzzy': '#aec7e8',
       'Q-learning (state-corrected)': '#ffbb78', 'Fuzzy Q-learning': '#2ca02c', 'GA-evolved fuzzy': '#1f77b4',
       'FQL + GA (hybrid)': '#9467bd', 'Myopic oracle (privileged)': '#ffffff'}
SHORT = {'Paper replica (Q+fuzzy)': 'Paper replica', 'Fuzzy-only (paper rules)': 'Fuzzy-only (paper)', 'Q-learning (state-corrected)': 'Q-learning (fixed state)',
         'Myopic oracle (privileged)': 'Oracle (privileged)', 'FQL + GA (hybrid)': 'FQL+GA hybrid'}
sh = lambda n: SHORT.get(n, n)
def arr(sc, n, key): return np.array([r[sc][n][key] for r in R])
out = {}

# Tabla nominal + estadística pareada vs paper réplica
base = arr('nominal', 'Paper replica (Q+fuzzy)', 'tfh')
rows = []
for n in names:
    row = dict(name=n)
    for key in ('tfh', 'hours', 'flow', 'err', 'frust', 'bore', 'destroyed', 'skill_gain'):
        v = arr('nominal', n, key); row[key] = (v.mean(), v.std(ddof=1))
    v = arr('nominal', n, 'tfh'); dlt = v - base
    row['gain_pct'] = 100 * dlt.mean() / base.mean()
    row['p'] = wilcoxon(v, base).pvalue if np.any(dlt != 0) and n != 'Paper replica (Q+fuzzy)' else np.nan
    row['dz'] = dlt.mean() / dlt.std(ddof=1) if dlt.std() > 0 else np.nan
    rows.append(row)
out['table'] = rows
# comparaciones adicionales
def pair(a, b, sc='nominal'):
    d = arr(sc, a, 'tfh') - arr(sc, b, 'tfh'); return dict(mean=d.mean(), p=wilcoxon(a_ := arr(sc, a, 'tfh'), arr(sc, b, 'tfh')).pvalue, wins=int((d > 0).sum()))
out['pairs'] = {'GA vs FQL': pair('GA-evolved fuzzy', 'Fuzzy Q-learning'), 'GA vs hand': pair('GA-evolved fuzzy', 'Hand-tuned fuzzy'),
                'FQL vs Qlearn': pair('Fuzzy Q-learning', 'Q-learning (state-corrected)'), 'Hybrid vs GA': pair('FQL + GA (hybrid)', 'GA-evolved fuzzy'),
                'replica vs fuzzyonly': pair('Paper replica (Q+fuzzy)', 'Fuzzy-only (paper rules)'), 'GA vs Static-Rain': pair('GA-evolved fuzzy', 'Static-Rain'),
                'Qlearn vs replica': pair('Q-learning (state-corrected)', 'Paper replica (Q+fuzzy)')}
# robustez: % de TFH del oracle retenido
out['robust'] = {sc: {n: (arr(sc, n, 'tfh').mean(), arr(sc, n, 'tfh').std(ddof=1)) for n in names} for sc in R[0]}
out['robust_p'] = {sc: {n: wilcoxon(arr(sc, n, 'tfh'), arr(sc, 'Paper replica (Q+fuzzy)', 'tfh')).pvalue for n in ('GA-evolved fuzzy', 'FQL + GA (hybrid)', 'Fuzzy Q-learning')} for sc in R[0]}

# Redundancia de Q en el sistema del paper
sk = np.linspace(0, 2.5, 251); dev = []
for q in np.linspace(0, 2.5, 26):
    dev.append(np.abs(paper_fuzzy(sk, np.full_like(sk, q)) - paper_fuzzy(sk)))
dev = np.array(dev); out['redund'] = dict(max=float(dev.max()), mean=float(dev.mean()))
ranks = [np.corrcoef(paper_fuzzy(sk, np.full_like(sk, q)), paper_fuzzy(sk))[0, 1] for q in (.05, 1.5, 2.45)]
out['redund']['corr'] = [float(x) for x in ranks]

# Latencia (N=1, ms por decision, Python/NumPy)
mm = M[0]; lat = {}
for c in [PaperReplica(True), PaperReplica(False), GFS(hand_genes()), QTabCtrl(mm['Q']), FQLCtrl(mm['q_fql']), GFS(mm['g_gfs'])]:
    env = Env(sample_population(1, np.random.default_rng(0)), Params(), 1); c.reset(env); ts = []
    for rep in range(300):
        t0 = time.perf_counter(); c.act(env); ts.append(time.perf_counter() - t0)
    lat[c.name] = (1e3 * np.mean(ts), 1e3 * np.std(ts))
out['latency'] = lat

# Fig 1: resultado principal
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
order = ['Static-Sunny', 'Static-Rain', 'Static-Storm', 'Random', 'Paper replica (Q+fuzzy)', 'Hand-tuned fuzzy', 'Q-learning (state-corrected)',
         'Fuzzy Q-learning', 'GA-evolved fuzzy', 'FQL + GA (hybrid)', 'Myopic oracle (privileged)']
y = np.arange(len(order))[::-1]
for yi, n in zip(y, order):
    m, s = arr('nominal', n, 'tfh').mean(), arr('nominal', n, 'tfh').std(ddof=1)
    ax[0].barh(yi, m, xerr=s, color=COL[n], edgecolor='k', lw=.6, hatch='//' if 'oracle' in n else None, capsize=2)
    ax[0].text(m + s + .3, yi, f'{m:.1f}', va='center', fontsize=7)
ax[0].set_yticks(y); ax[0].set_yticklabels([sh(n) for n in order]); ax[0].set_xlabel('Total flow-hours per session (mean ± std over 10 seeds)')
ax[0].set_xlim(0, 31); ax[0].grid(axis='y', alpha=0)
fr = np.array([arr('nominal', n, 'frust').mean() for n in order]); bo = np.array([arr('nominal', n, 'bore').mean() for n in order])
ax[1].barh(y, fr, color='#d62728', label='Frustration (p<0.4)', edgecolor='k', lw=.4); ax[1].barh(y, bo, left=fr, color='#1f77b4', label='Boredom (p>0.92)', edgecolor='k', lw=.4)
ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlabel('Fraction of play hours out of the flow zone'); ax[1].legend(fontsize=6.5, loc='lower right'); ax[1].grid(axis='y', alpha=0)
plt.tight_layout(); plt.savefig('figures/fig1_main.pdf'); plt.savefig('figures/fig1_main.png'); plt.close()

# Fig 2: robustez
fig, ax = plt.subplots(figsize=(3.5, 2.7))
scs = list(R[0].keys()); lab = ['nominal', r'$\kappa$=5', r'$\kappa$=12', r'noise 0.15', r'$p^*$+0.1']
for n, mk in (('Static-Rain', 's'), ('Paper replica (Q+fuzzy)', 'o'), ('Q-learning (state-corrected)', 'v'), ('Fuzzy Q-learning', '^'), ('GA-evolved fuzzy', 'D'), ('Myopic oracle (privileged)', 'x')):
    mu = [out['robust'][sc][n][0] for sc in scs]; sd = [out['robust'][sc][n][1] for sc in scs]
    ax.errorbar(range(5), mu, yerr=sd, marker=mk, ms=4, lw=1, capsize=2, label=sh(n), color=COL[n] if n != 'Myopic oracle (privileged)' else 'k', ls='--' if 'oracle' in n else '-')
ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=7); ax.set_ylabel('Total flow-hours'); ax.legend(fontsize=5.8, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.28))
plt.tight_layout(); plt.savefig('figures/fig2_robust.pdf'); plt.savefig('figures/fig2_robust.png'); plt.close()

# Fig 3: convergencia con presupuesto equivalente
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
sm = lambda x, w=60: np.convolve(x, np.ones(w) / w, mode='valid')
for key, lb, c in (('curve_q', 'Q-learning (fixed state)', COL['Q-learning (state-corrected)']), ('curve_fql', 'Fuzzy Q-learning', COL['Fuzzy Q-learning'])):
    C = np.array([sm(m[key]) for m in M]); x = (np.arange(C.shape[1]) + 60) * 64 / 1000
    ax[0].plot(x, C.mean(0), color=c, label=lb); ax[0].fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=c, alpha=.25)
ax[0].set_xlabel('Simulated sessions (thousands)'); ax[0].set_ylabel('Training TFH (ε-greedy)'); ax[0].legend(fontsize=7)
for key, lb, c in (('ga_gfs', 'GA from expert design', COL['GA-evolved fuzzy']),):
    H = np.array([m[key] for m in M]); x = (30 + np.arange(len(H[0])) * 30) * 160 / 1000
    ax[1].plot(x, H[:, :, 0].mean(0), color=c, label=lb + ' (best)'); ax[1].fill_between(x, H[:, :, 0].mean(0) - H[:, :, 0].std(0), H[:, :, 0].mean(0) + H[:, :, 0].std(0), color=c, alpha=.25)
    ax[1].plot(x, H[:, :, 1].mean(0), color=c, ls=':', label='population mean')
ax[1].axhline(np.mean([r['nominal']['Hand-tuned fuzzy']['tfh'] for r in R]), color='k', ls='--', lw=.8, label='expert design (test)')
ax[1].set_xlabel('Simulated sessions (thousands)'); ax[1].set_ylabel('Training fitness (TFH)'); ax[1].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig('figures/fig3_learning.pdf'); plt.savefig('figures/fig3_learning.png'); plt.close()

# Fig 4: MFs y superficies de control
g = M[0]['g_gfs']; gh = hand_genes(); gq = fql_to_genes(M[0]['q_fql'])
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
e = np.linspace(-.7, .3, 200); cE = np.sort(E_LO + np.clip(g[N_X1:N_X1 + N_E], 0, 1)); mu = mu_partition(e, cE)
for i, nm in enumerate(['too hard', 'on target', 'too easy']):
    ax[0].plot(e, mu[:, i], label=nm, lw=1.2)
ax[0].set_xlabel('e = recent success − 0.7'); ax[0].set_ylabel('membership'); ax[0].legend(fontsize=6); ax[0].set_title('Evolved MFs of e', fontsize=7.5)
wg = np.linspace(0, 1, 60); eg = np.linspace(-.5, .3, 60); WW, EE = np.meshgrid(wg, eg)
for a, (G, t) in zip(ax[1:], ((gh, 'Expert design'), (gq, 'Fuzzy Q-learning'), (g, 'GA-evolved'))):
    f = GFS(G); o = np.zeros((WW.size, 10)); o[:, 6] = WW.ravel(); o[:, 1] = EE.ravel() + P_TARGET; o[:, 2] = EE.ravel() + P_TARGET
    Z = (f.phi(o) @ f.cons.ravel()).reshape(WW.shape)
    cs = a.contourf(WW, EE, Z, levels=np.linspace(0, 1, 11), cmap='viridis'); a.set_xlabel('previous weather w'); a.set_title(t, fontsize=7.5)
ax[1].set_ylabel('e'); plt.colorbar(cs, ax=ax[3], label='target difficulty d', fraction=.08)
plt.tight_layout(); plt.savefig('figures/fig4_surfaces.pdf'); plt.savefig('figures/fig4_surfaces.png'); plt.close()

# Fig 5: trayectorias
T = np.load('results/traj_seed0.npz')
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), sharex=True)
for n, ls in (('Paper replica (Q+fuzzy)', '-'), ('GA-evolved fuzzy', '-'), ('Myopic oracle (privileged)', '--')):
    c = COL[n] if 'oracle' not in n else 'k'
    s, w, p, al = (T[f'{n}|rapid|{k}'] for k in ('s', 'w', 'p', 'alive')); h = np.arange(len(s))
    ax[0].plot(h, s, color=c, ls=ls, label=sh(n)); ax[1].plot(h, w, color=c, ls=ls); ax[2].plot(h, p, color=c, ls=ls)
ax[0].set_ylabel('latent skill s'); ax[1].set_ylabel('weather w (difficulty)'); ax[2].set_ylabel('success prob. p'); ax[2].axhspan(.62, .78, color='g', alpha=.12)
for a in ax: a.set_xlabel('in-game hour')
ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig('figures/fig5_traj.pdf'); plt.savefig('figures/fig5_traj.png'); plt.close()

# Fig 6: heatmap por arquetipo
ar = ['Low skill', 'Mid skill', 'High skill', 'Rapid growth', 'Plateau']
H = np.array([[np.mean([r['nominal'][n]['tfh_arch'][a] for r in R]) for a in range(5)] for n in order])
fig, ax = plt.subplots(figsize=(3.5, 2.9)); im = ax.imshow(H, cmap='YlGnBu', aspect='auto'); ax.grid(False)
ax.set_xticks(range(5)); ax.set_xticklabels(ar, rotation=30, ha='right', fontsize=6.5); ax.set_yticks(range(len(order))); ax.set_yticklabels([sh(n) for n in order], fontsize=6.5)
for i in range(H.shape[0]):
    for j in range(5): ax.text(j, i, f'{H[i, j]:.1f}', ha='center', va='center', fontsize=6, color='w' if H[i, j] > H.max() * .6 else 'k')
plt.tight_layout(); plt.savefig('figures/fig6_arch.pdf'); plt.savefig('figures/fig6_arch.png'); plt.close()
out['arch'] = {n: H[i].tolist() for i, n in enumerate(order)}

# Fig 7: Q es (casi) irrelevante en el controlador del paper
fig, ax = plt.subplots(figsize=(3.5, 2.3))
ax.plot(sk, paper_fuzzy(sk), 'k', lw=3, alpha=.3, label='skill only (no Q)')
for q, c in ((.05, 'C0'), (1.5, 'C1'), (2.45, 'C3')): ax.plot(sk, paper_fuzzy(sk, np.full_like(sk, q)), c, lw=1, label=f'Q-total = {q}')
ax.set_xlabel('skill input'); ax.set_ylabel('weather output'); ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig('figures/fig7_redund.pdf'); plt.savefig('figures/fig7_redund.png'); plt.close()

json.dump(out, open('results/summary.json', 'w'), default=float, indent=1)
for r in rows: print(f"{r['name']:30s} TFH {r['tfh'][0]:6.2f}±{r['tfh'][1]:.2f} hrs {r['hours'][0]:5.1f} frust {r['frust'][0]:.2f} bore {r['bore'][0]:.2f} dest {r['destroyed'][0]:.2f} dS {r['skill_gain'][0]:.3f} gain {r['gain_pct']:+5.1f}% p={r['p']:.4f} dz={r['dz']:.2f}")
print(json.dumps(out['pairs'], indent=1, default=float)); print(out['redund']); print(out['latency']); print(out['robust_p'])
