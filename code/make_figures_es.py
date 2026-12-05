# -*- coding: utf-8 -*-
"""Regenera las figuras 1-4 del informe con etiquetas en español.
"""
import sys, os, json, glob, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ddalib import *

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': .25,
                     'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

R = [json.load(open(f, encoding='utf-8')) for f in sorted(glob.glob('results/seed*.json'))]
M = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob('cache/seed*.pkl'))]
NS = len(R)
names = list(R[0]['nominal'].keys())

COL = {'Static-Sunny': '#bdbdbd', 'Static-Rain': '#9e9e9e', 'Static-Storm': '#757575',
       'Random': '#d9d9d9', 'Paper replica (Q+fuzzy)': '#d62728',
       'Fuzzy-only (paper rules)': '#ff9896', 'Hand-tuned fuzzy': '#aec7e8',
       'Q-learning (state-corrected)': '#ffbb78', 'Fuzzy Q-learning': '#2ca02c',
       'GA-evolved fuzzy': '#1f77b4', 'FQL + GA (hybrid)': '#9467bd',
       'Myopic oracle (privileged)': '#ffffff'}

SHORT = {
    'Static-Sunny': 'Estático (soleado)',
    'Static-Rain': 'Estático (lluvia)',
    'Static-Storm': 'Estático (tormenta)',
    'Random': 'Aleatorio',
    'Paper replica (Q+fuzzy)': 'Réplica del artículo',
    'Fuzzy-only (paper rules)': 'Solo difuso (reglas del art.)',
    'Hand-tuned fuzzy': 'Difuso ajustado a mano',
    'Q-learning (state-corrected)': 'Q-learning (estado corregido)',
    'Fuzzy Q-learning': 'Fuzzy Q-learning (FQL)',
    'GA-evolved fuzzy': 'Difuso evolucionado por GA (GFS)',
    'FQL + GA (hybrid)': 'Híbrido FQL + GA',
    'Myopic oracle (privileged)': 'Oráculo (privilegiado)',
}
sh = lambda n: SHORT.get(n, n)


def arr(sc, n, key):
    return np.array([r[sc][n][key] for r in R])

os.makedirs('figures', exist_ok=True)

def save(fig, name):
    fig.savefig(f'figures/{name}.pdf')
    fig.savefig(f'figures/{name}.png', dpi=300)
    plt.close(fig)


# Figura 1: resultado principal
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.45, 1]))
order = ['Static-Sunny', 'Static-Rain', 'Static-Storm', 'Random',
         'Paper replica (Q+fuzzy)', 'Hand-tuned fuzzy', 'Q-learning (state-corrected)',
         'Fuzzy Q-learning', 'GA-evolved fuzzy', 'FQL + GA (hybrid)',
         'Myopic oracle (privileged)']
y = np.arange(len(order))[::-1]
for yi, n in zip(y, order):
    m, s = arr('nominal', n, 'tfh').mean(), arr('nominal', n, 'tfh').std(ddof=1)
    ax[0].barh(yi, m, xerr=s, color=COL[n], edgecolor='k', lw=.6,
               hatch='//' if 'oracle' in n else None, capsize=2)
    ax[0].text(m + s + .3, yi, f'{m:.1f}', va='center', fontsize=7)
ax[0].set_yticks(y)
ax[0].set_yticklabels([sh(n) for n in order], fontsize=6.8)
ax[0].set_xlabel('Horas de flow totales por sesión\n(media ± desv. est. en 10 semillas)', fontsize=7.5)
ax[0].set_xlim(0, 31)
ax[0].grid(axis='y', alpha=0)
fr = np.array([arr('nominal', n, 'frust').mean() for n in order])
bo = np.array([arr('nominal', n, 'bore').mean() for n in order])
ax[1].barh(y, fr, color='#d62728', label='Frustración ($p<0.4$)', edgecolor='k', lw=.4)
ax[1].barh(y, bo, left=fr, color='#1f77b4', label='Aburrimiento ($p>0.92$)', edgecolor='k', lw=.4)
ax[1].set_yticks(y)
ax[1].set_yticklabels([])
ax[1].set_xlabel('Fracción de horas de juego\nfuera de la zona de flow', fontsize=7.5)
ax[1].legend(fontsize=6.2, loc='lower right')
ax[1].grid(axis='y', alpha=0)
plt.tight_layout()
save(fig, 'fig1_main')

# Figura 2: robustez
fig, ax = plt.subplots(figsize=(3.5, 2.7))
scs = list(R[0].keys())
lab = ['nominal', r'$\kappa$=5', r'$\kappa$=12', 'ruido 0.15', r'$p^*$+0.1']
robust = {sc: {n: (arr(sc, n, 'tfh').mean(), arr(sc, n, 'tfh').std(ddof=1)) for n in names}
          for sc in R[0]}
for n, mk in (('Static-Rain', 's'), ('Paper replica (Q+fuzzy)', 'o'),
              ('Q-learning (state-corrected)', 'v'), ('Fuzzy Q-learning', '^'),
              ('GA-evolved fuzzy', 'D'), ('Myopic oracle (privileged)', 'x')):
    mu = [robust[sc][n][0] for sc in scs]
    sd = [robust[sc][n][1] for sc in scs]
    ax.errorbar(range(5), mu, yerr=sd, marker=mk, ms=4, lw=1, capsize=2, label=sh(n),
                color=COL[n] if n != 'Myopic oracle (privileged)' else 'k',
                ls='--' if 'oracle' in n else '-')
ax.set_xticks(range(5))
ax.set_xticklabels(lab, fontsize=7)
ax.set_ylabel('Horas de flow totales')
ax.legend(fontsize=5.2, ncol=2, loc='upper center', bbox_to_anchor=(.5, 1.30))
plt.tight_layout()
save(fig, 'fig2_robust')

# Figura 3: convergencia
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
sm = lambda x, w=60: np.convolve(x, np.ones(w) / w, mode='valid')
for key, lb, c in (('curve_q', 'Q-learning (estado corregido)', COL['Q-learning (state-corrected)']),
                   ('curve_fql', 'Fuzzy Q-learning', COL['Fuzzy Q-learning'])):
    C = np.array([sm(m[key]) for m in M])
    x = (np.arange(C.shape[1]) + 60) * 64 / 1000
    ax[0].plot(x, C.mean(0), color=c, label=lb)
    ax[0].fill_between(x, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=c, alpha=.25)
ax[0].set_xlabel('Sesiones simuladas (miles)')
ax[0].set_ylabel('TFH de entrenamiento (ε-greedy)')
ax[0].legend(fontsize=7)
for key, lb, c in (('ga_gfs', 'GA desde el diseño experto', COL['GA-evolved fuzzy']),):
    H = np.array([m[key] for m in M])
    x = (30 + np.arange(len(H[0])) * 30) * 160 / 1000
    ax[1].plot(x, H[:, :, 0].mean(0), color=c, label=lb + ' (mejor)')
    ax[1].fill_between(x, H[:, :, 0].mean(0) - H[:, :, 0].std(0),
                       H[:, :, 0].mean(0) + H[:, :, 0].std(0), color=c, alpha=.25)
    ax[1].plot(x, H[:, :, 1].mean(0), color=c, ls=':', label='media poblacional')
ax[1].axhline(np.mean([r['nominal']['Hand-tuned fuzzy']['tfh'] for r in R]),
              color='k', ls='--', lw=.8, label='diseño experto (prueba)')
ax[1].set_xlabel('Sesiones simuladas (miles)')
ax[1].set_ylabel('Aptitud de entrenamiento (TFH)')
ax[1].legend(fontsize=6.2)
plt.tight_layout()
save(fig, 'fig3_learning')

# Figura 4: pertenencias y superficies de control
g = M[0]['g_gfs']
gh = hand_genes()
gq = fql_to_genes(M[0]['q_fql'])
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
e = np.linspace(-.7, .3, 200)
cE = np.sort(E_LO + np.clip(g[N_X1:N_X1 + N_E], 0, 1))
mu = mu_partition(e, cE)
for i, nm in enumerate(['demasiado difícil', 'en objetivo', 'demasiado fácil']):
    ax[0].plot(e, mu[:, i], label=nm, lw=1.2)
ax[0].set_xlabel('e = éxito reciente − 0.7')
ax[0].set_ylabel('pertenencia')
ax[0].legend(fontsize=6)
ax[0].set_title('Pertenencias evolucionadas de e', fontsize=7.5)
wg = np.linspace(0, 1, 60)
eg = np.linspace(-.5, .3, 60)
WW, EE = np.meshgrid(wg, eg)
for a, (G, t) in zip(ax[1:], ((gh, 'Diseño experto'), (gq, 'Fuzzy Q-learning'), (g, 'Evolucionado por GA'))):
    f = GFS(G)
    o = np.zeros((WW.size, 10))
    o[:, 6] = WW.ravel()
    o[:, 1] = EE.ravel() + P_TARGET
    o[:, 2] = EE.ravel() + P_TARGET
    Z = (f.phi(o) @ f.cons.ravel()).reshape(WW.shape)
    cs = a.contourf(WW, EE, Z, levels=np.linspace(0, 1, 11), cmap='viridis')
    a.set_xlabel('clima previo w')
    a.set_title(t, fontsize=7.5)
ax[1].set_ylabel('e')
plt.colorbar(cs, ax=ax[3], label='dificultad objetivo d', fraction=.08)
plt.tight_layout()
save(fig, 'fig4_surfaces')

print('OK figuras en', os.path.abspath('figures'))
