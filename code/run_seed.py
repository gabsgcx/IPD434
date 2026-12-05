"""Entrena y evalúa todos los controladores para una semilla. Uso: python run_seed.py 0 1 2 ..."""
import sys, json, pickle, os, time
import numpy as np
from ddalib import *

BUDGET_EPISODES = 1575            # x64 jugadores = ~100.8k sesiones simuladas (Q-learning, FQL)
GA_POP, GA_GENS = 30, 20          # 30+20*30 = 630 evaluaciones x 160 jugadores = ~100.8k sesiones
HYB_EPISODES, HYB_GENS = 788, 9   # hibrido FQL->GA con presupuesto total equivalente
SCENARIOS = {'nominal': {}, 'kappa5': dict(kappa=5.0), 'kappa12': dict(kappa=12.0),
             'noise15': dict(noise=0.15), 'pstar+0.1': dict(pstar_shift=0.10)}

def build_controllers(k, models):
    c = [Static(0., 'Static-Sunny'), Static(.5, 'Static-Rain'), Static(1., 'Static-Storm'),
         RandomWeather(k), PaperReplica(True, seed=k), PaperReplica(False, seed=k)]
    hand = GFS(hand_genes(), 'Hand-tuned fuzzy')
    ql = QTabCtrl(models['Q']); ql.name = 'Q-learning (state-corrected)'
    fq = FQLCtrl(models['q_fql']); fq.name = 'Fuzzy Q-learning'
    gfs = GFS(models['g_gfs'], 'GA-evolved fuzzy'); hyb = GFS(models['g_hyb'], 'FQL + GA (hybrid)')
    return c + [hand, ql, fq, gfs, hyb, OracleMyopic()]

def run(k):
    out = f'results/seed{k}.json'
    if os.path.exists(out): return
    t0 = time.time(); P = Params()
    trp = sample_population(160, np.random.default_rng(1000 + k), P)
    fit = lambda g: rollout(GFS(g), trp, P, 2000 + k).metrics()['tfh'].mean()
    Q, cq = train_qtab(P, 10 + k, BUDGET_EPISODES)
    q, cf = train_fql(P, 20 + k, BUDGET_EPISODES)
    g_gfs, h_gfs = run_ga(fit, np.random.default_rng(30 + k), GA_POP, GA_GENS, seed_genes=hand_genes())
    q_h, cfh = train_fql(P, 40 + k, HYB_EPISODES)
    g_hyb, h_hyb = run_ga(fit, np.random.default_rng(50 + k), GA_POP, HYB_GENS, seed_genes=fql_to_genes(q_h))
    models = dict(Q=Q, q_fql=q, g_gfs=g_gfs, g_hyb=g_hyb, q_hyb=q_h, curve_q=cq, curve_fql=cf,
                  ga_gfs=h_gfs, ga_hyb=h_hyb, curve_fql_h=cfh)
    pickle.dump(models, open(f'cache/seed{k}.pkl', 'wb'))
    res = {}
    for sc, kw in SCENARIOS.items():
        Ps = Params(**kw); tep = sample_population(300, np.random.default_rng(5000 + k), Ps)
        res[sc] = {}
        for c in build_controllers(k, models):
            m = rollout(c, tep, Ps, 6000 + k).metrics()
            d = {key: float(v.mean()) for key, v in m.items()}
            d['tfh_arch'] = [float(m['tfh'][tep['arch'] == a].mean()) for a in range(5)]
            res[sc][c.name] = d
    if k == 0:   # trayectorias para figuras
        tep = sample_population(300, np.random.default_rng(5000), P); tr = {}
        for c in build_controllers(0, models):
            env = rollout(c, tep, P, 6000, record=True)
            for a, an in ((3, 'rapid'), (0, 'low')):
                i = int(np.where(tep['arch'] == a)[0][0]); T = len(env.traj)
                for key in ('s', 'w', 'p', 'alive'):
                    tr[f'{c.name}|{an}|{key}'] = np.array([env.traj[t][key][i] for t in range(T)])
        np.savez('results/traj_seed0.npz', **tr)
    json.dump(res, open(out, 'w'))
    print(f'seed {k} listo en {time.time()-t0:.0f}s; GFS nominal TFH={res["nominal"]["GA-evolved fuzzy"]["tfh"]:.2f}', flush=True)

if __name__ == '__main__':
    t0 = time.time()
    for k in map(int, sys.argv[1:]):
        if time.time() - t0 > 200: print('stop por tiempo'); break
        run(k)
