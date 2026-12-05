"""
ddalib.py -- Simulador y controladores para Ajuste Dinamico de Dificultad (DDA)
Extension del paper Damastuti et al. (IEEE Access 2024), IPD434 Soft Computing.
Solo NumPy. Todas las reglas económicas son SUPUESTOS EXPLÍCITOS (el paper no las publica).
"""
import numpy as np, time

T_MAX = 48          # horas de juego máximas por sesion
ARCH = ['low', 'mid', 'high', 'rapid', 'plateau']   # escenarios 1-10 del paper
P_TARGET = 0.70     # tasa de éxito objetivo definida por el diseñador (observable)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Params:
    """Parámetros del simulador (nominales). Se perturban en el experimento de robustez."""
    def __init__(self, **kw):
        self.kappa = 8.0        # pendiente éxito vs (habilidad - desafío)
        self.noise = 0.05       # sigma del ruido de rendimiento
        self.h0 = 0.02          # riesgo base de abandono por hora
        self.h1 = 0.15          # riesgo extra por salirse de la zona de flow
        self.flow_sigma = 0.20
        self.pstar_shift = 0.0  # sesgo de preferencia de la población (desajuste de modelo)
        for k, v in kw.items():
            setattr(self, k, v)


def sample_population(n, rng, params=None):
    """Jugadores sintéticos heterogéneos: 5 arquetipos (low, mid, high, rapid growth, plateau)."""
    shift = 0.0 if params is None else params.pstar_shift
    arch = np.arange(n) % 5
    s0 = np.zeros(n); eta = np.zeros(n); cap = np.full(n, 2.0)
    u = lambda a, b: rng.uniform(a, b, n)
    m = arch == 0; s0[m] = u(.10, .30)[m]; eta[m] = u(.010, .020)[m]
    m = arch == 1; s0[m] = u(.40, .60)[m]; eta[m] = u(.010, .020)[m]
    m = arch == 2; s0[m] = u(.70, .90)[m]; eta[m] = u(.005, .015)[m]
    m = arch == 3; s0[m] = u(.20, .40)[m]; eta[m] = u(.040, .070)[m]
    m = arch == 4; s0[m] = u(.40, .60)[m]; eta[m] = u(.020, .030)[m]; cap[m] = (s0 + u(.05, .12))[m]
    pstar = np.clip(rng.uniform(.62, .78, n) + shift, .3, .95)   # preferencia latente (no observable)
    return dict(arch=arch, s0=s0, eta=eta, cap=cap, pstar=pstar)


class Env:
    """Entorno de gestión de flota pesquera, vectorizado sobre N jugadores.
    Salida del controlador: dificultad objetivo d in [0,1]; clima w = 0.5*w_prev + 0.5*d (Ec. 6 del paper)."""

    def __init__(self, pop, params, noise_seed):
        self.P = params
        self.pop = pop
        N = self.N = len(pop['s0'])
        rng = np.random.default_rng(noise_seed)
        self.eps = rng.standard_normal((T_MAX, N))     # números aleatorios comunes (CRN)
        self.us = rng.random((T_MAX, N))
        self.uq = rng.random((T_MAX, N))
        self.s = pop['s0'].copy()
        self.w = np.zeros(N)
        self.money = np.full(N, 30.0)
        self.L = np.zeros(N, dtype=int)
        self.hp = np.full(N, 100.0)
        self.alive = np.ones(N, bool)
        self.t = 0
        self.ema_f = np.full(N, .5); self.ema_s = np.full(N, .5)
        self.succ_last = np.full(N, .5); self.dmg_last = np.zeros(N); self.destr_ema = np.zeros(N)
        self.tfh = np.zeros(N); self.hours = np.zeros(N); self.abs_err = np.zeros(N)
        self.frust = np.zeros(N); self.bore = np.zeros(N); self.destroyed = np.zeros(N)
        self.s_start = pop['s0'].copy()
        self.traj = []

    # observables (lo que el juego realmente puede ver)
    def hmax(self, L=None):
        L = self.L if L is None else L
        return 100.0 * (1 + 0.2 * L)

    def obs(self):
        hf = self.hp / self.hmax()
        return np.stack([self.succ_last, self.ema_f, self.ema_s, hf,
                         np.clip(self.money / 200, 0, 1), self.L / 5, self.w,
                         self.dmg_last, np.full(self.N, self.t / T_MAX), self.destr_ema], 1)

    # dinámica
    def step(self, d, record=False):
        P, pop, t = self.P, self.pop, self.t
        d = np.clip(d, 0, 1)
        w = 0.5 * self.w + 0.5 * d
        self.w = w
        # gestión económica (reglas del jugador simulado)
        hmax = self.hmax()
        need = self.hp / hmax < 0.5
        rep = np.where(need, np.minimum(hmax - self.hp, self.money / 0.4), 0.0)
        self.hp = self.hp + rep; self.money = self.money - 0.4 * rep
        upc = 60.0 * (self.L + 1)
        up = (~need) & (self.money >= upc) & (self.L < 5)
        self.money = self.money - up * upc; self.L = self.L + up
        self.hp = self.hp + up * 20.0
        hmax = self.hmax()
        # viaje de pesca
        hf = self.hp / hmax
        rho = 0.6 * hf + 0.4 * np.minimum(1, self.money / 100)
        a = self.s + 0.25 * (rho - 0.5) + P.noise * self.eps[t]
        p = sigmoid(P.kappa * (a - w))
        succ = self.us[t] < p
        income = succ * 8.0 * (1 + w) * (1 + 0.3 * self.L)
        dmg = np.where(succ, 0.03 * (0.5 + w), 0.10 + 0.30 * w) * hmax
        self.hp = self.hp - dmg; self.money = self.money + income
        destroyed = self.hp <= 0
        self.money = np.where(destroyed, self.money * 0.5, self.money)
        self.L = np.where(destroyed, np.maximum(self.L - 1, 0), self.L)
        hmax2 = self.hmax()
        self.hp = np.where(destroyed, hmax2, self.hp)
        # flow y abandono
        f = np.exp(-(p - pop['pstar']) ** 2 / (2 * P.flow_sigma ** 2))
        al = self.alive
        r = f * al
        hazard = P.h0 + P.h1 * (1 - f) ** 2 + 0.12 * destroyed
        quit_ = self.uq[t] < hazard
        # métricas
        self.tfh += r; self.hours += al
        self.abs_err += al * np.abs(p - pop['pstar'])
        self.frust += al * (p < 0.4); self.bore += al * (p > 0.92); self.destroyed += al * destroyed
        if record:
            self.traj.append(dict(s=self.s.copy(), w=w.copy(), p=p.copy(), alive=al.copy(), f=f.copy()))
        # crecimiento de habilidad (zona de desarrollo proximal)
        self.s = self.s + al * pop['eta'] * (1 - self.s) * np.exp(-(w - self.s - 0.05) ** 2 / (2 * 0.2 ** 2)) * (self.s < pop['cap'])
        # observables
        self.ema_f = .6 * self.ema_f + .4 * succ; self.ema_s = .88 * self.ema_s + .12 * succ
        self.succ_last = succ.astype(float); self.dmg_last = dmg / hmax
        self.destr_ema = .8 * self.destr_ema + .2 * destroyed
        self.alive = al & ~quit_
        self.t += 1
        return r

    def metrics(self):
        h = np.maximum(self.hours, 1)
        return dict(tfh=self.tfh.copy(), hours=self.hours.copy(), flow=self.tfh / h,
                    err=self.abs_err / h, frust=self.frust / h, bore=self.bore / h,
                    destroyed=self.destroyed.copy(), skill_gain=self.s - self.s_start)


def rollout(ctrl, pop, params, noise_seed, record=False):
    env = Env(pop, params, noise_seed)
    ctrl.reset(env)
    for _ in range(T_MAX):
        if not env.alive.any():
            break
        env.step(ctrl.act(env), record=record)
    return env


N_X1, N_E, E_LO = 5, 3, -0.7
N_GENES = N_X1 + N_E + N_X1 * N_E
LEVELS = np.linspace(0, 1, 7)          # acciones discretas de dificultad (Q-learning / FQL)

# Controladores
class Static:
    def __init__(self, level, name=None):
        self.level = level; self.name = name or f'Static-{level}'
    def reset(self, env): pass
    def act(self, env): return np.full(env.N, self.level)


class RandomWeather:
    name = 'Random'
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def reset(self, env): pass
    def act(self, env): return self.rng.choice([0., .5, 1.], env.N)


def trap(x, a, b, c, d):
    """Funcion trapezoidal generica (a<=b<=c<=d), admite hombros (a==b o c==d)."""
    x = np.asarray(x, float)
    up = np.where(b > a, (x - a) / max(b - a, 1e-9), (x >= a).astype(float))
    dn = np.where(d > c, (d - x) / max(d - c, 1e-9), (x <= d).astype(float))
    return np.clip(np.minimum(up, dn), 0, 1)

# MFs reconstruidas de la Fig. 4 del paper
SKILL_MF = dict(low=(0, 0, .25, 1), avg=(.25, 1, 1.75, 2.25), high=(1.75, 2.25, 2.5, 99))
Q_MF = dict(low=(0, 0, .1, 1), mid=(0, 1, 2, 2.5), high=(2, 2.5, 2.5, 99))
WEATHER_OF_SKILL = np.array([0., .5, 1.])     # Tabla 4: el clima depende SOLO de la habilidad


def paper_fuzzy(skill_in, q_in=None):
    """Sugeno orden 0 con las 9 reglas de la Tabla 4. Si q_in=None, ablacion 'solo habilidad'."""
    ms = np.stack([trap(skill_in, *SKILL_MF[k]) for k in ('low', 'avg', 'high')], -1)
    if q_in is None:
        W = ms
        return (W * WEATHER_OF_SKILL).sum(-1) / np.maximum(W.sum(-1), 1e-9)
    mq = np.stack([trap(q_in, *Q_MF[k]) for k in ('low', 'mid', 'high')], -1)
    W = np.minimum(mq[:, :, None], ms[:, None, :])           # (N,3q,3s), regla (q,s) -> clima(s)
    return (W * WEATHER_OF_SKILL[None, None, :]).sum((1, 2)) / np.maximum(W.sum((1, 2)), 1e-9)


class PaperReplica:
    """Reconstruccion del sistema del paper: Q-learning tabular indexado SOLO por el clima (3 estados),
    20 iteraciones aleatorias por hora sobre una copia del barco + controlador Sugeno de la Tabla 4."""
    def __init__(self, use_q=True, iters=20, alpha=.1, gamma=.9, seed=0):
        self.use_q = use_q; self.iters = iters; self.alpha = alpha; self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.name = 'Paper replica (Q+fuzzy)' if use_q else 'Fuzzy-only (paper rules)'

    def reset(self, env):
        self.Q = self.rng.uniform(0, .1, (env.N, 3, 4))    # init pseudoaleatoria, como el paper
        self.N = env.N

    def _learn(self, env):
        N, rng = env.N, self.rng
        idx = np.arange(N)
        c = env.w; wb = np.abs(c[:, None] - np.array([0, .5, 1.])[None]).argmin(1)
        m = env.money.copy(); hp = env.hp.copy(); L = env.L.copy()
        for _ in range(self.iters):
            act = rng.integers(0, 4, N); hmax = 100.0 * (1 + .2 * L); r = np.zeros(N)
            so = act == 0                                    # SetOut
            succ = rng.random(N) < sigmoid(8 * (0.5 - c))
            hp = np.where(so & ~succ, hp - (.10 + .30 * c) * hmax, hp)
            r = np.where(so, .05 + np.where(succ, .1, -.1), r)
            dead = so & (hp <= 0); r = np.where(dead, -.7, r); hp = np.where(dead, hmax, hp)
            rp = act == 1                                    # Repair
            amt = np.where(rp, np.minimum(np.minimum(hmax - hp, m / .4), 20.), 0.)
            hp = hp + amt; m = m - .4 * amt; r = np.where(rp & (amt > 0), .01, r)
            upc = 60.0 * (L + 1); upm = (act == 2) & (m >= upc) & (L < 5)   # Upgrade
            m = m - upm * upc; L = L + upm; r = np.where(upm, .01, r)
            q = self.Q[idx, wb, act]
            self.Q[idx, wb, act] = q + self.alpha * (r + self.gamma * self.Q[idx, wb].max(1) - q)
        return wb

    def act(self, env):
        o = env.obs(); skill = 2.5 * o[:, 2]
        if not self.use_q:
            return paper_fuzzy(skill)
        wb = self._learn(env)
        qtot = np.clip(self.Q[np.arange(env.N), wb].sum(1), 0, 2.5)
        return paper_fuzzy(skill, qtot)


class OracleMyopic:
    """Cota de referencia con informacion PRIVILEGIADA (habilidad y preferencia reales)."""
    name = 'Myopic oracle (privileged)'
    def reset(self, env): pass
    def act(self, env):
        hf = env.hp / env.hmax(); rho = .6 * hf + .4 * np.minimum(1, env.money / 100)
        a = env.s + .25 * (rho - .5); ps = env.pop['pstar']
        c_star = a - np.log(ps / (1 - ps)) / env.P.kappa
        return np.clip(2 * c_star - env.w, 0, 1)            # compensa el suavizado 0.5/0.5


def run_ga(fitness, rng, pop_size=32, gens=25, n_genes=N_GENES, seed_genes=None, log=None):
    """GA de codificacion real: torneo k=3, BLX-0.3, mutacion gaussiana, elitismo 2."""
    P = rng.random((pop_size, n_genes))
    if seed_genes is not None:
        P[0] = seed_genes                 # inyecta el diseno de experto como individuo inicial
    fit = np.array([fitness(g) for g in P]); hist = []
    for gen in range(gens):
        hist.append((fit.max(), fit.mean()))
        el = np.argsort(-fit)[:2]; new = [P[i].copy() for i in el]
        sig = 0.15 * (1 - gen / gens) + 0.02
        while len(new) < pop_size:
            ia = max(rng.integers(0, pop_size, 3), key=lambda i: fit[i]); ib = max(rng.integers(0, pop_size, 3), key=lambda i: fit[i])
            a, b = P[ia], P[ib]
            if rng.random() < .9:
                lo, hi = np.minimum(a, b), np.maximum(a, b); dd = hi - lo
                ch = rng.uniform(lo - .3 * dd, hi + .3 * dd)
            else:
                ch = a.copy()
            mk = rng.random(n_genes) < .12
            ch = np.clip(ch + mk * rng.normal(0, sig, n_genes), 0, 1)
            new.append(ch)
        P = np.array(new); fit = np.array([fitness(g) for g in P])
        if log: log(gen, fit.max(), fit.mean())
    hist.append((fit.max(), fit.mean()))
    return P[fit.argmax()], np.array(hist)



# Sistema difuso Sugeno evolucionable (GFS)


def mu_partition(x, centers):
    """Particion de Ruspini triangular con hombros (suma 1 en todo el universo)."""
    m = len(centers); out = np.empty(x.shape + (m,))
    for i in range(m):
        e = np.zeros(m); e[i] = 1
        out[..., i] = np.interp(x, centers, e)
    return out


def err_signal(o):
    """Error de desafio observable: exito medio reciente - tasa objetivo (positivo = juego demasiado facil)."""
    return 0.5 * (o[:, 1] + o[:, 2]) - P_TARGET


class GFS:
    """Controlador difuso Sugeno de orden 0, 5x3 = 15 reglas (producto como 'y').
    Entradas: x1 = clima previo (5 terminos) y e = error de exito (3 terminos).
    23 genes: 5 centros MF de x1, 3 de e, 15 consecuentes singleton en [0,1]."""
    def __init__(self, genes, name='GFS'):
        g = np.asarray(genes, float)
        self.c1 = np.sort(np.clip(g[:N_X1], 0, 1))
        self.ce = np.sort(E_LO + np.clip(g[N_X1:N_X1 + N_E], 0, 1))
        self.cons = np.clip(g[N_X1 + N_E:], 0, 1).reshape(N_X1, N_E)
        self.name = name

    def reset(self, env): pass

    def phi(self, o):
        m1 = mu_partition(o[:, 6], self.c1); me = mu_partition(err_signal(o), self.ce)
        return (m1[:, :, None] * me[:, None, :]).reshape(len(o), -1)     # (N,15), suma 1

    def act(self, env):
        return self.phi(env.obs()) @ self.cons.ravel()


def hand_genes():
    """Diseno de experto (sin aprendizaje): centros uniformes; consecuente = clima previo + ajuste segun error."""
    c1 = np.linspace(0, 1, N_X1)
    ge = (np.array([-.3, 0., .2]) - E_LO)
    cons = np.clip(c1[:, None] + np.array([-.25, 0., .25])[None], 0, 1)
    return np.concatenate([c1, ge, cons.ravel()])


# Q-learning clasico (tabular) con estado corregido 
W_EDGES = np.array([.25, .5, .75]); E_EDGES = np.array([-.35, -.12, .05, .18])
N_STATES = 4 * 5 * 2

def discretize(o):
    """Estado Markoviano discreto: (clima previo, error de exito, salud baja/alta). 40 estados."""
    return (np.digitize(o[:, 6], W_EDGES) * 5 + np.digitize(err_signal(o), E_EDGES)) * 2 + (o[:, 3] >= .5)


class QTabCtrl:
    name = 'Q-learning (state-corrected)'
    def __init__(self, Q): self.Q = Q
    def reset(self, env): pass
    def act(self, env): return LEVELS[self.Q[discretize(env.obs())].argmax(1)]


def train_qtab(params, seed, episodes=1575, nenv=64, alpha=.1, gamma=.97):
    rng = np.random.default_rng(seed); Q = np.zeros((N_STATES, len(LEVELS))); curve = []
    for ep in range(episodes):
        eps = max(.05, 1 - ep / (.6 * episodes))
        env = Env(sample_population(nenv, rng, params), params, int(rng.integers(1 << 30)))
        for t in range(T_MAX):
            if not env.alive.any(): break
            m = env.alive.copy(); s = discretize(env.obs())
            a = np.where(rng.random(nenv) < eps, rng.integers(0, len(LEVELS), nenv), Q[s].argmax(1))
            r = env.step(LEVELS[a]); s2 = discretize(env.obs()); done = ~env.alive
            tgt = r + gamma * (~done) * Q[s2].max(1)
            np.add.at(Q, (s[m], a[m]), alpha * (tgt[m] - Q[s[m], a[m]]))
        curve.append(env.tfh.mean())
    return Q, np.array(curve)


# Fuzzy Q-learning
class FQLCtrl:
    name = 'Fuzzy Q-learning'
    def __init__(self, q, genes_uniform=None):
        self.q = q; g = hand_genes() if genes_uniform is None else genes_uniform
        self.fz = GFS(g); self.cons = LEVELS[q.argmax(1)]
    def reset(self, env): pass
    def act(self, env): return self.fz.phi(env.obs()) @ self.cons


def train_fql(params, seed, episodes=1575, nenv=64, alpha=.1, gamma=.97):
    """Cada regla difusa aprende, por refuerzo, cual consecuente (nivel de dificultad) conviene.
    Q(s,a)=sum_i phi_i q[i,a_i];  delta = r + gamma*V(s') - Q(s,a);  q[i,a_i] += alpha*delta*phi_i."""
    rng = np.random.default_rng(seed); fz = GFS(hand_genes()); R = N_X1 * N_E
    q = np.zeros((R, len(LEVELS))); curve = []; rr = np.arange(R)
    for ep in range(episodes):
        eps = max(.05, 1 - ep / (.6 * episodes))
        env = Env(sample_population(nenv, rng, params), params, int(rng.integers(1 << 30)))
        for t in range(T_MAX):
            if not env.alive.any(): break
            m = env.alive.copy(); ph = fz.phi(env.obs())
            idx = np.where(rng.random((nenv, R)) < eps, rng.integers(0, len(LEVELS), (nenv, R)), q.argmax(1)[None])
            d = (ph * LEVELS[idx]).sum(1); Qsa = (ph * q[rr[None], idx]).sum(1)
            r = env.step(d); ph2 = fz.phi(env.obs()); done = ~env.alive
            V2 = (ph2 * q.max(1)[None]).sum(1)
            delta = r + gamma * (~done) * V2 - Qsa
            upd = (alpha * delta * m)[:, None] * ph
            np.add.at(q, (np.broadcast_to(rr, idx.shape), idx), upd)
        curve.append(env.tfh.mean())
    return q, np.array(curve)


def fql_to_genes(q):
    """Convierte la politica aprendida por FQL en genes GFS (mismos centros uniformes) para refinarla con GA."""
    g = hand_genes().copy(); g[N_X1 + N_E:] = LEVELS[q.argmax(1)]
    return g
