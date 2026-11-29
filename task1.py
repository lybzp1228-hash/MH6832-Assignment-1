"""Task 1 and shared finite MDP. Run: python task1.py --out results"""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L, X0, H = 10, 20, 40
ALPHA, GAMMA, ETA, TIE = .05, .95, 1e-10, 1e-12
GRID = np.arange(L, H)
PROB = np.arange(45, 64, 2) / 100
NAMES = ['D10', 'D20', 'F10', 'C10', 'C20']
# Dollar holdings: diversified, first five stocks, or concentrated in stock 10.
MENU = np.array([[1]*10, [2]*10, [2]*5+[0]*5,
                 [0]*9+[10], [0]*9+[20]], dtype=int)
META = {'Creator': 'MH6832 reproducible experiments',
        'CreationDate': None, 'ModDate': None}

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')

def plot_save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / (name+'.pdf'), metadata=META)
    fig.savefig(out / (name+'.png'), dpi=180, metadata={'Software':'MH6832'})
    plt.close(fig)

class Market:
    def __init__(self):
        self.m, self.k = len(GRID), len(MENU)
        self.feasible = MENU.sum(1)[None, :] <= GRID[:, None]
        self.actions = [np.flatnonzero(row) for row in self.feasible]
        self.pairs = np.argwhere(self.feasible)
        self.bits = np.array(list(product([0, 1], repeat=10)), dtype=int)
        self.probs = np.prod(np.where(self.bits, PROB, 1-PROB), axis=1)
        # Integer cents avoid floating-point errors at projection thresholds.
        returns_cents = np.where(self.bits, 65, -35)
        self.delta = returns_cents @ MENU.T
        y = GRID[:, None, None]*100 + self.delta[None, :, :]
        nxt = np.where(y < L*100, self.m,
                       np.where(y >= H*100, self.m+1, y//100-L))
        self.next = nxt.astype(int)
        self.rewards = -np.expm1(-ALPHA*y/100)
        self.R = np.einsum('soa,o->sa', self.rewards, self.probs)
        self.P = np.zeros((self.m, self.k, self.m+2))
        for s in range(self.m):
            for a in range(self.k):
                self.P[s,a] = np.bincount(self.next[s,:,a], weights=self.probs,
                                          minlength=self.m+2)
        assert np.allclose(self.P.sum(2), 1, atol=1e-14)
        assert np.all(self.feasible.any(1))

    def q(self, v):
        return np.where(self.feasible,
                        self.R + GAMMA*(self.P[:,:,:self.m] @ v), -np.inf)

    def policy(self, greedy, epsilon=0.):
        pi = epsilon*self.feasible / self.feasible.sum(1)[:,None]
        pi[np.arange(self.m), greedy] += 1-epsilon
        return pi

    def evaluate(self, pi):
        p = np.einsum('sa,sat->st', pi, self.P[:,:,:self.m])
        r = (pi*self.R).sum(1)
        v = np.linalg.solve(np.eye(self.m)-GAMMA*p, r)
        assert np.max(np.abs(v-r-GAMMA*p@v)) < 1e-11
        return v

    def exit_stats(self, pi):
        p = np.einsum('sa,sat->st', pi, self.P)
        mat = np.eye(self.m)-p[:,:self.m]
        return (np.linalg.solve(mat, p[:,self.m:]),
                np.linalg.solve(mat, np.ones(self.m)))

    def step(self, rng, s, a):
        # Ten independent Bernoulli returns, not a transition-kernel sample.
        bits = rng.random(10) < PROB
        cents = int(GRID[s]*100 + np.where(bits, 65, -35) @ MENU[a])
        reward = float(-np.expm1(-ALPHA*cents/100))
        ns = self.m if cents < L*100 else self.m+1 if cents >= H*100 else cents//100-L
        return ns, reward

def value_iteration(env):
    v = np.zeros(env.m)
    history = [float(v[X0-L])]
    for sweep in range(1,100000):
        new = env.q(v).max(1)
        change = float(np.max(np.abs(new-v)))
        v = new
        history.append(float(v[X0-L]))
        if change <= ETA:
            break
    else:
        raise RuntimeError('VI did not converge')
    return v, env.q(v).argmax(1), history, change

def run(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    env = Market()
    v, g, history, change = value_iteration(env)
    result = dict(value_x0=float(v[X0-L]), greedy_x0=NAMES[g[X0-L]],
                  sweeps=len(history)-1, last_change=change,
                  bellman_residual=float(np.max(np.abs(env.q(v).max(1)-v))),
                  eta=ETA, gamma=GAMMA, alpha=ALPHA, wealth=GRID.tolist(),
                  values=v.tolist(), policy=g.tolist(), history=history,
                  mean_dollar_return=(MENU@(PROB-.35)).tolist(),
                  variance_dollar_return=((MENU**2)@(PROB*(1-PROB))).tolist())
    save_json(out/'task1.json',result)
    fig, ax = plt.subplots(figsize=(6.5,1.9))
    ax.plot(np.arange(len(history)), history, color='#176493', lw=1.8)
    ax.set(xlabel='Sweep k', ylabel=r'$v_k(20)$')
    ax.grid(alpha=.2)
    plot_save(fig,out,'value_iteration')
    print(json.dumps({k:result[k] for k in ['value_x0','greedy_x0','sweeps','bellman_residual']}))
    return result

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',default='results')
    run(parser.parse_args().out)
