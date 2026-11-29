"""Task 2: exact policy evaluation and conservative tie improvement."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from task1 import Market, GRID, L, X0, NAMES, TIE, ETA, GAMMA, save_json, plot_save, value_iteration

def policy_iteration(env):
    g = np.zeros(env.m,dtype=int)  # D10 is feasible everywhere.
    policies, values = [], []
    for _ in range(1000):
        v = env.evaluate(env.policy(g))
        policies.append(g.copy()); values.append(v.copy())
        q = env.q(v); improved = q.argmax(1)
        keep = q[np.arange(env.m),g] >= q.max(1)-TIE
        improved[keep] = g[keep]
        if np.array_equal(improved,g):
            return v,g,policies,values
        g = improved
    raise RuntimeError('PI did not converge')

def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    env=Market(); v,g,policies,values=policy_iteration(env)
    vi,vg,_,_=value_iteration(env)
    difference=float(np.max(np.abs(v-vi)))
    assert difference <= ETA/(1-GAMMA)+1e-11
    result=dict(value_x0=float(v[X0-L]), greedy_x0=NAMES[g[X0-L]],
                evaluations=len(values), improvements=len(values)-1,
                vi_max_difference=difference,
                differing_states=GRID[vg!=g].tolist(),
                bellman_residual=float(np.max(np.abs(env.q(v).max(1)-v))),
                policy=g.tolist(), values=v.tolist(),
                policies=[p.tolist() for p in policies],
                history=[float(x[X0-L]) for x in values])
    save_json(out/'task2.json', result)
    with (out/'table1.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f); writer.writerow(['wealth','initial','first_improvement','final'])
        for wealth in [10,15,20,25,30,35,39]:
            s=wealth-L
            writer.writerow([wealth,NAMES[policies[0][s]],NAMES[policies[min(1,len(policies)-1)][s]],NAMES[g[s]]])
    fig,ax=plt.subplots(figsize=(6.5,1.9))
    ax.plot(range(len(values)),result['history'],'o-',color='#147d64')
    ax.set(xlabel='Policy round j (initial policy: j = 0)',ylabel=r'$v_{\pi_j}(20)$')
    ax.set_xticks(range(len(values))); ax.grid(alpha=.2)
    plot_save(fig,out,'policy_iteration')
    print({k:result[k] for k in ['value_x0','evaluations','vi_max_difference','differing_states']})
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results'); run(p.parse_args().out)
