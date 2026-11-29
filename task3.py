"""Task 3: first-visit MC ES and fixed-epsilon on-policy control.
Training uses sampled stock returns. Frozen-policy gaps use exact evaluation.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from task1 import Market, GRID, MENU, PROB, L, X0, H, ALPHA, NAMES, GAMMA, save_json, plot_save
from task2 import policy_iteration

CHECKPOINTS=[100,1000,5000,20000,50000]
RUNS=[('ES',0.,683201),('eps0.05',.05,683202),('eps0.20',.20,683203)]

def first_visit_updates(episode, gamma=GAMMA):
    returns=np.empty(len(episode)); total=0.
    for t in range(len(episode)-1,-1,-1):
        total=episode[t][2]+gamma*total; returns[t]=total
    seen=set(); updates=[]
    for t,(s,a,_) in enumerate(episode):
        if (s,a) not in seen:
            updates.append((s,a,float(returns[t]))); seen.add((s,a))
    return updates

def select(rng,env,s,g,eps):
    return int(rng.choice(env.actions[s])) if eps and rng.random()<eps else int(g[s])

def train(env,label,eps,seed,checkpoints):
    rng=np.random.Generator(np.random.PCG64(seed))
    q=np.zeros((env.m,env.k)); counts=np.zeros_like(q,dtype=np.int64)
    g=np.zeros(env.m,dtype=int); records=[]; lengths=[]
    for n in range(1,max(checkpoints)+1):
        if label=='ES':
            s,a=map(int,env.pairs[rng.integers(len(env.pairs))])
        else:
            s=X0-L; a=select(rng,env,s,g,eps)
        episode=[]
        while True:
            ns,r=env.step(rng,s,a); episode.append((s,a,r))
            if ns>=env.m: break
            s=ns; a=select(rng,env,s,g,eps)
        # No artificial episode-length cap or bootstrapping.
        lengths.append(len(episode))
        for s,a,ret in first_visit_updates(episode):
            counts[s,a]+=1; q[s,a]+=(ret-q[s,a])/counts[s,a]
        # Exact ties choose the smallest menu index; unvisited states unchanged.
        for s in sorted({s for s,_,_ in episode}):
            feasible=env.actions[s]; g[s]=feasible[np.argmax(q[s,feasible])]
        if n in checkpoints:
            records.append(dict(episodes=n,value_x0=float(env.evaluate(env.policy(g,eps))[X0-L]),
                                greedy_x0=NAMES[g[X0-L]],policy=g.tolist()))
    return dict(label=label,epsilon=eps,seed=seed,checkpoints=records,
                policy=g.tolist(),counts=counts.tolist(),q=q.tolist(),
                mean_training_length=float(np.mean(lengths)),max_training_length=max(lengths),
                p99_training_length=float(np.quantile(lengths,.99)),
                min_feasible_count=int(counts[env.feasible].min()))

def test_policy(env,g,eps,seed,n):
    rng=np.random.Generator(np.random.PCG64(seed)); exits=np.zeros(2,dtype=int); times=[]
    for _ in range(n):
        s=X0-L; t=0
        while s<env.m:
            a=select(rng,env,s,g,eps); s,_=env.step(rng,s,a); t+=1
        exits[s-env.m]+=1; times.append(t)
    probs,exact_time=env.exit_stats(env.policy(g,eps))
    fractions=exits/n; se=np.sqrt(probs[X0-L]*(1-probs[X0-L])/n)
    time_se=float(np.std(times,ddof=1)/np.sqrt(n))
    assert np.all(np.abs(fractions-probs[X0-L]) <= 6*se+1/n)
    assert abs(np.mean(times)-exact_time[X0-L]) <= 6*time_se
    return dict(N=n,seed=seed,low=float(fractions[0]),high=float(fractions[1]),
                mean_weeks=float(np.mean(times)),exact_low=float(probs[X0-L,0]),
                exact_high=float(probs[X0-L,1]),exact_mean_weeks=float(exact_time[X0-L]),
                low_se=float(se[0]),mean_weeks_se=time_se,max_weeks=max(times))

def audit(env,result):
    """Independent scalar oracle and diagnostics; never used by MC training."""
    checks={}; oracle_p=np.zeros_like(env.P); oracle_r=np.zeros_like(env.R)
    for s,x in enumerate(GRID):
        for a in env.actions[s]:
            for mask in range(1024):
                probability=1.; delta_cents=0
                for i in range(10):
                    up=bool(mask&(1<<i))
                    probability*=PROB[i] if up else 1-PROB[i]
                    delta_cents+=int(MENU[a,i])*(65 if up else -35)
                y=int(x)*100+delta_cents
                if y<100*L: target=env.m
                elif y>=100*H: target=env.m+1
                else: target=max(j for j,g in enumerate(GRID) if int(g)*100<=y)
                oracle_p[s,a,target]+=probability
                oracle_r[s,a]+=probability*(1-np.exp(-ALPHA*y/100))
    checks['independent_kernel_max_error']=float(np.max(np.abs(oracle_p[env.feasible]-env.P[env.feasible])))
    checks['independent_reward_max_error']=float(np.max(np.abs(oracle_r[env.feasible]-env.R[env.feasible])))
    assert checks['independent_kernel_max_error']<1e-13
    assert checks['independent_reward_max_error']<1e-13
    up=np.flatnonzero(env.bits.sum(1)==10)[0]; down=np.flatnonzero(env.bits.sum(1)==0)[0]
    assert env.next[0,down,0]==env.m
    assert env.next[38-L,up,0]==env.m+1
    assert env.next[X0-L,up,0]==26-L
    assert abs(env.rewards[X0-L,up,0]-(1-np.exp(-ALPHA*26.5)))<1e-15
    assert env.next[33-L,up,1]==env.m+1
    assert len(env.pairs)==130 and np.isclose(env.probs.sum(),1)
    checks['feasible_pairs']=len(env.pairs)
    assert first_visit_updates([(0,0,1.),(1,1,2.),(0,0,3.)],gamma=.5)==[(0,0,2.75),(1,1,3.5)]
    checks['first_visit_repeated_pair']='passed'
    means=env.probs@(env.delta/100)
    variances=env.probs@((env.delta/100-means)**2)
    assert np.allclose(means,MENU@(PROB-.35),atol=1e-13)
    assert np.allclose(variances,MENU**2@(PROB*(1-PROB)),atol=1e-12)
    v,g,_,_=policy_iteration(env)
    assert np.max(np.abs(env.q(v).max(1)-v))<1e-11
    assert np.all((v>=0)&(v<=1/(1-GAMMA)))
    s=X0-L; path=[X0]
    for _ in range(4):
        s=env.next[s,up,0]; path.append(int(GRID[s]) if s<env.m else 'High')
    assert path==[20,26,32,38,'High']; checks['high_reachable_path']=path
    checks['initial_policy_pilot']=test_policy(env,np.zeros(env.m,dtype=int),0.,683200,1000)
    eps_opt={}
    for eps in [.05,.20]:
        g=np.zeros(env.m,dtype=int)
        for _ in range(1000):
            v=env.evaluate(env.policy(g,eps)); new=env.q(v).argmax(1)
            if np.array_equal(new,g): break
            g=new
        else: raise AssertionError('epsilon PI did not converge')
        eps_opt[str(eps)]=float(v[X0-L])
    checks['optimal_epsilon_soft_values']=eps_opt
    for r in result['runs']:
        assert np.all(env.feasible[np.arange(env.m),r['policy']])
        for c in r['checkpoints']:
            assert abs(env.evaluate(env.policy(np.array(c['policy']),r['epsilon']))[X0-L]-c['value_x0'])<1e-12
        assert np.all(np.array(r['counts'])[~env.feasible]==0)
    checks['exact_checkpoint_reevaluation']='passed'
    return checks

def run(out,checkpoints=CHECKPOINTS,n_test=10000):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    env=Market(); optimal,*_=policy_iteration(env); benchmark=float(optimal[X0-L])
    runs=[]
    for label,eps,seed in RUNS:
        r=train(env,label,eps,seed,checkpoints)
        for checkpoint in r['checkpoints']:
            checkpoint['gap']=benchmark-checkpoint['value_x0']
            assert checkpoint['gap']>=-1e-10
        print(label,[(c['episodes'],round(c['gap'],5),c['greedy_x0']) for c in r['checkpoints']],flush=True)
        runs.append(r)
    tests=[]
    # Formal Table 2 asks for ES and ONE final epsilon-greedy policy.
    for idx in [0,1]:
        r=runs[idx]; stats=test_policy(env,np.array(r['policy']),r['epsilon'],683211+idx,n_test)
        stats['label']=r['label']; tests.append(stats)
    result=dict(benchmark=benchmark,runs=runs,tests=tests)
    save_json(out/'task3.json',result)
    save_json(out/'validation_math.json',audit(env,result))
    with (out/'table2.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f); w.writerow(['policy','N','lower_exit_fraction','upper_exit_fraction','mean_weeks'])
        for r in tests: w.writerow([r['label'],r['N'],r['low'],r['high'],r['mean_weeks']])
    fig,ax=plt.subplots(figsize=(6.5,2.1))
    for r,color in zip(runs,['#176493','#d07b13','#8f4c91']):
        ax.plot([c['episodes'] for c in r['checkpoints']],[c['gap'] for c in r['checkpoints']],
                'o-',label=r['label'],color=color,ms=4)
    ax.set(xlabel='Training episodes n (log scale)',ylabel='Exact optimality gap',xscale='log')
    ax.grid(alpha=.2); ax.legend(fontsize=8,ncol=3)
    plot_save(fig,out,'exploration_sensitivity')
    print(tests,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results'); args=p.parse_args(); run(args.out)
