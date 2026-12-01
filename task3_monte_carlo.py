"""First-visit MC control with independent training and fresh testing seeds."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import *
CHECKPOINTS=[100,1000,5000,10000,50000]
NTEST=10000
ACTIONS=[np.flatnonzero(row) for row in FEAS]
PAIRS=np.argwhere(FEAS)
class MarketSampler:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed); self.market_rng=np.random.default_rng(seed+10000); self.i=0; self.gains=np.empty((0,K),int)
    def step(self,s,a):
        if self.i==len(self.gains):
            z=np.where(self.market_rng.random((8192,10))<P,UP,DOWN)
            self.gains=np.rint(100*z).astype(int)@D.astype(int).T; self.i=0
        yc=100*int(GRID[s])+int(self.gains[self.i,a]); self.i+=1
        return (-1 if yc<100*L else M if yc>=100*H else yc//100-L), -np.expm1(-ALPHA*yc/100)

def episode(sampler,greedy,eps,start=None):
    rng=sampler.rng; s=S0 if start is None else int(start[0]); first=None if start is None else int(start[1]); path=[]
    while 0<=s<M:
        a=first if first is not None else int(rng.choice(ACTIONS[s])) if eps and rng.random()<eps else int(greedy[s]); first=None
        nxt,reward=sampler.step(s,a); path.append((s,a,reward)); s=nxt
    return path,s

def policy(g,eps):
    return (1-eps)*deterministic(g)+eps*FEAS/FEAS.sum(axis=1,keepdims=True)

def train(seed,eps,es,r,t,benchmark):
    sampler=MarketSampler(seed); q=np.zeros((M,K)); count=np.zeros((M,K),int); g=FEAS.argmax(axis=1); gaps=[]; choices=[]
    for n in range(1,CHECKPOINTS[-1]+1):
        start=PAIRS[sampler.rng.integers(len(PAIRS))] if es else None
        path,_=episode(sampler,g,eps,start)
        returns=[]; ret=0.
        for s,a,reward in reversed(path):
            ret=reward+GAMMA*ret; returns.append(ret)
        seen=set(); visited=set()
        for (s,a,_),ret in zip(path,reversed(returns)):
            if (s,a) in seen: continue
            seen.add((s,a)); visited.add(s); count[s,a]+=1; q[s,a]+=(ret-q[s,a])/count[s,a]
        for s in visited: g[s]=np.argmax(np.where(FEAS[s],q[s],-np.inf))
        if n in CHECKPOINTS:
            gaps.append(benchmark-evaluate(policy(g,eps),r,t)[S0]); choices.append(NAMES[g[S0]])
    return g,gaps,choices

def test(g,eps,seed,n=NTEST):
    sampler=MarketSampler(seed); low=weeks=0
    for _ in range(n):
        path,end=episode(sampler,g,eps); low+=end==-1; weeks+=len(path)
    return low/n,1-low/n,weeks/n

def main():
    r,t=model(); v,optimal_greedy,_,_=policy_iteration(r,t)
    # Exact evaluation of epsilon-greedy references around the optimal deterministic policy.
    for eps in (0.05, 0.20):
        reference=evaluate(policy(optimal_greedy,eps),r,t)
        print(f"Exploration reference epsilon={eps:.2f}: gap={v[S0]-reference[S0]:.5f}",flush=True)
    pilot=test(FEAS.argmax(axis=1),.2,2026,1000); print('Pilot (1000, epsilon=.2):',pilot,flush=True)
    fig,ax=plt.subplots(figsize=(6,2.2)); results=[]
    for label,seed,eps,es in [('Exploring starts',101,0,True),(r'$\varepsilon$=0.05',102,.05,False),(r'$\varepsilon$=0.20',103,.2,False)]:
        g,gaps,choices=train(seed,eps,es,r,t,v[S0]); results.append(g); print(label.replace(r'$\varepsilon$','epsilon'),'gaps',gaps,'choices',choices,flush=True); ax.plot(CHECKPOINTS,gaps,'o-',label=label)
    ax.set(xscale='log',xlabel='Training episodes (log scale)',ylabel='Optimality gap'); ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('exploration_sensitivity.pdf'); plt.close(fig)
    print('Test ES',test(results[0],0,201),flush=True); print('Test epsilon=.05',test(results[1],.05,202),flush=True)
if __name__=='__main__': main()
