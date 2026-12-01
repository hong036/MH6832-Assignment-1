"""Optional regression checks for MH6832 Assignment 1.
Run from the repository root: python verify_results.py
Add --full to repeat the seeded Monte Carlo experiments as well.
No changes are made to task scripts or figures. A failed check exits nonzero.
"""
import argparse
from itertools import product
from unittest.mock import patch
import numpy as np
import market as m
import task3_monte_carlo as mc


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f'PASS: {name}', flush=True)


def close(actual, expected, atol=1e-8):
    return np.allclose(actual, expected, atol=atol, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='repeat all seeded MC training and tests')
    args = parser.parse_args()
    r, t = m.model()
    check('Market dimensions and distinct probabilities', m.M == 40 and m.K == 4 and len(m.P) == 10 and len(set(m.P)) == 10 and np.all((m.P > 0) & (m.P < 1)) and np.all(m.UP > 0) and np.all((m.DOWN < 0) & (m.DOWN > -1)))
    check('Feasible actions match dollar budgets', np.array_equal(m.FEAS, m.GRID[:, None] >= m.D.sum(axis=1)) and np.all(m.FEAS.any(axis=1)))
    mean, var = m.moments()
    check('Risk-return trade-off A versus D', mean[3] > mean[0] and var[3] > var[0] and m.FEAS[m.S0, 3])
    # Independent enumeration: explicitly track both absorbing exits as well.
    bits = np.array(list(product((0, 1), repeat=10)))
    probs = np.prod(np.where(bits, m.P, 1-m.P), axis=1)
    gains = np.rint(100*np.where(bits, m.UP, m.DOWN)).astype(int) @ m.D.astype(int).T
    check('Joint outcome probabilities sum to one', close(probs.sum(), 1, 1e-12) and np.all(probs > 0))
    low = np.zeros_like(r); high = np.zeros_like(r)
    rr = np.zeros_like(r); tt = np.zeros_like(t)
    for s, a in np.argwhere(m.FEAS):
        for gain, p in zip(gains[:, a], probs):
            cents = 100*int(m.GRID[s]) + int(gain)
            rr[s,a] += p*(1-np.exp(-m.ALPHA*cents/100))
            if cents < 100*m.L: low[s,a] += p
            elif cents >= 100*m.H: high[s,a] += p
            else: tt[s,a,cents//100-m.L] += p
    check('Transition probabilities including exits sum to one', close((t.sum(axis=2)+low+high)[m.FEAS], 1, 1e-12))
    check('Exact transition kernel matches independent enumeration', close(t, tt, 1e-12))
    check('Expected utility uses raw wealth including terminal trades', close(r, rr, 1e-12))
    # Inject known cent increments to exercise the actual MC sampler boundaries.
    sampler = mc.MarketSampler(1)
    for cents, expected in [(7999,-1),(8000,0),(8060,0),(11999,m.M-1),(12000,m.M)]:
        sampler.gains = np.full((1,m.K), cents-100*m.X0, dtype=int); sampler.i = 0
        nxt, reward = sampler.step(m.S0, 0)
        check(f'MC projection/reward at ${cents/100:.2f}', nxt == expected and close(reward, 1-np.exp(-m.ALPHA*cents/100),1e-12))
    check('All-down losses force exit within 14 weeks', np.max(gains[0]) <= -300 and 119-14*3 < m.L)
    # Follow the all-up path under A from x0 with floor projection until exit.
    x, weeks = m.X0, 0
    while m.L <= x < m.H and weeks < m.M:
        cents = 100*x + int(gains[-1, 0]); weeks += 1
        x = cents//100 if cents < 100*m.H else m.H
    check(f'High reachable from x0 via {weeks} all-up A weeks with positive probability', x >= m.H and probs[-1]**weeks > 0)
    vi, ai, vh = m.value_iteration(r,t)
    v, a, ph, policies = m.policy_iteration(r,t)
    check('VI initial value, sweep count and reported value', vh[0] == 0 and len(vh)-1 == 371 and close(vi[m.S0],12.6824852428,1e-9) and m.NAMES[ai[m.S0]] == 'A')
    check('VI Bellman residual within stopping tolerance', np.max(np.abs(m.q_values(vi,r,t).max(axis=1)-vi)) <= m.TOL+1e-12)
    check('PI benchmark and four improvements', len(ph)-1 == 4 and close(v[m.S0],12.6824852441,1e-9))
    check('VI and PI agree at every wealth state', np.max(np.abs(v-vi)) <= 2e-9 and np.array_equal(a,ai))
    check('PI initial policy is last feasible action', np.array_equal(policies[0], np.array([np.flatnonzero(row)[-1] for row in m.FEAS])))
    expected = [['C','C','C','C','C'],['C','A','C','B','B'],['D','A','A','A','A'],['D','A','A','A','A'],['D','A','A','A','A']]
    check('Table 1 portfolio histories', [[m.NAMES[i] for i in policies[:,x-m.L]] for x in [80,90,100,110,119]] == expected)
    check('Exploring starts covers every feasible pair', np.array_equal(mc.PAIRS,np.argwhere(m.FEAS)))
    for eps, gap in [(0.05,0.2839785293),(0.20,1.2757190622)]:
        pi = mc.policy(a,eps)
        check(f'Epsilon {eps:.2f}: valid probabilities and exploration retained', close(pi.sum(axis=1),1,1e-12) and np.all(pi[~m.FEAS]==0) and close(pi,(1-eps)*np.eye(m.K)[a]+eps*m.FEAS/m.FEAS.sum(axis=1,keepdims=True),1e-12))
        check(f'Epsilon {eps:.2f}: reported reference gap', close(v[m.S0]-m.evaluate(pi,r,t)[m.S0],gap,1e-8))
    # Exercise the actual train() update with two controlled episodes.
    # A first visit has return 1; its repeat has return 0. B has return .75.
    # First-visit chooses A; every-visit would choose B (.5 < .75).
    paths = [([(m.S0,0,1.),(m.S0,0,0.)],-1), ([(m.S0,1,.75)],-1)]
    with patch.object(mc,'CHECKPOINTS',[1,2]), patch.object(mc,'episode',side_effect=paths):
        g, _, choices = mc.train(1,0,True,r,t,v[m.S0])
    check('Controlled first-visit versus every-visit regression', choices == ['A','A'] and np.all(g==0))
    if args.full:
        print('Repeating seeded Monte Carlo experiments...',flush=True)
        check('Pilot duration', close(mc.test(m.FEAS.argmax(axis=1),.2,2026,1000)[2],69.278,1e-9))
        specs = [(101,0,True,[.102369,.177585,.121877,.098951,.048421],['A','B']), (102,.05,False,[.845176,.413243,.474520,.355035,.336161],['D','B']), (103,.2,False,[2.187454,1.662328,1.317845,1.164410,1.146259],['B','A'])]
        learned=[]
        for seed,eps,es,gaps,ends in specs:
            g, actual, choices = mc.train(seed,eps,es,r,t,v[m.S0]); learned.append(g)
            check(f'Seed {seed}: all five checkpoint gaps and endpoint actions', close(actual,gaps,5.1e-7) and [choices[0],choices[-1]]==ends)
        check('Table 2 exploring starts', close(mc.test(learned[0],0,201),[.0031,.9969,117.4178],1e-8))
        check('Table 2 epsilon .05', close(mc.test(learned[1],.05,202),[.0034,.9966,101.6773],1e-8))
    else:
        print('Full seeded MC rerun skipped; use --full to check Figure 3 data and Table 2.')
    print('ALL REQUESTED CHECKS PASSED. Figures are not regenerated by this script.')


if __name__ == '__main__':
    main()
