"""Common finite MDP for all three tasks."""
import itertools
import numpy as np
L, X0, H = 80, 100, 120
GRID = np.arange(L, H)
S0 = X0-L
ALPHA, GAMMA, TOL = .01, .95, 1e-10
P = np.linspace(.45, .63, 10)
UP = np.arange(4, 14)/100
DOWN = -np.arange(3, 13)/100
# Dollar holdings, not proportions. Menu order also defines tie breaking.
D = np.array([[4]*10, [8]*10, [0]*5+[16]*5, [0]*5+[20]*5], dtype=float)
NAMES = ['A','B','C','D']
FEAS = GRID[:,None] >= D.sum(axis=1)
M, K = FEAS.shape

def model():
    bits = np.array(list(itertools.product([0,1], repeat=10)))
    probs = np.prod(np.where(bits, P, 1-P), axis=1)
    z = np.where(bits, UP, DOWN)
    gains = np.rint(z*100).astype(int) @ D.astype(int).T
    trans = np.zeros((M,K,M))
    reward = np.zeros((M,K))
    for s,x in enumerate(GRID):
        for a in np.flatnonzero(FEAS[s]):
            yc = 100*x + gains[:,a]
            y = yc/100
            reward[s,a] = probs @ (-np.expm1(-ALPHA*y))
            ok = (yc>=100*L)&(yc<100*H)
            trans[s,a] = np.bincount(yc[ok]//100-L, weights=probs[ok], minlength=M)
    return reward, trans

def q_values(v,r,t):
    return np.where(FEAS, r + GAMMA*(t@v), -np.inf)

def evaluate(policy,r,t):
    # policy is a matrix of action probabilities
    return np.linalg.solve(np.eye(M)-GAMMA*np.einsum('sa,sat->st',policy,t), np.sum(policy*r,axis=1))

def deterministic(a):
    return np.eye(K)[a]

def value_iteration(r,t):
    v=np.zeros(M); history=[v[S0]]
    while True:
        new=q_values(v,r,t).max(axis=1)
        history.append(new[S0])
        delta=np.max(np.abs(new-v)); v=new
        if delta<=TOL: break
    return v, q_values(v,r,t).argmax(axis=1), np.array(history)

def policy_iteration(r,t):
    a=np.array([np.flatnonzero(row)[-1] for row in FEAS]); policies=[]; history=[]
    while True:
        v=evaluate(deterministic(a),r,t); policies.append(a.copy()); history.append(v[S0])
        q=q_values(v,r,t); new=q.argmax(axis=1)
        keep=q[np.arange(M),new]-q[np.arange(M),a]<=1e-12
        new[keep]=a[keep]
        if np.array_equal(a,new): return v,a,np.array(history),np.array(policies)
        a=new

def moments():
    mean=P*UP+(1-P)*DOWN
    var=P*(1-P)*(UP-DOWN)**2
    return D@mean, (D**2)@var
