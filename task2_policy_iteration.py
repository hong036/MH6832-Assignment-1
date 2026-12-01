import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import *

def main():
    r,t=model(); v,a,h,pol=policy_iteration(r,t); vi,ai,_=value_iteration(r,t)
    fig,ax=plt.subplots(figsize=(6,2.1)); ax.plot(np.arange(len(h)),h,'o-',color='#174778'); ax.set(xlabel='Policy round j',ylabel='Value at $x_0$',xticks=np.arange(len(h))); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig('policy_iteration.pdf'); plt.close(fig)
    print('Rounds:',h); print(f'Value={v[S0]:.10f}; max difference={np.max(np.abs(v-vi)):.3g}; policy differences={np.count_nonzero(a!=ai)}')
    for x in [80,90,100,110,119]: print(x,*[NAMES[i] for i in pol[:,x-L]])
if __name__=='__main__': main()
