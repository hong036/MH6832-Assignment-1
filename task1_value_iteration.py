import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import *

def main():
    v,a,h=value_iteration(*model())
    fig,ax=plt.subplots(figsize=(6,2.1)); ax.plot(np.arange(len(h)),h,color='#174778'); ax.set(xlabel='Sweep k',ylabel='Value at $x_0$'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig('value_iteration.pdf'); plt.close(fig)
    print(f'Sweeps={len(h)-1}, value={v[S0]:.10f}, portfolio={NAMES[a[S0]]}')
    print('Portfolio means and variances:', moments())
if __name__=='__main__': main()
