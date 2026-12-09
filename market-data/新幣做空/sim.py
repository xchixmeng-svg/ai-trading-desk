import numpy as np, numba as nb
@nb.njit(cache=True)
def run(O,Hh,L,C,j,i0,side,stop,mode,maxb,tgtR,exit_line):
    # O,H,L,C: N x S float32 ; entry at open of bar i0 ; returns exit bar index, exit price
    n=O.shape[0]; e=O[i0,j]
    if not (e>0): return -1,np.nan
    d=abs(e-stop)/e
    best=e; sl=stop
    for k in range(i0,min(n,i0+maxb)):
        o=O[k,j]; h=Hh[k,j]; l=L[k,j]; c=C[k,j]
        if not (c>0):   # data gap -> exit next available open
            for kk in range(k+1,min(n,k+200)):
                if O[kk,j]>0: return kk,O[kk,j]
            return -1,np.nan
        if side>0:
            if l<=sl: return k,min(o,sl)
            if mode==1 and tgtR>0 and h>=e*(1+tgtR*d): return k,max(o,e*(1+tgtR*d))
            if h>best: best=h
            if mode==0:
                m=2.0 if best>=e*(1+2*d) else 1.0
                ns=best*(1-m*d)
                if ns>sl: sl=ns
            if mode==3 and exit_line[k]==1: return k,c
        else:
            if h>=sl: return k,max(o,sl)
            if mode==1 and tgtR>0 and l<=e*(1-tgtR*d): return k,min(o,e*(1-tgtR*d))
            if l<best: best=l
            if mode==0:
                m=2.0 if best<=e*(1-2*d) else 1.0
                ns=best*(1+m*d)
                if ns<sl: sl=ns
            if mode==3 and exit_line[k]==1: return k,c
    k=min(n,i0+maxb)-1
    return k,C[k,j]
