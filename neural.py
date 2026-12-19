"""Run from this directory. Python 3, NumPy, pandas. No network or GPU."""
import numpy as np, pandas as pd
from pathlib import Path
from os import chdir
chdir(Path(__file__).resolve().parent)
def calc(X,y,P):
    W,b,V,c=P
    h=np.zeros((len(X),len(V))); state=h
    tape=[]
    for x in X.T:
        u=np.column_stack([x,h])
        a=u@W+b
        i,f,o=np.split(1/(1+np.exp(-a[:,:3*len(V)])),3,axis=1)
        g=np.tanh(a[:,3*len(V):])
        old=state
        state=f*old+i*g
        t=np.tanh(state)
        h=o*t
        tape.append((u,i,f,o,g,old,t))
    z=h@V+c
    if y is None:return z
    e=2*(z-y)/len(y)
    G,B=np.zeros_like(W),np.zeros_like(b)
    dh=e[:,None]*V
    ds=0
    for u,i,f,o,g,old,t in reversed(tape):
        ds=ds+dh*o*(1-t*t)
        da=np.hstack([ds*g*i*(1-i),ds*old*f*(1-f),dh*t*o*(1-o),ds*i*(1-g*g)])
        G+=u.T@da; B+=da.sum(0)
        dh=(da@W.T)[:,1:]; ds=ds*f
    return np.mean((z-y)**2),[G,B,h.T@e,e.sum(keepdims=True)]
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,.35,(5,16)),np.zeros(16),r.normal(0,.35,4),np.zeros(1)]
def fit(X,y,T,seed):
    P=init(seed)
    m=[0]*4; v=[0]*4
    for t in range(1,101):
        _,grad=calc(X,y,P)
        for j,g in enumerate(grad):
            m[j]=.9*m[j]+.1*g; v[j]=.999*v[j]+.001*g*g
            P[j]-=.01*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return calc(T,None,P)
def check():
    x=np.array([[1.,.1,-1.],[.2,.4,.3]])
    y=np.array([.3,-.6]);P=init(0)
    _,grads=calc(x,y,P)
    for p,g in zip(P,grads):
        for j in np.ndindex(p.shape):
            a=p[j];p[j]=a+1e-6;u=calc(x,y,P)[0];p[j]=a-1e-6;l=calc(x,y,P)[0];p[j]=a
            assert abs((u-l)/2e-6-g[j])<1e-7
check()
