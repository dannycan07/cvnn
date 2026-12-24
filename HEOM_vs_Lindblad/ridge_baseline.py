"""Ridge regression baseline at exactly train_matched.py's split, windows and rollout."""
import json,numpy as np
S0=json.load(open('splits.json'))
for d in('FMO6','FMO4','SBheom'):
    x=np.load(f'data/{d}.npz')['x']; sb=d=='SBheom'; x=x.conj() if d=='FMO6' else x; n,S=(2,40) if sb else (8,80)
    iu=[(i,j) for i in range(n) for j in range(i,n)];R=x[:,:,[1+n*i+j for i,j in iu]]
    dg=[k for k,(i,j) in enumerate(iu) if i==j];of=[k for k in range(len(iu)) if k not in dg]; nd=len(dg)
    D=np.concatenate([R[:,:,dg].real,R[:,:,of].real,R[:,:,of].imag],-1); sp=S0[d]; nc=D.shape[-1]
    W=lambda ix:(np.concatenate([D[ix,k*S:81+k*S] for k in range(320//S)]).reshape(-1,81*nc),np.concatenate([D[ix,81+k*S:81+(k+1)*S] for k in range(320//S)]).reshape(-1,S*nc))
    X,Y=W(sp['train']);Xv,Yv=W(sp['val']);mx,my=X.mean(0),Y.mean(0)
    U,s,V=np.linalg.svd(X-mx,full_matrices=False);UY=U.T@(Y-my);best=None
    for e in range(-12,3):
        a=10.**e*(s**2).mean();B=V.T@((s/(s**2+a))[:,None]*UY);v=((Xv-mx)@B+my-Yv);v=(v**2).mean()
        if best is None or v<best[0]:best=(v,e,B)
    B=best[2];w=D[sp['test'],:81];o=[]
    for _ in range(320//S):
        q=((w.reshape(len(w),-1)-mx)@B+my).reshape(len(w),S,nc);o.append(q);w=np.concatenate([w[:,S:],q],1)
    E=abs(np.concatenate(o,1)-D[sp['test'],81:401]);m=(len(of));M=abs(D[sp['train']].mean(0)[81:401]-D[sp['test'],81:401])
    f=lambda E:[round(1e3*E[:,:,a:b].mean(),3) for a,b in((0,nd),(nd,nd+m),(nd+m,nc))]
    print(d,'ridge pop/re/im',f(E),'lambda 1e%d'%best[1],'| mean-trajectory',f(M),'| hold-last',f(abs(D[sp['test'],80:81]-D[sp['test'],81:401])),flush=True)
