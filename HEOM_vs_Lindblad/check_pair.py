import numpy as np
A=np.load('data/FMO4.npz');B=np.load('data/FMO6.npz');K=A['keys'];assert (K==B['keys']).all()
n=8;iu=[(i,j) for i in range(8) for j in range(i,8)];c=[1+8*i+j for i,j in iu];hb=5308.8
a,b=A['x'],B['x'].conj();print('time grids agree',abs(a[0,:,0].real/1000-b[0,:,0].real).max())
for nm,x in(('Lindblad',a),('HEOM',b)):
    r=x[:,:,1:].reshape(-1,401,8,8);e=np.linalg.eigvalsh(r[:, ::20])
    print(nm,'trace err',abs(np.trace(r,axis1=2,axis2=3)-1).max(),'herm err',abs(r-r.conj().swapaxes(2,3)).max(),'min eig',e.min(),'frac<-1e-4',(e<-1e-4).mean(),'nan',np.isnan(r).any())
    # J_1k from early-time coherence growth: rho_1k ~ i J t/hbar
    print('  J1k est',np.round((r[:,1,0,1:].imag*hb/5).mean(0),1))
d=c and a[:,:,1:].reshape(-1,401,8,8)-b[:,:,1:].reshape(-1,401,8,8)
pop=abs(np.einsum('ktii->kti',d)).mean((1,2)); td=.5*abs(np.linalg.eigvalsh(d[:, ::10])).sum(-1).mean(1)
print('Lindblad vs HEOM: pop MAE',pop.mean(),'mean trace distance',td.mean())
for lo,hi in((0,100),(100,200),(200,350),(350,501)):
    m=(K[:,0]>lo)&(K[:,0]<=hi);print(f'gamma {lo}-{hi} cm-1 (memory {5308.8/max(lo,25):.0f}-{5308.8/hi:.0f} fs): n={m.sum()} trace dist {td[m].mean():.3f}')
print('window variance after 0.4ps, mean |off-diag|',abs(a[:,81:,[q for q in c if (q-1)%9]]).mean(),abs(b[:,81:,[q for q in c if (q-1)%9]]).mean())
