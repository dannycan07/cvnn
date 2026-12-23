import glob,re,numpy as np
f=sorted(glob.glob('SB/data/2_epsilon-0.0*.npy'))
k=[[float(q) for q in re.search(r'lambda-([\d.]+)_gamma-([\d.]+)_beta-([\d.]+)\.npy',g).groups()] for g in f]
x=np.array([np.load(g) for g in f]);np.savez('data/SBheom.npz',x=x,keys=np.array(k));print(x.shape)
