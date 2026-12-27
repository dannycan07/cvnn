"""Matched CVNN / RVNN training on 8-site FMO (or spin-boson) density-matrix windows.

arms: cv    paper's CVNN: complex linear + CReLU, populations embedded as a+ia
      rv    paper's RVNN: real MLP on populations + Re/Im coherences
      rvenc real MLP on exactly the CVNN's encoding and loss (Re,Im of every entry), size-matched
Same split (by trajectory), optimiser, epochs and seeds for every arm.
"""
import argparse,json,math,os,time,numpy as np,torch
import torch.nn as nn, torch.nn.functional as F
p=argparse.ArgumentParser()
p.add_argument('--data');p.add_argument('--arm');p.add_argument('--seed',type=int);p.add_argument('--epochs',type=int,default=20000)
p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--cosine',type=int,default=0);p.add_argument('--out');p.add_argument('--bench',type=int,default=0)
p.add_argument('--device',default='cpu');p.add_argument('--noise',type=float,default=0);p.add_argument('--split',default='random',choices=['random','lowlam','paper'])
a=p.parse_args(); wide=a.arm=='rvwide'; a.arm='rv' if wide else a.arm; torch.set_num_threads(1)
sb=a.data.startswith('SB')
z=np.load(f'data/{a.data}.npz');raw=z['x'];n=2 if sb else 8;raw=raw.conj() if a.data=='FMO6' else raw;S=40 if sb else 80
iu=[(i,j) for i in range(n) for j in range(i,n)]; col=[1+n*i+j for i,j in iu]
R=raw[:,:,col]; diag=[k for k,(i,j) in enumerate(iu) if i==j]; off=[k for k in range(len(iu)) if k not in diag]
# --noise: networks see Rn in training, validation and the rollout seed; test metrics are against clean R
g0=np.random.default_rng(5); Rn=R+a.noise*(g0.normal(size=R.shape)+1j*g0.normal(size=R.shape)) if a.noise else R.copy()
Rn[:,:,diag]=Rn[:,:,diag].real
C=Rn.copy(); C[:,:,diag]=Rn[:,:,diag].real*(1+1j)
if a.arm=='rv':   # order: populations real only, coherences Re,Im
    chan=[];
    for k in range(len(iu)): chan+= [(k,0)] if k in diag else [(k,0),(k,1)]
    D=np.stack([Rn[:,:,k].real if q==0 else Rn[:,:,k].imag for k,q in chan],-1)
    dch=[c for c,(k,q) in enumerate(chan) if k in diag]
else: D=np.concatenate([C.real,C.imag],-1); dch=diag; chan=[(k,0) for k in range(len(iu))]+[(k,1) for k in range(len(iu))]
D=torch.tensor(D,dtype=torch.float32,device=a.device)
perm=np.random.default_rng(0).permutation(len(D)); nte=int(.2*len(D));nva=int(.1*len(D)); te,va,tr=perm[:nte],perm[nte:nte+nva],perm[nte+nva:]
if a.split=='lowlam':   # test on the lowest fifth of coupling strengths, unseen in training and validation (as scouting/linear_baseline/gausskrr_holdout.py)
    K=z['keys'];j=0 if sb else 1;lv=np.unique(K[:,j]);hh=np.isin(K[:,j],lv[:max(1,len(lv)//5)])
    rest=np.random.default_rng(0).permutation(np.where(~hh)[0]);te=np.where(hh)[0];va=rest[:len(rest)//8];tr=rest[len(rest)//8:]
if a.split=='paper':   # spin-boson only: 400 training runs by farthest-point sampling on raw (lambda,gamma,beta), windows split 80/20 as in the paper's prep script.
    # First point unknown; raw axes and these starts keep both test runs named in the paper's scripts (lambda .6, gamma 8 and 9, beta 1) out of training.
    assert sb; K=z['keys']; clue=[i for i,k in enumerate(K) if k[0]==.6 and k[1] in(8,9) and k[2]==1]
    def fps(i0):
        s=[i0];d=np.linalg.norm(K-K[i0],axis=1);d[i0]=-1
        while len(s)<400: i=int(d.argmax());s.append(i);d=np.minimum(d,np.linalg.norm(K-K[i],axis=1));d[s]=-1
        return np.array(s)
    ok=[s for s in map(fps,np.random.default_rng(0).permutation(500)[:30]) if not np.isin(clue,s).any()]
    tr=ok[a.seed%len(ok)]; te=np.setdiff1d(np.arange(500),tr); va=tr[:50]   # va only feeds the logged rollouts
def win(ix):
    X,Y=[],[]
    for k in range(320//S): X.append(D[ix,k*S:81+k*S]);Y.append(D[ix,81+k*S:81+(k+1)*S])
    return torch.cat(X).flatten(1),torch.cat(Y).flatten(1)
nc=D.shape[-1]; X,Y=win(tr);Xv,Yv=win(va)
if a.split=='paper': q=np.random.default_rng(a.seed).permutation(len(X));k=int(.8*len(X));Xv,Yv,X,Y=X[q[k:]],Y[q[k:]],X[q[:k]],Y[q[:k]]
torch.manual_seed(a.seed)
class CL(nn.Module):     # W=(Wr,Wi) applied as the real block matrix [[Wr,-Wi],[Wi,Wr]] in one real matmul
    def __init__(s,i,o):
        super().__init__();b=math.sqrt(3/i);s.r=nn.Parameter(torch.empty(o,i).uniform_(-b,b));s.i=nn.Parameter(torch.empty(o,i).uniform_(-b,b));s.b=nn.Parameter(torch.zeros(2*o))
    def forward(s,x): return F.linear(x,torch.cat([torch.cat([s.r,-s.i],1),torch.cat([s.i,s.r],1)]),s.b)
class RL(nn.Linear):
    def __init__(s,i,o): super().__init__(i,o); b=math.sqrt(6/i); nn.init.uniform_(s.weight,-b,b); nn.init.zeros_(s.bias)
def npar(m): return sum(q.numel() for q in m.parameters())
class Net(nn.Module):
    def __init__(s,L,i,h,o): super().__init__(); s.l=nn.ModuleList([L(i,h),L(h,h),L(h,h),L(h,h),L(h,o)])
    def forward(s,x):
        for l in s.l[:-1]: x=F.relu(l(x))
        return s.l[-1](x)
hc,hr=(42,64) if sb else (111,128)
if wide: hr=2*hc   # width control: as many real hidden units as the CVNN, at ~2x its parameters
target=2*sum((i+1)*o for i,o in [(81*nc//2,hc),(hc,hc),(hc,hc),(hc,hc),(hc,S*nc//2)]) if a.arm!='rv' else None
if a.arm=='cv':
    net=Net(CL,81*nc//2,hc,S*nc//2)
    # window tensors are (time,channel) with channel=[Re..,Im..]; regroup to [all Re, all Im]
    def g(T,t): T=T.view(-1,t,2,nc//2); return torch.cat([T[:,:,0].flatten(1),T[:,:,1].flatten(1)],1)
    def ug(T,t): h=T.shape[1]//2; return torch.stack([T[:,:h].view(-1,t,nc//2),T[:,h:].view(-1,t,nc//2)],2).flatten(1)
    X,Y,Xv,Yv=g(X,81),g(Y,S),g(Xv,81),g(Yv,S)
    didx=torch.tensor([[t*(nc//2)+d for d in dch] for t in range(S)])
else:
    if a.arm=='rvenc': hr=min(range(8,400),key=lambda h:abs(81*nc*h+h+3*(h*h+h)+h*S*nc+S*nc-target))
    net=Net(RL,81*nc,hr,S*nc); didx=torch.tensor([[t*nc+d for d in dch] for t in range(S)])
net=net.to(a.device); didx=didx.to(a.device)
def loss(P,T): return F.mse_loss(P,T)+((P[:,didx].sum(-1)-1)**2).mean()
def rollout(ix):
    W=D[ix][:,:81]; out=[]
    with torch.no_grad():
        for _ in range(320//S):
            q=ug(net(g(W.flatten(1),81)),S) if a.arm=='cv' else net(W.flatten(1))
            q=q.view(len(ix),S,nc); out.append(q); W=torch.cat([W[:,S:],q],1)
    Q=torch.cat(out,1).cpu().numpy().astype(float); P=np.zeros((len(ix),320,len(iu)),complex)
    for c,(k,q) in enumerate(chan):
        if k in diag and q==1: continue
        P[:,:,k]+=Q[:,:,c]*(1 if q==0 else 1j)
    return P
def metrics(ix,full=False):
    P=rollout(ix);T=R[ix][:,81:401]; e=P-T; M=np.zeros((len(ix),320,n,n),complex)
    for k,(i,j) in enumerate(iu): M[:,:,i,j]=P[:,:,k]; M[:,:,j,i]=P[:,:,k].conj()
    m=dict(diag=abs(e[:,:,diag].real).mean(),off_re=abs(e[:,:,off].real).mean(),off_im=abs(e[:,:,off].imag).mean(),trace=abs(P[:,:,diag].real.sum(-1)-1).mean(),neg=(np.linalg.eigvalsh(M)<0).sum((1,2)).mean(),frob2=(abs(e[:,:,diag])**2).sum(-1).mean()+2*(abs(e[:,:,off])**2).sum(-1).mean())
    m={k:float(v) for k,v in m.items()}
    if full: m['per_traj_diag']=abs(e[:,:,diag].real).mean((1,2)).tolist(); m['per_traj_offre']=abs(e[:,:,off].real).mean((1,2)).tolist(); m['test_ix']=ix.tolist()
    return m
opt=torch.optim.Adam(net.parameters(),lr=a.lr); E=a.bench or a.epochs
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,E) if a.cosine else None
best=(9e9,None,0);hist=[];t0=time.time();done=0
ck=a.out+'.ck' if a.out else None
if ck and os.path.exists(ck):
    c=torch.load(ck,weights_only=False,map_location=a.device);net.load_state_dict(c['net']);opt.load_state_dict(c['opt']);best=c['best'];hist=c['hist'];done=c['ep'];t0-=c['t']
    if sch: sch.load_state_dict(c['sch'])
for ep in range(done+1,E+1):
    opt.zero_grad();l=loss(net(X),Y);l.backward();opt.step()
    if sch: sch.step()
    if ep%10==0 or ep==E:
        with torch.no_grad(): v=loss(net(Xv),Yv).item()
        if v<best[0]: best=(v,{k:q.clone() for k,q in net.state_dict().items()},ep)
        if ep%100==0 or ep in(10,20,50): hist.append((ep,l.item(),v))
        if ck and ep%1000==0:
            cur={k:q.clone() for k,q in net.state_dict().items()}; net.load_state_dict(best[1]); hist.append(('roll',ep,metrics(va),metrics(te))); net.load_state_dict(cur)
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),sch=sch.state_dict() if sch else None,best=best,hist=hist,ep=ep,t=time.time()-t0),ck+'.tmp');os.replace(ck+'.tmp',ck)
if a.bench: print(a.data,a.arm,npar(net),'ms/epoch',1e3*(time.time()-t0)/E,'loss',l.item(),v);raise SystemExit
net.load_state_dict(best[1])
json.dump(dict(args=vars(a),params=npar(net),n=[len(tr),len(va),len(te)],best_val=best[0],best_ep=best[2],time=time.time()-t0,hist=hist,test=metrics(te,True)),open(a.out,'w'))
print(a.out,npar(net),best[0],best[2])
