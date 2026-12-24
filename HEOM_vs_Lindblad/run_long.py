"""100k-epoch runs (FMO6 by default; second argument picks the dataset, e.g. SBheom; third is the split, random or lowlam; fourth the noise levels, e.g. 0; fifth the arms, e.g. rvenc; sixth the seeds, e.g. 3,4; 'cosine' as seventh decays the learning rate from 1e-3 to 0), clean and noisy, one after another on the GPU. Restartable: finished runs are skipped, partial ones resume."""
import subprocess,sys,os,itertools
os.makedirs('runs',exist_ok=True)
E=sys.argv[1] if len(sys.argv)>1 else '100000'
D=sys.argv[2] if len(sys.argv)>2 else 'FMO6'
SP=sys.argv[3] if len(sys.argv)>3 else 'random'
NS=sys.argv[4].split(',') if len(sys.argv)>4 else ['0','1e-3','1e-2']
AR=sys.argv[5].split(',') if len(sys.argv)>5 else ['cv','rv']
SD=sys.argv[6].split(',') if len(sys.argv)>6 else ['0','1','2']
COS=len(sys.argv)>7 and sys.argv[7]=='cosine'
for noise,s,m in itertools.product(NS,SD,AR):
    o=f'runs/{D}_{m}_s{s}_n{noise}{"" if SP=="random" else "_"+SP}{"_cos" if COS else ""}_e{E}.json'
    if os.path.exists(o): continue
    r=subprocess.run([sys.executable,'train_matched.py','--data',D,'--arm',m,'--seed',s,'--epochs',E,'--noise',noise,'--split',SP,'--device','cuda','--out',o]+(['--cosine','1'] if COS else []))
    print(o,'ok' if r.returncode==0 else 'FAILED',flush=True)
