"""100k-epoch FMO6 runs, clean and noisy, one after another on the GPU. Restartable: finished runs are skipped, partial ones resume."""
import subprocess,sys,os,itertools
os.makedirs('runs',exist_ok=True)
E=sys.argv[1] if len(sys.argv)>1 else '100000'
for noise,s,m in itertools.product(('0','1e-3','1e-2'),'012',('cv','rv')):
    o=f'runs/FMO6_{m}_s{s}_n{noise}_e{E}.json'
    if os.path.exists(o): continue
    r=subprocess.run([sys.executable,'train_matched.py','--data','FMO6','--arm',m,'--seed',s,'--epochs',E,'--noise',noise,'--device','cuda','--out',o])
    print(o,'ok' if r.returncode==0 else 'FAILED',flush=True)
