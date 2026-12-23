import subprocess,sys,os,time
E=sys.argv[1]; jobs=[tuple(j.split(',')) for j in sys.argv[2:]]
def out(d,m,s): return f'runs/{d}_{m}_s{s}_e{E}.json'
run=[];t0=time.time()
def start(d,m,s):
    # extend from the shared checkpoint
    c=f'runs/{d}_{m}_s{s}.json'
    return subprocess.Popen([sys.executable,'train_matched.py','--data',d,'--arm',m,'--seed',s,'--epochs',E,'--out',c],stdout=open('runs/log.txt','a'),stderr=subprocess.STDOUT)
q=[j for j in jobs if not os.path.exists(out(*j))]
while q or run:
    while q and len(run)<4: j=q.pop(0); run.append((start(*j),j))
    for r in run[:]:
        if r[0].poll() is not None:
            run.remove(r)
            if r[0].returncode==0: os.replace(f'runs/{r[1][0]}_{r[1][1]}_s{r[1][2]}.json',out(*r[1])); print(round(time.time()-t0),*r[1],'ok',flush=True)
            else: print('FAILED',r[1],flush=True)
    time.sleep(1)
