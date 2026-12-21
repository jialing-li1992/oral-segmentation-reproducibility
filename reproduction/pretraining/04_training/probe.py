"""独立短程速度与检查点回读试验。"""
from common import *
import subprocess
from concurrent.futures import ThreadPoolExecutor
def work(arch,kind,name,source):
    torch.set_num_threads(2)
    d=T/'smoke'/name;d.mkdir(parents=True,exist_ok=True)
    model,fp=initialize(arch,101,kind)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    ds=dataset(source,'train',16);val=dataset(source,'validation',4);seq,h=plan(len(ds),101,8*12)
    times=[];logs=[]
    with ThreadPoolExecutor(2) as pool:
        for i in range(1,13):
            a=time.time()
            log=update(model,opt,i,pool.map(lambda item:micro(ds,item),seq[(i-1)*8:i*8]))
            torch.mps.synchronize();b=time.time()
            logs.append(log);times.append([a,b])
            print(name,i,log['loss'],round(b-a,3),flush=True)
    t=time.time();score=validate(model,val);v=(time.time()-t)/len(val)
    check(np.isfinite(score) and fp['encoder']!=fingerprint(model,arch,True),'No encoder change')
    p=d/'probe.pt'
    atomic_torch_save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=torch.mps.get_rng_state(),step=12),p)
    obj=torch.load(p,map_location='cpu',weights_only=True)
    m=models.build_model(MODEL[arch],101);m.load_state_dict(obj['model'],strict=True)
    op=torch.optim.AdamW(m.parameters());op.load_state_dict(obj['opt'])
    check(all(torch.equal(t.cpu(),m.state_dict()[k]) for k,t in model.state_dict().items()))
    check(all(x['step'].item()==12 for x in op.state.values()))
    torch.mps.set_rng_state(obj['rng']);check(torch.equal(obj['rng'],torch.mps.get_rng_state()))
    save(d/'result.json',dict(start=times[2][0],end=times[-1][1],seconds_per_update=(times[-1][1]-times[2][0])/10,seconds_per_validation_image=v,driver_gib=torch.mps.driver_allocated_memory()/2**30,model=arch,init=kind,fp=fp,plan=h,encoder_updated=True,checkpoint_verified=True,source=source,validation=score,logs=logs,env=device_info()))
    p.unlink()
if __name__=='__main__':
    if len(sys.argv)>2:work(*sys.argv[1:])
    else:
        arch=sys.argv[1]
        for group in ['single','dual']:
            ps=[]
            for k,source in enumerate([S] if group=='single' else [S,O]):
                ps.append(subprocess.Popen([sys.executable,__file__,arch,('PRETRAINED' if arch in APPROVED and k==0 else 'SCRATCH'),arch+group+str(k),source]))
            check([x.wait() for x in ps]==[0]*len(ps),'Probe failed')
            print(subprocess.check_output(['sysctl','vm.swapusage']).decode(),flush=True)
