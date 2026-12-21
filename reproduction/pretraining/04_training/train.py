"""每百步以可恢复检查点提交进度，正式入口仅供经核验队列调用。"""
from common import *
import fcntl,shutil,traceback
from concurrent.futures import ThreadPoolExecutor
def rng():
    n=np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state(),torch_mps=torch.mps.get_rng_state(),python=random.getstate(),numpy=(n[0],n[1].tolist(),*n[2:]))
def restore(state):
    torch.set_rng_state(state['torch_cpu']);torch.mps.set_rng_state(state['torch_mps'])
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    check(torch.equal(torch.mps.get_rng_state(),state['torch_mps']))
def go(r):
    name=r['run_id'];arch=r['architecture'];seed=int(r['seed']);source=r['source'];kind=r['init']
    cfg=P/'FROZEN_CONFIGS'/(name+'.json');conf=js(cfg)
    check(sha(cfg)==r['config_sha256'] and arch in APPROVED and conf['seed']==seed and conf['init']==kind)
    check(sha(W/WEIGHT[arch])==APPROVED[arch])
    dest=T/'real'/name;dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (dest/'done.json').exists():return
    start=time.time();torch.set_num_threads(2)
    check(device_info()['mps'] and device_info()['fallback']=='0')
    model,fp=initialize(arch,seed,kind)
    train=dataset(source,'train');val=dataset(source,'validation')
    seq,h=plan(len(train),seed)
    info={**fp,'sampling_sha256':h,'config':conf,'environment':device_info(),'code':{p.name:sha(p) for p in [Path(__file__),T/'common.py',*sorted((T/'core').glob('*.py'))]}}
    if (dest/'initial.json').exists():check(js(dest/'initial.json')==info,'Resume fingerprint mismatch')
    else:save(dest/'initial.json',info)
    init=dest/'initial.pt'
    if not init.exists():atomic_torch_save(dict(model=model.state_dict(),rng=rng(),plan=h),init)
    other=T/'real'/name.replace(kind,'PRETRAINED' if kind=='SCRATCH' else 'SCRATCH')/'initial.json'
    if other.exists():
        pair=js(other)
        check(pair['head']==fp['head'] and pair['encoder']!=fp['encoder'] and pair['scratch_encoder']==fp['scratch_encoder'] and pair['sampling_sha256']==h,'Pair mismatch')
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    step=0;best=-1.;best_at=0;logs=[];vals=[];elapsed=0.
    latest=dest/'resume.pt';final=dest/'final.pt';bestfile=dest/'best.pt'
    if final.exists() or latest.exists():
        state=torch.load(final if final.exists() else latest,weights_only=True,map_location='cpu')
        step=state['step'];best_at=state['best_step'];best=state['best'];logs=state['training'];vals=state['validation'];elapsed=state['elapsed']
        check(state['info']==info and state['cursor']==step*8==len(logs)*8 and state['scheduler']==dict(step=step,lr=learning_rate_at_update(step)) and len(vals)*100==step)
        model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);restore(state['rng'])
        if not bestfile.exists() or torch.load(bestfile,weights_only=True,map_location='cpu')['step']!=best_at:
            check(step==best_at);linkcopy(final if final.exists() else latest,bestfile)
        del state
        print(now(),'resumed',step,flush=True)
    print(now(),'ready',name,len(train),len(val),step,flush=True)
    with ThreadPoolExecutor(2) as workers:
        for i in range(step+1,6001):
            batch=workers.map(lambda z:micro(train,z),seq[8*(i-1):8*i])
            row=update(model,opt,i,batch);logs.append(row)
            if i==1:check(fingerprint(model,arch,True)!=fp['encoder'],'Frozen encoder')
            if i%100:continue
            score=validate(model,val);check(np.isfinite(score))
            vals.append(dict(step=i,dice=score))
            if score>best:best=score;best_at=i
            spent=elapsed+time.time()-start
            payload=dict(info=info,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=dict(step=i,lr=row['lr']),rng=rng(),step=i,cursor=i*8,best=best,best_step=best_at,training=logs,validation=vals,elapsed=spent)
            target=final if i==6000 else latest
            atomic_torch_save(payload,target)
            if best_at==i:linkcopy(target,bestfile)
            save(dest/'training.csv',logs);save(dest/'validation.csv',vals)
            status=dict(run_id=name,pid=os.getpid(),step=i,draws=i*8,seconds=spent,seconds_per_100=spent/i*100,updates_s=i/spent,remaining_s=(6000-i)*spent/i,train_loss=row['loss'],val_dice=score,best_step=best_at,lr=row['lr'],driver_gib=torch.mps.driver_allocated_memory()/2**30,updated=now())
            save(dest/'progress.json',status)
            print(json.dumps(status),flush=True)
    check(len(logs)==6000 and len(vals)==60 and max(vals,key=lambda z:z['dice'])['step']==best_at)
    for file,expected in [(bestfile,best_at),(final,6000)]:
        state=torch.load(file,map_location='cpu',weights_only=True)
        check(state['info']==info and state['step']==expected and state['cursor']==8*expected)
        check(all(int(z['step'].item())==expected for z in state['optimizer']['state'].values()))
        model.load_state_dict(state['model'],strict=True)
        check(all(t.isfinite().all().item() for t in state['model'].values()))
        del state
    save(dest/'done.json',dict(run_id=name,config_sha256=sha(cfg),steps=6000,draws=48000,best_step=best_at,best_validation=best,final_validation=vals[-1]['dice'],best_sha256=sha(bestfile),final_sha256=sha(final),seconds=elapsed+time.time()-start,completed=now()))
    latest.unlink(missing_ok=True)
def linkcopy(src,dst):
    tmp=dst.with_suffix('.link')
    tmp.unlink(missing_ok=True)
    try:os.link(src,tmp)
    except OSError:shutil.copyfile(src,tmp)
    tmp.replace(dst)
if __name__=='__main__':
    check((R/'00_recovery/data_audit/SPLIT11_AUDIT.json').exists() and js(R/'00_recovery/data_audit/SPLIT11_AUDIT.json')['status']=='VERIFIED_WITH_LIMITATIONS')
    check(js(R/'03_weight_mapping/ENCODER_COMPATIBILITY.json')['architecture_audits'][sys.argv[1].split('_')[1]]['status']=='VERIFIED')
    go(next(r for r in read(P/'TRAINING_MATRIX.csv') if r['run_id']==sys.argv[1]))
