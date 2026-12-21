"""排程只读取运行资格、步数和资源，不读取目标分数。"""
from common import *
import fcntl,subprocess,shutil,re,signal
sys.path.insert(0,str(R))
from track import event
Q=R/'V2_4_TRAINING_QUEUE.csv'
LOG=R/'13_logs'
def swap():
    line=subprocess.check_output(['sysctl','vm.swapusage']).decode()
    return float(re.search(r'used =\s*([0-9.]+)M',line)[1])
def eligible():
    return {r['architecture'] for r in read(W/'PRETRAINED_WEIGHT_REGISTRY.csv') if r['compatibility_status']=='VERIFIED' and float(r['coverage'])==1}
def eta(seconds):return (dt.datetime.now().astimezone()+dt.timedelta(seconds=seconds)).isoformat(timespec='minutes')
def refresh(rows,phase,force=False):
    before=Q.read_bytes() if Q.exists() else b''
    for r in rows:
        d=T/'real'/r['run_id'];p=d/'progress.json'
        if p.exists():
            a=js(p)
            for k in ('step','draws','seconds','seconds_per_100','updates_s','remaining_s','updated','driver_gib'):r[k]=a[k]
        if (d/'done.json').exists():
            r.update(status='Completed',step=6000,draws=48000,remaining_s=0,seconds=js(d/'done.json')['seconds'],eta='',reason='')
        if r['status']=='Running' and r['step']!=r['last_eta_step']:
            r.update(eta=eta(r['remaining_s']),last_eta_step=r['step'])
    left=sum(max([r['remaining_s'] for r in rows if r['status'] in ('Planned','Running','Retrying') and r['pair']==pair] or [0]) for pair in set(r['pair'] for r in rows))
    key='|'.join(str((r['status'],r['step'],r['run_id'])) for r in rows)
    if not force and key==getattr(refresh,'key',None):return
    refresh.key=key
    for r in rows:r['queue_eta']=eta(left) if left else ''
    save(Q,rows)
    live=[r['run_id']+' '+str(r['step']) for r in rows if r['status']=='Running']
    msg='；'.join(live)+f" 完成 {sum(r['status']=='Completed' for r in rows)}/24，当前可执行队列预计 {eta(left) if left else '无剩余'}"
    print(now(),phase,msg,flush=True)
    event(phase,msg)
def main():
    lock=(LOG/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for line in (P/'PROTOCOL_SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ');check(sha(P/name)==h,'Frozen protocol mismatch')
    check(shutil.disk_usage(R).free>40*2**30 and torch.backends.mps.is_available())
    save(LOG/'scheduler.json',dict(pid=os.getpid(),started=now(),environment=device_info(),swap_mb=swap()))
    rows=read(P/'TRAINING_MATRIX.csv')
    for r in rows:
        arch=r['architecture'];ok=arch in eligible()
        est=6000*(1.47 if arch==RESNET else .48)+60*(59 if r['source']==S else 157)*(.066 if arch==RESNET else .020)
        r.update(status='Planned' if ok else 'Blocked',step=0,draws=0,total=6000,seconds=0,seconds_per_100='',updates_s='',remaining_s=est,eta='',queue_eta='',updated='',driver_gib='',pair=r['run_id'].replace(r['init'],'PAIR'),last_eta_step=-1,reason='' if ok else 'LICENSE_OR_MAPPING',pid='')
    refresh(rows,'SCHEDULE',True)
    for r in rows:
        d=T/'real'/r['run_id'];d.mkdir(exist_ok=True)
        f=(d/'lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);f.close()
    while True:
        for r in rows:
            if r['status']=='Blocked' and r['reason']=='LICENSE_OR_MAPPING' and r['architecture'] in eligible():r.update(status='Planned',reason='')
        active=[r for r in rows if r['status']=='Planned']
        if not active:break
        group=[r for r in active if r['pair']==active[0]['pair']]
        target=dt.datetime.fromisoformat(os.environ['V24_BUDGET_END']) if os.environ.get('V24_BUDGET_END') else None
        check(target is None or target.tzinfo is not None,'V24_BUDGET_END must include an offset')
        block=[r for r in rows if r['architecture']==group[0]['architecture'] and r['seed']==group[0]['seed']]
        if target is not None and all(r['status']=='Planned' and r['step']==0 for r in block) and dt.datetime.fromisoformat(eta(1.15*sum(r['remaining_s'] for r in block)/2))>target:
            for r in block:r.update(status='Blocked',reason='BUDGET')
            refresh(rows,'BUDGET');continue
        base=swap();procs=[]
        for r in group:
            log=(LOG/(r['run_id']+'.log')).open('a')
            p=subprocess.Popen([sys.executable,'-Bu',str(T/'train.py'),r['run_id']],stdout=log,stderr=subprocess.STDOUT)
            procs.append((r,p));r.update(status='Running',pid=p.pid)
        refresh(rows,'RUNNING')
        paused=None
        while any(p.poll() is None for r,p in procs):
            time.sleep(6);refresh(rows,'TRAINING')
            if len(procs)==2 and not paused and swap()-base>2048 and all(p.poll() is None for r,p in procs):
                paused=procs[1][1];paused.send_signal(signal.SIGSTOP);event('MEMORY','交换内存新增超过 2 GiB，暂停第二进程，首个进程完成后恢复。')
            if paused and procs[0][1].poll() is not None:
                paused.send_signal(signal.SIGCONT);paused=None
        for r,p in procs:
            if p.returncode!=0 or not (T/'real'/r['run_id']/'done.json').exists():r.update(status='Failed',reason=f'exit_{p.returncode}')
        refresh(rows,'PAIR_CHECK',True)
        if any(r['status']=='Failed' for r in group):
            event('DIAGNOSE','队列已保存。检查 13_logs 中失败记录后仅从最近成功提交的步数恢复。')
            return 2
    refresh(rows,'ELIGIBLE_TRAINING_ENDED',True)
if __name__=='__main__':sys.exit(main())
