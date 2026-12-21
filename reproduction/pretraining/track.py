"""只记本次修订的阶段状态，避免修改历史目录。"""
import csv,datetime as dt,os,json,sys,fcntl
from pathlib import Path
R=Path(__file__).resolve().parent
def event(phase,detail,remain=None):
    with open(R/'13_logs/state.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        now=dt.datetime.now().astimezone().isoformat(timespec='seconds')
        q=R/'V2_4_TRAINING_QUEUE.csv'
        rows=list(csv.DictReader(q.open())) if q.exists() else []
        hist=R/'V2_4_EXECUTION_LOG.csv'
        with hist.open('a') as f:
            w=csv.writer(f)
            if not f.tell():w.writerow(['time','phase','details'])
            w.writerow([now,phase,detail])
        if remain:(R/'V2_4_REMAINING_WORK.md').write_text('# 后续工作\n\n'+remain+'\n')
        for file in ['V2_4_PROGRESS','PLANS','DECISIONS','RUNBOOK','V2_4_RUNBOOK','NEEDS_HUMAN']:
            with (R/(file+'.md')).open('a') as f:
                if not f.tell():f.write('# V2.4 '+file+'\n\n')
                f.write(f'- {now} [{phase}] {detail}\n')
        state=dict(revision='2.4',phase=phase,updated=now,details=detail,queue='V2_4_TRAINING_QUEUE.csv',planned_total=24,completed=sum(r['status']=='Completed' for r in rows),running=[r for r in rows if r['status']=='Running'],blocked=sum(r['status']=='Blocked' for r in rows),submission=False,public_release=False)
        for file in ['V2_4_STATE','STATE']:
            tmp=R/(file+'.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2));tmp.replace(R/(file+'.json'))
if __name__=='__main__':event(*sys.argv[1:])
