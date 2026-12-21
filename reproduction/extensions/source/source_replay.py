"""Replay post hoc checks from authorized external inputs without writing to the release."""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, subprocess, sys
from check_source import ROOT, read, check, verify, sha

def location(key,folder=True):
    value=os.environ.get(key,'')
    check(value and Path(value).is_absolute(),f'Set {key} to an external absolute path')
    path=Path(value).resolve()
    if folder:check(path.is_dir(),f'Missing {key} directory')
    return path
def paths():
    private=location('SOURCE_WORK',False)
    engine=location('SOURCE_ENGINE') if os.environ.get('SOURCE_ENGINE') else ROOT.parents[1]/'pretraining'
    baseline=location('SOURCE_V24')
    roster=location('SOURCE_ROSTER')
    archive=location('D0_ARCHIVE')
    data=location('D0_DATA')
    for p in (ROOT,engine.parent,baseline,roster,archive,data):
        check(not private.is_relative_to(p) and not p.is_relative_to(private),'Choose a separate private workspace outside release and inputs')
    check(not private.is_symlink(),'Invalid working directory')
    return private,engine,baseline,roster,archive,data
def run(cwd,args,env):
    subprocess.run([sys.executable,'-Bu',*map(str,args)],cwd=cwd,env=env,check=True)
def environment(work,archive,data):
    return dict(os.environ,D0_ARCHIVE=str(archive),D0_DATA=str(data),V24=str(work/'pretraining'),
                CANDIDATES=str(work/'02_robustness/private/pairs.csv'),PYTHONDONTWRITEBYTECODE='1',
                PYTORCH_ENABLE_MPS_FALLBACK='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
def copy(src,dst):
    check(not dst.exists() and not dst.is_symlink(),'Refusing to replace an existing path')
    dst.parent.mkdir(mode=0o700,exist_ok=True,parents=True)
    shutil.copyfile(src,dst)
def link(src,dst):
    check(src.exists(),f'Unavailable external input for {dst.name}')
    dst.parent.mkdir(mode=0o700,exist_ok=True,parents=True)
    dst.symlink_to(src.resolve(),target_is_directory=src.is_dir())
def cfg():
    return json.loads((ROOT/'source_config.json').read_text())
def inspect_queue(work):
    p=work/'09_extension/private'
    queue=read(p/'queue.csv')
    known={r['run_id']:r for r in cfg()['runs']}
    check(len(queue)==len(known)==15 and {r['run_id'] for r in queue}==set(known),'Queue differs from the release')
    for r in queue:
        d=known[r['run_id']]
        for k in ('arm','source','seed','train_count'):check(str(d[k])==r[k],'Run settings differ')
        check(str(d['replaced_slots'])==r['replaced'] and (str(d['patients']) if d['patients'] else '')==r['patients'],'Training scope mismatch')
    return queue
def prepare(use_existing):
    work,engine,base,roster,archive,data=paths()
    settings=cfg()['replay']['source_hashes']
    ref=location('SOURCE_ARCHIVE') if use_existing else None
    if ref:check(not ref.is_relative_to(work) and not work.is_relative_to(ref),'Use a separate workspace')
    for k,h in settings.items():
        check(sha(engine/k)==h,'Incorrect pretraining module or frozen configuration')
    check(not work.exists(),'Use a fresh SOURCE_WORK directory')
    work.mkdir(mode=0o700,parents=True)
    public=work/'09_extension/public'
    out=work/'09_extension/private'
    v=work/'pretraining'
    for f in ('extension.py','analyze_extension.py','EXPLORATORY_PROTOCOL.md'):
        copy(ROOT/f,public/f)
    for name in settings:
        copy(engine/name,v/name)
        if name=='04_training/common.py' or name.startswith('04_training/core/'):
            copy(engine/name,out/Path(name).relative_to('04_training'))
    for key in ('04_training/real','05_inference/private','06_statistics/PRETRAINING_ANALYSIS_RECORD.json'):
        link(base/key,v/key)
    for name in ('pairs.csv','membership.csv'):
        link(roster/name,work/'02_robustness/private'/name)
    weights=os.environ.get('SOURCE_WEIGHTS')
    if weights and not use_existing:
        approved=location('SOURCE_WEIGHTS')/'mit-b0.bin'
        check(sha(approved)=='4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc','Unexpected local weight file')
        link(approved,v/'02_pretrained_weights/mit-b0.bin')
    if use_existing:
        for k in ('queue.csv','lock.json','FROZEN_CONFIGS','real','evaluation'):link(ref/k,out/k)
    else:
        run(work,[public/'extension.py','freeze'],environment(work,archive,data))
    inspect_queue(work)
    # 仅保存在外部受控副本。离线包不携带实际目录或病例索引。
    state=dict(mode='read_only_analysis' if use_existing else 'retraining',inputs=[str(p) for p in (engine,base,roster,archive,data)])
    (work/'workspace.json').write_text(json.dumps(state,indent=2))
    print('Private workspace prepared. No model was trained or evaluated.')
def execute(mode,run_id):
    work,engine,base,roster,archive,data=paths()
    state=json.loads((work/'workspace.json').read_text())
    check(state['inputs']==[str(p) for p in (engine,base,roster,archive,data)],'External input roots changed')
    public=work/'09_extension/public'
    out=public.parent/'private'
    for f in ('extension.py','analyze_extension.py','EXPLORATORY_PROTOCOL.md'):
        check(sha(public/f)==sha(ROOT/f),'Workspace driver drift')
    queue=inspect_queue(work)
    env=environment(work,archive,data)
    if mode=='analyze':
        run(work,[public/'analyze_extension.py'],env)
        print(json.dumps(verify(public.parent/'results'),indent=2))
        return
    check(state['mode']=='retraining' and not any((out/k).is_symlink() for k in ('real','evaluation')),'Existing evidence is read-only')
    if mode=='fit':
        selected=[r for r in queue if run_id in (r['run_id'],'all')]
        check(selected,'Supply a frozen run name or all')
        check((work/'pretraining/02_pretrained_weights/mit-b0.bin').is_file(),'The unchanged trainer requires the authorized local MiT digest guard. Prepare with SOURCE_WEIGHTS.')
        for r in selected:run(work,[public/'extension.py','fit',r['run_id']],env)
    else:
        run(work,[public/'extension.py',mode],env)
def replay_scores():
    # 仅在内存中按外部评分恢复病例自助法，无需网络、权重、照片或训练。
    import analyze_extension as a
    old=location('SOURCE_V24')
    study=location('SOURCE_ARCHIVE')
    roster=location('SOURCE_ROSTER')
    oldfile=old/'05_inference/private/PRETRAINING_CASE_LEVEL_SCORES.csv'
    doc=json.loads((old/'06_statistics/PRETRAINING_ANALYSIS_RECORD.json').read_text())
    check(sha(oldfile)==doc['source_sha256'],'Historical scores do not match their receipt')
    members=a.cohort(read(roster/'membership.csv'))
    selected={a.rid(a.CTRL,s) for s in a.SEEDS}
    prior,refs=a.bind([z for z in read(oldfile) if z['run_id'] in selected],members,old=True)
    queue=read(study/'queue.csv')
    check({r['run_id'] for r in queue}=={r['run_id'] for r in cfg()['runs']},'Unknown extension queue')
    tab=read(study/'evaluation/private/PRETRAINING_CASE_LEVEL_SCORES.csv')
    new,_=a.bind(tab,members,references=refs,queue=queue)
    actual,qa=a.analyze({**prior,**new},members,doc)
    keys=['comparison','source','target','subset','seed']
    maxerr=0.;n=0
    for cp,items in actual.items():
        key=lambda x:tuple(x[k] for k in keys)
        reference={key(x):x for x in read(ROOT/f'EXTENSION_DICE_{cp.upper()}.csv')}
        check(len(reference)==len(items)==40,'Incomplete release tables')
        for z in items:
            r=reference[key(z)]
            for k in z:
                if k.endswith(('_pct','95','_pp','_sd')) and r[k]!='':
                    err=abs(float(r[k])-float(z[k]))
                    check(err<=1e-9,'Released statistic or interval disagrees with case scores')
                    n+=1;maxerr=max(maxerr,err)
                else:check(str(z[k])==r[k],'Analysis definition or missingness differs')
    check(n==780,'Unexpected numerical coverage')
    print(json.dumps(dict(status='PASS',checked_values=n,largest_absolute_discrepancy=maxerr,
        internal_weighted_resample_error=qa['independent_max_abs_error_pp']),indent=2))
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','scores','prepare','prepare-existing','smoke','fit','infer','analyze'))
    p.add_argument('--run-id',default='')
    args=p.parse_args()
    if args.mode=='check':print(json.dumps(verify(),indent=2))
    elif args.mode=='scores':replay_scores()
    elif args.mode in ('prepare','prepare-existing'):prepare(args.mode=='prepare-existing')
    else:execute(args.mode,args.run_id)
