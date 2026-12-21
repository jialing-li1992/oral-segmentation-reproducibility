"""仅复用已冻结划分和训练程序，限制训练范围，不改原归档。"""
import os,sys,fcntl,subprocess,collections,math
from pathlib import Path
os.umask(0o077)
H=Path(__file__).resolve().parents[1]
B=Path(os.getenv('V24',H.parents[1]/'major_revision_v2_4')).resolve()
sys.path[:0]=[str(B/'04_training'),str(B/'05_inference')]
import common as c,train as tr,infer as inf
from common import read,save,js,sha,check,now,S,O,random,torch,np,hashlib,json
A=H/'private'
PAIRS=Path(os.getenv('CANDIDATES',H.parent/'02_robustness/private/pairs.csv'))
ARM={'AP_LABEL':S,'AP_MIX':S,'BD_LABEL':O,'BD_MIX':O,'BD_REPLACE':O}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def source_rows(src):
    smart=src==S
    names=read(c.D/'frozen_splits'/('smart_ap_seed11.csv' if smart else 'oraltrid_bd_seed11.csv'))
    m=c.manifest(src,'train')
    held={r['image_identity_sha256'] for r in names if r['split']!='train'}
    pool=[r for r in names if r['split']=='train']
    check([r['image_identity_sha256'] for r in pool]==[r['image_identity_sha256'] for r in m])
    check(not held&{r['image_identity_sha256'] for r in m})
    if smart:
        sets=[{r['subject_id'] for r in names if r['split']==s} for s in ('train','validation','test')]
        check([len(x) for x in sets]==[88,26,25] and len(set.union(*sets))==139)
    pairs=read(PAIRS)
    check(len(pairs)==36)
    banned={p[a] for p in pairs for a,b in [('i','j'),('j','i')] if p[b] in held}
    clean=[i for i,t in enumerate(m) if t['image_identity_sha256'] not in banned and int(t['foreground_pixels'])>0]
    check(len(clean)==(162 if smart else 430))
    if smart:
        dia={r['original_sha256']:r['diagnosis_from_official_metadata'] for r in read(c.D/'manifests/smart_om_lesion_canonical.csv') if r['top_level_category']=='03. OPMD'}
        label=[i for i in clean if pool[i]['category']=='03. OPMD' and 'homogenous leukoplakia' in [s.casefold().strip() for s in dia[pool[i]['image_identity_sha256']].split('|')]]
        check(len(label)==60 and len({pool[i]['subject_id'] for i in label})==28)
    else:
        label=[i for i in clean if pool[i]['class_folder']=='OLK']
        check(len(label)==154)
    cls=lambda i:pool[i]['category' if smart else 'class_folder']
    cats=sorted(set(map(cls,clean)))
    groups={k:[i for i in clean if cls(i)==k] for k in cats}
    frac={k:len(g)*len(label)/len(clean) for k,g in groups.items()}
    quotas={k:int(v) for k,v in frac.items()}
    for k in sorted(cats,key=lambda k:(quotas[k]-frac[k],k))[:len(label)-sum(quotas.values())]:quotas[k]+=1
    rng=random.Random(20261220)
    mixed=sorted(i for k in cats for i in rng.sample(groups[k],quotas[k]))
    check(len(mixed)==len(label) and len(set(map(cls,mixed)))>1)
    return m,pool,label,mixed
def spec(arm,seed,inputs):
    src=ARM[arm];pr='A-P' if src==S else 'B-D'
    baseline='P24_SEGFORMER_'+pr+'_SCRATCH_'+str(seed)
    cfg=js(c.P/'FROZEN_CONFIGS'/(baseline+'.json'))
    base=c.T/'real'/baseline
    check(js(base/'done.json')['steps']==6000 and js(base/'initial.json')['config']==cfg)
    m,pool,l,mix=inputs
    ids=l if arm.endswith('LABEL') else mix
    repl={}
    if arm=='BD_REPLACE':
        empty,=[i for i,t in enumerate(m) if int(t['foreground_pixels'])==0]
        ids=[i for i in range(len(m)) if i!=empty]
        check(len(ids)==447 and pool[empty]['class_folder']=='OLK')
        options=[i for i in ids if pool[i]['class_folder']==pool[empty]['class_folder']]
        order,h=c.plan(len(m),seed)
        check(h==js(base/'initial.json')['sampling_sha256'])
        rng=random.Random(20261220+seed);pick=[]
        for j,(i,_) in enumerate(order):
            if i!=empty:continue
            if not pick:pick=options[:];rng.shuffle(pick)
            repl[str(j)]=pick.pop()
        check(0<len(repl)<200)
    rid='E241_'+arm+'_SCRATCH_'+str(seed)
    cfg.update(run_id=rid,arm=arm,baseline=baseline,train_indices=ids,replace=repl,train_count=len(ids),patients=len({pool[i]['subject_id'] for i in ids}) if src==S else None,ordered_manifest_digest=digest(m),protocol_digest=sha(H/'public/EXPLORATORY_PROTOCOL.md'),candidate_digest=sha(PAIRS),extension_digest=sha(Path(__file__)))
    return cfg
def freeze():
    assert not (A/'queue.csv').exists()
    inputs={s:source_rows(s) for s in (S,O)}
    rows=[]
    for seed in (101,202,303):
        for arm in ARM:
            cfg=spec(arm,seed,inputs[ARM[arm]])
            p=A/'FROZEN_CONFIGS'/(cfg['run_id']+'.json')
            save(p,cfg)
            rows.append(dict(run_id=cfg['run_id'],seed=seed,arm=arm,source=cfg['source'],architecture='SEGFORMER',init='SCRATCH',train_count=cfg['train_count'],patients=cfg['patients'],replaced=len(cfg['replace']),config_sha256=sha(p)))
    save(A/'queue.csv',rows)
    save(A/'lock.json',dict(time=now(),queue=sha(A/'queue.csv'),code={k:sha(B/k) for k in ['04_training/train.py','04_training/common.py','05_inference/infer.py']},driver=sha(__file__)))
    print('preflight OK',[(r['arm'],r['train_count'],r['patients'],r['replaced']) for r in rows[:5]])
def queue():
    lock=js(A/'lock.json')
    check(sha(__file__)==lock['driver'] and sha(A/'queue.csv')==lock['queue'] and all(sha(B/k)==v for k,v in lock['code'].items()))
    rows=read(A/'queue.csv');check(len(rows)==15)
    for r in rows:
        p=A/'FROZEN_CONFIGS'/(r['run_id']+'.json')
        check(sha(p)==r['config_sha256'] and sha(H/'public/EXPLORATORY_PROTOCOL.md')==js(p)['protocol_digest'])
    return rows
def fit(row,smoke=False):
    cfg=js(A/'FROZEN_CONFIGS'/(row['run_id']+'.json'))
    src=cfg['source'];seed=cfg['seed']
    check(cfg==spec(row['arm'],seed,source_rows(src)))
    orig=c.dataset
    def subset(source,role):
        if role=='validation':return orig(source,role)
        data=[]
        for i in cfg['train_indices']:
            t=m[i];a=c.getref(t);check(a.any())
            x,y,v,meta=c.resize_and_pad(c.getimg(t),a);data.append((x,y,v,meta,None))
        return data
    def planning(n,seed):
        if cfg['arm']!='BD_REPLACE':return c.plan(n,seed)
        lut={v:i for i,v in enumerate(cfg['train_indices'])}
        order,h=c.plan(len(m),seed)
        rows=[(lut[cfg['replace'].get(str(j),i)],aug) for j,(i,aug) in enumerate(order)]
        check(sum(cfg['train_indices'][new[0]]!=old[0] for old,new in zip(order,rows))==len(cfg['replace']))
        return rows,digest([h,cfg['train_indices'],cfg['replace']])
    m=c.manifest(src,'train')
    check(digest(m)==cfg['ordered_manifest_digest'])
    check(all(sha(A/f.relative_to(c.T))==sha(f) for f in (c.T/'common.py',*sorted((c.T/'core').glob('*.py')))))
    check(row['run_id'].replace('SCRATCH','PRETRAINED')!=row['run_id'])
    tr.P=A;tr.T=A;tr.dataset=subset;tr.plan=planning
    if smoke:
        torch.set_num_threads(2)
        model,fp=c.initialize('SEGFORMER',seed,'SCRATCH')
        check(fp['encoder']==js(c.T/'real'/cfg['baseline']/'initial.json')['encoder'])
        order,h=planning(len(cfg['train_indices']),seed)
        data=subset(src,'train');opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
        log=c.update(model,opt,1,[c.micro(data,item) for item in order[:8]])
        check(c.fingerprint(model,'SEGFORMER',True)!=fp['encoder'])
        save(H/'smoke'/(row['arm']+'.json'),log)
        print('smoke',row['arm'],log['loss'],flush=True)
        return
    tr.go(row)
    d=A/'real'/row['run_id']
    init=js(d/'initial.json');base=js(c.T/'real'/cfg['baseline']/'initial.json')
    check(all(init[k]==base[k] for k in ('encoder','head','seed')))
    check(js(d/'done.json')['config_sha256']==row['config_sha256'])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':freeze()
    elif mode=='smoke':
        for row in queue()[:5]:fit(row,True)
    elif mode=='fit':fit(next(r for r in queue() if r['run_id']==sys.argv[2]))
    elif mode=='infer':
        rows=queue()
        check(all((A/'real'/r['run_id']/'done.json').exists() for r in rows))
        inf.R=A;inf.T=A;inf.P=A;inf.OUT=A/'evaluation';inf.PRIVATE=inf.OUT/'private';inf.PRIVATE.mkdir(parents=True,exist_ok=True)
        inf.completed=lambda:rows
        inf.run()
    else:raise ValueError(mode)
