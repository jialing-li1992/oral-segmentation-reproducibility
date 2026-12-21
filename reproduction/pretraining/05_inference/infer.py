"""源验证选点和最终权重的固定目标评价。"""
from pathlib import Path
import sys,fcntl,os,itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'04_training'))
from common import *
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
OUT=R/'05_inference';PRIVATE=OUT/'private'
def cohort(target,binding):
    smart=target==S
    key='record_id' if smart else 'annotation_relative_path'
    path=D/'frozen_splits'/('C3_smart_seed11.csv' if smart else 'C3_oraltrid_seed11.csv')
    check(sha(path)==('92c27973973ad3e014c39052282368e41d61d633811d2df92c622be2a69cf16a' if smart else '5ec7d1cf897ac9789bb64d54900dace07879905b624297de1dcf8fbc9ea5819b'))
    meta={m[key]:m for m in read(D/'data_validation/frozen_mask_cache_manifest.csv') if m['dataset']==target}
    rows=[]
    for a in read(path):
        if a['split']!='test':continue
        m=meta[a[key]]
        check(a['split_seed']=='11' and a['dataset']==target and a['original_sha256' if smart else 'image_identity_sha256']==m['image_identity_sha256'])
        check(a['subject_id_reliable']=='YES' if smart else a['frozen_reference_annotation_path'].endswith(m['annotation_relative_path']))
        rows.append({**m,'unit_key':a['subject_id_normalized' if smart else 'image_identity_sha256']})
    check(len(rows)==len(set(m['image_identity_sha256'] for m in rows))==(26 if smart else 160))
    check(len(set(m['unit_key'] for m in rows))==(16 if smart else 160))
    entries=sorted((m['image_identity_sha256'],m['annotation_relative_path'],m['mask_array_sha256']) for m in rows)
    check(hashlib.sha256(json.dumps(entries,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()==binding)
    return rows
def score(row,m,path):
    with Image.open(path) as im:b=np.asarray(im)>0
    a=getref(m).astype(bool)
    n=np.count_nonzero(a);k=np.count_nonzero(b);tp=np.count_nonzero(a&b)
    check(n and a.shape==b.shape)
    mean=hd=normmean=normhd=''
    if k:
        def surface(x):return np.argwhere(x^binary_erosion(x,np.ones((3,3)),border_value=0))
        x,y=surface(a),surface(b)
        u,v=cKDTree(x).query(y)[0],cKDTree(y).query(x)[0]
        mean=(u.sum()+v.sum())/(len(u)+len(v));hd=max(np.percentile(u,95),np.percentile(v,95))
        d=np.hypot(*a.shape);normmean=mean/d;normhd=hd/d
    return dict(**row,image_key=m['image_identity_sha256'],unit_key=m['unit_key'],reference_sha256=m['mask_array_sha256'],prediction_sha256=sha(path),prediction_path=path.relative_to(R).as_posix(),dice=2*tp/(n+k),iou=tp/(n+k-tp),precision=tp/k if k else '',recall=tp/n,assd=mean,hd95=hd,normalized_assd=normmean,normalized_hd95=normhd,empty_prediction=int(not k),zero_dice=int(tp==0))
def completed():
    rows=read(R/'V2_4_TRAINING_QUEUE.csv')
    check(not any(r['status'] in ('Running','Retrying','Planned') for r in rows),'Unfinished queue')
    groups={}
    for r in rows:
        if r['status']=='Completed':groups.setdefault((r['architecture'],r['seed']),[]).append(r)
    return [r for group in groups.values() if len(group)==4 for r in group]
def run():
    torch.set_num_threads(2);PRIVATE.mkdir(exist_ok=True)
    lock=(PRIVATE/'evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=completed();check(rows)
    results=[];matrix=[]
    with ThreadPoolExecutor(3) as pool:
        for cp,r in itertools.product(['best','final'],rows):
            rid=r['run_id'];d=T/'real'/rid;done=js(d/'done.json')
            p=d/(cp+'.pt');checkpoint_hash=sha(p)
            check(checkpoint_hash==done[cp+'_sha256'] and done['config_sha256']==r['config_sha256'])
            state=torch.load(p,map_location='cpu',weights_only=True)
            cfg=state['info']['config'];check(cfg==js(P/'FROZEN_CONFIGS'/(rid+'.json')))
            step=state['step'];check(step==(done['best_step'] if cp=='best' else 6000))
            model=models.build_model(cfg['model'],cfg['seed']);model.load_state_dict(state['model'],strict=True)
            del state
            model=model.eval().to('mps')
            for target in (S,O):
                binding=cfg['reference_digest'][target];ms=cohort(target,binding)
                cell=dict(run_id=rid,architecture=r['architecture'],source=r['source'],init=r['init'],seed=r['seed'],checkpoint=cp,target=target)
                dest=PRIVATE/rid/cp/target;dest.mkdir(parents=True,exist_ok=True)
                base={**cell,'step':step,'checkpoint_digest':checkpoint_hash,'cohort_digest':binding,'engine':sha(__file__),'common':sha(T/'common.py')}
                status=dest/'done.json';scores=dest/'scores.csv'
                if status.exists():
                    old=js(status);check(old['base']==base and sha(scores)==old['scores'])
                    cases=read(scores)
                    check(all(sha(R/z['prediction_path'])==z['prediction_sha256'] for z in cases))
                else:
                    futures=[]
                    for m in ms:
                        x=getimg(m);arr,_,_,meta=resize_and_pad(x,np.zeros(x.shape[:2],dtype=np.uint8))
                        pred=predict(model,arr,meta)
                        path=dest/(m['image_identity_sha256']+'.png');temp=path.with_suffix('.part')
                        Image.fromarray(pred*255).save(temp,format='PNG',compress_level=1);temp.replace(path)
                        futures.append(pool.submit(score,cell,m,path))
                    cases=[f.result() for f in futures]
                    save(scores,cases);save(status,dict(base=base,scores=sha(scores),completed=now()))
                check(len(cases)==len(ms) and len({z['image_key'] for z in cases})==len(ms))
                results.extend(cases)
                matrix.append(dict(**base,n_images=len(cases),n_units=len({z['unit_key'] for z in cases}),device='mps',precision='FP32',status='Completed'))
                save(OUT/'PRETRAINING_INFERENCE_MATRIX.csv',matrix)
                print(now(),rid,cp,target,len(cases),flush=True)
            del model
    check(len(results)==len(rows)*372)
    save(PRIVATE/'PRETRAINING_CASE_LEVEL_SCORES.csv',results)
if __name__=='__main__':run()
