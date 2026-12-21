"""按冻结矩阵逐单元保存、回读并评分；限定在获准的本地环境。"""
from c3io import *
import sys,argparse,collections,statistics,fcntl,traceback,platform
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch,PIL,scipy
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
def overlap(x,y):
    n=int(np.count_nonzero(x));m=int(np.count_nonzero(y));tp=int(np.count_nonzero(x&y))
    check(n>0 and x.shape==y.shape)
    return dict(dice=2*tp/(m+n),iou=tp/(n+m-tp),precision=tp/m if m else '',recall=tp/n,empty_prediction=int(m==0),zero_dice=int(tp==0))
def surface(x):
    return np.argwhere(x^binary_erosion(x,np.ones((3,3)),border_value=0))
def boundary(x,y):
    if not y.any():return dict(assd='',hd95='',normalized_assd='',normalized_hd95='')
    a=surface(x);b=surface(y)
    u=cKDTree(a).query(b)[0];v=cKDTree(b).query(a)[0]
    d=np.hypot(*x.shape);m=(u.sum()+v.sum())/(len(u)+len(v));h=max(np.percentile(u,95),np.percentile(v,95))
    return dict(assd=m,hd95=h,normalized_assd=m/d,normalized_hd95=h/d)
def score(path,data,r,cell,old,old_scores):
    with Image.open(path) as im:y=np.asarray(im)>0
    x=load_reference(data,r).astype(bool)
    result=overlap(x,y);i=r['image_identity_sha256']
    row=dict(**cell,image_key=i,unit_key=r['unit_key'],reference=r['mask_array_sha256'],prediction=sha(path),**result,**boundary(x,y))
    if old:
        f=old/'predictions'/(old.name+'__sha256-'+i+'__prediction_restored.png')
        with Image.open(f) as im:z=np.asarray(im)>0
        prev=overlap(x,z);arch=old_scores[i]
        check(arch['source_run_id']==cell['source_run_id'] and arch['evaluation_id']==old.name and arch['target_dataset']==cell['target'])
        err=max(abs(prev[k]-float(arch[col])) for k,col in [('dice','Dice'),('iou','IoU')])
        check(err<1e-10 and prev['empty_prediction']==int(arch['empty_prediction_failure'].lower()=='true'),'Archive regression failed')
        row.update(archive_dice=prev['dice'],archive_iou=prev['iou'],archive_empty=prev['empty_prediction'],archive_error=err,pixel_disagreement=np.mean(y!=z))
    return row
def mean(rows,key):
    a=collections.defaultdict(list)
    for r in rows:a[r['unit_key']].append(float(r[key]))
    return statistics.mean(statistics.mean(v) for v in a.values())
def compare(rows,cell):
    return dict(**cell,images=len(rows),archive_dice=mean(rows,'archive_dice'),replay_dice=mean(rows,'dice'),delta_dice=mean(rows,'dice')-mean(rows,'archive_dice'),archive_iou=mean(rows,'archive_iou'),replay_iou=mean(rows,'iou'),max_image_abs_dice=max(abs(float(r['dice'])-float(r['archive_dice'])) for r in rows),max_archive_error=max(float(r['archive_error']) for r in rows),mean_pixel_disagreement=statistics.mean(float(r['pixel_disagreement']) for r in rows),archive_empty=sum(int(r['archive_empty']) for r in rows),replay_empty=sum(int(r['empty_prediction']) for r in rows))
def run(args):
    D,data,out,priv,proto=args.archive,args.data,args.audit,args.private,args.protocol
    sys.path.insert(0,str(D.resolve()))
    from src.models import build_model
    from src.data import load_original_rgb,resize_and_pad,restore_mask_to_original
    torch.set_num_threads(2);torch.manual_seed(101)
    plans=proto/'C3_ADDITIONAL_SPLIT_MATRIX.csv'
    hashes=js(proto/'C3_PROTOCOL_FINGERPRINT.json')['sha256']
    for p in [plans,D/'src/data.py',D/'src/models.py',D/'registry/C3_EVALUATION_RUNS.csv']:check(sha(p)==hashes[p.name])
    plan=read(plans);ck=index(read(out/'C3_ALL_CHECKPOINTS.csv'),'source_run_id');cohort=read(priv/'C3_TARGET_COHORTS.csv')
    regs=read(D/'registry/C3_EVALUATION_RUNS.csv');runs=index(read(D/'registry/runs.csv'),'run_id')
    refs=read(out/'C3_REFERENCE_SELECTION_AUDIT.csv');lock=(priv/'batch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    version=digest([sha(Path(__file__)),sha(Path(__file__).with_name('c3io.py'))])
    writejs(priv/'process.json',dict(pid=os.getpid(),started=now(),arguments=sys.argv,python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,pillow=PIL.__version__,device=args.device,version=version))
    allrows=[];log=[];parity=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool,torch.inference_mode():
        for c in plan:
            s=c['split_seed'];t=c['target'];rid=c['run_id'];src=c['source_run_id'];meta=ck[src]
            if s!='11':
                check(len(parity)==8 and max(abs(x['delta_dice']) for x in parity)<=0.01,'Investigate baseline deviation')
                if args.baseline_only:break
            folder=priv/'predictions'/rid;folder.mkdir(parents=True,exist_ok=True)
            scorepath=folder/'scores.csv';status=folder/'status.json'
            targets=[r for r in cohort if r['split_seed']==s and r['target']==t]
            tag=next(x for x in refs if x['split_seed']==s and x['target']==t)
            bind=digest([(r['image_identity_sha256'],r['annotation_relative_path'],r['mask_array_sha256']) for r in targets])
            check(bind==tag['binding_sha256'] and sha(manifest(D,t,s))==tag['manifest_sha256'])
            p=D/meta['checkpoint_path'];check(sha(p)==meta['checkpoint_sha256'] and meta['checkpoint_path']==runs[src]['checkpoint_path'])
            check(all(c[k]==meta[k] for k in ('source','model','protocol','split_seed','training_seed')))
            base=dict(**c,checkpoint_path=meta['checkpoint_path'],checkpoint_fingerprint=meta['checkpoint_sha256'],manifest_fingerprint=tag['manifest_sha256'],reference_fingerprint=bind,evaluation_script_version=version,device=args.device,precision='float32')
            if status.exists() and js(status)['status']=='COMPLETE':
                state=js(status);check(all(state[k]==v for k,v in base.items()) and sha(scorepath)==state['score_digest'],'Cannot resume different batch')
                rows=read(scorepath)
                check(all(sha(folder/(r['image_key']+'.png'))==r['prediction'] for r in rows))
            else:
                state=dict(**base,start_time=now(),status='RUNNING',pid=os.getpid())
                writejs(status,state);print(now(),rid,'start',flush=True)
                try:
                    model=build_model(c['model'],101);x=torch.load(p,weights_only=True,map_location='cpu')
                    check(x['config_hash']==meta['config_sha256'] and x['update']==int(meta['best_update']))
                    model.load_state_dict(x['model_state_dict'],strict=True);model.to(args.device).eval();del x
                    old=None;arch={}
                    if s=='11':
                        match=[r for r in regs if r['source_run_id']==src and r['target_dataset']==t and r['source_checkpoint_sha256']==meta['checkpoint_sha256'] and r['target_split_sha256']==tag['manifest_sha256']]
                        check(len(match)==1);old=D/'evaluations/C3'/match[0]['evaluation_id'];arch=index(read(old/'metrics/image_metrics.csv'),'image_identity_sha256')
                        check(set(arch)=={r['image_identity_sha256'] for r in targets})
                    jobs=[]
                    for r in targets:
                        i=r['image_identity_sha256'];image=data/t/r['image_relative_path'];check(sha(image)==i)
                        rgb=load_original_rgb(image)
                        canvas,_,_,m=resize_and_pad(rgb,np.zeros(rgb.shape[:2],np.uint8))
                        tensor=torch.from_numpy(canvas.transpose(2,0,1).astype(np.float32)/255.).unsqueeze(0)
                        logits=model(tensor.to(args.device))
                        prob=logits.float().sigmoid()[0,0].cpu().numpy()
                        check(prob.shape==(512,512) and np.isfinite(prob).all() and bool(torch.isfinite(logits).all().item()),'Invalid logits')
                        pred=restore_mask_to_original((prob>=.5).astype(np.uint8),m)
                        path=folder/(i+'.png');tmp=path.with_suffix('.part')
                        Image.fromarray(pred.astype(np.uint8)*255).save(tmp,format='PNG',compress_level=1);os.replace(tmp,path)
                        jobs.append(pool.submit(score,path,data,r,c,old,arch))
                    rows=[j.result() for j in jobs]
                    check(len(rows)==len(index(rows,'image_key'))==int(tag['validated_masks']))
                    save(scorepath,rows);del model
                    state.update(end_time=now(),exit_code=0,image_count=len(targets),analysis_unit_count=len(set(r['unit_key'] for r in rows)),prediction_count=len(jobs),scoring_count=len(rows),failure_count=0,reused_or_new='FP32 replay' if old else 'new evaluation',score_digest=sha(scorepath),status='COMPLETE')
                    writejs(status,state);print(now(),rid,'complete',len(rows),flush=True)
                except BaseException as exc:
                    state.update(end_time=now(),status='FAILED',error=str(exc),exit_code=1);writejs(status,state);raise
            if s=='11':
                parity.append(compare(rows,c));save(out/'C3_BASELINE_REPLAY.csv',parity)
            log.append(state);save(out/'C3_RUN_REGISTRY.csv',log)
            allrows.extend({k:v for k,v in r.items() if not k.startswith('archive_') and k!='pixel_disagreement'} for r in rows)
    if not args.baseline_only:
        check(len(log)==24);save(priv/'scores.csv',allrows)
    print('Done',len(log),len(allrows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['archive','data','protocol','audit','private']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--device',choices=['mps','cpu','cuda'],default='cpu')
    ap.add_argument('--workers',type=int,default=3);ap.add_argument('--baseline-only',action='store_true')
    os.umask(0o077);run(ap.parse_args())
