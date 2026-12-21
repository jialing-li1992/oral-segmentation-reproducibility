"""独立通路：从冻结清单和掩膜重新建立每个测量，使用距离变换验证树搜索结果。"""
from pathlib import Path
import argparse,os,csv,json,hashlib,sys,math,itertools,collections,statistics,concurrent.futures,datetime,fcntl
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter,distance_transform_edt
M=['dice','iou','precision','recall','assd','hd95','normalized_assd','normalized_hd95']
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def require(b,msg):
    if not b:raise RuntimeError(msg)
def write(path,rows,fields=None):
    f=path.with_suffix('.tmp')
    with f.open('w') as h:
        w=csv.DictWriter(h,fields or list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(f,path)
def worker(arg):
    path,dest,inputs=arg
    key=hashlib.sha256((sha(Path(__file__))+''.join(sha(p)+sha(q)+i+u for p,q,i,u in inputs)).encode()).hexdigest()
    if dest.exists():
        rows=read(dest)
        if len(rows)==len(inputs) and all(r['signature']==key for r in rows):return rows
    rows=[]
    for p,q,i,u in inputs:
        with Image.open(p) as im:pred=np.array(im)
        ref=np.load(q,allow_pickle=False)
        require(pred.shape==ref.shape and not ((pred!=0)&(pred!=255)).any() and ref.max()==1 and ref.min()==0,'Invalid mask')
        out=pred//255
        hist=np.bincount((ref*2+out).ravel(),minlength=4)
        _,fp,fn,tp=map(int,hist);empty=tp+fp==0
        vals=[2*tp/(2*tp+fn+fp),tp/(tp+fn+fp),tp/(tp+fp) if not empty else '',tp/(tp+fn)]
        if empty:vals+=['']*4
        else:
            # 在包含两边界的最小外接矩形内做精确 EDT，矩形外没有前景。
            common=ref|out;v,h=[np.flatnonzero(common.any(axis=axis)) for axis in (1,0)]
            f=(slice(v[0],v[-1]+1),slice(h[0],h[-1]+1))
            a,b=[z[f]>minimum_filter(z[f],size=3,mode='constant',cval=0) for z in (ref,out)]
            d1=distance_transform_edt(~a)[b];d2=distance_transform_edt(~b)[a]
            g=float(np.concatenate((d1,d2)).mean());z=max(np.quantile(d1,.95),np.quantile(d2,.95));diag=math.sqrt(sum(k*k for k in ref.shape))
            vals.extend([g,z,g/diag,z/diag])
        rows.append(dict(signature=key,image_key=i,unit_key=u,reference=hashlib.sha256(ref.tobytes()).hexdigest(),prediction=sha(p),empty_prediction=int(empty),zero_dice=int(tp==0),**dict(zip(M,vals))))
    write(dest,rows)
    return rows
def main(a):
    if not a.private.exists():raise RuntimeError('Missing private prediction directory')
    lock=(a.private/'verify.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache=a.private/'independent';cache.mkdir(exist_ok=True);a.out.mkdir(exist_ok=True,parents=True)
    env={'pid':os.getpid(),'start':datetime.datetime.now().astimezone().isoformat(),'arguments':sys.argv,'script':sha(Path(__file__))}
    (cache/'process.json').write_text(json.dumps(env))
    plan=read(a.protocol/'C3_ADDITIONAL_SPLIT_MATRIX.csv')
    def bind(rows,key):
        idx={r[key]:r for r in rows};require(len(idx)==len(rows),'Duplicate '+key);return idx
    reg=bind(read(a.audit/'C3_RUN_REGISTRY.csv'),'run_id')
    D=a.archive;source=bind(read(D/'registry/runs.csv'),'run_id');mask=read(D/'data_validation/frozen_mask_cache_manifest.csv')
    entries={(r['dataset'],r['image_identity_sha256'],r['annotation_relative_path']):r for r in mask}
    scores=collections.defaultdict(list)
    for r in read(a.private/'scores.csv'):scores[r['run_id']].append(r)
    require(set(reg)==set(scores)==set(bind(plan,'run_id')) and len(reg)==24,'Run registry mismatch')
    tasks=[];ids=[];checks=[];fail=[];units={};summaries={}
    def compare(scope,k,actual,target):
        if target=='' or actual=='' or str(actual)=='nan':
            ok=(actual=='' or str(actual)=='nan') and (target=='' or str(target)=='nan');e=rel=0.
        else:
            x,y=float(actual),float(target);e=abs(x-y);rel=e/max(abs(y),1e-15)
            ok=math.isfinite(x) and math.isfinite(y) and e<=1e-9+1e-10*abs(y)
        checks.append((scope,k,e,rel,ok))
        if not ok:fail.append(dict(scope=scope,field=k,actual=actual,reported=target,error=e))
    for row in plan:
        rid=row['run_id'];t=row['target'];s=row['split_seed'];smart=t=='SMART-OM'
        r=reg[rid];src=source[row['source_run_id']];d=a.private/'predictions'/rid
        require(all(r[k]==v for k,v in row.items()) and r['status']=='COMPLETE' and r['exit_code']=='0' and sha(d/'scores.csv')==r['score_digest'],'Wrong run')
        require(all(src[k]==row[k] for k in ['model','protocol','split_seed','training_seed']) and src['dataset']==row['source'] and sha(D/src['checkpoint_path'])==r['checkpoint_fingerprint'],'Wrong model')
        p=D/'frozen_splits'/('C3_'+('smart' if smart else 'oraltrid')+'_seed'+s+'.csv')
        require(sha(p)==r['manifest_fingerprint'],'Manifest mismatch')
        target=[x for x in read(p) if x['split']=='test']
        items=[]
        for z in target:
            i=z['original_sha256' if smart else 'image_identity_sha256'];u=z['subject_id_normalized'] if smart else i
            rel=z['lesion_annotation_path' if smart else 'annotation_path'].replace(chr(92),'/').rsplit(t+'/',1)[-1]
            item=entries[t,i,rel];q=a.data/'frozen_mask_cache_d0_exact'/item['mask_cache_relative_path']
            require(sha(q)==item['cache_file_sha256'] and (not smart or (z['record_index']==item['record_index'] and z['top_level_category']=='03. OPMD')),'Reference mismatch')
            items.append((d/(i+'.png'),q,i,u))
        require(len(target)==len(scores[rid])==len(set(z[2] for z in items))==len(list(d.glob('*.png'))),'Coverage')
        for j in range(0,len(items),8):
            tasks.append((rid,cache/(rid+'_'+str(j)+'.csv'),items[j:j+8]));ids.append(rid)
    print('Verified archive bindings and input coverage',len(tasks),'chunks',flush=True)
    res=collections.defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for n,(rid,rows) in enumerate(zip(ids,pool.map(worker,tasks)),1):
            res[rid].extend(rows)
            if n%15==0:print('Chunks',n,len(tasks),flush=True)
    def tbl(name):return read(a.stats/('C3_ADDITIONAL_'+name+'.csv'))
    levels=tbl('FULL_METRICS');effects=tbl('FIXED_TARGET_EFFECTS');den=tbl('FAILURE_COUNTS');summary=tbl('SPLIT_COMPARISON');boot=tbl('BOOTSTRAP_RESULTS')
    require([len(x) for x in [levels,effects,den,summary,boot]]==[192,96,24,12,96],'Output shape')
    require(len(set((x['run_id'],x['metric']) for x in levels))==192,'Repeated estimate')
    for rid,rows in res.items():
        g=reg[rid];reported=bind(scores[rid],'image_key');groups=collections.defaultdict(list)
        for j,r in enumerate(rows):
            x=reported[r['image_key']]
            require(all(x[k]==r[k] for k in ['unit_key','reference','prediction']) and all(x[k]==g[k] for k in ['model','split_seed','source','target','training_seed']),'Case binding mismatch')
            for k in M+['empty_prediction','zero_dice']:compare(rid+'#'+str(j+1),k,r[k],x[k])
            groups[r['unit_key']].append(r)
        f=next(r for r in den if r['run_id']==rid)
        empty=sum(int(z['empty_prediction']) for z in rows);zero=sum(int(z['zero_dice']) for z in rows)
        for k,v in dict(images=len(rows),units=len(groups),empty_prediction_N=empty,zero_dice_N=zero,empty_prediction_rate=empty/len(rows),assd_defined=len(rows)-empty,hd95_defined=len(rows)-empty,precision_defined=len(rows)-empty,boundary_units=sum(any(i['assd']!='' for i in group) for group in groups.values())).items():compare(rid,k,v,f[k])
        units[g['model'],g['target'],g['split_seed'],g['source']]=(groups,rid)
    def avg(rs,k):
        v=[float(r[k]) for r in rs if r[k]!=''];return statistics.fmean(v) if v else np.nan
    def interval(label,v,r,pp=False):
        arr=np.sort(v[np.isfinite(v)])
        compare(label,'valid_replicates',len(arr),r['valid_replicates'])
        for name,q in [('ci_low',.025),('ci_high',.975)]:
            pos=q*(len(arr)-1);l=int(pos);d=pos-l;v=(1-d)*arr[l]+d*arr[math.ceil(pos)]
            compare(label,name,v,r[name])
            if pp:compare(label,name+'_pp',100*v,r[name+'_pp'])
    for m,t,s in sorted({k[:3] for k in units}):
        other='OralTriD' if t=='SMART-OM' else 'SMART-OM'
        (a1,id1),(a2,id2)=[units[m,t,s,z] for z in (t,other)]
        require(set(a1)==set(a2) and all({(z['image_key'],z['reference']) for z in a1[u]}=={(z['image_key'],z['reference']) for z in a2[u]} for u in a1),'Paired keys')
        n=len(a1);rng=np.random.default_rng(20260927);counts=rng.multinomial(n,[1/n]*n,5000)
        key=lambda x:x['model']==m and x['target']==t and x['split_seed']==s
        for k in M:
            means=[];draws=[]
            for group,rid in ((a1,id1),(a2,id2)):
                vals=np.asarray([avg(group[u],k) for u in sorted(group)]);valid=np.isfinite(vals)
                means.append(float(np.nanmean(vals)))
                with np.errstate(invalid='ignore'):draws.append(np.sum(counts[:,valid]*vals[valid],axis=1)/np.sum(counts[:,valid],axis=1))
                r=next(x for x in levels if x['run_id']==rid and x['metric']==k)
                compare(rid,k+'_estimate',means[-1],r['estimate']);compare(rid,k+'_finite',valid.sum(),r['finite_units'])
                compare(rid,k+'_images',sum(z[k]!='' for z in res[rid]),r['finite_images']);interval(rid+' '+k,draws[-1],r)
            r=next(x for x in effects if key(x) and x['metric']==k);tag=m+' '+s+' '+t+' '+k
            require(r['within_source']==t and r['cross_source']==other,'Contrast direction')
            diff=means[1]-means[0];v=draws[1]-draws[0]
            for z in [r]+([next(x for x in summary if key(x))] if k=='dice' else []):
                for col,val in [('within',means[0]),('cross',means[1]),('effect_raw',diff),('effect_pp',100*diff if k in M[:4] else '')]:compare(tag,col,val,z[col])
                interval(tag,v,z,k in M[:4])
            interval(tag,v,next(x for x in boot if key(x) and x['metric']==k))
            if k=='dice':summaries[m,t,s]=100*diff
    for r in tbl('DIRECTION_STABILITY'):
        series=[summaries[r['model'],r['target'],s] for s in ['11','23','37']]
        for k,v in zip(['split11_pp','split23_pp','split37_pp','min_pp','max_pp','span_pp','negative','positive','reversals_vs_11'],series+[min(series),max(series),max(series)-min(series),sum(z<0 for z in series),sum(z>0 for z in series),sum(np.sign(z)!=np.sign(series[0]) for z in series)]):compare('stability',k,v,r[k])
    stats=[]
    for key in sorted(set(z[1] for z in checks)):
        subset=[x for x in checks if x[1]==key];stats.append(dict(field=key,checks=len(subset),passed=sum(x[4] for x in subset),failed=sum(not x[4] for x in subset),max_absolute_error=max(x[2] for x in subset),max_relative_error=max(x[3] for x in subset)))
    write(a.out/'C3_INDEPENDENT_VERIFICATION.csv',stats);write(a.out/'C3_DISCREPANCY_LOG.csv',fail,['scope','field','actual','reported','error'])
    total=sum(map(len,res.values()))
    md=f"""# Internal verification of the split extension

A separate program matched {len(reg)} run, source and partition records to the archived registry, test memberships, original annotation entries and checkpoint digests. It read all {total:,} restored predictions and frozen references. Binary contingency tables and an independent minimum-filter and Euclidean distance transform implementation checked all eight measures and failure flags. The primary path uses nearest-neighbour search on boundary pixels. This comparison covers outputs from the same model runs.

The verification calculated within-patient means or unique-image scores anew, applied shared PCG64 multinomial frequencies in sorted unit order, and interpolated the percentile limits on sorted finite replicates. It checked levels, denominators, fixed-target subtraction, percentage-point units, 5,000-draw intervals, valid counts and three-split ranges. Tolerance was 1e-9 plus 1e-10 times absolute reported magnitude. Relative errors use a 1e-15 denominator floor.

Numeric checks {len(checks):,}. Passed {len(checks)-len(fail):,}. Failed {len(fail)}. Maximum absolute difference {max(x[2] for x in checks):.12g}. Maximum relative difference {max(x[3] for x in checks):.12g}. Both-missing values count as agreements. See the field summary and discrepancy log.

This internal program does not retrain models, independently establish the source annotations, resolve patient linkage or reproduce the historical CUDA environment. MPS FP32 replay differences are tabulated separately. There was no external replication.
"""
    (a.out/'C3_INDEPENDENT_VERIFICATION.md').write_text(md)
    print(md);require(not fail,'Discrepancies')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['archive','data','audit','protocol','stats','private','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--workers',type=int,default=4);os.umask(0o077);main(p.parse_args())
