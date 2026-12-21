"""2026-12-18。逐个恢复登记标注，并从保存的原图预测独立核验分数。无随机数。
可从任意目录执行。中间缓存不含原图或原标识，仅保留非公开排序序号与聚合所需数字。
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import time
import numpy as np
import PIL
from PIL import Image,ImageDraw
import scipy
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
R2 = REV / 'stage_r2'
BATCH = R2/'results'/'real'/'r3_20261215_01'
FORM = R2/'inputs'/'real'/BATCH.name
KEYS = ('dice','iou','empty_failure','assd','hd95','assd_normalized','hd95_normalized','precision','recall')
ARMS = ('control','exposure')
SEEDS = (101,202,303)
MODELS = ('unet','segformer_mit_b0')
TOL = 1.e-10

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    return json.loads(path.read_bytes())

def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def h(raw):
    return hashlib.sha256(raw).hexdigest()

def raster(item):
    # 从登记文件读取多边形，不调用旧评分器、旧栅格化或旧距离函数。
    size = (item['width'],item['height'])
    raw = Path(item['image_path']).read_bytes()
    check(h(raw) == item['file_sha256'],'Source file mismatch')
    with Image.open(io.BytesIO(raw)) as image:
        check(image.size == size, 'Wrong size')
        pixels=image.convert('RGB').tobytes()
        check(h(f'{size[0]}x{size[1]}/RGB\x00'.encode()+pixels)==item['pixels_sha256'],'Decoded RGB mismatch')
    doc = Path(item['annotation_path']).read_bytes()
    check(h(doc) == item['annotation_sha256'], 'Annotation source mismatch')
    shapes = json.loads(doc)
    if '_via_img_metadata' in shapes:
        group=shapes['_via_img_metadata']
        record=(list(group.values()) if isinstance(group,dict) else group)[int(item['record_index'])-1]
        regions=record['regions']
        if isinstance(regions,dict):
            regions=regions.values()
        polygons=[]
        for entry in regions:
            attrs=entry['shape_attributes']
            if attrs['name'].lower()=='polygon':
                polygons.append(list(zip(attrs['all_points_x'],attrs['all_points_y'],strict=True)))
    else:
        polygons=[row['points'] for row in shapes['shapes'] if row['shape_type'].lower()=='polygon']
    canvas=Image.new('L',size,0)
    pen=ImageDraw.Draw(canvas)
    for polygon in polygons:
        points=[(float(x),float(y)) for x,y in polygon if math.isfinite(float(x)) and math.isfinite(float(y))]
        if len(set(points))>=3:
            pen.polygon(points,fill=1)
    mask=np.asarray(canvas)
    count=np.count_nonzero(mask)
    check(h(mask.tobytes())==item['mask_sha256'] and count>0, 'Wrong mask digest')
    check(abs(count/mask.size-item['foreground_fraction']) < 1.e-7,'Mismatch in recorded fraction')
    return mask

def surface(mask):
    # 逐行、逐列检查 3×3 完整邻域，图框外视作背景。
    interior=mask[1:-1,1:-1] & mask[1:-1,2:] & mask[1:-1,:-2]
    horizontal=mask[:,1:-1] & mask[:,2:] & mask[:,:-2]
    interior &= horizontal[:-2] & horizontal[2:]
    edges=mask.copy()
    edges[1:-1,1:-1] ^= interior
    return cKDTree(np.argwhere(edges))

def q95(v):
    s=np.sort(v)
    i,frac=divmod((len(v)-1)*0.95,1)
    return float(s[int(i)]+(s[min(int(i)+1,len(v)-1)]-s[int(i)])*frac)

def verify_one(task):
    # 每个目标合并读取两个架构和全部检查点，C2-B 对照和 C2-C 引用同一预测。
    item, refs, files = task
    bases={}
    for version,r in refs.items():
        check(r['pixels_sha256']==item['pixels_sha256'] and r['image_id']==item['image_id'],'Reference not paired to image')
        arr=raster(r)
        bases[version]=(arr,np.count_nonzero(arr),surface(arr))
    md=defaultdict(float)
    out=[]
    unique=0
    for p, recs in files.items():
        raw=Path(p).read_bytes()
        digest=h(raw)
        pred_img=Image.open(io.BytesIO(raw))
        check(pred_img.mode=='L' and pred_img.size==(item['width'],item['height']),'Prediction dimensions mismatch')
        pix=np.asarray(pred_img)
        check(not np.any((pix!=0)&(pix!=255)),'Non-binary prediction')
        pmask=(pix>0).view(np.uint8)
        n=np.count_nonzero(pmask)
        predicted=surface(pmask) if n else None
        by_version={}
        for row, key, v in recs:
            check(row['prediction_sha256']==digest,'Prediction digest mismatch')
            if v not in by_version:
                mask,N,gt=bases[v]
                overlap=np.count_nonzero(pmask & mask)
                assd=hd95=assdn=hdn=prec=None
                if n:
                    prec=overlap/n
                    a=gt.query(predicted.data)[0]
                    b=predicted.query(gt.data)[0]
                    assd=float(np.concatenate((a,b)).mean())
                    hd95=max(q95(a),q95(b))
                    diag=math.hypot(*pmask.shape)
                    assdn,hdn=assd/diag,hd95/diag
                values=[2*overlap/(n+N),overlap/(n+N-overlap),int(n==0),assd,hd95,assdn,hdn,prec,overlap/N]
                by_version[v]=values
                unique+=1
            values=by_version[v]
            for field,x in zip(KEYS[:7],values[:7],strict=True):
                old=row['empty_prediction' if field=='empty_failure' else field]
                if x is None:
                    check(old=='','Undefined boundary must be missing')
                else:
                    err=abs(float(old)-x)
                    check(err<=TOL,f'Score error in {field}: {err:g}')
                    md[field]=max(md[field],err)
            out.append((key,values))
    return out,dict(md),len(files),len(bases),unique

def load_jobs(batch):
    todo={}
    queue=read(BATCH/'queue_logs'/'queue_state.json')
    manifests={ex:FORM/ex/'manifest.json' for ex in ('C1','C2_A','C2_B')}
    sources={}
    for ex, path in manifests.items():
        code=str(path.relative_to(REV.parent))
        sources[ex]=h(path.read_bytes())
        check(sources[ex]==queue['input_sha256'][code],'Manifest seal mismatch')
    m={ex:read(path) for ex,path in manifests.items()}
    for key in ('test','validation'):
        check(m['C2_A']['arms']['control'][key]==m['C2_B']['arms']['control'][key], 'Shared cohort mismatch')
    records={}
    groups={}
    for ex,manifest in m.items():
        test=manifest['arms']['control']['test']
        check(all(manifest['arms']['exposed'][k]==manifest['arms']['control'][k] for k in ('test','validation')),'Test/validation difference')
        exposed={pair['test_image_id'] for pair in manifest['exposure_pairs']}
        check((len(test),len(exposed))=={'C1':(25,25),'C2_A':(160,16),'C2_B':(160,0)}[ex],'Wrong sample size')
        units={r['image_id']:r['patient_id'] if ex=='C1' else r['image_id'] for r in test}
        check(len(set(units.values()))==len(test) and all(units.values()),'One image per unit required')
        index={u:i for i,u in enumerate(sorted(units.values()))}
        alternates={a['test_record_id']:a['records'] for a in manifest['alternative_references']}
        if ex=='C2_A':
            check(len(alternates)==16 and all(len(items)==1 for items in alternates.values()),'Alternate grid')
            training={(r['image_id'],r['mask_sha256']) for r in manifest['arms']['exposed']['train']}
            check(all((t[0]['image_id'],t[0]['mask_sha256']) in training for t in alternates.values()),'Training mask differs from alternate')
        targets={}
        for pos,r in enumerate(test):
            i=r['image_id']
            task=todo.setdefault(i,(r,{'canonical':r},defaultdict(list)))
            check(task[0]==r,'Repeated unit reference mismatch')
            targets[i,'canonical']=(pos,index[units[i]],units[i],i in exposed,r['mask_sha256'],'canonical')
            if ex=='C2_A':
                check((r['record_id'] in alternates)==(i in exposed),'Alternate registered subset mismatch')
                if i in exposed:
                    alt=alternates[r['record_id']][0]
                    check(alt['image_id']==i and alt['mask_sha256']!=r['mask_sha256'],'No alternate difference')
                    task[1]['alternate']=alt
                    targets[i,'alternate:'+alt['mask_sha256']]=(pos,index[units[i]],units[i],True,alt['mask_sha256'],'alternate')
        records[ex]=targets
        groups[ex]=sorted(index[units[i]] for i in exposed)
    score_hashes={}
    grids={}
    scorefiles=sorted((batch/'scores').glob('*.csv'))
    check(bool(scorefiles),'No scores found')
    for path in scorefiles:
        ex,cp=path.stem.rsplit('_',1)
        score_hashes[path.name]=h(path.read_bytes())
        targets=records[ex]
        seen=set()
        for row in csvrows(path):
            model,arm,seed=row['model'],row['arm'],int(row['seed'])
            check(row['experiment']==ex and row['checkpoint']==cp and row['split']=='primary','Wrong score dimensions')
            check(model in MODELS and arm in ARMS and seed in SEEDS,'Unexpected run')
            i=row['image_id']
            pos,rank,unit,show,refid,v=targets[i,row['reference_version']]
            check(row['reference_sha256']==refid and row['unit_id']==unit and int(row['exposed'])==int(show) and row['reference_empty']=='0','Score/manifest pairing mismatch')
            run=(ex if ex!='C2_B' or arm!='control' else 'C2_A')+'__primary__'+model+f'__s{seed}__'+('exposed' if arm=='exposure' else arm)
            pred=Path(row['prediction_path'])
            check(pred.parts[-3:]==(run,'inference_'+cp,f'prediction_{pos:04d}.png'),'Wrong prediction-to-test index')
            check(pred.resolve().is_relative_to(batch) or pred.resolve().is_relative_to(BATCH),'Output path outside controlled run')
            key=(ex,cp,model,seed,arm,rank,v)
            check(key not in seen,'Duplicate score')
            seen.add(key)
            todo[i][2][pred].append((row,key,v))
        check(len(seen)==len(targets)*len(SEEDS)*len(ARMS)*len(MODELS),'Incomplete score grid')
        grids[path.stem]=len(seen)
    return [x for x in todo.values() if x[2]],groups,sources,score_hashes,grids

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,default=BATCH)
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--out',default='base')
    args=parser.parse_args()
    os.umask(0o077)
    start=time.time()
    jobs,groups,manifests,scores,grids=load_jobs(args.batch.resolve())
    print('grid',grids,flush=True)
    values=[]
    count=Counter()
    maxerr=defaultdict(float)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k,(out,errors,preds,refs,pairs) in enumerate(pool.map(verify_one,jobs)):
            values.extend(out)
            count.update(predictions=preds,references=refs,pairs=pairs)
            for metric,v in errors.items():
                maxerr[metric]=max(maxerr[metric],v)
            if k%20==0:
                print(f'{k+1}/{len(jobs)} targets, {time.time()-start:.1f}s',flush=True)
    check(sum(grids.values())==len(values),'Missing rows after parallel check')
    meta=dict(grids=grids,counts=dict(count),maxerr=dict(maxerr),manifests=manifests,scores=scores,
              software=dict(Python=platform.python_version(),NumPy=np.__version__,SciPy=scipy.__version__,Pillow=PIL.__version__),
              program_sha256=h(Path(__file__).read_bytes()))
    print(meta['counts'],meta['maxerr'],flush=True)
    (HERE/(args.out+'.json')).write_text(json.dumps(dict(meta=meta,groups=groups,values=values),allow_nan=False))
if __name__=='__main__':
    main()
