"""从上游二次构建的划分与获准的二值预测产生评分。无需历史缓存。"""
import sys,argparse,collections
from c3io import *
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'D0_experiment_freeze'))
from src.data import read_reference_mask
from infer import boundary,overlap
def replay(args):
    cfg=js(ROOT/'rebuild/expected_all_protocols.json')
    report=js(args.manifests/'report.json')
    def verified(name):
        p=args.manifests/name
        check(report['status']=='VERIFIED' and cfg[name]==report[name]['semantic_sha256'] and sha(p)==report[name]['file_sha256'],'Unverified '+name)
        return read(p)
    jobs=[]
    plan=read(Path(__file__).with_name('protocol')/'C3_ADDITIONAL_SPLIT_MATRIX.csv')
    for s in ('11','23','37'):
        for t in (S,O):
            tag='smart' if t==S else 'oraltrid'
            rows=verified('C3_'+tag+'_seed'+s+'.csv')
            test=index([r for r in rows if r['split']=='test'],'image_identity_sha256')
            if t==O:
                refs=index(verified('reference_seed'+s+'.csv'),'image_identity_sha256')
                check(set(refs)==set(test))
                for i,r in test.items():r.update(refs[i])
            cells=[c for c in plan if c['target']==t and c['split_seed']==s]
            check(len(cells)==4)
            for c in cells:
                files={p.stem for p in (args.predictions/c['run_id']).glob('*.png')}
                check(files==set(test),'Prediction coverage '+c['run_id'])
            for i,r in test.items():
                jobs.append((i,r,cells))
    def score(task):
        i,r,cells=task
        check(sha(r['image_path'])==i)
        mask=read_reference_mask(r);ref=hashlib.sha256(mask.tobytes()).hexdigest()
        unit=r['subject_id'] if r['dataset']==S else i
        result=[]
        for cell in cells:
            p=args.predictions/cell['run_id']/(i+'.png')
            with Image.open(p) as im:pred=np.asarray(im)
            check(np.isin(pred,[0,255]).all() and pred.shape==mask.shape,'Invalid prediction')
            a=mask.astype(bool);b=pred>0
            result.append(dict(**cell,image_key=i,unit_key=unit,reference=ref,prediction=sha(p),**overlap(a,b),**boundary(a,b)))
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for group in pool.map(score,jobs) for r in group]
    check(not args.out.exists(),'Use a new output path');save(args.out,sorted(rows,key=lambda r:r['run_id']))
    print('Rescored',len(rows),'predictions from',len(jobs),'target positions')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['manifests','predictions','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.out.resolve().is_relative_to(ROOT):p.error('Use a private output directory outside the release')
    os.umask(0o077);replay(a)
