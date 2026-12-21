"""按目标配对，逐划分计算有限分母和点态区间。"""
from c3io import *
import argparse,itertools,collections
import numpy as np
METRICS='dice iou precision recall assd hd95 normalized_assd normalized_hd95'.split()
SEED=20260927
B=5000
MODELS=['U-Net','SegFormer MiT-B0']
def aggregate(rows,target):
    ids=index(rows,'image_key');by=collections.defaultdict(list)
    for r in rows:
        check(r['unit_key'] and r['reference'] and r['prediction'],'Missing binding')
        if target==O:check(r['image_key']==r['unit_key'],'OralTriD unit mismatch')
        vector=np.array([float(r[k]) if r[k] else np.nan for k in METRICS])
        empty=int(r['empty_prediction'])
        check(empty in [0,1] and int(r['zero_dice'])==int(vector[0]==0) and np.isfinite(vector[[0,1,3]]).all() and (np.isnan(vector[[2,4,5,6,7]]).all() if empty else np.isfinite(vector).all()),'Invalid denominator')
        check(((vector[:4][np.isfinite(vector[:4])]>=0)&(vector[:4][np.isfinite(vector[:4])]<=1)).all() and (not empty or vector[0]==vector[1]==vector[3]==0),'Invalid ratio')
        by[r['unit_key']].append(vector)
    def finite_average(a):
        n=np.sum(np.isfinite(a),axis=0)
        return np.nansum(a,axis=0)/np.where(n>0,n,np.nan)
    mat=np.stack([finite_average(by[k]) for k in sorted(by)])
    return mat,{i:(r['unit_key'],r['reference']) for i,r in ids.items()}
def bootstrap(x,w):
    valid=np.isfinite(x)
    denom=w@valid.astype(float)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (w@np.where(valid,x,0.))/denom
def ci(v):
    valid=v[np.isfinite(v)]
    l,h=np.percentile(valid,[2.5,97.5],method='linear') if len(valid) else (np.nan,np.nan)
    return dict(ci_low=l,ci_high=h,valid_replicates=len(valid),replicates=B,bootstrap_seed=SEED)
def analyze(scores,out,synthetic=False):
    groups=collections.defaultdict(list)
    for r in read(scores):
        check(r['training_seed']=='101' and r['protocol']==('A-P' if r['source']==S else 'B-D'))
        groups[int(r['split_seed']),r['model'],r['source'],r['target']].append(r)
    check(set(groups)==set(itertools.product([11,23,37],MODELS,[S,O],[S,O])),'Incomplete design')
    levels=[];effects=[];failures=[];summary=[];stability=[];boot=[];seen=set();targets={}
    for m,t in itertools.product(MODELS,[S,O]):
        series=[]
        for s in [11,23,37]:
            within=groups[s,m,t,t];other=O if t==S else S;cross=groups[s,m,other,t]
            x,a=aggregate(within,t);y,b=aggregate(cross,t)
            check(a==b==targets.setdefault((s,t),a),'Different paired targets or references')
            n=len(x);N=len(a)
            if not synthetic:check((n,N)==((16,26) if t==S else ((160,160) if s==11 else (159,159))),'Unexpected cohort')
            rng=np.random.Generator(np.random.PCG64(SEED))
            w=rng.multinomial(n,np.full(n,1/n),size=B)
            base=dict(model=m,split_seed=s,training_seed=101,target=t,unit='patient' if t==S else 'unique_image_identity',images=N,units=n)
            values=[];draws=[];empty=[]
            for src,rows,z in [(t,within,x),(other,cross,y)]:
                chk={r['run_id'] for r in rows};check(len(chk)==1 and not chk&seen,'Run identifiers');seen.update(chk)
                h=dict(**base,source=src,run_id=rows[0]['run_id'])
                counts=np.isfinite(z).sum(axis=0);point=np.nansum(z,axis=0)/np.where(counts,counts,np.nan)
                bs=bootstrap(z,w);values.append(point);draws.append(bs)
                k=sum(int(r['empty_prediction']) for r in rows);empty.append(k)
                failures.append(dict(**h,empty_prediction_N=k,empty_prediction_rate=k/N,zero_dice_N=sum(int(r['zero_dice']) for r in rows),assd_defined=N-k,hd95_defined=N-k,precision_defined=N-k,boundary_units=int(counts[4])))
                for j,mtr in enumerate(METRICS):
                    levels.append(dict(**h,metric=mtr,estimate=point[j],finite_units=counts[j],finite_images=sum(r[mtr]!='' for r in rows),**ci(bs[:,j])))
            delta=values[1]-values[0];d=draws[1]-draws[0]
            for j,mtr in enumerate(METRICS):
                iv=ci(d[:,j]);mul=lambda v:100*v if j<4 else ''
                r=dict(**base,within_source=t,cross_source=other,metric=mtr,within=values[0][j],cross=values[1][j],effect_raw=delta[j],effect_pp=mul(delta[j]),ci_low_pp=mul(iv['ci_low']),ci_high_pp=mul(iv['ci_high']),**iv)
                effects.append(r)
                boot.append(dict(**base,metric=mtr,finite_units_within=int(np.isfinite(x[:,j]).sum()),finite_units_cross=int(np.isfinite(y[:,j]).sum()),**iv,method='shared multinomial frequencies, percentile',generator='PCG64'))
                if j==0:
                    summary.append(dict(**r,empty_within=empty[0],empty_cross=empty[1]));series.append(r['effect_pp'])
        stability.append(dict(model=m,target=t,training_seed=101,split11_pp=series[0],split23_pp=series[1],split37_pp=series[2],min_pp=min(series),max_pp=max(series),span_pp=max(series)-min(series),negative=sum(v<0 for v in series),positive=sum(v>0 for v in series),reversals_vs_11=sum(np.sign(v)!=np.sign(series[0]) for v in series[1:])))
    for name,rows in [('FULL_METRICS',levels),('FIXED_TARGET_EFFECTS',effects),('FAILURE_COUNTS',failures),('BOOTSTRAP_RESULTS',boot),('SPLIT_COMPARISON',summary),('DIRECTION_STABILITY',stability)]:
        save(out/('C3_ADDITIONAL_'+name+'.csv'),rows)
    print('Evaluations',len(failures),'estimates',len(levels),'paired differences',len(effects),'Dice differences',len(summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scores',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();analyze(a.scores,a.out)
