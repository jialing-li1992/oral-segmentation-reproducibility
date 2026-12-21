"""R5 独立汇总与交付。2026-12-18，PCG64(20260927)，5000 次按单位重采样。
validate_masks.py 提供本地独立分割指标。未导入既有评分和统计程序。
"""
from collections import Counter
import csv
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from statistics import stdev
import numpy as np
from validate_masks import (HERE,REV,R2,BATCH,SEEDS,MODELS,KEYS,ARMS,TOL,h,read,csvrows,check)

EXTRA=BATCH.with_name('r5_final_20261218')
OUT=REV/'final_revision_delivery'
TABLES=OUT/'TABLES'
RSEED=20260927
NBOOT=5000
COLS=('experiment','split','model','checkpoint','cohort','contrast','metric')
REFCHANGES=('control_alternate_minus_canonical','exposure_alternate_minus_canonical','reference_by_arm_difference_in_differences')
PROPORTIONS={'dice','iou','empty_failure','precision','recall'}

def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k:('' if v is None or isinstance(v,float) and math.isnan(v) else v) for k,v in r.items()})

def get_key(row,withseed):
    fields=COLS+(('seed',) if withseed else ())
    return tuple(str(row[f]) for f in fields)

def gather():
    grid={}
    extra={}
    archives={}
    seeds={}
    filechecks={}
    refs={}
    groups=None
    trace={}
    for batch,cache in ((BATCH,'base'),(EXTRA,'extra')):
        blob=read(HERE/(cache+'.json'))
        if groups is None:
            groups=blob['groups']
        check(groups==blob['groups'],'Exposure registration changed')
        meta=blob['meta']
        extra[cache]=meta
        check(meta['program_sha256']==h((HERE/'validate_masks.py').read_bytes()),'Independent scoring code changed')
        for arr,v in blob['values']:
            key=tuple(arr)
            check(key not in grid, 'Duplicate score from independent file')
            grid[key]=np.asarray(v,dtype=float)
        for fname,digest in meta['scores'].items():
            path=batch/'scores'/fname
            check(h(path.read_bytes())==digest,'Score file changed')
            for r in csvrows(path):
                ex=r['experiment']
                cp=r['checkpoint']
                uid=(cp,r['model'],int(r['seed']),r['arm'],r['image_id'])
                if r['reference_version']=='canonical':
                    refs[(ex,*uid)]=(r['prediction_sha256'],r['reference_sha256'])
                else:
                    check(ex=='C2_A' and refs[(ex,*uid)][0]==r['prediction_sha256'],'Stored prediction changed across versions')
                pred=Path(r['prediction_path'])
                run=pred.parent.parent
                if run in trace and cp in trace[run]:
                    continue
                proof=read(pred.parent/'inference.json')
                raw=read(run/'run.json')
                check(proof['scores_sha256']==h((pred.parent/'scores.csv').read_bytes()),'Per-run scores changed')
                check(proof['checkpoint_sha256']==raw['checkpoint_sha256'][cp]==h((run/(cp+'.pt')).read_bytes()),'Checkpoint binding')
                check(raw['manifest_sha256']==meta['manifests'][run.name.split('__')[0]],'Wrong manifest hash in run')
                trace.setdefault(run,set()).add(cp)
        for analysis in sorted((batch/'analysis').iterdir()):
            if not analysis.is_dir():continue
            code=read(analysis/'analysis_metadata.json')
            cp=analysis.name
            check(code['mode']=='formal' and code['checkpoint']==cp and code['planned_primary_family_size']==4,'Analysis metadata')
            check(code['bootstrap_seed']==RSEED and code['bootstrap_replicates']==NBOOT,'Bootstrap metadata')
            check(code['code_sha256']==h((R2/'scripts/analyze_r2.py').read_bytes()),'Frozen source changed')
            check(sorted(code['input_files_sha256'])==sorted(value for name,value in meta['scores'].items() if name.endswith('_'+cp+'.csv')),'Wrong analysis inputs')
            for target,fname in ((archives,'effects.csv'),(seeds,'seed_effects.csv')):
                filechecks[f'{cache}/{cp}/{fname}']=h((analysis/fname).read_bytes())
                if batch==BATCH:
                    signed=read(batch/'finalize'/f'independent_{cp}.json')
                    check(signed['analysis_sha256'][fname]==filechecks[f'{cache}/{cp}/{fname}'],'Existing output file changed')
                for row in csvrows(analysis/fname):
                    key=get_key(row,target is seeds)
                    check(key not in target,'Repeated archived effect')
                    target[key]=row
    reuse=0
    for k,v in refs.items():
        if k[0]=='C2_B' and k[4]=='control':
            check(v==refs[('C2_A',)+k[1:]],'C2-B differs from C2-A control')
            reuse+=1
    check(reuse==2*2*3*160,'Control count')
    result={'inputs':extra,'aggregates_sha256':filechecks,'control_reuses':reuse,'score_rows':len(grid),
            'canonical_values':len(refs),'unique_predictions':len(refs)-reuse,
            'score_pairs':len(grid)-reuse,'reference_switches':len(grid)-len(refs),
            'n_aggregate':len(archives),'n_seed':len(seeds),'program_sha256':h(Path(__file__).read_bytes())}
    return grid,groups,archives,seeds,result

@lru_cache(maxsize=None)
def weights(n):
    # 把每次抽样映射为 n 个单位的出现频数，按频数加权并排除未定义单位。
    rng=np.random.Generator(np.random.PCG64(RSEED))
    chosen=rng.choice(n,size=(NBOOT,n),replace=True)
    return np.vstack([np.bincount(row,minlength=n) for row in chosen]).astype(float)

def mean(values,axis=None):
    good=np.isfinite(values)
    k=good.sum(axis=axis)
    return np.divide(np.nansum(values,axis=axis),k,out=np.full(np.shape(k),np.nan),where=(k>0))

def macro(x):
    return float(mean(mean(x,axis=1)))

def percentile(sorted_x,p):
    i=(len(sorted_x)-1)*p
    j=math.floor(i)
    t=i-j
    return float(sorted_x[j]*(1-t)+sorted_x[math.ceil(i)]*t)

def summary(left,right,primary,metric,contrast):
    ok=np.isfinite(left)&np.isfinite(right)
    a=np.where(ok,left,np.nan)
    b=np.where(ok,right,np.nan)
    diff=mean(b-a,axis=1)
    defined=np.isfinite(diff)
    units=defined.sum()
    w=weights(len(a))
    denom=w@defined.astype(float)
    keep=denom>0
    seq=np.sort((w@np.nan_to_num(diff))[keep]/denom[keep])
    def limits(prob):
        if units<2 or not len(seq):return (None,None)
        return percentile(seq,prob),percentile(seq,1-prob)
    low,high=limits(0.025)
    slo,shi=limits(0.00625) if primary else (None,None)
    byseed=[]
    for k,seed in enumerate(SEEDS):
        byseed.append(dict(seed=seed,n_units_defined=int(ok[:,k].sum()),left=float(mean(a[:,k])),right=float(mean(b[:,k])),estimate=float(mean(b[:,k]-a[:,k]))))
    delta=float(mean(diff))
    sd=stdev([x['estimate'] for x in byseed if math.isfinite(x['estimate'])])
    eligible_dice=metric=='dice' and contrast=='arm_effect'
    counts=dict(left=macro(a),right=macro(b),estimate=delta,effect_percentage_points=100*delta if metric in PROPORTIONS else None,
                ci_low=low,ci_high=high,simultaneous_ci_level=0.9875 if primary else None,simultaneous_ci_low=slo,simultaneous_ci_high=shi,
                n_images=len(a),n_units=len(a),n_units_defined=int(units),n_images_seed_pairs=a.size,n_reference_pairs=a.size,
                n_left_defined=int(np.isfinite(left).sum()),n_right_defined=int(np.isfinite(right).sum()),n_paired_defined=int(ok.sum()),
                n_paired_units_seed=int(ok.sum()),n_valid_bootstrap=int(len(seq)),seed_effect_sd=sd,
                left_empty_failures=int(np.nansum(left)) if metric=='empty_failure' else None,
                right_empty_failures=int(np.nansum(right)) if metric=='empty_failure' else None,
                left_zero_dice=int((left==0).sum()) if eligible_dice else None,
                right_zero_dice=int((right==0).sum()) if eligible_dice else None)
    return counts,byseed

def compare(row,source,sums,withseed):
    key=get_key(row,withseed)
    old=source.pop(key)
    check(set(row)==set(old), 'Wrong output schema')
    for k,x in row.items():
        y=old[k]
        if x is None or isinstance(x,float) and math.isnan(x):
            check(y=='',f'Expected blank: {key} {k}')
            sums['blanks']+=1
        elif type(x) in (str,bool,int):
            check(str(x)==y,f'Label or count: {key} {k} {x} {y}')
            sums['counts' if type(x)==int else 'labels']+=1
        else:
            d=abs(float(y)-x)
            check(d<=TOL,f'Numerical mismatch: {key} {k} {x} {y}')
            sums['max_error']=max(d,sums['max_error'])
            sums['numeric']+=1
    return old

def absolutes(meta,cells,arms,failures):
    for k in (*range(3),None):
        picks=cells if k is None else cells[:,k:k+1,:,:]
        key=dict(**meta,seed='pooled' if k is None else SEEDS[k])
        fdata={**key,'units_total':picks.shape[0],'image_seed_pairs':picks.shape[0]*picks.shape[1]}
        for j,arm in enumerate(ARMS):
            data=picks[:,:,j,:]
            precision=data[:,:,KEYS.index('precision')]
            any_good=np.isfinite(precision)
            n_good=int(any_good.sum())
            n_units=int(any_good.any(axis=1).sum())
            for metric in ('assd','hd95','assd_normalized','hd95_normalized'):
                check(np.array_equal(np.isfinite(data[:,:,KEYS.index(metric)]),any_good),'Undefined metric pattern')
            empty=int(data[:,:,KEYS.index('empty_failure')].sum())
            zero=int((data[:,:,KEYS.index('dice')]==0).sum())
            check(n_good+empty==any_good.size and zero>=empty,'Failure counting')
            report={m:macro(data[:,:,z]) for z,m in enumerate(KEYS)}
            arms.append(dict(**key,arm=arm,**report,n_units=fdata['units_total'],image_seed_n=any_good.size,
                             distance_precision_units=n_units,distance_precision_image_seed_n=n_good,empty_n=empty,zero_dice_n=zero))
            for k2,v in dict(empty_n=empty,empty_pct=100*empty/any_good.size,zero_dice_n=zero,
                             nonempty_zero_dice_n=zero-empty,distance_precision_n=n_good,distance_precision_units=n_units).items():
                fdata[arm+'_'+k2]=v
        paired=np.isfinite(picks[:,:,:,KEYS.index('precision')]).all(axis=2)
        failures.append(dict(**fdata,paired_distance_precision_n=int(paired.sum()),paired_distance_precision_units=int(paired.any(axis=1).sum()),
                             paired_dice_iou_recall_empty_n=paired.size,paired_dice_iou_recall_empty_units=len(paired)))

def readout(grid,groups,archives,seeds,review):
    effects=[]; byseed=[]; arms=[]; failures=[]
    counts=Counter()
    for cp in ('best','final'):
        for ex,n in (('C1',25),('C2_A',160),('C2_B',160)):
            reg=groups[ex]
            plans={'full':list(range(n))}
            if ex in ('C1','C2_A'):plans['registered_exposure']=reg
            if ex=='C2_A':
                plans['not_registered']=sorted(set(range(n))-set(reg))
                plans['alternate_reference_canonical_subset']=reg
                plans['alternate_reference']=reg
            for model in MODELS:
                for scope,units in plans.items():
                    def cube(version):
                        return np.asarray([[[grid[ex,cp,model,s,arm,i,version] for arm in ARMS] for s in SEEDS] for i in units])
                    can=cube('canonical')
                    alt=scope=='alternate_reference'
                    chosen=cube('alternate') if alt else can
                    meta=dict(experiment=ex,split='primary',model=model,checkpoint=cp,cohort=scope)
                    if not (ex=='C1' and scope=='registered_exposure' or scope=='alternate_reference_canonical_subset'):
                        absolutes(dict(**meta,reference='alternate' if alt else 'canonical'),chosen,arms,failures)
                    contrasts=['arm_effect']+(list(REFCHANGES) if alt else [])
                    for contrast in contrasts:
                        metrics=KEYS if contrast=='arm_effect' else ('dice','iou')
                        for metric in metrics:
                            z=KEYS.index(metric)
                            u,v=chosen[:,:,0,z],chosen[:,:,1,z]
                            if contrast in REFCHANGES:
                                a,b=can[:,:,0,z],can[:,:,1,z]
                                u,v={REFCHANGES[0]:(a,u),REFCHANGES[1]:(b,v),REFCHANGES[2]:(b-a,v-u)}[contrast]
                            primary=cp=='best' and metric=='dice' and ((ex=='C1' and scope=='full') or (ex=='C2_A' and scope=='registered_exposure'))
                            dims=dict(**meta,contrast=contrast,metric=metric)
                            metrics_row,seedrows=summary(u,v,primary,metric,contrast)
                            row=dict(**dims,primary=primary,unit='patient' if ex=='C1' else 'image_identity',**metrics_row)
                            frozen=metric not in ('precision','recall') and not (alt and contrast=='arm_effect')
                            if frozen:
                                row=compare(row,archives,counts,False)
                            source='prespecified' if frozen else 'supplementary'
                            scale=100 if metric in PROPORTIONS else 1
                            display='percentage points' if scale==100 else ('pixels' if metric in ('assd','hd95') else 'fraction of diagonal')
                            def convert(val):
                                return '' if val in (None,'') else scale*float(val)
                            effects.append(dict(**row,analysis=source,reported_difference_unit=display,
                                                difference=convert(row['estimate']),lower_95=convert(row['ci_low']),upper_95=convert(row['ci_high']),
                                                lower_98_75=convert(row['simultaneous_ci_low']),upper_98_75=convert(row['simultaneous_ci_high']),
                                                seed_sd=convert(row['seed_effect_sd'])))
                            for seedrow in seedrows:
                                full=dict(**dims,**seedrow)
                                if frozen:
                                    full=compare(full,seeds,counts,True)
                                byseed.append(dict(**full,analysis=source,reported_difference_unit=display,difference=convert(full['estimate'])))
    check(not archives and not seeds, 'Unverified estimates remain')
    review['crosschecks']=dict(counts)
    review['output_counts']=dict(S1=len(effects),S2=len(byseed),S3=len(arms),S4=len(failures))
    check(sum(str(x['primary'])=='True' for x in effects)==4,'Wrong family size')
    return effects,byseed,arms,failures

def main():
    os.umask(0o077)
    np.random.seed(RSEED)
    grid,groups,archives,seeds,review=gather()
    outcomes=readout(grid,groups,archives,seeds,review)
    paths=['paired_effects','seed_effects','absolute_performance','failures_denominators']
    for i,(title,rows) in enumerate(zip(paths,outcomes,strict=True),1):
        dest=TABLES/f'Controlled_S{i}_{title}.csv'
        write(dest,rows)
        check(len(csvrows(dest))==len(rows),'Output truncated')
    (HERE/'review.json').write_text(json.dumps(review,indent=2))
    print(json.dumps({k:v for k,v in review.items() if k!='inputs'},indent=2))

if __name__=='__main__':
    main()
