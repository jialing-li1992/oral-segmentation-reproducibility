"""Rebuild numerical tables from restricted scores and compare with the archived supplement."""
import argparse
import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from export_scores import M, C

ROOT=Path(__file__).resolve().parents[1]
SUP=ROOT/'supplement'
sys.path[:0]=[str(ROOT/'D2_statistical_analysis/scripts'),str(ROOT/'major_revision/v2_work/verify')]
import analyze as d2
import aggregate as r5


def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def compare(file,frame,keys,out,report):
    # 只比较有明确定义的重新计算字段，维持原表的空值位置。
    if isinstance(file,int):
        file=next(SUP.glob(f'TableS{file}_*.csv'))
    old=read(file)
    frame=frame.copy()
    for k in keys:
        for t in [old,frame]:
            t[k]=t[k].astype(str)
    a=old.set_index(keys,verify_integrity=True).sort_index()
    b=frame.set_index(keys,verify_integrity=True).sort_index()
    if not a.index.equals(b.index):
        raise ValueError(f'Key mismatch {file.name}: {a.index.difference(b.index)[:2]}')
    frame.to_csv(out/file.name,index=False)
    maxabs=maxrel=0.
    failures=[]
    fields=[]
    for field in a.columns:
        if field not in b or not pd.api.types.is_numeric_dtype(a[field]):
            continue
        fields.append(field)
        expected=a[field].to_numpy(dtype=float)
        real=pd.to_numeric(b[field],errors='raise').to_numpy(dtype=float)
        abserr=np.abs(real-expected)
        finite=np.isfinite(abserr)
        relative=finite&(expected!=0)
        maxabs=max(maxabs,abserr[finite].max(initial=0))
        maxrel=max(maxrel,np.max(abserr[relative]/np.abs(expected[relative]),initial=0))
        for i in np.flatnonzero(~np.isclose(real,expected,atol=1e-10,rtol=0,equal_nan=True)):
            failures.append(dict(key=str(a.index[i]),column=field,expected=str(expected[i]),observed=str(real[i])))
    if not fields:
        raise ValueError('No numerical comparison')
    report[file.name]=dict(rows=len(a),numeric_fields=fields,cells_checked=len(a)*len(fields),
                           max_absolute=maxabs,max_relative_nonzero=maxrel,failed_cells=len(failures),failures=failures)


def controlled(src,out,report):
    frame=read(src/'controlled.csv')
    if len(frame)!=8664 or not set(frame.registered)<={0,1}:
        raise ValueError('Controlled records or subgroup flags are invalid')
    grid={}
    group={}
    for key,t in frame.groupby(['experiment','checkpoint','model','seed','arm','case_rank','version']):
        if len(t)!=1:
            raise ValueError('Duplicate controlled score')
        grid[key]=t[C].to_numpy(dtype=float)[0]
    for ex,t in frame.groupby('experiment'):
        if (t.groupby('case_rank').registered.nunique()!=1).any():
            raise ValueError('Exposure flag changed between fits')
        group[ex]=sorted(set(t[t.registered==1].case_rank))
    # 独立复核程序原先逐项比对旧表。这里仅保留重新计算值，核对在输出后统一完成。
    original=r5.compare
    try:
        r5.compare=lambda row,*args:row
        tables=r5.readout(grid,group,{},{},{})
    finally:
        r5.compare=original
    e=list(r5.COLS)
    arm=e[:5]+['reference','seed']
    for i,(data,key) in enumerate(zip(tables,[e,e+['seed'],arm+['arm'],arm],strict=True),1):
        f=next((SUP/'controlled').glob(f'Controlled_S{i}_*.csv'))
        compare(f,pd.DataFrame(data),key,out,report)


def split_comparisons(runs,src,out,report):
    keys=['contribution','model','split_seed','training_seed']
    seedwise=[]; c1=[]; c2=[]; shifts=[]
    earlier=read(src/'original_means.csv').set_index(['model','protocol','split_seed'])
    contrasts={'C1':[('A-I','A-P')],'C2':[('B-R','B-G'),('B-G','B-D'),('B-R','B-D')],
        'C3':[('SMART→SMART','OralTriD→SMART'),('OralTriD→OralTriD','SMART→OralTriD'),
              ('SMART→SMART','SMART→OralTriD'),('OralTriD→OralTriD','OralTriD→SMART')]}
    for (study,model,split,train),t in runs.groupby(keys):
        by=t.set_index('protocol')
        for a,b in contrasts[study]:
            for m in M:
                x,y=by.at[a,m],by.at[b,m]
                delta=y-x
                label=(b+' − '+a).replace('SMART','SMART-OM')
                seedwise.append([study,model,label,m,split,train,by.at[a,'N'],by.at[b,'N'],delta])
                if model not in ['U-Net','SegFormer MiT-B0'] or train!=101:
                    continue
                if study=='C1':
                    c1.append(dict(model=model,split_seed=split,training_seed=train,metric=m,delta=delta,
                                   A_metric=x,B_metric=y,AI_metric=x,AP_metric=y,
                                   AI_test_patients=by.at[a,'N'],AP_test_patients=by.at[b,'N']))
                if study=='C2':
                    c2.append(dict(model=model,contrast=label,metric=m,split_seed=split,training_seed=train,
                                   first_protocol_estimate=x,second_protocol_estimate=y,delta=delta,
                                   delta_percentage_points=delta*100 if m in M[:4] else np.nan,test_identities=by.at[a,'N']))
                    prior=earlier.at[(model,b,split),m]-earlier.at[(model,a,split),m] if split!=11 else delta
                    shifts.append(dict(model=model,contrast=label,metric=m,split_seed=split,
                                       delta=prior,fixed_reference_delta=delta,absolute_shift=abs(prior-delta),
                                       opposite_sign=bool(delta*prior<0)))
    cols=['Study','Model','Contrast','Metric','Split seed','Training seed','N A','N B','Recomputed signed delta (native units)']
    compare(SUP/'historical/HISTORICAL_SEEDWISE_CONTRASTS.csv',pd.DataFrame(seedwise,columns=cols),cols[:6],out,report)
    compare(3,pd.DataFrame(c1),['model','split_seed','metric'],out,report)
    labels=['model','contrast','metric','split_seed']
    df=pd.DataFrame(c2)
    df['same_direction_across_three_splits']=df.groupby(labels[:-1]).delta.transform(lambda v:np.sign(v).nunique()==1)
    compare(8,df,labels,out,report)
    compare(SUP/'historical/HISTORICAL_C2_FIXED_REFERENCE_SENSITIVITY.csv',pd.DataFrame(shifts),labels,out,report)
    pairs=read(src/'alternates.csv')
    fields=['reference_Dice','reference_IoU','alternate_Dice','alternate_IoU']
    x=pairs.groupby(['model','protocol','case_rank'])[fields].mean()
    agg=x.groupby(['model','protocol']).mean().add_suffix('_mean')
    agg['N_identities']=x.groupby(['model','protocol']).size()
    agg['split_seed']=11
    for m in ['Dice','IoU']:
        agg['delta_'+m+'_mean']=agg['alternate_'+m+'_mean']-agg['reference_'+m+'_mean']
        agg['delta_'+m+'_percentage_points']=100*agg['delta_'+m+'_mean']
    compare(9,agg.reset_index(),['model','protocol'],out,report)


def failures(images,out,report):
    c1=[]; c2=[]; c3=[]
    for (study,model,protocol,split),g in images.groupby(['contribution','model','protocol','split_seed']):
        if split!=11 and study!='C2':
            continue
        cases=g.groupby(['training_seed','case_id'])
        empty=g.empty_prediction_failure.sum()
        n=g.image_rank.nunique()
        case_n=g.case_id.nunique()
        zero=(g.Dice==0).sum()
        seeds=g.training_seed.nunique()
        all_empty=g.groupby('image_rank').empty_prediction_failure.all().sum()
        any_empty=g.groupby('case_id').empty_prediction_failure.any().sum()
        base=dict(model=model,protocol=protocol,split_seed=split)
        if study=='C2':
            c2.append(dict(**base,source_run_count=seeds,unique_test_image_N=n,image_run_observation_N=len(g),
                empty_prediction_N=empty,empty_prediction_rate=empty/len(g),Dice_zero_image_run_N=zero,
                boundary_calculable_image_run_N=g.ASSD_pixels.count(),boundary_other_NA_N=g.ASSD_pixels.isna().sum()-empty,
                seed_averaged_identity_N=n if split==11 else np.nan,
                boundary_calculable_seed_averaged_identity_N=g.groupby('case_id').ASSD_pixels.mean().count() if split==11 else np.nan,
                images_empty_all_training_seeds_N=all_empty,images_any_empty_training_seed_N=any_empty))
            continue
        for m in [M[2],*M[4:]] if study=='C1' else ['ASSD_pixels']:
            means=cases[m].mean()
            count=means.groupby('case_id').count()
            totals=[(count==i).sum() for i in (1,2,3)]
            byseed=means.groupby('training_seed').count()
            if study=='C1':
                row=dict(**base,metric=m, training_seed_count=seeds,patient_mean_total_N=case_n,patient_mean_calculable_N=(count>0).sum(),
                         patient_run_total_N=len(means),patient_run_calculable_N=means.count(),image_run_total_N=len(g),
                         image_run_calculable_N=g[m].count(),image_run_empty_prediction_N=empty,
                         image_run_other_NA_N=g[m].isna().sum()-empty,unique_test_image_N=n,
                         patients_any_empty_across_seeds_N=any_empty,images_empty_all_seeds_N=all_empty,dice_zero_image_run_N=zero)
                for i,seed in enumerate(byseed.index):
                    row[f'patient_mean_defined_{i+1}_seed_N']=totals[i]
                    row[f'training{seed}_patient_total_N']=case_n
                    row[f'training{seed}_patient_calculable_N']=byseed[seed]
                c1.append(row)
            else:
                row=dict(model=model,direction=protocol,target_unique_image_N=n,target_analysis_unit_N=case_n,evaluation_count=seeds,
                         image_run_observation_N=len(g),empty_prediction_N=empty,empty_prediction_rate=empty/len(g),
                         Dice_zero_image_run_N=zero, ASSD_calculable_image_run_N=g.ASSD_pixels.count(),HD95_calculable_image_run_N=g.HD95_pixels.count(),
                         boundary_other_NA_N=g[m].isna().sum()-empty,analysis_unit_run_N=len(means),
                         boundary_calculable_analysis_unit_run_N=means.count(),Dice_zero_analysis_unit_run_N=(cases.Dice.mean()==0).sum(),
                         ASSD_calculable_seed_averaged_analysis_unit_N=(count>0).sum(),
                         HD95_calculable_seed_averaged_analysis_unit_N=g.groupby('case_id').HD95_pixels.mean().count(),
                         analysis_units_any_empty_across_seeds_N=any_empty,images_empty_all_seeds_N=all_empty)
                for i,seed in enumerate(byseed.index):
                    row[f'boundary_analysis_units_defined_{i+1}_seed_N']=totals[i]
                    row[f'training{seed}_boundary_calculable_analysis_unit_N']=byseed[seed]
                c3.append(row)
    compare(5,pd.DataFrame(c1),['model','protocol','split_seed','metric'],out,report)
    compare(10,pd.DataFrame(c2),['model','protocol','split_seed'],out,report)
    compare(14,pd.DataFrame(c3),['model','direction'],out,report)


def historical(src,out,report):
    images=read(src/'historical.csv').rename(columns={'case_rank':'case_id','protocol_or_direction':'protocol'})
    if len(images)!=16850 or images.duplicated(['contribution','model','protocol','split_seed','training_seed','image_rank']).any():
        raise ValueError('Invalid historical coverage')
    keys=['contribution','model','protocol','split_seed','training_seed','aggregation_unit']
    cases=d2.unit_mean(images,keys+['case_id'])
    cases['run_id']=cases.groupby(keys).ngroup().astype(str)
    runs=cases.groupby(keys)[M].mean()
    runs['N']=cases.groupby(keys).size()
    runs=runs.reset_index()
    if len(runs)!=155:
        raise ValueError('Historical grid changed')
    d2.OUT=out
    d2.DIST_INDEX.clear()
    for study,num in [('C1',1),('C2',6),('C3',11)]:
        avg=d2.seed_average(cases[cases.contribution==study],'protocol')
        levels=d2.protocol_results(avg,runs[runs.contribution==study],'protocol')
        compare(num,levels.drop(columns=['notes','bootstrap_distribution']),['model','protocol_or_direction','metric'],out,report)
        def effects(prots,spec,unit,design='paired'):
            return d2.effect_rows(avg,'protocol',prots,spec,study,design,unit)
        if study=='C1':
            t=effects(['A-I','A-P'],[('DELTA_C1','A-I','A-P','primary')],'patient','partially_overlapping_patient_union')
        if study=='C2':
            t=effects(['B-R','B-G','B-D'],[('DELTA_B1','B-R','B-G','primary'),('DELTA_B2','B-G','B-D','primary'),
                       ('DELTA_Btotal','B-R','B-D','secondary')],'unique_image_identity')
        if study=='C3':
            a,b='SMART→SMART','OralTriD→SMART'
            c,d='OralTriD→OralTriD','SMART→OralTriD'
            t=pd.concat([effects([a,b],[('DELTA_C3_SMART',a,b,'primary')],'patient'),
                         effects([c,d],[('DELTA_C3_ORAL',c,d,'primary')],'unique_image_identity')])
            t['first_direction_calculable_units']=t.calculable_N_A
            t['second_direction_calculable_units']=t.calculable_N_B
            same=d2.secondary_transfer(avg.rename(columns={'protocol':'direction'}))
            for bound in ['ci_low','ci_high']:
                same[bound+'_percentage_points']=np.where(same.metric.isin(M[:4]),same[bound]*100,np.nan)
            compare(13,same.drop(columns=['notes','bootstrap_distribution']),['model','contrast','metric'],out,report)
        compare(num+1,t.drop(columns=['notes','bootstrap_distribution']),['model','contrast','metric'],out,report)
    split_comparisons(runs,src,out,report)
    failures(images,out,report)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.resolve().is_relative_to(ROOT) or args.output.resolve().is_relative_to(args.scores.resolve()):
        p.error('Place the output outside the release and score archives')
    for file in ['historical.csv','alternates.csv','controlled.csv','original_means.csv']:
        if not (args.scores/file).is_file():
            p.error(f'Missing restricted input: {file}')
    args.output.mkdir(mode=0o700)
    report={}
    historical(args.scores,args.output,report)
    controlled(args.scores,args.output,report)
    overview={'rows':sum(t['rows'] for t in report.values()), 'cells':sum(t['cells_checked'] for t in report.values()),
              'max_absolute':max(t['max_absolute'] for t in report.values()),
              'max_relative_nonzero':max(t['max_relative_nonzero'] for t in report.values()),
              'failed_cells':sum(t['failed_cells'] for t in report.values())}
    (args.output/'comparison.json').write_text(json.dumps({'overview':overview,'tables':report},indent=2,allow_nan=False))
    print(json.dumps(overview))
    if overview['failed_cells']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
