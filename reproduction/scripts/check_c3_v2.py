#!/usr/bin/env python3
"""只依靠标准库核对 S11–S14 的结构、算术和分母。"""
import argparse,copy,csv,io,itertools,json,math,sys,zipfile
from pathlib import Path
FILES=['TableS11_C3_FullMetrics.csv','TableS12_C3_TargetEffects.csv','TableS13_C3_SameSourceEffects.csv','TableS14_C3_EmptyBoundary.csv']
MODELS=['U-Net','Attention U-Net','DeepLabV3+','SegNet','SegFormer MiT-B0']
RATIO=['Dice','IoU','Precision','Recall']
METRICS=RATIO+['ASSD_pixels','HD95_pixels','ASSD_normalized','HD95_normalized']
S,O='SMART','OralTriD'
SS,SO,OO,OS='SMART→SMART','SMART→OralTriD','OralTriD→OralTriD','OralTriD→SMART'
DIR=[SS,SO,OO,OS]
DESIGN=[{'DELTA_C3_SMART':(SS,OS),'DELTA_C3_ORAL':(OO,SO)},{'SMART_SAME_SOURCE_DIFFERENT_TARGET':(SS,SO),'OralTriD_SAME_SOURCE_DIFFERENT_TARGET':(OO,OS)}]
SCOPE='Aggregate arithmetic, recorded design labels, structure and denominator consistency only. This does not verify underlying masks, resampling draws, model execution or external replication.'
def require(ok,why):
    if not ok:raise ValueError(why)
def parse(data):return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def load(path):
    if path.is_dir():
        if all((path/k).is_file() for k in FILES):return [parse((path/k).read_bytes()) for k in FILES]
        ds=[p.parent for p in path.rglob(FILES[0])]
        if len(ds)==1 and ds[0]!=path:return load(ds[0])
        zs=list(path.rglob('*FILE_2*zip'));require(len(zs)==1,'Expected one table set or Additional file 2')
        return load(zs[0])
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if any(Path(a).name==FILES[0] for a in names):
            groups=[[a for a in names if Path(a).name==k] for k in FILES]
            require(all(len(g)==1 for g in groups),'Ambiguous or missing table')
            return [parse(z.read(g[0])) for g in groups]
        zs=[a for a in names if 'FILE_2' in Path(a).name.upper() and a.endswith('.zip')]
        require(len(zs)==1,'Missing nested supplement')
        with zipfile.ZipFile(io.BytesIO(z.read(zs[0]))) as inner:
            return [parse(inner.read(k)) for k in FILES]
def audit(tables):
    levels,pair,secondary,failures=tables
    def keyed(rows,fields,expected):
        lookup={tuple(r[k] for k in fields):r for r in rows}
        require(len(lookup)==len(rows),'Duplicate primary key')
        require(set(lookup)==set(expected),'Incomplete or unexpected combinations')
        return lookup
    L=keyed(levels,('model','direction','metric'),itertools.product(MODELS,DIR,METRICS))
    F=keyed(failures,('model','direction'),itertools.product(MODELS,DIR))
    def details(d):return ('patient','SMART-OM',16,26) if d.endswith(S) else ('unique_image_identity',O,160,160)
    def label(d):return d.replace(S,'SMART-OM').replace('→',' → ')
    def check(r,**kws):
        for k,v in kws.items():require(r[k]==str(v),f"{r['model']}, {r.get('contrast',r.get('direction'))}, {k}: expected {v}, got {r[k]}")
    def numeric(r,k):
        v=float(r[k]);require(math.isfinite(v),'Invalid value '+k);return v
    errors=[]
    def close(a,b,key):
        require(math.isclose(a,b,abs_tol=2e-11,rel_tol=2e-12),'Numerical mismatch '+key)
        errors.append(abs(a-b))
    for r in levels+pair+secondary:
        m=r['metric'];direction='higher_is_better' if m in RATIO else 'lower_is_better'
        check(r,contribution='C3',bootstrap_seed=20260927,bootstrap_replicates=5000,ci_method='percentile',metric_direction=direction)
        if 'metric_unit' in r:check(r,metric_unit='unitless' if m in RATIO else ('pixels' if m.endswith('pixels') else 'fraction of image diagonal'))
        lo=numeric(r,'ci_low');hi=numeric(r,'ci_high');require(lo<=hi,'CI order')
        if 'contrast' in r:check(r,interval_relation_to_zero='interval includes zero' if lo<=0<=hi else 'interval excludes zero',primary_metric=m=='Dice')
    for (model,d,m),r in L.items():
        unit,target,n,images=details(d)
        check(r,direction_label=label(d),protocol_or_direction=d,aggregation_unit=unit,bootstrap_unit=unit,N=n,training_seed_count=3,split_seed=11,target_dataset=target)
        nvalid=n if m in ['Dice','IoU','Recall'] else F[model,d]['ASSD_calculable_seed_averaged_analysis_unit_N']
        check(r,calculable_case_N=nvalid)
        require(0<int(nvalid)<=n and numeric(r,'training_seed_SD')>=0,'Level denominator or SD')
        for k in ['estimate','seed_aggregate_mean','ci_low','ci_high']:
            val=numeric(r,k);require(val>=0 and (m not in RATIO or val<=1),'Level range '+k)
    for j,rows in enumerate((pair,secondary)):
        G=keyed(rows,('model','contrast','metric'),itertools.product(MODELS,DESIGN[j],METRICS))
        for (model,c,m),r in G.items():
            a,b=DESIGN[j][c];x,y=L[model,a,m],L[model,b,m]
            check(r,protocol_A=a,protocol_B=b,N_A=x['N'],N_B=y['N'])
            if j:check(r,bootstrap_design='independent_target_bootstrap',bootstrap_unit='SMART patient + OralTriD unique image identity',bootstrap_valid_replicates=5000,contrast_role='secondary_descriptive')
            else:
                unit=x['aggregation_unit']
                check(r,contrast_role='primary',bootstrap_design='paired',bootstrap_unit=unit,first_direction_unit=unit,second_direction_unit=unit,contrast_label=label(b)+' minus '+label(a),N_shared=x['N'],N_union=x['N'],calculable_N_A=x['calculable_case_N'],calculable_N_B=y['calculable_case_N'],first_direction_calculable_units=x['calculable_case_N'],second_direction_calculable_units=y['calculable_case_N'])
            close(numeric(r,'effect_raw'),numeric(y,'estimate')-numeric(x,'estimate'),c+' '+m+' effect_raw')
            for k,p in [('effect_raw','effect_percentage_points'),('ci_low','ci_low_percentage_points'),('ci_high','ci_high_percentage_points')]:
                if m in RATIO:close(numeric(r,k)*100,numeric(r,p),c+' '+p)
                else:check(r,**{p:'NA'})
    totals=dict(evaluations=0,image_runs=0,empty=0,zero_dice=0,assd=0,hd95=0)
    for (model,d),r in F.items():
        unit,target,n,images=details(d);N=3*images;u=3*n
        check(r,direction_label=label(d),target_dataset=target,analysis_unit=unit,target_unique_image_N=images,target_analysis_unit_N=n,evaluation_count=3,training_seeds='101|202|303',image_run_observation_N=N,analysis_unit_run_N=u,boundary_other_NA_N=0)
        empty=int(r['empty_prediction_N']);zero=int(r['Dice_zero_image_run_N']);v=N-empty
        require(0<=empty<=zero<=N,'Empty or zero count')
        close(numeric(r,'empty_prediction_rate'),empty/N,'Empty rate')
        freq=[int(r[f'boundary_analysis_units_defined_{i}_seed_N']) for i in [1,2,3]]
        valid=sum(freq);count=sum(i*x for i,x in enumerate(freq,1))
        per=[int(r[f'training{i}_boundary_calculable_analysis_unit_N']) for i in [101,202,303]]
        require(sum(per)==count and min(freq)>=0 and max(per)<=valid<=n and min(per)>=freq[2] and count<=v,'Unit denominator')
        check(r,boundary_calculable_analysis_unit_run_N=count)
        for k in ['ASSD','HD95']:check(r,**{k+'_calculable_image_run_N':v,k+'_calculable_seed_averaged_analysis_unit_N':valid})
        z=int(r['Dice_zero_analysis_unit_run_N']);any_empty=int(r['analysis_units_any_empty_across_seeds_N']);always=int(r['images_empty_all_seeds_N'])
        require(u-count<=z<=min(u,zero) and n-freq[2]<=any_empty<=min(empty,n) and n-valid<=always<=empty//3,'Failure bounds')
        if target==O:require(count==v and always==n-valid and any_empty==n-freq[2] and z==zero,'Image unit identity')
        for k,val in zip(totals,[3,N,empty,zero,v,v]):totals[k]+=val
    require(list(totals.values())==[60,5580,257,531,5323,5323],'Incorrect S14 totals')
    return dict(rows=list(map(len,tables)),contrasts_checked=160,numerical_checks=len(errors),max_abs_error=max(errors),**totals)
def negative(tables):
    tests={}
    for k in ['split_seed','effect_raw','direction','empty_prediction_N','duplicate','missing']:
        t=copy.deepcopy(tables)
        if k=='split_seed':t[0][0][k]='23'
        elif k=='effect_raw':t[1][0][k]='0.1'
        elif k=='direction':
            r=t[2][0];r['protocol_A'],r['protocol_B']=r['protocol_B'],r['protocol_A']
        elif k=='empty_prediction_N':t[3][0][k]=str(int(t[3][0][k])+1)
        elif k=='duplicate':t[0].append(t[0][0])
        else:t[1].pop()
        try:audit(t)
        except ValueError as e:tests[k]=str(e)
        else:raise ValueError('Undetected fault '+k)
    return tests
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=SCOPE);ap.add_argument('input',type=Path);ap.add_argument('--self-test',action='store_true');ap.add_argument('--out',type=Path,default=Path('c3_audit'))
    a=ap.parse_args();report={'scope':SCOPE}
    try:
        tables=load(a.input);report.update(audit(tables))
        if a.self_test:report['injected_faults_detected']=negative(tables)
        report['status']='PASS'
    except (ValueError,KeyError,IndexError,OSError,zipfile.BadZipFile) as e:report.update(status='FAIL',reason=str(e))
    a.out.mkdir(parents=True,exist_ok=True);txt=json.dumps(report,ensure_ascii=False,indent=2)
    (a.out/'C3_V2_CHECK.json').write_text(txt+'\n',encoding='utf-8')
    (a.out/'C3_V2_CHECK.md').write_text('# Historical C3 aggregate audit\n\n'+SCOPE+'\n\n~~~json\n'+txt+'\n~~~\n',encoding='utf-8')
    print(txt);sys.exit(int(report['status']!='PASS'))
