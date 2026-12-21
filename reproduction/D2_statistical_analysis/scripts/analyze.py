#!/usr/bin/env python3
"""按固定 D2 方案只读分析已保存的正式逐图指标。"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent / 'D1A_CUDA/checkout/D0_experiment_freeze'
METRICS = ['Dice','IoU','Precision','Recall','ASSD_pixels','HD95_pixels','ASSD_normalized','HD95_normalized']
B = 5000
SEED = 20260927
MODELS = ['U-Net','Attention U-Net','DeepLabV3+','SegNet','SegFormer MiT-B0']
DIST_INDEX = []

def csv(path):
    return pd.read_csv(path, keep_default_na=True)

def save(frame, name, folder='tables'):
    path = OUT / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.parquet':
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False, na_rep='NA', float_format='%.15g')

def aliases(frame):
    frame = frame.copy()
    for a, b in [('ASSD','ASSD_pixels'),('HD95','HD95_pixels')]:
        if b in frame:
            frame[a] = frame[b]
    return frame

def unit_mean(frame, keys):
    """保留缺失值对应的每层可计算分母。"""
    g = frame.groupby(keys, sort=True, dropna=False)
    result = g[METRICS].mean()
    for metric in METRICS:
        result[metric+'_defined_image_count'] = g[metric].count()
    result['num_test_images'] = g.size()
    result['empty_prediction_count'] = g.empty_prediction_failure.sum()
    result['dice_zero_image_count'] = g.Dice.apply(lambda s: int((s == 0).sum()))
    return result.reset_index()

def seed_average(cases, protocol_col):
    keys = ['contribution','model',protocol_col,'case_id','aggregation_unit']
    g = cases[cases.split_seed == 11].groupby(keys, sort=True, dropna=False)
    assert (g.training_seed.nunique() == 3).all()
    result = g[METRICS].mean()
    for metric in METRICS:
        result[metric+'_defined_seed_count'] = g[metric].count()
    result['training_seed_count'] = g.training_seed.nunique()
    result['num_test_images'] = g.num_test_images.first()
    result['empty_prediction_count_across_seeds'] = g.empty_prediction_count.sum()
    result['dice_zero_image_count_across_seeds'] = g.dice_zero_image_count.sum()
    result['source_run_ids'] = g.run_id.apply(lambda s: '|'.join(sorted(s)))
    result['split_seed'] = 11
    return result.reset_index()

def weights(n, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    return rng.multinomial(n, np.full(n, 1/n), size=B)

def weighted(values, counts):
    valid = np.isfinite(values)
    numer = counts @ np.where(valid, values, 0.0)
    denom = counts @ valid.astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        result = numer/denom
    return result, denom

def export_distribution(name, data, design, units):
    path = 'intermediate/bootstrap/' + name + '.parquet'
    frame = pd.DataFrame({'replicate':np.arange(1,B+1), **data})
    save(frame, name+'.parquet', 'intermediate/bootstrap')
    DIST_INDEX.append({'name':name,'path':path,'design':design,'bootstrap_seed':SEED,'replicates':B,'units':units})
    return path

def protocol_results(averaged, runs, pcol):
    rows = []
    for (contribution, model, protocol), part in averaged.groupby(['contribution','model',pcol], sort=True):
        part = part.sort_values('case_id')
        counts = weights(len(part))
        distributions, defined = weighted(part[METRICS].to_numpy(float), counts)
        run_part = runs[(runs.model == model) & (runs[pcol] == protocol) & (runs.split_seed == 11)]
        data = {}
        for j, metric in enumerate(METRICS):
            arr = distributions[:,j]
            lo, hi = np.nanquantile(arr,[.025,.975])
            data[metric] = arr
            data[metric+'_calculable_n'] = defined[:,j]
            rows.append({'contribution':contribution,'model':model,'protocol_or_direction':protocol,pcol:protocol,'split_seed':11,
                'metric':metric,'metric_direction':'lower_is_better' if metric.startswith(('ASSD','HD95')) else 'higher_is_better',
                'aggregation_unit':part.aggregation_unit.iloc[0],'N':len(part),'calculable_case_N':part[metric].count(),
                'estimate':part[metric].mean(),'seed_aggregate_mean':run_part[metric].mean(),'training_seed_SD':run_part[metric].std(ddof=1),
                'training_seed_count':3,'ci_low':lo,'ci_high':hi,'bootstrap_replicates':B,'bootstrap_valid_replicates':np.isfinite(arr).sum(),
                'bootstrap_seed':SEED,'ci_method':'percentile','bootstrap_unit':part.aggregation_unit.iloc[0],
                'notes':'病例CI与训练seed SD分开；NA指标均值条件于各层可计算值，详见完整性表。'})
        safe = f'{contribution}_LEVEL_{model}_{protocol}'.replace(' ','_').replace('→','_TO_').replace('/','_')
        path = export_distribution(safe,data,'single_protocol_case_bootstrap',len(part))
        for row in rows[-len(METRICS):]:
            row['bootstrap_distribution'] = path
    return pd.DataFrame(rows)

def effect_rows(averaged, pcol, protocols, contrasts, contribution, design, bootstrap_unit):
    rows = []
    for model in MODELS:
        subsets = {p:averaged[(averaged.model == model)&(averaged[pcol] == p)].set_index('case_id').sort_index() for p in protocols}
        units = sorted(set().union(*(set(df.index) for df in subsets.values())))
        if design == 'paired':
            assert all(set(df.index) == set(units) for df in subsets.values())
        counts = weights(len(units))
        boots = {}
        ndefs = {}
        points = {}
        for p, df in subsets.items():
            boots[p], ndefs[p] = weighted(df.reindex(units)[METRICS].to_numpy(float),counts)
            points[p] = df[METRICS].mean().to_numpy()
        for label, a, b, role in contrasts:
            diffs = boots[b] - boots[a]
            data = {}
            for j, metric in enumerate(METRICS):
                data[metric] = diffs[:,j]
                data[metric+'_A'] = boots[a][:,j]
                data[metric+'_B'] = boots[b][:,j]
                data[metric+'_A_calculable_n'] = ndefs[a][:,j]
                data[metric+'_B_calculable_n'] = ndefs[b][:,j]
            name = f'{contribution}_{model}_{label}'.replace(' ','_').replace('/','_')
            path = export_distribution(name,data,design,len(units))
            for j, metric in enumerate(METRICS):
                low, high = np.nanquantile(diffs[:,j],[.025,.975])
                val = points[b][j]-points[a][j]
                rows.append({'contribution':contribution,'model':model,'contrast':label,'protocol_A':a,'protocol_B':b,'metric':metric,
                    'contrast_role':role,'primary_metric':metric == 'Dice','effect_raw':val,
                    'effect_percentage_points':val*100 if metric in METRICS[:4] else np.nan,
                    'ci_low':low,'ci_high':high,'ci_low_percentage_points':low*100 if metric in METRICS[:4] else np.nan,
                    'ci_high_percentage_points':high*100 if metric in METRICS[:4] else np.nan,
                    'metric_direction':'lower_is_better' if metric.startswith(('ASSD','HD95')) else 'higher_is_better',
                    'bootstrap_unit':bootstrap_unit,'bootstrap_design':design,'bootstrap_replicates':B,'bootstrap_seed':SEED,
                    'bootstrap_valid_replicates':np.isfinite(diffs[:,j]).sum(),'ci_method':'percentile',
                    'N_A':len(subsets[a]),'N_B':len(subsets[b]),'N_shared':len(set(subsets[a].index)&set(subsets[b].index)),
                    'N_union':len(units),'calculable_N_A':subsets[a][metric].count(),'calculable_N_B':subsets[b][metric].count(),
                    'evidence_status':'CLEAR_NONZERO' if low > 0 or high < 0 else 'DIRECTION_UNCERTAIN',
                    'bootstrap_distribution':path,'notes':('条件于当前两套测试构成；不能全部归因于患者泄漏。' if contribution == 'C1' else '固定测试身份与参考标注；协议差值不等于单一纯因果效应。') + (' NA保持缺失；此指标比较条件于各协议可计算值。' if metric not in ['Dice','IoU','Recall'] else '')})
    return pd.DataFrame(rows)

def secondary_transfer(averaged):
    rows = []
    for model in MODELS:
        for source, a, b in [('SMART','SMART→SMART','SMART→OralTriD'),('OralTriD','OralTriD→OralTriD','OralTriD→SMART')]:
            x = averaged[(averaged.model == model)&(averaged.direction == a)].sort_values('case_id')
            y = averaged[(averaged.model == model)&(averaged.direction == b)].sort_values('case_id')
            rng = np.random.default_rng(SEED)
            bx, nx = weighted(x[METRICS].to_numpy(float),weights(len(x),rng))
            by, ny = weighted(y[METRICS].to_numpy(float),weights(len(y),rng))
            diff = by-bx
            name = f'C3_TRANSFER_{model}_{source}'.replace(' ','_')
            data = {metric:diff[:,j] for j,metric in enumerate(METRICS)}
            for j,metric in enumerate(METRICS):
                data[metric+'_A'] = bx[:,j]
                data[metric+'_B'] = by[:,j]
                data[metric+'_A_calculable_n'] = nx[:,j]
                data[metric+'_B_calculable_n'] = ny[:,j]
            path = export_distribution(name,data,'independent_target_bootstrap',f'{len(x)}+{len(y)}')
            for j,metric in enumerate(METRICS):
                lo,hi = np.nanquantile(diff[:,j],[.025,.975])
                value = y[metric].mean()-x[metric].mean()
                rows.append({'contribution':'C3','model':model,'contrast':f'{source}_SAME_SOURCE_DIFFERENT_TARGET','protocol_A':a,'protocol_B':b,
                    'metric':metric,'contrast_role':'secondary_descriptive','primary_metric':metric == 'Dice','effect_raw':value,
                    'effect_percentage_points':value*100 if metric in METRICS[:4] else np.nan,'ci_low':lo,'ci_high':hi,
                    'metric_direction':'lower_is_better' if metric.startswith(('ASSD','HD95')) else 'higher_is_better',
                    'bootstrap_unit':'SMART patient + OralTriD unique image identity','bootstrap_design':'independent_target_bootstrap',
                    'bootstrap_replicates':B,'bootstrap_seed':SEED,'bootstrap_valid_replicates':np.isfinite(diff[:,j]).sum(),
                    'ci_method':'percentile','N_A':len(x),'N_B':len(y),
                    'evidence_status':'CLEAR_NONZERO' if lo>0 or hi<0 else 'DIRECTION_UNCERTAIN','bootstrap_distribution':path,
                    'notes':'同来源、不同目标；独立重采样，无逐图配对，仅描述性。目标单位不同：SMART患者、OralTriD图像；不能归因于单一域因素。'})
    return pd.DataFrame(rows)

def main():
    audit_path = OUT/'source_manifest/input_audit.json'
    audit = json.loads(audit_path.read_text())
    if not (audit.get('gate') == 'PASS' or audit.get('core_analysis_eligible') is True):
        raise RuntimeError('D2_CORE_INPUT_AUDIT_NOT_PASS')
    registry = csv(ROOT/'registry/runs.csv')
    evaluations = csv(ROOT/'registry/C3_EVALUATION_RUNS.csv')
    assert len(registry)==95 and (registry.status=='COMPLETED').all()
    assert len(evaluations)==60 and (evaluations.status=='COMPLETED').all()
    all_images, all_cases, run_rows = [], [], []
    for c3, records in [(False,registry),(True,evaluations)]:
        for row in records.to_dict('records'):
            rid = row['evaluation_id'] if c3 else row['run_id']
            directory = ROOT/'evaluations/C3'/rid if c3 else ROOT/'experiments'/row['contribution']/row['protocol'].replace('-','_')/rid
            image = csv(directory/'metrics/image_metrics.csv')
            assert not image.image_identity_sha256.duplicated().any()
            image['empty_prediction_failure'] = image.empty_prediction_failure.astype(str).str.lower().map({'true':True,'false':False})
            assert image.empty_prediction_failure.notna().all()
            contribution = 'C3' if c3 else row['contribution']
            target = row['target_dataset'] if c3 else row['dataset']
            direction = (row['source_dataset'].replace('SMART-OM','SMART')+'→'+target.replace('SMART-OM','SMART')) if c3 else row['protocol']
            split_seed = int(row['source_split_seed'] if c3 else row['split_seed'])
            metadata = {'contribution':contribution,'model':row['model'],'protocol':row.get('protocol',direction),'direction':direction,
                'protocol_or_direction':direction,'split_seed':split_seed,'training_seed':int(row['training_seed']),
                'source_run_id':row['source_run_id'] if c3 else rid,'run_id':rid,'target_dataset':target}
            split = csv(ROOT/row['target_manifest']) if c3 else csv(directory/'split_manifest.csv')
            test = split[split.split=='test']
            identity_col = 'original_sha256' if c3 and target=='SMART-OM' else 'image_identity_sha256'
            assert set(test[identity_col]) == set(image.image_identity_sha256)
            if target == 'SMART-OM':
                subject_col = 'subject_id_normalized' if c3 else 'subject_id'
                mapping = test[[identity_col,subject_col]].drop_duplicates()
                assert not mapping[identity_col].duplicated().any() and mapping[subject_col].notna().all()
                image['patient_id'] = image.image_identity_sha256.map(mapping.set_index(identity_col)[subject_col])
                image['case_id'] = image.patient_id
                unit = 'patient'
            else:
                image['case_id'] = image.image_identity_sha256
                unit = 'unique_image_identity'
                if c3:
                    related = test[['image_identity_sha256','duplicate_cluster_id']].drop_duplicates()
                    assert (related.dropna().groupby('duplicate_cluster_id').image_identity_sha256.nunique()<=1).all()
            for key,value in metadata.items():
                image[key] = value
            image['aggregation_unit'] = unit
            cases = unit_mean(image,['case_id'])
            for key,value in metadata.items():
                cases[key] = value
            cases['aggregation_unit'] = unit
            if target=='SMART-OM':
                cases['patient_id'] = cases.case_id
            else:
                cases['image_identity_sha256'] = cases.case_id
                cols = ['class_folder','duplicate_cluster_id']
                cases = cases.merge(image[['case_id']+cols],on='case_id',validate='1:1')
                cases['empty_prediction_failure'] = cases.empty_prediction_count.astype(bool)
            summary = {**metadata,'aggregation_unit':unit,'N':len(cases),'test_images':len(image),
                'unique_test_images':len(image),'test_patients':len(cases) if unit=='patient' else np.nan,
                'empty_prediction_count':int(image.empty_prediction_failure.sum()),'dice_zero_count':int((image.Dice==0).sum())}
            for metric in METRICS:
                summary[metric] = cases[metric].mean()
                summary[metric+'_calculable_N'] = int(cases[metric].count())
                if contribution=='C1':
                    summary['patient_macro_'+metric] = summary[metric]
            if contribution=='C1':
                train_ids=set(split.loc[split.split=='train','subject_id'])
                trainval_ids=set(split.loc[split.split.isin(['train','validation']),'subject_id'])
                summary['test_image_train_patient_exposure_rate']=image.patient_id.isin(train_ids).mean()
                summary['test_patient_train_exposure_rate']=cases.case_id.isin(train_ids).mean()
                summary['test_image_trainval_patient_exposure_rate']=image.patient_id.isin(trainval_ids).mean()
            run_rows.append(summary)
            all_images.append(image)
            all_cases.append(cases)
    images=pd.concat(all_images,ignore_index=True)
    cases=pd.concat(all_cases,ignore_index=True)
    runs=aliases(pd.DataFrame(run_rows))
    runs['patient_macro_ASSD']=runs.get('patient_macro_ASSD_pixels')
    runs['patient_macro_HD95']=runs.get('patient_macro_HD95_pixels')
    save(aliases(images),'ALL_IMAGE_LEVEL_METRICS.parquet','intermediate')
    save(aliases(cases),'ALL_CASE_LEVEL_METRICS.parquet','intermediate')
    save(runs,'MASTER_RESULT_TABLE.csv')
    for c in ['C1','C2','C3']:
        save(runs[runs.contribution==c],f'{c}_RUN_LEVEL_METRICS.csv')
    save(aliases(cases[cases.contribution=='C1']),'C1_PATIENT_LEVEL_METRICS.parquet')
    save(aliases(cases[cases.contribution=='C2']),'C2_IMAGE_LEVEL_METRICS.parquet')
    save(aliases(cases[cases.contribution=='C3']),'C3_CASE_LEVEL_METRICS.parquet')
    avgs={}
    levels={}
    for c in ['C1','C2','C3']:
        pcol='direction' if c=='C3' else 'protocol'
        avgs[c]=seed_average(cases[cases.contribution==c],pcol)
        levels[c]=protocol_results(avgs[c],runs[runs.contribution==c],pcol)
        save(aliases(avgs[c]),f'{c}_SEED_AVERAGED_CASES.parquet')
        save(levels[c],f'{c}_DIRECTION_MATRIX.csv' if c=='C3' else f'{c}_MAIN_RESULTS.csv')
    c1=effect_rows(avgs['C1'],'protocol',['A-I','A-P'],[('DELTA_C1','A-I','A-P','primary')],'C1','partially_overlapping_patient_union','patient')
    c2=effect_rows(avgs['C2'],'protocol',['B-R','B-G','B-D'],[('DELTA_B1','B-R','B-G','primary'),('DELTA_B2','B-G','B-D','primary'),('DELTA_Btotal','B-R','B-D','secondary')],'C2','paired','unique_image_identity')
    c3s=effect_rows(avgs['C3'],'direction',['SMART→SMART','OralTriD→SMART'],[('DELTA_C3_SMART','SMART→SMART','OralTriD→SMART','primary')],'C3','paired','patient')
    c3o=effect_rows(avgs['C3'],'direction',['OralTriD→OralTriD','SMART→OralTriD'],[('DELTA_C3_ORAL','OralTriD→OralTriD','SMART→OralTriD','primary')],'C3','paired','unique_image_identity')
    c3=pd.concat([c3s,c3o],ignore_index=True)
    c3['notes']+=' SMART目标仅OPMD；OralTriD患者身份未知，图像bootstrap可能低估未知患者内相关性。'
    transfer=secondary_transfer(avgs['C3'])
    for frame,name in [(c1,'C1_EFFECTS.csv'),(c2,'C2_EFFECTS.csv'),(c3,'C3_TARGET_EFFECTS.csv'),(transfer,'C3_SECONDARY_TRANSFER_EFFECTS.csv')]:
        save(frame,name)
    master_effect=pd.concat([c1,c2,c3,transfer],ignore_index=True)
    save(master_effect,'MASTER_EFFECT_TABLE.csv')
    assertions=json.loads((ROOT/'frozen_splits/split_assertions.json').read_text())
    sensitivity=[]
    for c,comparisons in [('C1',[('DELTA_C1','A-I','A-P')]),('C2',[('DELTA_B1','B-R','B-G'),('DELTA_B2','B-G','B-D'),('DELTA_Btotal','B-R','B-D')])]:
        for model in ['U-Net','SegFormer MiT-B0']:
            for split_seed in [11,23,37]:
                selected=runs[(runs.contribution==c)&(runs.model==model)&(runs.training_seed==101)&(runs.split_seed==split_seed)].set_index('protocol')
                for contrast,a,b in comparisons:
                    for metric in METRICS:
                        row={'contribution':c,'model':model,'split_seed':split_seed,'training_seed':101,'contrast':contrast,'metric':metric,
                            'protocol_A':a,'protocol_B':b,'A_metric':selected.loc[a,metric],'B_metric':selected.loc[b,metric],
                            'delta':selected.loc[b,metric]-selected.loc[a,metric],
                            'comparison_status':'VALID' if c=='C1' or split_seed==11 else 'NOT_COMPARABLE_FIXED_REFERENCE',
                            'notes':'' if c=='C1' or split_seed==11 else '测试identity相同但参考mask不同；仅原始描述差值，不能用于固定reference协议稳健性结论。'}
                        if c=='C1':
                            row.update({'AI_metric':row['A_metric'],'AP_metric':row['B_metric'],
                                'AI_test_patients':selected.loc[a,'test_patients'],'AP_test_patients':selected.loc[b,'test_patients'],
                                'AI_test_exposure_rate':assertions['SMART-OM']['A-I'][str(split_seed)]['test_patient_exposure_rate'],
                                'AI_unique_image_train_exposure_rate':selected.loc[a,'test_image_train_patient_exposure_rate'],
                                'AI_patient_train_exposure_rate':selected.loc[a,'test_patient_train_exposure_rate'],
                                'AI_unique_image_trainval_exposure_rate':selected.loc[a,'test_image_trainval_patient_exposure_rate']})
                        sensitivity.append(row)
    sens=pd.DataFrame(sensitivity)
    for c in ['C1','C2']:
        save(sens[sens.contribution==c],f'{c}_SPLIT_SENSITIVITY.csv')
    signs=[]
    for key,part in sens.groupby(['contribution','model','contrast','metric'],sort=True):
        part=part.set_index('split_seed')
        values=part.loc[[11,23,37],'delta'].to_numpy()
        signs.append(dict(zip(['contribution','model','contrast','metric'],key))|{
            'seed11_delta':values[0],'seed23_delta':values[1],'seed37_delta':values[2],
            'same_sign_3_of_3':len(set(np.sign(values)))==1 if key[0]=='C1' else pd.NA,
            'raw_descriptive_same_sign':len(set(np.sign(values)))==1,
            'comparison_status':'VALID' if key[0]=='C1' else 'DESCRIPTIVE_CONFOUNDED_BY_REFERENCE'})
    save(pd.DataFrame(signs),'SPLIT_SIGN_CONSISTENCY.csv')
    empty=[]
    boundary=[]
    for key,part in images.groupby(['contribution','model','protocol_or_direction','split_seed'],sort=True):
        base=dict(zip(['contribution','model','protocol_or_direction','split_seed'],key))
        group_cases=cases[(cases.contribution==key[0])&(cases.model==key[1])&(cases.protocol_or_direction==key[2])&(cases.split_seed==key[3])]
        ne=int(part.empty_prediction_failure.sum())
        empty.append(base|{'denominator_unit':'image_run_observation; same case across seeds is repeated, not independent',
            'training_seed_count':part.training_seed.nunique(),'source_run_count':part.run_id.nunique(),
            'test_image_observation_N':len(part),'unique_test_image_N':part.image_identity_sha256.nunique(),
            'empty_prediction_count':ne,'empty_prediction_rate':ne/len(part),'dice_zero_image_count':int((part.Dice==0).sum()),
            'case_run_N':len(group_cases),'dice_zero_case_count':int((group_cases.Dice==0).sum()),
            'cases_any_empty_across_seeds':part.groupby('case_id').empty_prediction_failure.any().sum(),
            'images_empty_all_seeds':part.groupby('image_identity_sha256').empty_prediction_failure.all().sum()})
        for metric in ['Precision','ASSD_pixels','HD95_pixels','ASSD_normalized','HD95_normalized']:
            boundary.append(base|{'metric':metric,'test_N':len(part),'test_N_unit':'image_run_observation',
                'calculable_N':part[metric].count(),'empty_prediction_N':ne,
                'other_NA_N':int((part[metric].isna()&~part.empty_prediction_failure).sum()),
                'case_run_N':len(group_cases),'calculable_case_run_N':group_cases[metric].count(),
                'training_seed_count':part.training_seed.nunique(),'unique_test_image_N':part.image_identity_sha256.nunique(),
                'notes':'不可计算值保留NA，完整队列仍含空预测；边界单位pixels及图像对角线归一化，不使用毫米。'})
    empty=pd.DataFrame(empty);boundary=pd.DataFrame(boundary)
    save(empty,'EMPTY_PREDICTION_SUMMARY.csv');save(boundary,'BOUNDARY_METRIC_COMPLETENESS.csv')
    evidence=[]
    for (c,label),part in master_effect[(master_effect.metric=='Dice')&(master_effect.contrast_role=='primary')].groupby(['contribution','contrast']):
        evidence.append({'contribution':c,'contrast':label,'models_N':len(part),'models_negative_delta':int((part.effect_raw<0).sum()),
            'models_positive_delta':int((part.effect_raw>0).sum()),'models_zero_delta':int((part.effect_raw==0).sum()),
            'models_CI_excludes_zero':int((part.evidence_status=='CLEAR_NONZERO').sum()),
            'models_CI_includes_zero':int((part.evidence_status=='DIRECTION_UNCERTAIN').sum()),
            'same_sign_all_models':part.effect_raw.gt(0).all() or part.effect_raw.lt(0).all(),
            'notes':'描述计数，非整体显著性检验；95% CI为逐contrast区间，未多重性调整。'})
    save(pd.DataFrame(evidence),'CONTRIBUTION_EVIDENCE_SUMMARY.csv')
    save(pd.DataFrame(DIST_INDEX),'BOOTSTRAP_DISTRIBUTION_INDEX.csv')
    # 总体HOLD时仅暂存已验证主分析候选，不将其标为D3最终冻结输入。
    candidate='intermediate/d3_candidates'
    for c in ['C1','C2']:
        save(aliases(avgs[c]),f'D3_{c}_PLOT_DATA.csv',candidate)
    save(aliases(avgs['C3']),'D3_C3_CASE_DISTRIBUTION.csv',candidate)
    save(levels['C3'],'D3_C3_HEATMAP_DATA.csv',candidate)
    save(master_effect,'D3_FOREST_EFFECT_DATA.csv',candidate)
    save(empty,'D3_EMPTY_PREDICTION_DATA.csv',candidate)
    save(boundary,'D3_BOUNDARY_DATA.csv',candidate)
    summary={'formal_training_runs_analyzed':95,'C3_evaluations_analyzed':60,'image_run_rows':len(images),'case_run_rows':len(cases),
        'bootstrap_distribution_files':len(DIST_INDEX),'effect_rows':len(master_effect),'primary_Dice_contrasts':25,
        'source_modified':False,'C1':'PASS','C2_main':'PASS','C2_split_sensitivity':'HOLD_REFERENCE_MISMATCH','C3':'PASS',
        'D3_inputs':'STAGED_NOT_RELEASED','D2_GATE':'HOLD'}
    (OUT/'intermediate/analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
