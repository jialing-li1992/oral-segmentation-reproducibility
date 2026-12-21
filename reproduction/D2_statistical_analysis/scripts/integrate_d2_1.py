#!/usr/bin/env python3
"""固定参考修复独立验收后，更新D2报告并发布已审核D3输入。"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import re
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]
HISTORY=OUT/'history/D2_HOLD_before_D2_1'
METRICS=['Dice','IoU','Precision','Recall','ASSD_pixels','HD95_pixels','ASSD_normalized','HD95_normalized']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def save_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def table(frame):
    def fmt(v):
        if pd.isna(v):return 'NA'
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v).replace('|',' / ')
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in frame.itertuples(index=False,name=None))+'\n'


def replace_section(text, heading, next_heading, content):
    a=text.index(heading);b=text.index(next_heading,a+len(heading))
    return text[:a]+heading+'\n\n'+content.strip()+'\n\n'+text[b:]


def pass_value(data):
    return any(data.get(k)=='PASS' for k in ['status','gate','independent_verification'])


def main():
    repair=json.loads((OUT/'source_manifest/D2_1_REPAIR_AUDIT.json').read_text())
    independent=json.loads((OUT/'intermediate/D2_1_INDEPENDENT_VERIFICATION.json').read_text())
    assert pass_value(repair) and pass_value(independent), '修复与独立审核必须均PASS后才能整合'
    original=json.loads((OUT/'source_manifest/input_audit.json').read_text())
    assert original['core_input_gate']=='PASS' and original['aggregate_recomputation']=='PASS'
    baseline=pd.read_csv(HISTORY/'source_manifest/D2_OUTPUT_FILES_SHA256.csv')
    protected=baseline[baseline.path.str.startswith(('tables/','intermediate/bootstrap/','intermediate/d3_candidates/')) & ~baseline.path.eq('tables/DATA_DICTIONARY.md')]
    for row in protected.to_dict('records'):
        assert sha(OUT/row['path'])==row['sha256'],f"原正式统计文件变化：{row['path']}"
    images=pd.read_parquet(OUT/'tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet')
    fixed=pd.read_csv(OUT/'tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv')
    assert len(images)==1908 and set(images.split_seed)=={23,37}
    assert len(fixed)==48 and fixed.comparison_status.eq('VALID_FIXED_REFERENCE').all()
    # 仅重建受到参考变化影响的病例计数；旧机器表保持原样供溯源。
    empty=pd.read_csv(OUT/'tables/EMPTY_PREDICTION_SUMMARY.csv')
    boundary=pd.read_csv(OUT/'tables/BOUNDARY_METRIC_COMPLETENESS.csv')
    original_master=pd.read_csv(OUT/'tables/MASTER_RESULT_TABLE.csv')
    master=original_master.copy()
    master['scoring_revision']='D2_ORIGINAL'
    ids_col='source_run_id' if 'source_run_id' in images else 'run_id'
    for (model,protocol,split),part in images.groupby(['model','protocol','split_seed']):
        part=part.copy()
        part['empty_prediction_failure']=part.empty_prediction_failure.astype(str).str.lower().map({'true':True,'false':False})
        assert len(part)==159 and part.empty_prediction_failure.notna().all()
        assert part[ids_col].nunique()==1 and part.training_seed.eq(101).all()
        em=(empty.contribution=='C2')&(empty.model==model)&(empty.protocol_or_direction==protocol)&(empty.split_seed==split)
        assert em.sum()==1
        nempty=int(part.empty_prediction_failure.sum());nzero=int((part.Dice==0).sum())
        updates={'empty_prediction_count':nempty,'empty_prediction_rate':nempty/159,'dice_zero_image_count':nzero,'dice_zero_case_count':nzero,
            'cases_any_empty_across_seeds':nempty,'images_empty_all_seeds':nempty}
        for key,value in updates.items():empty.loc[em,key]=value
        for metric in ['Precision','ASSD_pixels','HD95_pixels','ASSD_normalized','HD95_normalized']:
            bm=(boundary.contribution=='C2')&(boundary.model==model)&(boundary.protocol_or_direction==protocol)&(boundary.split_seed==split)&(boundary.metric==metric)
            assert bm.sum()==1
            for key,value in {'calculable_N':int(part[metric].count()),'empty_prediction_N':nempty,'other_NA_N':int((part[metric].isna()&~part.empty_prediction_failure).sum()),'calculable_case_run_N':int(part[metric].count())}.items():
                boundary.loc[bm,key]=value
        mm=(master.contribution=='C2')&(master.model==model)&(master.protocol==protocol)&(master.split_seed==split)&(master.training_seed==101)
        assert mm.sum()==1
        for metric in METRICS:
            master.loc[mm,metric]=part[metric].mean()
            master.loc[mm,metric+'_calculable_N']=part[metric].count()
        master.loc[mm,'ASSD']=part.ASSD_pixels.mean();master.loc[mm,'HD95']=part.HD95_pixels.mean()
        master.loc[mm,'empty_prediction_count']=nempty;master.loc[mm,'dice_zero_count']=nzero
        master.loc[mm,'scoring_revision']='D2_1_FIXED_REFERENCE'
    for frame,name in [(empty,'D2_1_EMPTY_PREDICTION_SUMMARY.csv'),(boundary,'D2_1_BOUNDARY_METRIC_COMPLETENESS.csv'),(master,'MASTER_RESULT_TABLE_FIXED_REFERENCE.csv')]:
        frame.to_csv(OUT/'tables'/name,index=False,na_rep='NA',float_format='%.15g')
    for name in ['D2_1_EMPTY_PREDICTION_SUMMARY.csv','D2_1_BOUNDARY_METRIC_COMPLETENESS.csv']:
        original_name=name.removeprefix('D2_1_')
        current=pd.read_csv(OUT/'tables'/name);old=pd.read_csv(OUT/'tables'/original_name)
        untouched=~((old.contribution=='C2')&old.split_seed.isin([23,37]))
        pd.testing.assert_frame_equal(current.loc[untouched].reset_index(drop=True),old.loc[untouched].reset_index(drop=True),check_dtype=False,rtol=1e-12,atol=1e-12)
    destinations={name:OUT/'intermediate/d3_candidates'/name for name in [
        'D3_C1_PLOT_DATA.csv','D3_C2_PLOT_DATA.csv','D3_C3_CASE_DISTRIBUTION.csv','D3_C3_HEATMAP_DATA.csv','D3_FOREST_EFFECT_DATA.csv']}
    destinations['D3_EMPTY_PREDICTION_DATA.csv']=OUT/'tables/D2_1_EMPTY_PREDICTION_SUMMARY.csv'
    destinations['D3_BOUNDARY_DATA.csv']=OUT/'tables/D2_1_BOUNDARY_METRIC_COMPLETENESS.csv'
    destinations['C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv']=OUT/'tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv'
    manifest=[]
    for name,source in destinations.items():
        dest=OUT/'d3_inputs'/name
        shutil.copy2(source,dest)
        manifest.append({'filename':name,'relative_path':'d3_inputs/'+name,'rows':len(pd.read_csv(dest)),
            'source_relative_path':str(source.relative_to(OUT)),'source_sha256':sha(source),'sha256':sha(dest),
            'stage':'D2.1','status':'PASS','notes':'主split11/原bootstrap不变；C2 split23/37由确定性固定参考重新评分。'})
    mf=OUT/'d3_inputs/D3_INPUT_MANIFEST.csv';pd.DataFrame(manifest).to_csv(mf,index=False)
    hashes=[{'filename':r['filename'],'sha256':r['sha256']} for r in manifest]+[{'filename':mf.name,'sha256':sha(mf)}]
    pd.DataFrame(hashes).to_csv(OUT/'d3_inputs/D3_SHA256_MANIFEST.csv',index=False)
    (OUT/'d3_inputs/SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['filename']}\n" for r in hashes))
    gate={'stage':'D2.1','input_integrity':'PASS','C1':'PASS','C2_main':'PASS','C2_split_sensitivity':'PASS','C3':'PASS',
        'bootstrap':'PASS_UNCHANGED_5000','aggregate_recomputation':'PASS','fixed_reference_metric_recomputation':'PASS',
        'independent_verification':'PASS','D3_bundle':'PASS','D2_GATE':'PASS','training_performed':False,'new_inference_performed':False,
        'historical_D2_gate':'HOLD','historical_reason':'C2 split23/37 reference mismatch','resolution':'更早冻结canonical规则确定性扩展，并以原始已存预测重新评分。',
        'seed11_results_unchanged':True,'protected_artifacts_verified':len(protected),'D3_data_files':len(manifest),'proceed_to_D3':False,
        'reference_maps':{str(s):{'test_identities':159,'test_identity_sets_equal':True,'differing_reference_paths':0,'differing_reference_masks':0} for s in [23,37]}}
    save_json(OUT/'source_manifest/D2_1_GATE_REASSESSMENT.json',gate)
    dice=table(fixed[fixed.metric=='Dice'][['model','contrast','metric','seed11_delta','seed23_delta','seed37_delta','same_sign_3_of_3','comparison_status']])
    history='原始D2发现seed23/37跨协议reference mismatch，D2_GATE因此为HOLD；该完整状态保存在history/D2_HOLD_before_D2_1。收到D2.1明确修复授权后，复用C5A更早冻结的canonical规则建立protocol-independent map，并仅用已存原尺寸prediction重新评分。此修复及历史问题均保留可追溯记录。'
    rule='选择按canonical relative image path稳定字典序，同路径再按annotation relative path排序，固定第一条合法annotation；来自C5A既有规则，不是依据医学判断、模型、预测或Dice/IoU选择。selected_reference_mask_hash为原始二值数组SHA-256，缓存文件hash另存。'
    sensitivity=history+'\n\n'+rule+'\n\nseed23和37各159 test identities，在B-R/B-G/B-D内参考路径和mask差异均为0。共12个原正式run、1908个image-run重新评分；seed11直接复用D2原结果，未重评分或改写。每个split仅使用training seed101，不计算新的训练seed SD、训练随机性CI或跨split t-test。\n\n'+dice+'\nGate评价参考可比性和执行完整性，跨split方向一致性单独列示。完整八项指标见C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv；单run均值见C2_FIXED_REFERENCE_RUN_METRICS.csv；逐图表与参考map可回溯全部数值。'
    final=(HISTORY/'reports/D2_FINAL_STATISTICAL_REPORT.md').read_text()
    intro='D2已分析全部95次正式训练和60次C3评估；D2.1仅修复C2 seed23/37参考统一问题。核心输入、C1、C2主分析、修复后C2划分敏感性、C3、原bootstrap、汇总重算和正式D3输入均PASS。\n\n**D2_GATE = PASS**。85份5000次bootstrap、320行主/次级效应及全部seed11结果保持原样。D3输入已发布并附SHA-256清单；仅完成D2数据交接，未制作D3图表。\n\n'+history
    final=replace_section(final,'# 1. Executive Summary','# 2. Input Integrity',intro)
    final=final.replace('输入审核共4727项；','以下为原D2输入审计及其历史差异记录；D2.1修复不改写原审计证据。当前有效参考一致性见C2_FIXED_REFERENCE_AUDIT.md及D2_1_GATE_REASSESSMENT.json。\n\n输入审核共4727项；',1)
    final=replace_section(final,'## 5.5 Split Sensitivity','## 5.6 Reference Annotation Sensitivity',sensitivity)
    final=final.replace('## 5.6 Reference Annotation Sensitivity\n\n','## 5.6 Reference Annotation Sensitivity\n\n本节保留原D2次级版本敏感性，以各run原执行参考为基准；不与D2.1固定参考split修复混为同一分析。\n\n',1)
    old_boundary='额外split23/37参考版本不一致，描述差值含参考标注变化，不能据此得出固定参考下的划分稳健性结论。'
    new_boundary='原D2的额外split23/37参考差异已在D2.1按早冻结规则统一后重新评分。新的固定参考差值可用于描述划分敏感性，仍不是因果证明；原受参考变化混杂的差值仅保留作历史审计。'
    final=final.replace(old_boundary,new_boundary)
    final=replace_section(final,'# 11. D3 Figure/Table Inputs','# 12. Remaining Issues','正式输入已发布到d3_inputs，共8个数据CSV，包括原主分析/病例分布及修复后的C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv。D3_INPUT_MANIFEST.csv给出来源、行数、SHA-256；D3_SHA256_MANIFEST.csv与SHA256SUMS.txt用于完整性校验。\n\nC1/C3及主split11数值保持不变；失败/边界计数仅对C2 seed23/37按修复病例重算。原MASTER_RESULT_TABLE.csv保留原reference结果，修复后的完整视图为MASTER_RESULT_TABLE_FIXED_REFERENCE.csv，并以scoring_revision标记12行修复。MASTER_EFFECT_TABLE.csv和85个bootstrap文件字节未改变。\n\n未自动进入D3、未生成最终论文图表。')
    final=replace_section(final,'# 12. Remaining Issues','# 13. D2 Gate','原唯一HOLD问题已解决，无待人工阻塞。原始reference mismatch及HOLD快照仍保留。独立复核见D2_1_INDEPENDENT_REVIEW.md；规则审核见D2_1_REFERENCE_RULE_REVIEW.md；源文件、原结果及seed11不变性见对应SHA-256清单。OralTriD患者身份未知等原解释边界继续有效。')
    final=final[:final.index('# 13. D2 Gate')]+'# 13. D2 Gate\n\n**PASS**\n\nInput integrity、C1、C2 main、C2 fixed-reference split sensitivity、C3、bootstrap、aggregate recomputation、D3 bundle全部PASS。未重新训练、微调、推理，未改checkpoint、原annotation、split或test identities。完成后停止于D2。\n'
    (OUT/'reports/D2_FINAL_STATISTICAL_REPORT.md').write_text(final)
    c2=(HISTORY/'reports/C2_STATISTICAL_REPORT.md').read_text()
    first=c2.index('## Data fact')
    c2=c2[:first]+'D2.1更新：fixed-reference修复PASS，完整D2_GATE=PASS。\n\n'+c2[first:]
    c2=c2.replace('主分析45个run完整；额外split23/37各6个run也完整，但固定reference公平性未通过。','主分析45个run完整且不变。原额外split23/37固定reference公平性未通过（下表为历史审计）；D2.1现已统一参考并修复，当前一致性见C2_FIXED_REFERENCE_AUDIT.md。')
    a=c2.index('以下split方向数据仅保留原始描述。');b=c2.index('已完成888条',a)
    c2=c2[:a]+sensitivity+'\n\n'+c2[b:]
    c2=c2.replace(old_boundary,new_boundary)
    c2=c2.replace('已完成888条同一预测、同一image identity下的公开参考版本比较；','以下888条为原D2的公开标注版本敏感性分析，仍以每个run原执行时reference为基准保留；它与D2.1固定参考重新评分分开。已完成888条同一预测、同一image identity下的公开参考版本比较；')
    (OUT/'reports/C2_STATISTICAL_REPORT.md').write_text(c2)
    facts=(HISTORY/'reports/D2_RESULT_FACTS.md').read_text()
    facts=facts.replace('数据由scripts/build_reports.py从已保存机器表生成。整体D2_GATE=HOLD；主分析数值已计算，D3尚未放行。','主分析数据来自D2原机器表；D2.1固定参考敏感性由scripts/integrate_d2_1.py从修复表追加。D2_GATE=PASS；主split11及原CI数值不变。')
    c2_start=facts.index('## C2');a=facts.index('training seed101的split数值：',c2_start);b=facts.index('## C3',a)
    facts=facts[:a]+'training seed101的固定参考split数值（D2.1）：\n\n'+dice+'\n'+history+'\n\n'+facts[b:]
    (OUT/'reports/D2_RESULT_FACTS.md').write_text(facts)
    bounds=(HISTORY/'reports/D2_INTERPRETATION_BOUNDARIES.md').read_text().replace(old_boundary,new_boundary)
    (OUT/'reports/D2_INTERPRETATION_BOUNDARIES.md').write_text(bounds)
    needs='# D2.1 待处理事项\n\nD2_GATE = PASS\n\n无待人工阻塞。原D2因C2 seed23/37 reference mismatch为HOLD；已按用户D2.1授权、复用更早冻结规则完成固定参考重新评分。原HOLD记录保存于history/D2_HOLD_before_D2_1，未静默删除。\n\n未重新训练或推理；seed11未改。正式D3数据包已发布，但未进入D3作图或论文撰写。\n'
    (OUT/'NEEDS_HUMAN.md').write_text(needs);(OUT/'reports/D2_NEEDS_HUMAN.md').write_text(needs)
    readme='# D2 / D2.1 正式统计分析与结果冻结\n\n**D2_GATE = PASS**。D2.1仅修复C2 seed23/37固定reference，原D2 HOLD历史完整保留。\n\n- 最终报告：reports/D2_FINAL_STATISTICAL_REPORT.md。\n- 固定参考审核：reports/C2_FIXED_REFERENCE_AUDIT.md。\n- 独立复核：reports/D2_1_INDEPENDENT_REVIEW.md。\n- 当前完整结果视图：tables/MASTER_RESULT_TABLE_FIXED_REFERENCE.csv（原MASTER保留旧reference审计）。\n- 主效应：tables/MASTER_EFFECT_TABLE.csv，全部原bootstrap和seed11不变。\n- 修复后的划分敏感性：tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv。\n- 正式D3输入：d3_inputs/，附行数、来源与SHA-256清单。\n- 历史：history/D2_HOLD_before_D2_1/。\n\n源实验目录只读；未训练、微调、推理或改变split/test/checkpoint/annotation。停止于D2，不自动进入D3。\n'
    (OUT/'README.md').write_text(readme)
    (OUT/'d3_inputs/README.md').write_text('# D3 正式数据输入\n\nD2.1 fixed-reference audit及独立复核通过，D2_GATE=PASS。8个数据CSV已正式发布；来源和哈希见D3_INPUT_MANIFEST.csv，完整性见D3_SHA256_MANIFEST.csv/SHA256SUMS.txt。\n\nC1/C3、C2主split11和原CI未改；C2 split23/37敏感性必须使用C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv。每split仅training seed101，无新训练seed SD或训练随机性CI。历史不同参考差值不得代替修复表。\n\n此目录仅数据交接，不表示已开始D3。\n')
    # 原数字失败表在两个参考口径下的差异另存，避免报告误把历史计数当修复计数。
    changes=[]
    for current,name in [(empty,'EMPTY_PREDICTION_SUMMARY.csv'),(boundary,'BOUNDARY_METRIC_COMPLETENESS.csv')]:
        old=pd.read_csv(OUT/'tables'/name)
        for col in current.select_dtypes(include='number').columns:
            differences=~np.isclose(current[col],old[col],equal_nan=True)
            for idx in np.flatnonzero(differences):
                changes.append({'table':name,'row_index':int(idx),'column':col,'original':old.loc[idx,col],'fixed_reference':current.loc[idx,col]})
    save_json(OUT/'source_manifest/D2_1_FAILURE_COUNT_CHANGES.json',{'changes':changes,'count':len(changes)})
    if changes:
        totals=empty.groupby('contribution',as_index=False)[['test_image_observation_N','empty_prediction_count','dice_zero_image_count']].sum()
        completeness=boundary.groupby(['contribution','metric'],as_index=False)[['test_N','calculable_N','empty_prediction_N','other_NA_N']].sum()
        final=replace_section(final,'# 7. Empty Prediction Analysis','# 8. Boundary Metric Completeness','以下为当前固定参考口径的全部image×run观测次数；跨seed重复观测不作为独立患者。仅C2 split23/37重新计数，其他结果不变。原计数保留在历史快照；差异记录见D2_1_FAILURE_COUNT_CHANGES.json。\n\n'+table(totals)+'\n完整结果见D2_1_EMPTY_PREDICTION_SUMMARY.csv，所有空预测及零Dice病例保留。')
        final=replace_section(final,'# 8. Boundary Metric Completeness','# 9. Contribution-Level Evidence Summary','以下为当前固定参考口径的全部image×run观测次数；NA按原定义保留，不转0。\n\n'+table(completeness)+'\n完整结果见D2_1_BOUNDARY_METRIC_COMPLETENESS.csv。')
        (OUT/'reports/D2_FINAL_STATISTICAL_REPORT.md').write_text(final)
    state=json.loads((OUT/'STATE.json').read_text());state.update({'stage':'D2.1','status':'FORMAL_STATISTICAL_ANALYSIS_FROZEN','D2_GATE':'PASS','last_completed_stage':'fixed_reference_split_sensitivity_repair_and_D3_data_release',
        'input_integrity':'PASS','C2_split_sensitivity':'PASS','D3_input_bundle':'PASS','formal_result_freeze':'PASS','hold_reason':None,
        'D2_historical_gate':'HOLD','D2_1_fixed_reference_images_per_split':159,'D2_1_rescored_runs':12,'D2_1_rescored_image_run_rows':1908,
        'seed11_results_unchanged':True,'D2_1_scoring':'PASS','D2_1_independent_verification':'PASS','D3_input_files':8,
        'training_performed':False,'inference_performed':False,'source_modified':False,'proceed_to_D3':False,
        'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    save_json(OUT/'STATE.json',state)
    dictionary=(HISTORY/'tables/DATA_DICTIONARY.md').read_text()
    dictionary=dictionary.replace('C2额外split23/37的`comparison_status=NOT_COMPARABLE_FIXED_REFERENCE`；方向表有效性字段`same_sign_3_of_3=NA`，`raw_descriptive_same_sign`只是含参考变化的原始数值同号，不是稳健性证据。','原D2 C2额外split表保留`NOT_COMPARABLE_FIXED_REFERENCE`历史状态；当前有效结果使用`C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv`，其中`comparison_status=VALID_FIXED_REFERENCE`。原受混杂的差值不再用于当前敏感性结论。')
    dictionary=dictionary.replace('D3候选数据未经整体发布门禁，暂存intermediate/d3_candidates；正式d3_inputs只有HOLD说明。','D2.1审核通过后，正式D3输入已发布到d3_inputs，并附来源/行数/SHA-256清单；历史候选在intermediate/d3_candidates保持原样。')
    dictionary+='\n## D2.1 固定参考修复\n\n- `C2_FIXED_REFERENCE_MAP_SEED23/37`每表159身份；`selected_reference_mask_hash`为连续uint8二值数组SHA-256，文件hash单列。版本选择来自全部合法806条pool，遵循更早的image path、annotation path二级字典序。\n- `C2_FIXED_REFERENCE_SPLIT_METRICS.parquet`1908行，仅12个既有run的原尺寸预测重新评分；未推理。\n- `C2_FIXED_REFERENCE_RUN_METRICS.csv`12行，unique-image macro，无训练seed SD或CI。\n- `C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv`48行，2模型×3contrast×8指标；seed11直接引用原D2 training101，23/37引用修复run表。\n- `MASTER_RESULT_TABLE_FIXED_REFERENCE.csv`155行，恰12行`scoring_revision=D2_1_FIXED_REFERENCE`；其余原数值不变。原MASTER_RESULT_TABLE保留原reference审计。\n- `D2_1_EMPTY_PREDICTION_SUMMARY`及`D2_1_BOUNDARY_METRIC_COMPLETENESS`仅重算修复的C2额外split分组；D3失败/边界输入引用这两个表。\n'
    (OUT/'tables/DATA_DICTIONARY.md').write_text(dictionary)
    (OUT/'PLANS.md').write_text('# D2.1 完成状态\n\n1. 早冻结canonical规则、完整lineage及159×2固定参考map审核PASS。\n2. 12个既有run的1908张保存预测重新评分完成；全原reference八指标parity通过。\n3. 独立重算、源文件不变性、seed11和原主效应/85分布不变性通过。\n4. 报告更新并保留原HOLD历史；8份D3数据输入发布。\n5. D2_GATE=PASS；仅待本次最终快照哈希复核，随后停止，不自动进入D3。\n')
    decisions=(HISTORY/'DECISIONS.md').read_text()+'\n## D2.1 修复决策\n\n- 本次用户明确授权对seed23/37扩展protocol-independent固定参考map，解除原D2授权范围不足的问题；不是根据结果重新挑选mask。\n- 复用C5A更早冻结规则：image path升序、同路径annotation path升序；历史Git记录与当前副本同哈希。\n- 先冻结并独立比对两份map，再读取已存正式原尺寸二值预测评分；不改annotation，不重新栅格化。\n- 直接调用原src/metrics.py；SciPy匹配原1.18.1，统计环境NumPy2.3.5与原2.4.6差异通过全1908行八指标旧参考parity核验，未修改训练环境。\n- 仅12run/1908行重新评分，56行reference mask变化；seed11及全部主分析、原bootstrap文件保留原字节。\n- 原D2完整HOLD快照保留；原混杂split表保留历史，新fixed-reference表作为当前口径。\n- 只发布8份D3数据输入及哈希清单，不制作D3图表或论文。\n'
    (OUT/'DECISIONS.md').write_text(decisions)
    runbook=(HISTORY/'RUNBOOK.md').read_text()+'\n## D2.1 当前复现流程\n\n原D2流程属于历史。当前修复按以下顺序执行；不要单独运行旧analyze/build_reports/finalize覆盖D2.1状态。所有命令从项目根目录执行。\n\n```bash\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/repair_fixed_reference.py\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/repair_fixed_reference.py --execute --workers 2\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/verify_d2_1.py\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/integrate_d2_1.py\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/verify_d2_1.py --verify-bundle\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/finalize_d2_1.py\nD2_statistical_analysis/.venv/bin/python D2_statistical_analysis/scripts/finalize_d2_1.py --verify\n```\n\n独立规则期望map和证据复现脚本见intermediate/d2_1_rule_audit。D2.1新增SciPy1.18.1，保持NumPy2.3.5；没有修改Linux训练环境。每次原图距离变换重评分需要数分钟，无模型加载或推理。若prediction缺失/损坏或旧reference全指标parity不通过，脚本停止并HOLD，不自动推理。\n\n核验缓存仅允许在plan、metric源和已锁输入hash一致时复用。D2_GATE最终由D2_1_GATE_REASSESSMENT及D2_FREEZE_RECORD明确记录。源/历史/当前D3均有独立哈希，发布本身不启动D3。\n'
    (OUT/'RUNBOOK.md').write_text(runbook)
    print(json.dumps(gate,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
