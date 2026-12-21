#!/usr/bin/env python3
"""从已保存的D2机器表自动生成事实摘要及带门禁状态的报告。"""
from pathlib import Path
import json
import platform
import sys
import numpy as np
import pandas as pd
import pyarrow
import yaml

OUT=Path(__file__).resolve().parents[1]
T=OUT/'tables'
R=OUT/'reports'

def read(name):
    return pd.read_csv(T/name)

def table(df, columns=None):
    if columns:
        df=df[columns]
    def fmt(v):
        if pd.isna(v): return 'NA'
        if isinstance(v,(float,np.floating)): return f'{v:.6f}'
        return str(v).replace('|',' / ').replace('\n',' ')
    names=list(df.columns)
    return '| '+' | '.join(names)+' |\n| '+' | '.join(['---']*len(names))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'

def write(name,text):
    (R/name).write_text(text.rstrip()+'\n',encoding='utf-8')

def dice_level(frame):
    return table(frame[frame.metric=='Dice'],['model','protocol_or_direction','N','estimate','training_seed_SD','ci_low','ci_high'])

def dice_effect(frame):
    return table(frame[frame.metric=='Dice'],['model','contrast','effect_raw','effect_percentage_points','ci_low','ci_high','evidence_status'])

def main():
    audit=json.loads((OUT/'source_manifest/input_audit.json').read_text())
    summary=json.loads((OUT/'intermediate/analysis_summary.json').read_text())
    levels={c:read(f'{c}_MAIN_RESULTS.csv' if c!='C3' else 'C3_DIRECTION_MATRIX.csv') for c in ['C1','C2','C3']}
    effects={c:read(f'{c}_EFFECTS.csv' if c!='C3' else 'C3_TARGET_EFFECTS.csv') for c in ['C1','C2','C3']}
    transfer=read('C3_SECONDARY_TRANSFER_EFFECTS.csv')
    sens=read('SPLIT_SIGN_CONSISTENCY.csv')
    empty=read('EMPTY_PREDICTION_SUMMARY.csv')
    boundary=read('BOUNDARY_METRIC_COMPLETENESS.csv')
    evidence=read('CONTRIBUTION_EVIDENCE_SUMMARY.csv')
    fairness=pd.read_csv(OUT/'source_manifest/C2_REFERENCE_FAIRNESS.csv')
    review_path=OUT/'intermediate/independent_verification.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else {'status':'PENDING'}
    core_note='95/95正式训练（C1 38、C2 57）及60/60 C3已读取。仅registry COMPLETED最终目录纳入；历史attempt、失败产物、smoke、preliminary和QC不纳入。'
    method='''主指标为 Foreground Dice；次要指标为 Foreground IoU、Pixel Precision、Pixel Recall、ASSD和HD95。ASSD/HD95同时保留pixels和图像对角线归一化值，未使用毫米。Dice/IoU/Precision/Recall越高越好，ASSD/HD95越低越好；全部差值保留B−A原始符号。机器表ASSD、HD95是pixels列的别名，归一化列单独保存。

主split=11，training seeds=101/202/303。每个run先按既定单位汇总：C1及C3 SMART先图片→患者均值，再患者宏平均；C2及C3 OralTriD为唯一SHA-256图像宏平均。CI输入先对同一病例跨三个training seeds求均值；病例bootstrap固定PCG64 seed=20260927、5000次、percentile 2.5%/97.5%。训练seed SD为三个run聚合值的sample SD（ddof=1），单独描述训练随机性，不是病例CI。

C1对两个测试患者集合并集有放回抽样，同一replicate使用相同患者权重，分别以协议内实际存在患者为分母。C2三个协议共用同一图像抽样权重；C3固定target后配对抽样。SMART target按患者，OralTriD按唯一图像identity；已知exact duplicate簇在test中均只含一个unique identity。跨target的secondary transfer差值分别独立重采样两目标后相减，无逐图配对。

NA保留；每次聚合对当前层可计算值求均值，全NA仍为NA。保存逐病例defined image count及跨seed defined seed count。Precision及边界空预测NA不改成0；其效应条件于各协议可计算结果，不是包含所有失败的无条件边界效应。未删除空预测病例，另列空预测和可计算分母。Dice、IoU、Recall完整。

CI为逐contrast的95%区间，条件于当前冻结测试构成及已实现三个training seeds，不包含训练算法随机性总体不确定性；不做p-value、不做模型两两检验、不作全模型总体检验或多重性调整后的全局断言。证据状态仅CLEAR_NONZERO或DIRECTION_UNCERTAIN；CI包含0不证明没有影响，CI不含0不构成因果证明。'''
    c1_bound='C1差异同时涉及协议和测试病例构成；这是条件于当前两套测试构成的协议差异CI，不能将全部差异归因于patient leakage。'
    c2_bound='C2主split11参考一致；差值是重复处理政策整体变化下的性能差异，不能解释为重复泄漏的单一纯因果效应。额外split23/37参考版本不一致，描述差值含参考标注变化，不能据此得出固定参考下的划分稳健性结论。'
    c3_bound='''C3仅表示目标数据集专家参考标注定义区域的性能差异，不是所有临床真实病灶或真正临床泛化能力。SMART目标评价仅03. OPMD；没有补回Variation from normal或Oral Cancer。实际SMART来源模型复用冻结C1 A-P checkpoint，其训练范围包括原C1的Variation from normal及OPMD，不能称训练也仅OPMD。C3_SCOPE遗留文字不是实际类别证据。

OralTriD patient identity unavailable; image-level / known-cluster bootstrap may underestimate uncertainty due to unknown within-patient correlation.

OralTriD患者身份不可得；图像或已知簇bootstrap可能因未知患者内相关性而低估不确定性。UNKNOWN不能解释成患者独立。不能将跨数据集差异单独归因于设备、医院、人群、疾病构成或标注质量。'''
    ref_report=(R/'C2_REFERENCE_VERSION_AUDIT.md').read_text()
    ref=pd.read_csv(T/'C2_REFERENCE_VERSION_SENSITIVITY.csv')
    ref_stats=f'已完成{len(ref)}条同一预测、同一image identity下的公开参考版本比较；未重新训练或推理。该结果仅为secondary reference-version sensitivity，不是主H2，也不是独立专家分歧。完整可追溯性及各split说明见C2_REFERENCE_VERSION_AUDIT.md。'
    ref_main=pd.read_csv(OUT/'intermediate/reference_sensitivity/main_split_seed_averaged_summary.csv')
    ref_stats+='\n\n以下仅针对主split中具有alternate标注的16个identity，先跨seed平均，差值为alternate−reference，不代表全部160个test identities：\n\n'+table(ref_main,['model','protocol','unique_identities','reference_Dice_mean','alternate_Dice_mean','delta_Dice_mean','delta_IoU_mean'])
    c1=f'''# C1 正式统计报告

## Data fact

{core_note}

主split11：A-I 55张unique测试图像/46患者，A-P 59张/25患者，共有11患者，并集60。split23两边患者52/25，共有9；split37为44/25，共有9。split37冻结记录存在同SHA重复，已按正式逐图输出保留unique图像权重（A-I 54张、A-P 58张）。

## Statistical result

下表estimate为先按病例平均training seeds再做患者宏平均；SD仅训练随机性。

{dice_level(levels['C1'])}

Δ_C1=A-P−A-I。

{dice_effect(effects['C1'])}

划分敏感性固定training seed101：

{table(sens[(sens.contribution=='C1')&(sens.metric=='Dice')])}

AI_test_exposure_rate保留D0冻结字段的原记录图像分母；另列unique-image及patient分母的train-only exposure。seed37原记录图像率34/55，分析unique-image率34/54；两种口径未混用。

## Interpretation boundary

{c1_bound}

{method}
'''
    c2=f'''# C2 正式统计报告

## Data fact

主split11三协议为同一160 unique test identities及同一参考mask，C2_FAIR_TEST_REFERENCE_MAIN=PASS。主分析45个run完整；额外split23/37各6个run也完整，但固定reference公平性未通过。

{table(fairness)}

## Statistical result

{dice_level(levels['C2'])}

Δ_B1=B-G−B-R；Δ_B2=B-D−B-G；Δ_Btotal=B-D−B-R为secondary。

{dice_effect(effects['C2'])}

以下split方向数据仅保留原始描述。split23/37的delta不满足固定reference可比条件；状态NOT_COMPARABLE_FIXED_REFERENCE，方向表状态DESCRIPTIVE_CONFOUNDED_BY_REFERENCE，不用于协议稳健性结论。

{table(sens[(sens.contribution=='C2')&(sens.metric=='Dice')])}

{ref_stats}

## Interpretation boundary

{c2_bound}

{method}
'''
    c3=f'''# C3 正式统计报告

## Data fact

60/60正式evaluation，四方向各15；5模型×3 training seeds。SMART目标为26张unique测试图像、16名可靠患者，全部OPMD；OralTriD目标160 unique identities、无可确认的跨identity related-image cluster。

## Statistical result

{dice_level(levels['C3'])}

固定target的主比较：Δ_C3_SMART=OralTriD→SMART−SMART→SMART；Δ_C3_ORAL=SMART→OralTriD−OralTriD→OralTriD。

{dice_effect(effects['C3'])}

同源跨目标差值仅作secondary descriptive transfer：

{dice_effect(transfer)}

## Interpretation boundary

{c3_bound}

本次明确D2任务要求SMART目标使用患者宏平均，覆盖旧D0统计计划的image macro报告文字；此口径决策在计算效应前保存，源run图像宏均值仍用于完整性核验，没有修改源实验结果。

{method}
'''
    write('C1_STATISTICAL_REPORT.md',c1);write('C2_STATISTICAL_REPORT.md',c2);write('C3_STATISTICAL_REPORT.md',c3)
    facts='# D2 数字事实摘要\n\n数据由scripts/build_reports.py从已保存机器表生成。整体D2_GATE=HOLD；主分析数值已计算，D3尚未放行。\n'
    for c in ['C1','C2','C3']:
        facts+=f'\n## {c}\n\n'+dice_level(levels[c])+'\n'+dice_effect(effects[c])
        if c!='C3':
            facts+='\ntraining seed101的split数值：\n\n'+table(sens[(sens.contribution==c)&(sens.metric=='Dice')])
    write('D2_RESULT_FACTS.md',facts)
    write('D2_INTERPRETATION_BOUNDARIES.md',f'# D2 解释边界\n\n## C1\n\n{c1_bound}\n\n## C2\n\n{c2_bound}\n\n## C3\n\n{c3_bound}\n\n## 共同边界\n\n'+method)
    needs='''# D2 待人工决策事项

D2_GATE = HOLD

## 阻止完整结果冻结的问题

C2 split23/37虽然三协议使用相同测试image identities，但实际reference mask不同。split23的B-G−B-R、B-D−B-G、B-D−B-R分别有12、8、6个identity参考不同；split37分别14、6、8个。主split11为0，主C2有效。

本阶段已保存全部原始数值及逐identity差异，没有重选参考、改mask、改split、改threshold、改checkpoint或重推理。C2_SPLIT_SENSITIVITY.csv只提供显式标记受参考版本混杂的描述差值，不能作为严格固定reference敏感性结论。相关D3候选数据留在intermediate/d3_candidates，正式d3_inputs未发布。

需要对后续处理作出明确科研口径决策：记录偏差并修订敏感性结论范围，或在新的、明确记录的分析修订中，依据可核实的既有冻结参考规则对已存预测统一重计分。不得根据已见结果挑选参考版本。此决策未在D2中擅自作出。

## 不构成阻塞的说明

- 所有核心统计文件完整，无MISSING_STATISTICAL_INPUT；原aggregate重算全部一致。
- 标注版本敏感性可执行且已完成；它不能替代或修复原split23/37的公平性。
- OralTriD患者身份未知，图像bootstrap的局限已写入报告。
- SMART来源模型训练范围与SMART目标OPMD评价范围分别记录，不修改已完成实验。

本次D2结束于HOLD，不自动进入D3，不请求重新训练或推理。
'''
    write('D2_NEEDS_HUMAN.md',needs)
    (OUT/'NEEDS_HUMAN.md').write_text(needs)
    totals=empty.groupby('contribution',as_index=False)[['test_image_observation_N','empty_prediction_count','dice_zero_image_count']].sum()
    completeness=boundary.groupby(['contribution','metric'],as_index=False)[['test_N','calculable_N','empty_prediction_N','other_NA_N']].sum()
    boot=pd.read_csv(T/'BOOTSTRAP_DISTRIBUTION_INDEX.csv')
    final=f'''# 1. Executive Summary

D2已读取全部95次正式训练与60次C3评估，并完成合格主分析。核心输入完整性PASS，原aggregate重算PASS；{len(boot)}份5000次bootstrap分布已保存，其中40份为正式contrast分布、45份为协议/方向本身分布。320行效应（40个模型×contrast组合×8指标）保留全部模型和符号。

**D2_GATE = HOLD**。C2额外split23/37参考mask不统一，无法给出严格固定reference的split sensitivity结论；主split11不受影响。D3候选数据已备齐于intermediate/d3_candidates，但未作为正式冻结输入发布。未训练、微调、推理或修改任何源实验产物。

# 2. Input Integrity

{core_note}

输入审核共{audit['check_count']}项；源清单{audit['source_files_hashed']}文件。aggregate重算{audit['aggregate_checks']}项，最大绝对误差{audit['aggregate_max_absolute_error']}，阈值1e-6。CSV/Parquet、run/config/scientific config、manifest、implementation、split和C3实际checkpoint/target hashes已核实。源早期运行采用normalized_config_hash/git_commit字段，后期采用scientific_config_hash/source_hash，按实际语义重算核验，非缺失科学输入。

{table(fairness)}

详见D2_INPUT_INTEGRITY_REPORT.md、d2_input_integrity.csv、AGGREGATE_RECOMPUTATION.csv及source_manifest。

# 3. Statistical Methods

{method}

# 4. C1 Patient Grouping Results

## 4.1 Main Split

A-I 46患者、55图；A-P 25患者、59图；共有11患者、并集60。

{dice_level(levels['C1'])}

## 4.2 Effect Estimates

{dice_effect(effects['C1'])}

## 4.3 Training Seed Variability

上表training_seed_SD仅表示三个run患者宏均值的训练随机性；八项指标全部mean/SD及病例CI见C1_MAIN_RESULTS.csv。病例分布见C1_PATIENT_LEVEL_METRICS.parquet及C1_SEED_AVERAGED_CASES.parquet。

## 4.4 Split Sensitivity

固定training seed101，不对三个重叠split进行普通t-test。

{table(sens[(sens.contribution=='C1')&(sens.metric=='Dice')])}

# 5. C2 Duplicate-Aware Results

## 5.1 Main Protocol Results

主split11同一160 unique identities、同一reference annotation。

{dice_level(levels['C2'])}

## 5.2 B-G vs B-R

{dice_effect(effects['C2'][effects['C2'].contrast=='DELTA_B1'])}

## 5.3 B-D vs B-G

{dice_effect(effects['C2'][effects['C2'].contrast=='DELTA_B2'])}

## 5.4 Total B-D vs B-R

此对比为secondary。

{dice_effect(effects['C2'][effects['C2'].contrast=='DELTA_Btotal'])}

## 5.5 Split Sensitivity

split23/37已读取且未丢弃；每split三个协议使用同一159个test identities，但部分reference mask不同。下表只是原始描述，comparison_status明确标记受reference变化混杂。不能据此完成严格固定reference的划分稳健性审核。

{table(sens[(sens.contribution=='C2')&(sens.metric=='Dice')])}

## 5.6 Reference Annotation Sensitivity

{ref_stats}

该分析逐run以实际使用reference为基准，alternate来自同一identity可追溯公开标注及冻结mask缓存。同一prediction重算原reference Dice/IoU最大误差0；不选择有利版本。

# 6. C3 Cross-Dataset Results

## 6.1 Four-Direction Matrix

SMART目标26图/16患者，OralTriD目标160 unique图；各方向三个训练seed。SD仅训练随机性。

{dice_level(levels['C3'])}

## 6.2 Target SMART Comparison

{dice_effect(effects['C3'][effects['C3'].contrast=='DELTA_C3_SMART'])}

## 6.3 Target OralTriD Comparison

{dice_effect(effects['C3'][effects['C3'].contrast=='DELTA_C3_ORAL'])}

## 6.4 Secondary Transfer Differences

分别bootstrap两个目标，比较单位SMART为患者、OralTriD为unique图像；仅描述性，不作为H3主检验。

{dice_effect(transfer)}

# 7. Empty Prediction Analysis

下表为全部正式run/evaluation的图像观测次数；同一病例跨seed出现多次，分母不是独立病例数。训练结果与C3重用同域checkpoint的评估也不是独立新增患者。完整表另给unique病例数、每case/run零Dice及跨seed失败分布。

{table(totals)}

详见EMPTY_PREDICTION_SUMMARY.csv；未删除任何空预测或零Dice病例。

# 8. Boundary Metric Completeness

以下仍为全部run/evaluation图像观测次数；同时列出Precision，因为空预测时它同样NA。

{table(completeness)}

详细逐model×protocol/direction×split表见BOUNDARY_METRIC_COMPLETENESS.csv；病例层及seed层可计算分母在parquet表保留。

# 9. Contribution-Level Evidence Summary

{table(evidence)}

计数只作描述，不汇总为整体显著性；没有模型排行榜或全模型两两检验。

# 10. Interpretation Boundaries

{c1_bound}

{c2_bound}

{c3_bound}

# 11. D3 Figure/Table Inputs

候选文件位于intermediate/d3_candidates：D3_C1_PLOT_DATA.csv、D3_C2_PLOT_DATA.csv、D3_C3_CASE_DISTRIBUTION.csv、D3_C3_HEATMAP_DATA.csv、D3_FOREST_EFFECT_DATA.csv、D3_EMPTY_PREDICTION_DATA.csv、D3_BOUNDARY_DATA.csv。主效应候选基于审核合格的split11，不包含不公平的split23/37伪配对效应。

整体HOLD期间不写入正式d3_inputs，不生成论文最终图表。qc仅保留审校用途，不发布论文图。MASTER_RESULT_TABLE.csv的155行与MASTER_EFFECT_TABLE.csv的320行是可复核D2分析表，整体冻结状态以STATE.json及冻结清单为准。

# 12. Remaining Issues

唯一科学门禁问题为C2额外split参考不一致，详见D2_NEEDS_HUMAN.md。独立实现核验状态：{review.get('independent_verification','PENDING')}；完整结果见D2_INDEPENDENT_REVIEW.md。最终源只读复核及分析产物哈希由source_manifest中审计清单记录。

# 13. D2 Gate

**HOLD**

核心输入PASS；C1主分析PASS；C2主分析PASS、划分敏感性HOLD；C3主分析PASS；bootstrap完成；aggregate重算PASS；D3正式输入包HOLD。HOLD表示尚未完成完整结果冻结，不表示主分析无效。未改源、未重新训练或推理，不进入D3。
'''
    write('D2_FINAL_STATISTICAL_REPORT.md',final)
    (OUT/'README.md').write_text('''# D2 正式统计分析与结果冻结

**D2_GATE = HOLD**：主统计已完成；C2额外split23/37的部分参考mask跨协议不一致，严格固定reference的划分敏感性尚不能通过。

- 入口：reports/D2_FINAL_STATISTICAL_REPORT.md。
- 数字事实：reports/D2_RESULT_FACTS.md。
- 需决策事项：reports/D2_NEEDS_HUMAN.md。
- 总表：tables/MASTER_RESULT_TABLE.csv、tables/MASTER_EFFECT_TABLE.csv。
- 所有bootstrap分布：intermediate/bootstrap/（5000次，seed20260927）。
- D3候选：intermediate/d3_candidates/；正式d3_inputs尚未放行。

唯一正式结果输入为上一级D1A_CUDA/checkout/D0_experiment_freeze。原始实验目录只读；本阶段没有训练、推理或改动split/checkpoint/threshold。白光结果单独保存，不混入NDB-UFES病理主线。复核命令和依赖见RUNBOOK.md。
''')
    (OUT/'d3_inputs/README.md').write_text('# D3 正式输入暂未发布\n\nD2_GATE=HOLD。C2 split23/37参考不一致尚未解决。已审核主分析的候选文件位于intermediate/d3_candidates；本目录不放置未获完整冻结状态的数据，以免误用。不得自动进入D3。\n')
    (OUT/'qc/README.md').write_text('# QC / NOT FINAL FIGURE\n\n本阶段采用数值与独立代码复核，不生成论文最终图。所有机器可读核验记录见source_manifest和reports。\n')
    # 宽矩阵作为补充，长表继续直接供候选heatmap使用。
    wide=levels['C3'].pivot(index=['model','metric'],columns='direction',values=['estimate','training_seed_SD','ci_low','ci_high'])
    wide.columns=['__'.join(k) for k in wide.columns]
    wide.reset_index().to_csv(T/'C3_DIRECTION_MATRIX_WIDE.csv',index=False,na_rep='NA',float_format='%.15g')
    environment={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pyarrow.__version__,'pyyaml':yaml.__version__,
        'analysis_only':True,'training_environment_modified':False}
    (OUT/'source_manifest/STATISTICAL_ENVIRONMENT.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2)+'\n')
    print('D2 reports generated; overall gate remains HOLD.')

if __name__=='__main__': main()
