#!/usr/bin/env python3
"""独立从只读源逐图指标复核 D2；不导入主分析脚本，不训练、不推理。"""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math
import statistics

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
SOURCE = OUT.parent / 'D1A_CUDA/checkout/D0_experiment_freeze'
METRICS = ['Dice', 'IoU', 'Precision', 'Recall', 'ASSD_pixels', 'HD95_pixels', 'ASSD_normalized', 'HD95_normalized']
REPLICATES = 5000
SEED = 20260927
CHECKED_REPLICATES = [0, 1, 17, 499, 999, 2499, 4999]
CHECKS = defaultdict(int)


def check(condition, message, category='assertion'):
    if not bool(condition):
        raise AssertionError(message)
    CHECKS[category] += 1


def mean_defined(values):
    values = [float(x) for x in values if pd.notna(x)]
    return statistics.fmean(values) if values else np.nan


def equal(actual, expected, message):
    check(np.isclose(actual, expected, atol=1e-9, rtol=1e-12, equal_nan=True), f'{message}: {actual!r} != {expected!r}', 'numeric')


def read_table(path):
    return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)


def source_reconstruction():
    training = pd.read_csv(SOURCE / 'registry/runs.csv')
    evaluations = pd.read_csv(SOURCE / 'registry/C3_EVALUATION_RUNS.csv')
    check(len(training) == 95 and training.status.eq('COMPLETED').all(), 'Formal registry')
    check(len(evaluations) == 60 and evaluations.status.eq('COMPLETED').all(), 'C3 registry')
    cases, runs, images = [], [], []
    for is_c3, registry in [(False, training), (True, evaluations)]:
        for row in registry.to_dict('records'):
            run_id = row['evaluation_id'] if is_c3 else row['run_id']
            contribution = 'C3' if is_c3 else row['contribution']
            target = row['target_dataset'] if is_c3 else row['dataset']
            protocol = (row['source_dataset'].replace('SMART-OM', 'SMART') + '→' + target.replace('SMART-OM', 'SMART')) if is_c3 else row['protocol']
            directory = SOURCE / 'evaluations/C3' / run_id if is_c3 else SOURCE / 'experiments' / contribution / protocol.replace('-', '_') / run_id
            frame = pd.read_csv(directory / 'metrics/image_metrics.csv')
            frozen = pd.read_csv(SOURCE / row['target_manifest'] if is_c3 else directory / 'split_manifest.csv')
            frozen = frozen[frozen.split.eq('test')]
            key = 'original_sha256' if is_c3 and target == 'SMART-OM' else 'image_identity_sha256'
            check(not frame.image_identity_sha256.duplicated().any(), f'{run_id} unique image identity')
            check(set(frame.image_identity_sha256) == set(frozen[key]), f'{run_id} frozen target identity')
            if target == 'SMART-OM':
                subject = 'subject_id_normalized' if is_c3 else 'subject_id'
                check(frozen.groupby(key)[subject].nunique().eq(1).all() and frozen[subject].notna().all(), f'{run_id} subject mapping')
                mapping = dict(zip(frozen[key], frozen[subject]))
                frame['case_id'] = frame.image_identity_sha256.map(mapping)
                if is_c3:
                    check(frozen.top_level_category.eq('03. OPMD').all(), 'C3 SMART OPMD scope')
            else:
                frame['case_id'] = frame.image_identity_sha256
                if is_c3:
                    check(frozen.groupby('duplicate_cluster_id').image_identity_sha256.nunique().le(1).all(), 'C3 OralTriD known clusters')
            frame['empty_prediction_failure'] = frame.empty_prediction_failure.astype(str).str.lower().map({'true': True, 'false': False})
            check(frame.empty_prediction_failure.notna().all(), f'{run_id} failure flags')
            aggregate = json.loads((directory / 'metrics/aggregate_metrics.json').read_text())
            check(aggregate['n_unique_image_identity'] == len(frame), f'{run_id} aggregate N')
            check(aggregate['empty_prediction_failure_count'] == int(frame.empty_prediction_failure.sum()), f'{run_id} aggregate failure N')
            for metric in METRICS:
                values = [float(v) for v in frame[metric] if pd.notna(v)]
                actual = aggregate['metrics'][metric]
                check(actual['n_defined'] == len(values), f'{run_id} {metric} aggregate denominator')
                equal(actual['mean'] if actual['mean'] is not None else np.nan, mean_defined(values), f'{run_id} {metric} source mean')
                equal(actual['sd'] if actual['sd'] is not None else np.nan, statistics.stdev(values) if len(values) > 1 else (0 if values else np.nan), f'{run_id} {metric} source SD')
            for metric in ['Precision', 'ASSD_pixels', 'HD95_pixels', 'ASSD_normalized', 'HD95_normalized']:
                check(frame[metric].isna().equals(frame.empty_prediction_failure), f'{run_id} {metric} NA exactly empty prediction')
            metadata = {'run_id': run_id, 'contribution': contribution, 'model': row['model'], 'protocol': protocol,
                        'split_seed': int(row['source_split_seed'] if is_c3 else row['split_seed']), 'training_seed': int(row['training_seed'])}
            local_cases = []
            for case_id, group in frame.groupby('case_id'):
                record = {**metadata, 'case_id': case_id, 'num_test_images': len(group), 'empty_prediction_count': int(group.empty_prediction_failure.sum())}
                for metric in METRICS:
                    record[metric] = mean_defined(group[metric])
                    record[metric + '_defined_image_count'] = int(group[metric].count())
                local_cases.append(record)
            cases.extend(local_cases)
            run = {**metadata, 'N': len(local_cases), 'test_images': len(frame), 'empty_prediction_count': int(frame.empty_prediction_failure.sum())}
            run.update({metric: mean_defined([x[metric] for x in local_cases]) for metric in METRICS})
            runs.append(run)
            images.append(frame.assign(**metadata))
    return pd.DataFrame(cases), pd.DataFrame(runs), pd.concat(images, ignore_index=True)


def verify_export_rows(expected, actual, keys, columns, label):
    check(not actual.duplicated(keys).any(), f'{label} unique row keys')
    check(set(map(tuple, expected[keys].to_numpy())) == set(map(tuple, actual[keys].to_numpy())), f'{label} complete row keys')
    joint = expected[keys + columns].merge(actual[keys + columns], on=keys, suffixes=('_expected', '_actual'), validate='1:1')
    for metric in columns:
        check(np.allclose(joint[metric + '_expected'].to_numpy(float), joint[metric + '_actual'].to_numpy(float), atol=1e-9, rtol=1e-12, equal_nan=True), f'{label} {metric}', 'table_columns')


def construct_seed_averages(cases):
    rows = []
    keys = ['contribution', 'model', 'protocol', 'case_id']
    for key, group in cases[cases.split_seed.eq(11)].groupby(keys, sort=True):
        check(set(group.training_seed) == {101, 202, 303} and len(group) == 3, f'{key} 3 seeds')
        row = dict(zip(keys, key))
        for metric in METRICS:
            row[metric] = mean_defined(group[metric])
            row[metric + '_defined_seed_count'] = int(group[metric].count())
        rows.append(row)
    return pd.DataFrame(rows)


def selected_cases(averages, contribution, model, protocol):
    return averages[(averages.contribution == contribution) & (averages.model == model) & (averages.protocol == protocol)].set_index('case_id').sort_index()


def rng_counts(n, rng):
    return rng.multinomial(n, [1.0 / n] * n, size=REPLICATES)


def direct_sample_means(frame, counts, replicate):
    # 独立展开重复抽到的病例，逐列普通均值；不调用主脚本的矩阵加权实现。
    indices = np.repeat(np.arange(len(frame)), counts[replicate])
    return frame.iloc[indices][METRICS].mean().to_numpy(float)


def verify_bootstrap(averages, runs):
    levels = pd.concat([pd.read_csv(OUT / 'tables' / name) for name in ['C1_MAIN_RESULTS.csv', 'C2_MAIN_RESULTS.csv', 'C3_DIRECTION_MATRIX.csv']], ignore_index=True)
    effects = pd.read_csv(OUT / 'tables/MASTER_EFFECT_TABLE.csv')
    index = pd.read_csv(OUT / 'tables/BOOTSTRAP_DISTRIBUTION_INDEX.csv')
    check(len(index) == 85 and index.path.nunique() == 85, '85 planned bootstrap distributions')
    check(set(index.path) == set(levels.bootstrap_distribution) | set(effects.bootstrap_distribution), 'bootstrap index complete')
    check(effects.bootstrap_replicates.eq(REPLICATES).all() and effects.bootstrap_seed.eq(SEED).all(), 'bootstrap constants')
    check((effects[(effects.metric == 'Dice') & (effects.contrast_role == 'primary')].shape[0]) == 25, '25 primary Dice contrasts')
    for is_effect, rows in [(False, levels), (True, effects)]:
        for path, group in rows.groupby('bootstrap_distribution'):
            row = group.iloc[0]
            distribution = pd.read_parquet(OUT / path)
            check(distribution.replicate.tolist() == list(range(1, REPLICATES + 1)), f'{path} full replicate sequence')
            check(len(group) == 8, f'{path} 8 metrics')
            rng = np.random.Generator(np.random.PCG64(SEED))
            if is_effect:
                a = selected_cases(averages, row.contribution, row.model, row.protocol_A)
                b = selected_cases(averages, row.contribution, row.model, row.protocol_B)
                independent = row.bootstrap_design == 'independent_target_bootstrap'
                if independent:
                    counts_a = rng_counts(len(a), rng)
                    counts_b = rng_counts(len(b), rng)
                else:
                    union = sorted(set(a.index) | set(b.index))
                    if row.bootstrap_design == 'paired':
                        check(set(a.index) == set(b.index), f'{path} actual paired cases')
                    if row.contribution == 'C1':
                        check(len(a) == 46 and len(b) == 25 and len(union) == 60, f'{path} actual partial overlap')
                    a = a.reindex(union)
                    b = b.reindex(union)
                    counts_a = counts_b = rng_counts(len(union), rng)
                for replicate in CHECKED_REPLICATES:
                    expected = direct_sample_means(b, counts_b, replicate) - direct_sample_means(a, counts_a, replicate)
                    check(np.allclose(distribution.iloc[replicate][METRICS].to_numpy(float), expected, atol=1e-9, rtol=1e-12, equal_nan=True), f'{path} independently expanded replicate {replicate + 1}', 'bootstrap_replicates')
                point = b[METRICS].mean() - a[METRICS].mean()
            else:
                a = selected_cases(averages, row.contribution, row.model, row.protocol_or_direction)
                counts_a = rng_counts(len(a), rng)
                for replicate in CHECKED_REPLICATES:
                    expected = direct_sample_means(a, counts_a, replicate)
                    check(np.allclose(distribution.iloc[replicate][METRICS].to_numpy(float), expected, atol=1e-9, rtol=1e-12, equal_nan=True), f'{path} independently expanded replicate {replicate + 1}', 'bootstrap_replicates')
                point = a[METRICS].mean()
            for record in group.to_dict('records'):
                metric = record['metric']
                valid_distribution = distribution[metric].dropna().to_numpy()
                check(len(valid_distribution) == record['bootstrap_valid_replicates'], f'{path} {metric} valid B')
                check(len(valid_distribution) == REPLICATES, f'{path} {metric} no invalid draws hidden')
                low, high = np.percentile(valid_distribution, [2.5, 97.5])
                equal(record['ci_low'], low, f'{path} {metric} percentile 2.5')
                equal(record['ci_high'], high, f'{path} {metric} percentile 97.5')
                equal(record['effect_raw'] if is_effect else record['estimate'], point[metric], f'{path} {metric} source point')
                direction = 'lower_is_better' if metric.startswith(('ASSD', 'HD95')) else 'higher_is_better'
                check(record['metric_direction'] == direction, f'{path} {metric} direction')
                if is_effect:
                    expected_status = 'CLEAR_NONZERO' if low > 0 or high < 0 else 'DIRECTION_UNCERTAIN'
                    check(record['evidence_status'] == expected_status, f'{path} {metric} evidence status')
                    if metric in METRICS[:4]:
                        equal(record['effect_percentage_points'], point[metric] * 100, f'{path} {metric} percentage points')
                    else:
                        check(pd.isna(record['effect_percentage_points']), f'{path} boundary unit unchanged')
                else:
                    values = runs[(runs.contribution == record['contribution']) & (runs.model == record['model']) & (runs.protocol == record['protocol_or_direction']) & runs.split_seed.eq(11)][metric].dropna().tolist()
                    equal(record['seed_aggregate_mean'], statistics.fmean(values), f'{path} {metric} run seed mean')
                    equal(record['training_seed_SD'], statistics.stdev(values), f'{path} {metric} training SD ddof1')
    return len(index), len(effects), len(levels)


def main():
    cases, runs, images = source_reconstruction()
    verify_export_rows(runs, pd.read_csv(OUT / 'tables/MASTER_RESULT_TABLE.csv'), ['run_id'], METRICS + ['N', 'test_images', 'empty_prediction_count'], 'run summary')
    actual_cases = pd.read_parquet(OUT / 'intermediate/ALL_CASE_LEVEL_METRICS.parquet')
    verify_export_rows(cases, actual_cases, ['run_id', 'case_id'], METRICS + ['num_test_images', 'empty_prediction_count'] + [m + '_defined_image_count' for m in METRICS], 'case summary')
    averaged = construct_seed_averages(cases)
    for c in ['C1', 'C2', 'C3']:
        actual = pd.read_parquet(OUT / f'tables/{c}_SEED_AVERAGED_CASES.parquet')
        if c == 'C3':
            actual = actual.rename(columns={'direction': 'protocol'})
        verify_export_rows(averaged[averaged.contribution.eq(c)], actual, ['contribution', 'model', 'protocol', 'case_id'], METRICS + [m + '_defined_seed_count' for m in METRICS], f'{c} seed average')
    distributions, effect_rows, level_rows = verify_bootstrap(averaged, runs)
    summary = {}
    for c, expected in [('C1', (38, 2162, 15, 45)), ('C2', (57, 9108, 499, 765)), ('C3', (60, 5580, 257, 531))]:
        selected = images[images.contribution.eq(c)]
        observed = (selected.run_id.nunique(), len(selected), int(selected.empty_prediction_failure.sum()), int(selected.Dice.eq(0).sum()))
        check(observed == expected, f'{c} independently observed source counts')
        summary[c] = dict(zip(['runs', 'image_run_rows', 'empty_predictions', 'zero_Dice_images'], observed))
    sensitivity = pd.read_csv(OUT / 'tables/C2_SPLIT_SENSITIVITY.csv')
    check(sensitivity[sensitivity.split_seed.isin([23, 37])].comparison_status.eq('NOT_COMPARABLE_FIXED_REFERENCE').all(), 'C2 secondary split limitation preserved')
    for row in sensitivity.to_dict('records'):
        subset = runs[(runs.contribution == 'C2') & (runs.model == row['model']) & (runs.split_seed == row['split_seed']) & runs.training_seed.eq(101)].set_index('protocol')
        equal(row['delta'], subset.loc[row['protocol_B'], row['metric']] - subset.loc[row['protocol_A'], row['metric']], 'C2 descriptive sensitivity uses only seed101')
    c1_sensitivity = pd.read_csv(OUT / 'tables/C1_SPLIT_SENSITIVITY.csv')
    for row in c1_sensitivity.to_dict('records'):
        subset = runs[(runs.contribution == 'C1') & (runs.model == row['model']) & (runs.split_seed == row['split_seed']) & runs.training_seed.eq(101)].set_index('protocol')
        equal(row['delta'], subset.loc['A-P', row['metric']] - subset.loc['A-I', row['metric']], 'C1 sensitivity uses only seed101')
    failure = pd.read_csv(OUT / 'tables/EMPTY_PREDICTION_SUMMARY.csv')
    check(int(failure.empty_prediction_count.sum()) == 771, 'all 771 empty predictions retained')
    completeness = pd.read_csv(OUT / 'tables/BOUNDARY_METRIC_COMPLETENESS.csv')
    check(completeness.other_NA_N.eq(0).all(), 'boundary NA all explained')
    for row in completeness.to_dict('records'):
        equal(row['test_N'], row['calculable_N'] + row['empty_prediction_N'] + row['other_NA_N'], 'boundary completeness full denominator')
    check(not list((OUT / 'd3_inputs').glob('*.csv')), 'HOLD data not presented as frozen D3 inputs')
    result = {'independent_verification': 'PASS', 'D2_gate': 'HOLD', 'reason': 'C2 split23/37 frozen reference mismatch unresolved',
              'source_counts': summary, 'checks': dict(CHECKS), 'bootstrap_files': distributions, 'effect_rows': effect_rows,
              'protocol_result_rows': level_rows, 'directly_recomputed_replicates_per_file': [x + 1 for x in CHECKED_REPLICATES],
              'analyze_sha256': hashlib.sha256((OUT / 'scripts/analyze.py').read_bytes()).hexdigest(),
              'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'intermediate/independent_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    lines = ['# D2 独立统计实现复核', '', '**独立实现复核：PASS。总体 D2 gate：HOLD。**', '',
             '复核仅读取权威源与 D2 统计输出；未导入或调用主分析脚本，未训练、推理或修改冻结实验。', '',
             '## 核验结果', '',
             f'- 从全部 95 次正式训练及 60 次 C3 评价的原始逐图 CSV 独立重构病例与 run 汇总，{sum(CHECKS.values())} 项核验通过。',
             '- 原 aggregate 均为 unique-image macro；155 个源 aggregate 的 mean、样本 SD、可计算 N、空预测 N 全部一致。C1 与 C3 SMART 新患者宏平均另算，无口径混用。',
             '- C1 split11 A-I 为 55 图 / 46 患者；A-P 为 59 图 / 25 患者；共有患者 11、并集 60。所有 SHA256→冻结 subject_id 映射唯一。',
             '- C1 每个 run 先图像→患者，再患者宏平均；主分析先相同患者跨三 seed 均值，再按并集共享抽样权重分别计算两协议均值。',
             '- C2 主 split11 每协议 160 unique identities，固定身份配对。seed23 / 37 为 159 identities；参考版本不一致，相关 delta 仅作带状态的原始描述。',
             '- C3 SMART target 为 26 图 / 16 可靠患者，全部 OPMD；OralTriD target 为 160 unique identities，已知 exact-duplicate cluster 在测试中均只含一个 identity。未知患者内相关性未被当作独立性证明。',
             '- C3 固定 target 比较采用同病例配对；同 source 不同 target 的 secondary difference 使用独立重采样，未逐图配对。',
             '- 训练 SD 使用三个 run aggregate 的 ddof=1 样本 SD，与病例 bootstrap CI 分开。',
             f'- {distributions} 个分布文件均保存 5000 次结果；逐文件直接展开第 1、2、18、500、1000、2500、5000 次抽样独立重算，全部一致。所有 {effect_rows + level_rows} 组指标 CI 均与保存分布的 2.5% / 97.5% 分位数一致。',
             '- 所有正式效应符号为 B−A；边界保留原始正负与 pixels / normalized 单位；percentage points 仅用于 Dice / IoU / Precision / Recall。',
             '- 全部 Precision 与边界 NA 都恰对应空预测失败；没有其他 NA。原始 NA 保留，分层 available-case 均值保存每层可计算分母，边界对比限于可计算结果。', '',
             '| 数据 | 正式运行数 | 图像×run 行 | 空预测 | Dice=0 图像×run 行 |', '|---|---:|---:|---:|---:|']
    for c, values in summary.items():
        lines.append(f"| {c} | {values['runs']} | {values['image_run_rows']} | {values['empty_predictions']} | {values['zero_Dice_images']} |")
    lines += ['', '## 未解决问题与结论边界', '',
              '- C2 split23 / 37 的不同协议参考 mask 不同，不能作为固定 reference 的 split sensitivity；这是正式冻结输入问题，当前统计代码不能消除。总体 HOLD，不将候选文件冒充 D3 已冻结输入。',
              '- C1 split37 冻结记录行 A-I 55 / A-P 59，而正式 unique-image 指标行 54 / 58；采用正式 unique identity 权重。AI 暴露率同时保留原 frozen 记录分母和新 unique-image / patient 分母。',
              '- C3 SMART 的评价目标仅 OPMD；实际 SMART source 复用 C1 A-P checkpoint，其原训练池包含 Variation from normal 与 OPMD，不能把目标范围误写成模型训练范围。',
              '- 所有 CI 条件于当前冻结测试构成和已观察的训练 seeds；不作纯因果、整体显著或真正临床泛化声明。', '',
              '## 可复核文件', '',
              '- `scripts/verify_statistics.py`：独立复核程序。',
              '- `intermediate/independent_verification.json`：计数、核验数量和脚本 SHA256。',
              '- `tables/BOOTSTRAP_DISTRIBUTION_INDEX.csv`：85 个保存分布的索引。',
              f"- 已审主脚本 SHA256：`{result['analyze_sha256']}`。", '']
    (OUT / 'reports/D2_INDEPENDENT_REVIEW.md').write_text('\n'.join(lines))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
