#!/usr/bin/env python3
"""独立只读复核 D2.1 固定参考重评分；直接使用冻结指标实现，不调用修复脚本。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from PIL import Image
import scipy

OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parent
SOURCE = PROJECT / 'D1A_CUDA/checkout/D0_experiment_freeze'
DATA = PROJECT / 'D1A_CUDA/data'
HISTORY = OUT / 'history/D2_HOLD_before_D2_1'
METRICS = ['Dice', 'IoU', 'Precision', 'Recall', 'ASSD_pixels', 'HD95_pixels', 'ASSD_normalized', 'HD95_normalized']
METRIC_KEYS = ['dice', 'iou', 'precision', 'recall', 'assd_px', 'hd95_px', 'assd_normalized_diagonal', 'hd95_normalized_diagonal']
MODELS = ['U-Net', 'SegFormer MiT-B0']
CONTRASTS = {'DELTA_B1': ('B-R', 'B-G'), 'DELTA_B2': ('B-G', 'B-D'), 'DELTA_Btotal': ('B-R', 'B-D')}
CHECKS = Counter()
INPUT_HASHES = {}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def check(value, message, category='structural'):
    if not bool(value):
        raise AssertionError(message)
    CHECKS[category] += 1


def numeric(actual, expected, label, atol=1e-9):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    check(np.allclose(actual, expected, rtol=1e-12, atol=atol, equal_nan=True), label, 'numeric')


def tracked(path):
    path = Path(path)
    INPUT_HASHES[str(path)] = digest(path)
    return path


def relative_oral(value):
    value = str(value)
    return value.rsplit('/OralTriD/', 1)[-1] if '/OralTriD/' in value else value


def flags(values):
    result = values.astype(str).str.lower().map({'true': True, 'false': False})
    check(result.notna().all(), '布尔列必须无缺失且有效')
    return result.astype(bool)


def verify_unchanged():
    freeze = json.loads((HISTORY / 'source_manifest/D2_FREEZE_RECORD.json').read_text())
    manifest_path = HISTORY / 'source_manifest/D2_OUTPUT_FILES_SHA256.csv'
    check(digest(manifest_path) == freeze['output_manifest_sha256'], '历史快照总清单哈希')
    manifest = pd.read_csv(manifest_path)
    history_count = 0
    preserved_count = 0
    for row in manifest.to_dict('records'):
        check(digest(HISTORY / row['path']) == row['sha256'], f"历史快照不变: {row['path']}", 'history_hash')
        history_count += 1
        # 用户授权仅新增固定参考结果；所有原统计表和分布保持原字节。
        if (row['path'].startswith(('tables/', 'intermediate/bootstrap/', 'intermediate/d3_candidates/')) and row['path'] != 'tables/DATA_DICTIONARY.md') or row['path'] in ['intermediate/ALL_IMAGE_LEVEL_METRICS.parquet', 'intermediate/ALL_CASE_LEVEL_METRICS.parquet', 'scripts/analyze.py', 'scripts/verify_statistics.py', 'scripts/reference_sensitivity.py']:
            check(digest(OUT / row['path']) == row['sha256'], f"原正式统计结果不变: {row['path']}", 'preserved_output_hash')
            preserved_count += 1
    source_manifest = pd.read_csv(HISTORY / 'source_manifest/SOURCE_FILES_SHA256.csv')
    for row in source_manifest.to_dict('records'):
        source_file = SOURCE / row['path']
        check(source_file.is_file(), f"正式源文件存在: {row['path']}", 'source_file')
        check(digest(source_file) == row['sha256'], f"正式源文件 SHA256 不变: {row['path']}", 'source_hash')
    return {'history_files': history_count, 'preserved_analysis_files': preserved_count, 'formal_source_files': len(source_manifest), 'checkpoint_files': int(source_manifest.path.str.contains('/checkpoint/').sum())}


def verify_maps(registry):
    canonical = pd.read_csv(tracked(SOURCE / 'manifests/oraltrid_canonical.csv'))
    canonical['relative_path'] = canonical.annotation_path.map(relative_oral)
    canonical['relative_image_path'] = canonical.image_path.map(relative_oral)
    cache = pd.read_csv(tracked(SOURCE / 'data_validation/frozen_mask_cache_manifest.csv'))
    cache = cache[cache.dataset.eq('OralTriD')].copy()
    check(not cache.annotation_relative_path.duplicated().any(), '缓存annotation路径唯一')
    lookup = cache.set_index('annotation_relative_path')
    maps = {}
    summary = {}
    for seed in [23, 37]:
        mapped = pd.read_csv(tracked(OUT / f'tables/C2_FIXED_REFERENCE_MAP_SEED{seed}.csv'))
        check(len(mapped) == 159 and not mapped.image_identity_sha256.duplicated().any(), f'seed{seed}完整159映射')
        check(mapped.split_seed.eq(seed).all(), f'seed{seed}映射种子')
        mapped = mapped.set_index('image_identity_sha256')
        identity_sets = []
        for run in registry[registry.split_seed.eq(seed)].to_dict('records'):
            split_path = SOURCE / run['split_manifest_path']
            check(digest(split_path) == run['split_hash'], f"{run['run_id']}冻结划分哈希")
            split = pd.read_csv(split_path)
            identities = set(split.loc[split.split.eq('test'), 'image_identity_sha256'])
            identity_sets.append(identities)
            check(identities == set(mapped.index), f"{run['run_id']}固定身份集相等")
        check(all(ids == identity_sets[0] for ids in identity_sets), f'seed{seed}协议间身份相等')
        for identity, row in mapped.iterrows():
            lineage_rows = canonical[canonical.sha256.eq(identity)].sort_values(['relative_image_path', 'relative_path'], kind='stable')
            versions = sorted(lineage_rows.relative_path.unique())
            cache_versions = sorted(cache.loc[cache.image_identity_sha256.eq(identity), 'annotation_relative_path'].unique())
            check(versions == cache_versions and bool(versions), f'{identity}A3/D0全版本映射一致')
            check(row.selected_reference_path == lineage_rows.relative_path.iloc[0], f'{identity}复用更早canonical image/annotation双键稳定字典序首条')
            check(row.selected_reference_path == versions[0], f'{identity}本轮候选annotation单键顺序与更早双键规则等价')
            available = json.loads(row.all_available_reference_paths)
            check(sorted(available) == versions and len(available) == len(versions), f'{identity}全部可追溯版本完整')
            check(pd.notna(row.selection_rule) and pd.notna(row.selection_provenance), f'{identity}规则与来源不为空')
            selected = lookup.loc[versions[0]]
            check(selected.image_identity_sha256 == identity, f'{identity}选中reference身份')
            check(row.selected_reference_mask_hash == selected.mask_array_sha256, f'{identity}选中reference数组hash')
            for version in versions:
                lineage = lookup.loc[version]
                annotation_path = DATA / 'OralTriD' / version
                check(digest(annotation_path) == lineage.annotation_sha256, f'{identity}合法annotation内容hash', 'annotation_hash')
            mask_file = DATA / 'frozen_mask_cache_d0_exact' / selected.mask_cache_relative_path
            check(digest(mask_file) == selected.cache_file_sha256, f'{identity}mask文件hash', 'mask_file_hash')
            array = np.load(mask_file, allow_pickle=False)
            check(array.dtype == np.uint8 and array.ndim == 2 and set(np.unique(array)).issubset({0, 1}), f'{identity}mask二值合法')
            check(hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == row.selected_reference_mask_hash, f'{identity}mask数组hash', 'mask_array_hash')
            check(array.shape == tuple(map(int, selected.mask_shape_hw.split(','))), f'{identity}原尺寸mask')
            check(int(array.sum()) == int(selected.foreground_pixels) and array.any(), f'{identity}非空参考与前景计数')
        maps[seed] = mapped
        summary[str(seed)] = {'test_identities': len(mapped), 'test_identity_sets_equal': True, 'differing_reference_paths': 0, 'differing_reference_masks': 0, 'runs': len(identity_sets)}
    return maps, cache, summary


def metric_module():
    spec = importlib.util.spec_from_file_location('d21_original_frozen_metric', SOURCE / 'src/metrics.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_seed11_reference(cache):
    frozen = pd.read_csv(tracked(SOURCE / 'frozen_splits/oraltrid_frozen_test_reference.csv')).set_index('image_identity_sha256')
    check(len(frozen) == 160 and not frozen.index.duplicated().any(), '主seed11固定参考160身份')
    lookup = cache.set_index('annotation_relative_path')
    paths = frozen.selected_annotation_path.map(relative_oral)
    mask_hashes = paths.map(lookup.mask_array_sha256)
    check(mask_hashes.notna().all(), '主seed11固定mask映射完整')
    registry = pd.read_csv(SOURCE / 'registry/runs.csv')
    registry = registry[registry.contribution.eq('C2') & registry.split_seed.eq(11)]
    check(len(registry) == 45, '主seed11全部45正式run保留')
    for run in registry.to_dict('records'):
        source = pd.read_csv(SOURCE / 'experiments/C2' / run['protocol'].replace('-', '_') / run['run_id'] / 'metrics/image_metrics.csv').set_index('image_identity_sha256')
        check(set(source.index) == set(frozen.index), f"{run['run_id']}seed11固定身份")
        actual_paths = source.annotation_path.map(relative_oral).reindex(frozen.index)
        check(actual_paths.equals(paths), f"{run['run_id']}seed11固定reference路径")
        check(actual_paths.map(lookup.mask_array_sha256).equals(mask_hashes), f"{run['run_id']}seed11固定reference mask")
    return {'runs': len(registry), 'test_identities': 160, 'differing_reference_paths': 0, 'differing_reference_masks': 0, 'metrics_recomputed': False}


def recompute_one(row):
    # 每个子进程只读取 .npy / PNG，调用冻结的原指标实现，无模型导入与执行。
    reference = np.load(row['reference_mask_cache_path'], allow_pickle=False)
    if hashlib.sha256(np.ascontiguousarray(reference, dtype=np.uint8).tobytes()).hexdigest() != row['reference_mask_hash']:
        raise AssertionError(f"reference mask hash mismatch: {row['reference_mask_cache_path']}")
    prediction_path = Path(row['prediction_path'])
    if digest(prediction_path) != row['prediction_sha256']:
        raise AssertionError(f"prediction hash mismatch: {prediction_path}")
    with Image.open(prediction_path) as image:
        prediction = np.asarray(image)
    if prediction.ndim != 2 or prediction.shape != reference.shape or not set(np.unique(prediction)).issubset({0, 255}):
        raise AssertionError(f"prediction shape/binary mismatch: {prediction_path}")
    calculated = metric_module().calculate_metrics(reference, prediction > 0)
    return row['run_id'], row['image_identity_sha256'], [calculated[key] for key in METRIC_KEYS], calculated['empty_prediction_failure']


def precompute_expected(workers):
    plan_path = OUT / 'intermediate/D2_1/frozen_scoring_plan.json'
    plan_hash = digest(plan_path)
    plan = json.loads(plan_path.read_text())
    if len(plan) != 1908:
        raise AssertionError('Frozen plan must contain 1908 rows')
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, (run_id, identity, values, failure) in enumerate(pool.map(recompute_one, plan, chunksize=4), start=1):
            rows.append({'run_id': run_id, 'image_identity_sha256': identity, **dict(zip(METRICS, values)), 'empty_prediction_failure': failure})
            if number % 159 == 0:
                print(f'Independently precomputed {number}/1908 predictions', flush=True)
    if digest(plan_path) != plan_hash:
        raise AssertionError('Frozen scoring plan changed during independent computation')
    destination = OUT / 'intermediate/D2_1/independent_expected_metrics.parquet'
    pd.DataFrame(rows).to_parquet(destination, index=False)
    metadata = {'status': 'PASS', 'rows': len(rows), 'scoring_plan_sha256': plan_hash,
                'metric_implementation_sha256': digest(SOURCE / 'src/metrics.py'),
                'expected_metrics_sha256': digest(destination), 'numpy': np.__version__, 'scipy': scipy.__version__,
                'verifier_sha256_at_precompute': digest(__file__), 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                'training_performed': False, 'inference_performed': False}
    (OUT / 'intermediate/D2_1/independent_expected_metrics_provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


def expected_computations(frame, workers):
    cache_path = OUT / 'intermediate/D2_1/independent_expected_metrics.parquet'
    provenance_path = OUT / 'intermediate/D2_1/independent_expected_metrics_provenance.json'
    if cache_path.is_file() and provenance_path.is_file():
        provenance = json.loads(tracked(provenance_path).read_text())
        check(provenance['status'] == 'PASS' and provenance['rows'] == 1908, '独立预计算完整性')
        check(provenance['numpy'] == np.__version__ and provenance['scipy'] == scipy.__version__, '预计算与验证数值运行环境一致')
        check(digest(tracked(cache_path)) == provenance['expected_metrics_sha256'], '独立预计算病例值hash')
        check(digest(tracked(OUT / 'intermediate/D2_1/frozen_scoring_plan.json')) == provenance['scoring_plan_sha256'], '预计算前后冻结plan未改')
        check(digest(SOURCE / 'src/metrics.py') == provenance['metric_implementation_sha256'], '预计算前后原指标实现未改')
        plan = pd.DataFrame(json.loads((OUT / 'intermediate/D2_1/frozen_scoring_plan.json').read_text())).set_index(['run_id', 'image_identity_sha256']).sort_index()
        actual = frame.set_index(['run_id', 'image_identity_sha256']).sort_index()
        fields = ['model', 'protocol', 'split_seed', 'training_seed', 'reference_path', 'reference_mask_hash', 'reference_mask_cache_path', 'prediction_path', 'prediction_sha256']
        pd.testing.assert_frame_equal(plan[fields], actual[fields], check_exact=True)
        check(True, '独立预计算plan所有identity/reference/prediction hash逐项等于正式表')
        cache = pd.read_parquet(cache_path)
        check(len(cache) == 1908 and not cache.duplicated(['run_id', 'image_identity_sha256']).any(), '独立预计算1908唯一行')
        check(set(map(tuple, cache[['run_id', 'image_identity_sha256']].to_numpy())) == set(map(tuple, frame[['run_id', 'image_identity_sha256']].to_numpy())), '独立预计算正式逐图主键完整')
        for row in cache.to_dict('records'):
            yield row['run_id'], row['image_identity_sha256'], [row[m] for m in METRICS], row['empty_prediction_failure']
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(recompute_one, frame.to_dict('records'), chunksize=4)


def verify_scores(registry, maps, cache, workers):
    path = tracked(OUT / 'tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet')
    frame = pd.read_parquet(path)
    check(len(frame) == 1908, '固定参考病例表1908行')
    check(set(frame.run_id) == set(registry.run_id) and not frame.duplicated(['run_id', 'image_identity_sha256']).any(), '12run逐图主键唯一完整')
    check(frame.training_seed.eq(101).all() and set(frame.split_seed) == {23, 37}, '仅补充split training101')
    cache_lookup = cache.set_index('annotation_relative_path')
    unchanged_rows = 0
    for run in registry.to_dict('records'):
        part = frame[frame.run_id.eq(run['run_id'])].set_index('image_identity_sha256')
        mapped = maps[run['split_seed']]
        check(set(part.index) == set(mapped.index) and len(part) == 159, f"{run['run_id']}159唯一测试身份")
        for key in ['model', 'protocol', 'split_seed', 'training_seed']:
            check(part[key].eq(run[key]).all(), f"{run['run_id']}元数据{key}")
        source = pd.read_csv(tracked(SOURCE / 'experiments/C2' / run['protocol'].replace('-', '_') / run['run_id'] / 'metrics/image_metrics.csv')).set_index('image_identity_sha256')
        check(set(source.index) == set(part.index), f"{run['run_id']}源正式metrics身份")
        for identity, row in part.iterrows():
            fixed = mapped.loc[identity]
            check(row.reference_path == fixed.selected_reference_path and row.reference_mask_hash == fixed.selected_reference_mask_hash, f'{identity}所有run复用同一固定参考')
            cache_row = cache_lookup.loc[fixed.selected_reference_path]
            check(Path(row.reference_mask_cache_path) == DATA / 'frozen_mask_cache_d0_exact' / cache_row.mask_cache_relative_path, f'{identity}新表mask路径可追溯')
            check(row.reference_annotation_sha256 == cache_row.annotation_sha256, f'{identity}新表annotation hash')
            prediction_path = SOURCE / 'experiments/C2' / run['protocol'].replace('-', '_') / run['run_id'] / 'predictions' / f"{run['run_id']}__sha256-{identity}__prediction_restored.png"
            check(Path(row.prediction_path) == prediction_path and prediction_path.is_file(), f'{identity}使用原尺寸正式预测')
            original = source.loc[identity]
            original_path = relative_oral(original.annotation_path)
            original_cache = cache_lookup.loc[original_path]
            check(row.original_reference_path == original_path and row.original_reference_mask_hash == original_cache.mask_array_sha256, f'{identity}旧参考追溯')
            if row.reference_mask_hash == row.original_reference_mask_hash:
                numeric(row[METRICS].to_numpy(float), original[METRICS].to_numpy(float), f'{identity}参考未改时原正式全部指标保持', atol=1e-6)
                check(bool(row.empty_prediction_failure) == bool(original.empty_prediction_failure), f'{identity}原失败标记')
                unchanged_rows += 1
    maximum_errors = np.zeros(len(METRICS))
    indexed = frame.set_index(['run_id', 'image_identity_sha256'])
    for number, (run_id, identity, values, failure) in enumerate(expected_computations(frame, workers), start=1):
            row = indexed.loc[(run_id, identity)]
            got = np.array([np.nan if value is None else value for value in values], dtype=float)
            actual = row[METRICS].to_numpy(float)
            numeric(actual, got, f'{run_id}/{identity}直接原metric逐项重算')
            maximum_errors = np.maximum(maximum_errors, np.nan_to_num(np.abs(actual - got), nan=0.0))
            check(bool(row.empty_prediction_failure) == failure, f'{run_id}/{identity}失败标記独立重算')
            if number % 159 == 0:
                print(f'Independently recomputed {number}/1908 predictions', flush=True)
    numeric(frame.ASSD, frame.ASSD_pixels, 'ASSD别名与pixels一致')
    numeric(frame.HD95, frame.HD95_pixels, 'HD95别名与pixels一致')
    for metric in ['Precision', 'ASSD_pixels', 'HD95_pixels', 'ASSD_normalized', 'HD95_normalized']:
        check(frame[metric].isna().equals(frame.empty_prediction_failure), f'{metric}缺失恰好对应空预测失败')
    check(frame.Dice.notna().all() and frame.IoU.notna().all() and frame.Recall.notna().all(), '非边界指标分母完整')
    return frame, {'recomputed_rows': len(frame), 'original_reference_unchanged_mask_rows': unchanged_rows, 'max_abs_error_by_metric': dict(zip(METRICS, maximum_errors.tolist())), 'empty_prediction_count': int(frame.empty_prediction_failure.sum())}


def independent_mean(series):
    values = [float(value) for value in series if pd.notna(value)]
    return statistics.fmean(values) if values else np.nan


def verify_aggregates(frame):
    # 函数体内显式普通均值；不调用修复实现的聚合辅助函数。
    aggregate_path = OUT / 'tables/C2_FIXED_REFERENCE_RUN_METRICS.csv'
    actual = pd.read_csv(tracked(aggregate_path))
    check(len(actual) == 12 and not actual.run_id.duplicated().any(), '12run汇总完整')
    check(set(actual.run_id) == set(frame.run_id), 'run汇总身份一致')
    indexed = actual.set_index('run_id')
    expected = []
    for run_id, part in frame.groupby('run_id', sort=True):
        row = indexed.loc[run_id]
        record = {'run_id': run_id, 'model': part.model.iloc[0], 'protocol': part.protocol.iloc[0], 'split_seed': int(part.split_seed.iloc[0]), 'training_seed': 101}
        for metric in METRICS:
            record[metric] = independent_mean(part[metric])
            numeric(row[metric], record[metric], f'{run_id}/{metric}run宏平均')
            count_column = next((name for name in [metric + '_calculable_N', metric + '_defined_image_count', metric + '_n_defined'] if name in indexed), None)
            if count_column:
                check(int(row[count_column]) == int(part[metric].count()), f'{run_id}/{metric}可计算分母')
        for column in ['N', 'test_images', 'test_image_count']:
            if column in indexed:
                check(int(row[column]) == 159, f'{run_id}/{column}159')
        for column in ['empty_prediction_count', 'empty_prediction_failure_count']:
            if column in indexed:
                check(int(row[column]) == int(part.empty_prediction_failure.sum()), f'{run_id}空预测分母')
        expected.append(record)
    check(not any('training_seed_SD' in name or 'ci_' in name for name in actual.columns), '补充split不制造训练SD/CI')
    return pd.DataFrame(expected)


def verify_old_parity_and_sources(frame):
    audit = json.loads(tracked(OUT / 'source_manifest/D2_1_REPAIR_AUDIT.json').read_text())
    check(audit['status'] == 'PASS' and audit['phase'] == 'FIXED_REFERENCE_REPAIR_COMPLETE' and audit['old_reference_metric_check'] == 'PASS', '修复已完成且全原参考parity通过')
    check(audit['old_reference_rows_checked'] == 1908 and audit['old_reference_max_abs_error'] <= 1e-6, '原参考全部1908行误差门槛')
    parity = pd.read_csv(tracked(OUT / 'tables/C2_FIXED_REFERENCE_OLD_METRIC_RECOMPUTATION.csv'))
    check(len(parity) == 1908 and not parity.duplicated(['run_id', 'image_identity_sha256']).any(), '原参考parity逐行完整')
    check(set(map(tuple, parity[['run_id', 'image_identity_sha256']].to_numpy())) == set(map(tuple, frame[['run_id', 'image_identity_sha256']].to_numpy())), '原参考parity身份完整')
    check(parity.status.eq('PASS').all() and flags(parity.empty_prediction_flag_equal).all(), '原参考parity状态/失败标记全部通过')
    for metric in METRICS:
        errors = parity[metric + '_abs_error']
        check(errors.dropna().between(0, 1e-6).all(), f'{metric}全部原参考数值parity')
        numeric(errors.max(), audit['per_metric_max_original_abs_error'][metric], f'{metric}parity审计最大误差')
        expected_missing = frame.set_index(['run_id', 'image_identity_sha256'])[metric].isna().sort_index()
        actual_missing = parity.set_index(['run_id', 'image_identity_sha256'])[metric + '_abs_error'].isna().sort_index()
        check(actual_missing.equals(expected_missing), f'{metric}原参考parity缺失位置与原有空预测语义一致')
    for key in ['retraining_performed', 'new_inference_performed', 'checkpoint_modified', 'annotation_modified', 'seed11_results_modified', 'selection_uses_predictions', 'selection_uses_metrics', 'selection_uses_protocol', 'selection_uses_model']:
        check(audit[key] is False, f'修复范围限制{key}')
    source_manifest = pd.read_csv(tracked(OUT / 'source_manifest/D2_1_SOURCES_SHA256.csv'))
    for row in source_manifest.to_dict('records'):
        check(digest(row['path']) == row['sha256'], f"全部修复输入hash不变: {row['path']}", 'repair_source_hash')
    prediction_paths = set(frame.prediction_path)
    prediction_manifest = source_manifest[source_manifest.path.isin(prediction_paths)]
    check(len(prediction_manifest) == 1908 and not prediction_manifest.path.duplicated().any(), '全部1908预测存在评分前源hash清单')
    hashes = prediction_manifest.set_index('path').sha256
    check(frame.prediction_path.map(hashes).equals(frame.prediction_sha256), '1908预测逐行hash与评分前清单一致')
    return {'old_reference_rows': len(parity), 'old_reference_max_abs_error': audit['old_reference_max_abs_error'], 'repair_source_files': len(source_manifest), 'prediction_files': len(prediction_manifest)}


def verify_sensitivity(runs):
    main = pd.read_csv(tracked(OUT / 'tables/MASTER_RESULT_TABLE.csv'))
    baseline = pd.read_csv(HISTORY / 'tables/MASTER_RESULT_TABLE.csv')
    main = main[(main.contribution == 'C2') & main.model.isin(MODELS) & main.split_seed.eq(11) & main.training_seed.eq(101)]
    check(len(main) == 6, '主seed11六run不重评分')
    pd.testing.assert_frame_equal(main.reset_index(drop=True), baseline.loc[main.index].reset_index(drop=True), check_exact=True)
    combined = pd.concat([main, runs], ignore_index=True).set_index(['model', 'split_seed', 'protocol'])
    sensitivity = pd.read_csv(tracked(OUT / 'tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv'))
    check(len(sensitivity) == 48 and not sensitivity.duplicated(['model', 'contrast', 'metric']).any(), '48条方向检查唯一完整')
    check(set(map(tuple, sensitivity[['model', 'contrast', 'metric']].to_numpy())) == {(model, contrast, metric) for model in MODELS for contrast in CONTRASTS for metric in METRICS}, '全部2model×3contrast×8metric')
    check(sensitivity.comparison_status.eq('VALID_FIXED_REFERENCE').all(), '所有对比参考条件有效')
    sign_summary = []
    for row in sensitivity.to_dict('records'):
        a, b = CONTRASTS[row['contrast']]
        deltas = []
        for seed in [11, 23, 37]:
            delta = combined.loc[(row['model'], seed, b), row['metric']] - combined.loc[(row['model'], seed, a), row['metric']]
            numeric(row[f'seed{seed}_delta'], delta, f"{row['model']}/{row['contrast']}/{row['metric']}/{seed}B-A")
            deltas.append(delta)
        same_sign = len(set(np.sign(deltas))) == 1
        check(bool(row['same_sign_3_of_3']) == same_sign, f"{row['model']}/{row['contrast']}/{row['metric']}三split符号")
        if row['metric'] == 'Dice':
            sign_summary.append({key: row[key] for key in ['model', 'contrast', 'seed11_delta', 'seed23_delta', 'seed37_delta', 'same_sign_3_of_3']})
    check(not any('training_seed_SD' in name or 'ci_' in name for name in sensitivity.columns), 'split敏感性未制造训练随机性统计')
    return sign_summary


def verify_bundle():
    result_path = OUT / 'intermediate/D2_1_INDEPENDENT_VERIFICATION.json'
    result = json.loads(result_path.read_text())
    check(result['status'] == 'PASS' and result['independent_verification'] == 'PASS', '发布前独立核心复核必须PASS')
    for path, expected in result['input_hashes'].items():
        check(digest(path) == expected, f'发布后核心核验输入不变: {path}', 'bundle_input_hash')
    bundle = OUT / 'd3_inputs'
    manifest = pd.read_csv(bundle / 'D3_INPUT_MANIFEST.csv')
    expected_names = {'D3_C1_PLOT_DATA.csv', 'D3_C2_PLOT_DATA.csv', 'D3_C3_CASE_DISTRIBUTION.csv', 'D3_C3_HEATMAP_DATA.csv', 'D3_FOREST_EFFECT_DATA.csv', 'D3_EMPTY_PREDICTION_DATA.csv', 'D3_BOUNDARY_DATA.csv', 'C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv'}
    check(len(manifest) == 8 and set(manifest.filename) == expected_names, 'D3八个数据文件完整')
    for row in manifest.to_dict('records'):
        check(row['status'] == 'PASS', f"{row['filename']}发布状态")
        destination = OUT / row['relative_path']
        source = OUT / row['source_relative_path']
        check(destination == bundle / row['filename'], f"{row['filename']}发布路径")
        check(digest(destination) == row['sha256'] == digest(source) == row['source_sha256'], f"{row['filename']}发布内容与审计来源hash一致")
        check(len(pd.read_csv(destination)) == row['rows'], f"{row['filename']}发布行数")
    hashes = pd.read_csv(bundle / 'D3_SHA256_MANIFEST.csv')
    check(len(hashes) == 9 and set(hashes.filename) == expected_names | {'D3_INPUT_MANIFEST.csv'}, 'D3 hash清单覆盖数据和来源清单')
    for row in hashes.to_dict('records'):
        check(digest(bundle / row['filename']) == row['sha256'], f"{row['filename']}最终D3 SHA256")
    sums = [line.split('  ', 1) for line in (bundle / 'SHA256SUMS.txt').read_text().splitlines()]
    check(dict((name, value) for value, name in sums) == hashes.set_index('filename').sha256.to_dict(), 'D3 SHA256SUMS与CSV清单相同')
    images = pd.read_parquet(OUT / 'tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet')
    old_master = pd.read_csv(HISTORY / 'tables/MASTER_RESULT_TABLE.csv').set_index('run_id')
    master = pd.read_csv(OUT / 'tables/MASTER_RESULT_TABLE_FIXED_REFERENCE.csv').set_index('run_id')
    check(len(master) == 155 and set(master.index) == set(old_master.index), '当前完整视图155run且身份不变')
    repaired_ids = set(images.run_id)
    check(master.scoring_revision.eq('D2_1_FIXED_REFERENCE').sum() == 12, '当前完整视图仅12行修复标签')
    preserved = sorted(set(master.index) - repaired_ids)
    pd.testing.assert_frame_equal(master.loc[preserved, old_master.columns], old_master.loc[preserved], check_dtype=False, rtol=1e-12, atol=1e-12)
    check(True, '完整视图其余143run包括主seed11全部数值不变')
    allowed = set(METRICS) | {m + '_calculable_N' for m in METRICS} | {'ASSD', 'HD95', 'empty_prediction_count', 'dice_zero_count'}
    for run_id, part in images.groupby('run_id'):
        row = master.loc[run_id]
        numeric(row[METRICS].to_numpy(float), [independent_mean(part[m]) for m in METRICS], f'{run_id}当前视图8项macro')
        for metric in METRICS:
            check(row[metric + '_calculable_N'] == part[metric].count(), f'{run_id}当前视图可计算分母')
        check(row.empty_prediction_count == int(part.empty_prediction_failure.sum()) and row.dice_zero_count == int(part.Dice.eq(0).sum()), f'{run_id}当前视图失败/zero计数')
        other = [name for name in old_master.columns if name not in allowed]
        pd.testing.assert_series_equal(row[other], old_master.loc[run_id, other], check_dtype=False, rtol=1e-12, atol=1e-12)
    empty = pd.read_csv(OUT / 'tables/D2_1_EMPTY_PREDICTION_SUMMARY.csv')
    boundary = pd.read_csv(OUT / 'tables/D2_1_BOUNDARY_METRIC_COMPLETENESS.csv')
    for current, filename in [(empty, 'EMPTY_PREDICTION_SUMMARY.csv'), (boundary, 'BOUNDARY_METRIC_COMPLETENESS.csv')]:
        original = pd.read_csv(HISTORY / 'tables' / filename)
        keep = ~(original.contribution.eq('C2') & original.split_seed.isin([23, 37]))
        check(len(current) == len(original), f'{filename}当前行数不变')
        pd.testing.assert_frame_equal(current.loc[keep].reset_index(drop=True), original.loc[keep].reset_index(drop=True), check_dtype=False, rtol=1e-12, atol=1e-12)
    for (model, protocol, seed), part in images.groupby(['model', 'protocol', 'split_seed']):
        sel = empty[empty.contribution.eq('C2') & empty.model.eq(model) & empty.protocol_or_direction.eq(protocol) & empty.split_seed.eq(seed)]
        check(len(sel) == 1, '当前失败计数分组唯一')
        row = sel.iloc[0]
        nempty, nzero = int(part.empty_prediction_failure.sum()), int(part.Dice.eq(0).sum())
        for column, expected in {'empty_prediction_count': nempty, 'dice_zero_image_count': nzero, 'dice_zero_case_count': nzero, 'cases_any_empty_across_seeds': nempty, 'images_empty_all_seeds': nempty, 'test_image_observation_N': 159, 'unique_test_image_N': 159, 'case_run_N': 159, 'training_seed_count': 1, 'source_run_count': 1}.items():
            check(row[column] == expected, f'{model}/{protocol}/{seed}失败计数{column}')
        numeric(row.empty_prediction_rate, nempty / 159, '空预测率原159分母')
        for metric in ['Precision', 'ASSD_pixels', 'HD95_pixels', 'ASSD_normalized', 'HD95_normalized']:
            sel = boundary[boundary.contribution.eq('C2') & boundary.model.eq(model) & boundary.protocol_or_direction.eq(protocol) & boundary.split_seed.eq(seed) & boundary.metric.eq(metric)]
            check(len(sel) == 1, '当前边界完整性分组唯一')
            row = sel.iloc[0]
            for column, expected in {'test_N': 159, 'calculable_N': int(part[metric].count()), 'empty_prediction_N': nempty, 'other_NA_N': 0, 'calculable_case_run_N': int(part[metric].count()), 'training_seed_count': 1}.items():
                check(row[column] == expected, f'{model}/{protocol}/{seed}/{metric}边界分母{column}')
    result['d3_bundle_verification'] = {'status': 'PASS', 'data_files': 8, 'hash_manifest_files': 9, 'current_master_rows': 155, 'repaired_master_rows': 12, 'preserved_master_rows': 143, 'checks': dict(CHECKS), 'checked_at_utc': datetime.now(timezone.utc).isoformat()}
    result['verifier_sha256'] = digest(__file__)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    write_report(result)
    print(json.dumps(result['d3_bundle_verification'], ensure_ascii=False), flush=True)


def write_report(result):
    status = result['independent_verification']
    lines = ['# D2.1 固定参考修复独立复核', '', f'**独立复核：{status}。**', '',
             '复核脚本未导入修复脚本；直接读取 A3/D0 canonical lineage、冻结 mask 与已保存原尺寸正式预测，调用只读原始 src/metrics.py。无训练、微调、模型加载或推理。', '']
    if status != 'PASS':
        lines += [f"失败原因：{result.get('error', 'UNKNOWN')}。D2_GATE 必须保持 HOLD。", '']
    else:
        unchanged = result['unchanged']
        score = result['fixed_metric_parity']
        lines += [f"- seed23 与 seed37 各 159 test identities；各自全部 6 run 使用相同 annotation 路径与二值 mask，路径差异及 mask 差异均为 0。",
                  '- 逐 identity 从 A3/D0 全部可追溯版本独立排序，复用更早 canonical 相对 image path、再 annotation path 双键稳定字典序首条规则；本次全部候选中也与 annotation 单键首条等价。未读预测或得分决定 reference。',
                  f"- 全部 {score['recomputed_rows']} 条病例行直接通过冻结原指标实现重算 8 项指标与空预测标记；每项最大绝对误差见 JSON。另有 {score['original_reference_unchanged_mask_rows']} 行固定 mask 与原 mask 相同，全部指标与原正式 CSV 一致。",
                  '- 独立重算 12 run 的可计算值宏平均、全部 48 条 split 方向对比及三 split 同号结果；补充 split 仅 training seed101，无训练 SD 或训练随机性 CI。',
                  f"- 历史快照 {unchanged['history_files']} 个文件哈希完整；{unchanged['preserved_analysis_files']} 个原统计/病例/候选文件保持字节不变，包括 C1、C3、C2 主 split11、主效应和全部 85 份 5000 次 bootstrap 分布。",
                  f"- 原 D2 源清单 {unchanged['formal_source_files']} 个文件 SHA-256 不变，包含 {unchanged['checkpoint_files']} 个 checkpoint；原 metric code、split 与正式指标保持不变。",
                  f"- 统计环境：NumPy {np.__version__}、SciPy {scipy.__version__}；原 CUDA 为 NumPy 2.4.6、SciPy 1.18.1。使用现有 D2 NumPy，跨环境差异以完整原参考指标 parity 和本轮直接原实现重算约束。",
                  '', '原始 D2 曾发现 seed23/37 参考不一致并进入 HOLD；本报告只复核用户授权的 D2.1 固定参考修复，不删除原始不一致证据。D2 总 Gate 与 D3 发布另由最终审计确定。', '']
        lines += ['| 模型 | 对比 | seed11 Dice delta | seed23 Dice delta | seed37 Dice delta | 三split同号 |', '|---|---|---:|---:|---:|---|']
        for row in result['dice_split_sensitivity']:
            lines.append(f"| {row['model']} | {row['contrast']} | {row['seed11_delta']:+.8f} | {row['seed23_delta']:+.8f} | {row['seed37_delta']:+.8f} | {row['same_sign_3_of_3']} |")
        lines += ['', f"检查计数：{sum(result['checks'].values())}。机器可读证据：`intermediate/D2_1_INDEPENDENT_VERIFICATION.json`。", '']
        if 'd3_bundle_verification' in result:
            lines += ['## D3 正式输入发布后复核', '', 'D3 bundle：PASS。8 个数据文件与来源逐个 SHA-256 相同；来源清单、9 项 SHA-256 清单及 SHA256SUMS 一致。当前完整视图 155 run 中仅 12 行使用固定参考重评分，其余 143 行不变。失败与边界完整性表逐组由新病例表重算一致，C1/C3 与 seed11 保持原值。未进入 D3。', '']
    (OUT / 'reports/D2_1_INDEPENDENT_REVIEW.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--precompute', action='store_true')
    parser.add_argument('--verify-bundle', action='store_true')
    args = parser.parse_args()
    check(1 <= args.workers <= 2, '并行进程数量限制')
    if args.precompute:
        precompute_expected(args.workers)
        return
    if args.verify_bundle:
        try:
            verify_bundle()
        except Exception as error:
            path = OUT / 'intermediate/D2_1_INDEPENDENT_VERIFICATION.json'
            failed = json.loads(path.read_text())
            failed['status'] = 'HOLD'
            failed['d3_bundle_verification'] = {'status': 'HOLD', 'error': str(error), 'checked_at_utc': datetime.now(timezone.utc).isoformat()}
            path.write_text(json.dumps(failed, ensure_ascii=False, indent=2) + '\n')
            with (OUT / 'reports/D2_1_INDEPENDENT_REVIEW.md').open('a') as stream:
                stream.write(f'\nD3 发布后复核：HOLD。失败原因：{error}。最终 D2_GATE 不得置 PASS。\n')
            raise
        return
    result = {'status': 'HOLD', 'independent_verification': 'HOLD', 'training_performed': False, 'inference_performed': False}
    try:
        result['unchanged'] = verify_unchanged()
        registry = pd.read_csv(tracked(SOURCE / 'registry/runs.csv'))
        registry = registry[registry.contribution.eq('C2') & registry.split_seed.isin([23, 37]) & registry.training_seed.eq(101)].copy()
        check(len(registry) == 12 and set(registry.model) == set(MODELS) and registry.status.eq('COMPLETED').all(), '12个正式已完成run')
        maps, cache, result['fixed_reference_audit'] = verify_maps(registry)
        result['seed11_reference_audit'] = verify_seed11_reference(cache)
        frame, result['fixed_metric_parity'] = verify_scores(registry, maps, cache, args.workers)
        result['original_metric_parity_and_repair_inputs'] = verify_old_parity_and_sources(frame)
        runs = verify_aggregates(frame)
        result['dice_split_sensitivity'] = verify_sensitivity(runs)
        for path, expected in INPUT_HASHES.items():
            check(digest(path) == expected, f'独立复核前后输入不变: {path}', 'verification_input_hash')
        result.update({'status': 'PASS', 'independent_verification': 'PASS', 'checks': dict(CHECKS), 'input_hashes': INPUT_HASHES, 'verifier_sha256': digest(__file__), 'metric_implementation_sha256': digest(SOURCE / 'src/metrics.py'), 'runtime': {'numpy': np.__version__, 'scipy': scipy.__version__, 'source_numpy': '2.4.6', 'source_scipy': '1.18.1'}, 'completed_at_utc': datetime.now(timezone.utc).isoformat()})
    except Exception as error:
        result.update({'error': str(error), 'checks': dict(CHECKS), 'completed_at_utc': datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        (OUT / 'intermediate/D2_1_INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        write_report(result)
    print(json.dumps({key: result[key] for key in ['independent_verification', 'checks', 'fixed_metric_parity']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
