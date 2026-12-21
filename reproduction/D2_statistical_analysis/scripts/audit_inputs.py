#!/usr/bin/env python3
"""D2 只读输入审计：不导入训练代码，不训练、不推理、不反序列化模型权重。"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ['Dice', 'IoU', 'Precision', 'Recall', 'ASSD_pixels', 'HD95_pixels', 'ASSD_normalized', 'HD95_normalized']
TOLERANCE = 1e-6


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def identity(row):
    return row.get('image_identity_sha256') or row.get('original_sha256') or row.get('sha256')


def rel_dataset(path, dataset):
    marker = '/' + dataset + '/'
    if marker not in str(path):
        raise ValueError(f'DATASET_PATH_ROOT_MISSING: {dataset}: {path}')
    return str(path).rsplit(marker, 1)[1]


class Audit:
    def __init__(self, source, output):
        self.source, self.output = source.resolve(), output.resolve()
        if self.output == self.source or self.source in self.output.parents:
            raise ValueError('OUTPUT_MUST_BE_OUTSIDE_SOURCE')
        for name in ['tables', 'reports', 'source_manifest']:
            (self.output / name).mkdir(parents=True, exist_ok=True)
        self.checks, self.recompute, self.files = [], [], {}
        self.frames, self.expected_rows, self.registry = {}, {}, {}
        self.fairness, self.reference_differences = [], []
        self.started = datetime.now(timezone.utc).isoformat()

    def record(self, scope, run_id, name, ok, detail='', core=True):
        self.checks.append(dict(scope=scope, run_id=run_id, check=name, status='PASS' if ok else 'HOLD', core_required=core, detail=str(detail)))
        return bool(ok)

    def digest(self, path):
        path = path.resolve()
        if path in self.files:
            return self.files[path]['sha256']
        if self.source not in path.parents:
            raise ValueError('SOURCE_OUTSIDE_AUTHORITY: ' + str(path))
        before = path.stat()
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError('SOURCE_MUTATED_DURING_HASH: ' + str(path))
        self.files[path] = dict(path=str(path.relative_to(self.source)), size_bytes=after.st_size,
                                sha256=h.hexdigest(), mtime_ns=after.st_mtime_ns)
        return h.hexdigest()

    def required(self, path, scope='GLOBAL', run_id=''):
        present = path.is_file()
        self.record(scope, run_id, 'REQUIRED_INPUT', present,
                    str(path.relative_to(self.source)) if present else 'MISSING_STATISTICAL_INPUT: ' + str(path))
        if present:
            self.digest(path)
        return present

    def verify_hash(self, path, expected, scope, run_id, name):
        if not path.is_file():
            self.record(scope, run_id, name, False, 'MISSING_STATISTICAL_INPUT: ' + str(path))
            return
        actual = self.digest(path)
        self.record(scope, run_id, name, bool(expected) and actual == expected,
                    f'{path.relative_to(self.source)}; expected={expected}; actual={actual}')

    def read_csv(self, path):
        self.digest(path)
        return csv_read(path)

    def read_json(self, path):
        self.digest(path)
        return json.loads(path.read_text(encoding='utf-8'))

    def frozen_registries(self):
        for relative in ['registry/code_hashes.csv', 'registry/frozen_split_hashes.csv', 'registry/data_manifest_hashes.csv']:
            for row in self.read_csv(self.source / relative):
                self.verify_hash(self.source / (row.get('artifact_path') or row['path']), row['sha256'],
                                 'FROZEN', '', relative)
        for row in self.read_csv(self.source / 'registry/models.csv'):
            self.verify_hash(self.source / 'src/models.py', row['implementation_source_sha256'], 'FROZEN', row['model'], 'MODEL_SOURCE_HASH')
        for relative in ['reports/FORMAL_TRAINING_COMPLETION_AUDIT.json', 'reports/FORMAL_TRAINING_COMPLETION_REPORT.md',
                         'reports/C3_EVALUATION_COMPLETION_REPORT.md', 'formal_run_freeze/FORMAL_95RUN_CUDA_BF16.json',
                         'data_validation/frozen_mask_cache_manifest.csv', 'data_validation/server_full_matrix_verification/split_integrity_report.json',
                         'scripts/sequential_formal_executor.py', 'scripts/d1a_run.py', 'scripts/c3_evaluate.py', 'scripts/cuda_data_paths.py']:
            self.required(self.source / relative)
        prior = self.read_json(self.source / 'reports/FORMAL_TRAINING_COMPLETION_AUDIT.json')
        self.record('GLOBAL', '', 'PRIOR_FORMAL_COMPLETION', all(prior.get(k) == v for k, v in
                    dict(planned=95, completed=95, failed=0, C1_completed=38, C2_completed=57).items()), prior)
        self.smart_pool = self.read_csv(self.source / 'manifests/C1_SMART_PATIENT_POOL.csv')
        self.smart_by_record = {x['record_id']: x for x in self.smart_pool}
        self.oral_pool = self.read_csv(self.source / 'manifests/C2_ORALTRID_POOL.csv')
        self.oral_by_path = {x['canonical_relative_path']: x for x in self.oral_pool}
        self.reference11 = {identity(x): x for x in self.read_csv(self.source / 'frozen_splits/oraltrid_frozen_test_reference.csv')}
        self.cache_rows = self.read_csv(self.source / 'data_validation/frozen_mask_cache_manifest.csv')
        self.cache_map = {(x['dataset'], x['image_relative_path'], x['annotation_relative_path'], x['record_id']): x for x in self.cache_rows}
        self.cache_oral = {(x['image_identity_sha256'], x['annotation_relative_path']): x for x in self.cache_rows if x['dataset'] == 'OralTriD'}
        self.smart_by_hash = defaultdict(set)
        for row in self.smart_pool:
            self.smart_by_hash[row['original_sha256']].add(row['subject_id_normalized'])
        self.record('GLOBAL', '', 'FROZEN_SUBJECT_MAPPING', all(len(v) == 1 and next(iter(v)) for v in self.smart_by_hash.values()) and
                    all(x['subject_id_reliable'] == 'YES' for x in self.smart_pool),
                    f'pool_records={len(self.smart_pool)}; unique_identities={len(self.smart_by_hash)}')

    def check_matrix(self, registry, matrix, id_field, count, fields, scope):
        rows = self.read_csv(self.source / registry)
        planned = self.read_csv(self.source / matrix)
        ids = [x[id_field] for x in rows]
        matrix_ids = [x[id_field] for x in planned]
        self.record(scope, '', 'REGISTRY_MATRIX_MEMBERSHIP', len(rows) == count and len(set(ids)) == count and len(set(matrix_ids)) == count and set(ids) == set(matrix_ids),
                    f'registry={len(rows)}; frozen_matrix={len(planned)}; expected={count}')
        self.record(scope, '', 'FINAL_COMPLETED_ONLY', all(x['status'] == 'COMPLETED' for x in rows), Counter(x['status'] for x in rows))
        plan_by_id = {x[id_field]: x for x in planned}
        for row in rows:
            rid = row[id_field]
            mismatches = [f for f in fields if str(row.get(f)) != str(plan_by_id.get(rid, {}).get(f))]
            self.record(scope, rid, 'FROZEN_MATRIX_IDENTITY', not mismatches, ','.join(mismatches))
        return rows

    def joined_test(self, row, split):
        joined = []
        for record in split:
            if record['split'] != 'test':
                continue
            base = self.smart_by_record[record['record_id']] if row['dataset'] == 'SMART-OM' else self.oral_by_path[record['canonical_relative_path']]
            joined.append({**base, **record})
        selected = {}
        for record in joined:
            selected.setdefault(identity(record), record)
        if row['dataset'] == 'OralTriD' and str(row['split_seed']) == '11':
            self.record('C2', row['run_id'], 'C2_SEED11_FROZEN_TEST_IDENTITIES', set(selected) == set(self.reference11), len(selected))
            for key, record in selected.items():
                ref = self.reference11[key]
                record.update(image_path=ref['selected_image_path'], annotation_path=ref['selected_annotation_path'], class_folder=ref['selected_class_folder'])
        return selected

    def check_metrics(self, directory, rid, scope, expected, dataset, summary):
        names = ['run_summary.json', 'metrics/aggregate_metrics.json', 'metrics/image_metrics.csv', 'metrics/image_metrics.parquet']
        if not all([self.required(directory / n, scope, rid) for n in names]):
            return
        aggregate = self.read_json(directory / 'metrics/aggregate_metrics.json')
        frame = pd.read_csv(directory / 'metrics/image_metrics.csv', float_precision='round_trip')
        parquet = pd.read_parquet(directory / 'metrics/image_metrics.parquet')
        self.frames[rid], self.expected_rows[rid] = frame, expected
        same = list(frame.columns) == list(parquet.columns) and frame.shape == parquet.shape
        detail = ''
        if same:
            for column in frame:
                if column in METRICS:
                    left, right = pd.to_numeric(frame[column]).to_numpy(), pd.to_numeric(parquet[column]).to_numpy()
                    equal = np.allclose(left, right, atol=1e-12, rtol=0, equal_nan=True)
                else:
                    equal = frame[column].fillna('').astype(str).equals(parquet[column].fillna('').astype(str))
                if not equal:
                    same, detail = False, column
                    break
        self.record(scope, rid, 'CSV_PARQUET_EQUIVALENT', same, detail)
        id_column = 'evaluation_id' if scope == 'C3' else 'run_id'
        self.record(scope, rid, 'METRIC_RUN_ID', (frame[id_column] == rid).all(), id_column)
        identities = frame['image_identity_sha256'].tolist()
        self.record(scope, rid, 'UNIQUE_EXPECTED_TEST_IDENTITIES', len(set(identities)) == len(frame) and set(identities) == set(expected),
                    f'actual={len(frame)}; expected={len(expected)}')
        self.record(scope, rid, 'SUMMARY_AGGREGATE_STATUS', summary['status'] == aggregate['status'] == 'COMPLETED' and aggregate['run_id'] == rid)
        actual_reference = {}
        mask_failures, path_failures = [], []
        for record in frame.to_dict('records'):
            key = record['image_identity_sha256']
            wanted = expected.get(key)
            if wanted is None:
                continue
            annotation = rel_dataset(record['annotation_path'], dataset)
            wanted_annotation = rel_dataset(wanted.get('annotation_path') or wanted.get('lesion_annotation_path'), dataset)
            actual_reference[key] = annotation
            if annotation != wanted_annotation:
                path_failures.append(key)
            if dataset == 'OralTriD':
                cache = self.cache_oral.get((key, annotation))
            else:
                image_path = wanted.get('image_path') or wanted.get('original_image_path')
                cache = self.cache_map.get((dataset, rel_dataset(image_path, dataset), annotation, wanted['record_id']))
            if cache is None or int(cache['foreground_pixels']) <= 0:
                mask_failures.append(key)
        self.record(scope, rid, 'REFERENCE_MAPPING_MATCHES_FROZEN_SELECTION', not path_failures, f'mismatch_n={len(path_failures)}')
        self.record(scope, rid, 'REFERENCE_MASK_HASH_TRACEABILITY', not mask_failures, f'untraceable_or_empty_reference_n={len(mask_failures)}')
        empty = frame['empty_prediction_failure'].astype(str).str.lower().eq('true')
        self.record(scope, rid, 'EMPTY_FLAG_BOOLEAN', frame['empty_prediction_failure'].astype(str).str.lower().isin(['true', 'false']).all())
        range_errors, na_errors = [], []
        for metric in METRICS:
            values = pd.to_numeric(frame[metric], errors='raise')
            valid = values.notna()
            if np.isinf(values[valid]).any() or (values[valid] < 0).any() or (metric in METRICS[:4] and (values[valid] > 1).any()):
                range_errors.append(metric)
            if metric in ['Dice', 'IoU', 'Recall'] and (~valid).any():
                na_errors.append(metric + ': unexpected NA')
            if metric in ['Precision'] + METRICS[4:] and not ((~valid) == empty).all():
                na_errors.append(metric + ': NA/empty mismatch')
            finite_values = [float(x) for x in values[valid]]
            stats = dict(n_defined=len(finite_values), mean=statistics.fmean(finite_values) if finite_values else None,
                         sd=statistics.stdev(finite_values) if len(finite_values) > 1 else (0.0 if finite_values else None))
            for stat, value in stats.items():
                reported = aggregate['metrics'][metric][stat]
                equal = value is None and reported is None
                error = None
                if value is not None and reported is not None:
                    error = abs(value - reported)
                    equal = error <= TOLERANCE
                self.recompute.append(dict(contribution=scope, run_id=rid, metric=metric, statistic=stat,
                                           reported=reported, recomputed=value, absolute_error=error, tolerance=TOLERANCE,
                                           status='PASS' if equal else 'AGGREGATE_RECOMPUTE_MISMATCH', aggregation_unit='unique_image_identity'))
        self.record(scope, rid, 'METRIC_RANGE', not range_errors, ','.join(range_errors))
        self.record(scope, rid, 'DEFINED_NA_POLICY', not na_errors, ','.join(na_errors))
        self.record(scope, rid, 'EMPTY_PREDICTION_DICE_ZERO', (frame.loc[empty, ['Dice', 'IoU', 'Recall']] == 0).all().all())
        for stat, value in [('n_unique_image_identity', len(frame)), ('empty_prediction_failure_count', int(empty.sum()))]:
            reported = aggregate[stat]
            self.recompute.append(dict(contribution=scope, run_id=rid, metric='ALL', statistic=stat, reported=reported, recomputed=value,
                                       absolute_error=abs(value - reported), tolerance=TOLERANCE,
                                       status='PASS' if value == reported else 'AGGREGATE_RECOMPUTE_MISMATCH', aggregation_unit='unique_image_identity'))
        self.record(scope, rid, 'AGGREGATE_RECOMPUTATION', all(x['status'] == 'PASS' for x in self.recompute if x['run_id'] == rid),
                    'image-macro mean/sample SD(ddof=1)/defined N/empty count; D2 patient-macro uses a different estimand')
        return actual_reference

    def training(self):
        fields = ['contribution', 'dataset', 'protocol', 'model', 'split_seed', 'training_seed', 'config_hash', 'split_hash', 'data_manifest_hash', 'implementation_hash']
        rows = self.check_matrix('registry/runs.csv', 'registry/FORMAL_RUN_MATRIX.csv', 'run_id', 95, fields, 'TRAINING')
        self.registry = {row['run_id']: row for row in rows}
        self.record('TRAINING', '', 'CONTRIBUTION_COUNTS', Counter(x['contribution'] for x in rows) == Counter(C1=38, C2=57), Counter(x['contribution'] for x in rows))
        for row in rows:
            rid, scope = row['run_id'], row['contribution']
            directory = self.source / 'experiments' / scope / row['protocol'].replace('-', '_') / rid
            if row['status'] != 'COMPLETED':
                continue
            required = ['config.yaml', 'split_manifest.csv', 'run_summary.json', 'environment.json', 'checkpoint/best_validation_dice.pt']
            if not all([self.required(directory / relative, scope, rid) for relative in required]):
                continue
            config = self.read_json(directory / 'config.yaml')
            summary = self.read_json(directory / 'run_summary.json')
            environment = self.read_json(directory / 'environment.json')
            for path, expected, name in [
                (directory / 'config.yaml', row['config_hash'], 'CONFIG_HASH'),
                (directory / 'split_manifest.csv', row['split_hash'], 'RUN_SPLIT_HASH'),
                (self.source / row['split_manifest_path'], row['split_hash'], 'FROZEN_SPLIT_HASH'),
                (self.source / config['data_manifest_path'], row['data_manifest_hash'], 'DATA_MANIFEST_HASH'),
                (self.source / 'registry/code_hashes.csv', row['implementation_hash'], 'IMPLEMENTATION_HASH'),
                (self.source / 'environment/cuda_server_environment.json', row['environment_hash'], 'ENVIRONMENT_HASH'),
                (self.source / 'data_validation/frozen_mask_cache_manifest.csv', row['mask_cache_manifest_sha256'], 'MASK_CACHE_MANIFEST_HASH')]:
                self.verify_hash(path, expected, scope, rid, name)
            config_ids = ['run_id', 'contribution', 'dataset', 'model', 'protocol', 'split_seed', 'training_seed']
            self.record(scope, rid, 'CONFIG_REGISTRY_IDENTITY', all(str(config.get(k)) == str(row.get(k)) for k in config_ids))
            normalized = {k: v for k, v in config.items() if k not in ['run_id', 'training_seed', 'output_dir']}
            scientific = hashlib.sha256(json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            self.record(scope, rid, 'SCIENTIFIC_CONFIG_HASH', scientific == row['scientific_config_hash'], scientific)
            self.record(scope, rid, 'ENVIRONMENT_SCIENTIFIC_PROVENANCE', (environment.get('scientific_config_hash') or environment.get('normalized_config_hash')) == scientific and
                        (environment.get('source_hash') or environment.get('git_commit')) == row['source_hash'],
                        '兼容早期正式 environment 的 normalized_config_hash/git_commit 与后续 scientific_config_hash/source_hash 字段')
            self.record(scope, rid, 'FROZEN_THRESHOLD', config['training']['prediction_threshold']['probability_gte'] == 0.5 and summary['test_evaluation']['threshold'] == 0.5)
            self.record(scope, rid, 'FINAL_CHECKPOINT_SELECTION', row['checkpoint_path'] == str((directory / 'checkpoint/best_validation_dice.pt').relative_to(self.source)) and
                        summary['test_evaluation']['source_validation_only_selection'] is True)
            split = self.read_csv(self.source / row['split_manifest_path'])
            expected = self.joined_test(row, split)
            if scope == 'C1':
                self.record(scope, rid, 'TEST_PATIENT_MAPPING', all(x['subject_id'] == x['subject_id_normalized'] and self.smart_by_hash[identity(x)] == {x['subject_id']} for x in expected.values()))
                if row['protocol'] == 'A-P':
                    memberships = defaultdict(set)
                    for record in split:
                        memberships[record['subject_id']].add(record['split'])
                    self.record(scope, rid, 'PATIENT_SPLIT_ISOLATION', all(len(v) == 1 for v in memberships.values()))
            self.check_metrics(directory, rid, scope, expected, row['dataset'], summary)
        self.training_rows = rows

    def reference_fairness(self):
        for seed in ['11', '23', '37']:
            representatives = {}
            for protocol in ['B-R', 'B-G', 'B-D']:
                runs = [x for x in self.training_rows if x['contribution'] == 'C2' and x['protocol'] == protocol and x['split_seed'] == seed]
                maps = []
                for run in runs:
                    frame = self.frames.get(run['run_id'])
                    if frame is not None:
                        maps.append({x['image_identity_sha256']: rel_dataset(x['annotation_path'], 'OralTriD') for x in frame.to_dict('records')})
                same = bool(maps) and all(x == maps[0] for x in maps)
                self.record('C2', f'{protocol}_split{seed}', 'WITHIN_PROTOCOL_MODEL_SEED_REFERENCE', same)
                if maps:
                    representatives[protocol] = maps[0]
            for a, b in [('B-R', 'B-G'), ('B-G', 'B-D'), ('B-R', 'B-D')]:
                left, right = representatives.get(a, {}), representatives.get(b, {})
                ids_equal = bool(left) and set(left) == set(right)
                path_diff, mask_diff = 0, 0
                for key in sorted(set(left) & set(right)):
                    lcache = self.cache_oral[(key, left[key])]
                    rcache = self.cache_oral[(key, right[key])]
                    different_path = left[key] != right[key]
                    different_mask = lcache['mask_array_sha256'] != rcache['mask_array_sha256']
                    path_diff += different_path
                    mask_diff += different_mask
                    if different_path or different_mask:
                        self.reference_differences.append(dict(split_seed=seed, protocol_A=a, protocol_B=b, image_identity_sha256=key,
                            reference_annotation_A=left[key], reference_annotation_B=right[key],
                            annotation_sha256_A=lcache['annotation_sha256'], annotation_sha256_B=rcache['annotation_sha256'],
                            mask_array_sha256_A=lcache['mask_array_sha256'], mask_array_sha256_B=rcache['mask_array_sha256'],
                            reference_annotation_path_differs=different_path, reference_mask_differs=different_mask))
                ok = ids_equal and path_diff == 0 and mask_diff == 0
                self.fairness.append(dict(split_seed=seed, protocol_A=a, protocol_B=b, test_identities_A=len(left), test_identities_B=len(right),
                    test_identity_sets_equal=ids_equal, differing_reference_paths=path_diff, differing_reference_masks=mask_diff,
                    status='PASS' if ok else 'NOT_COMPARABLE_FIXED_REFERENCE', primary_split=seed == '11'))
                self.record('C2', f'{b}_minus_{a}_split{seed}', 'C2_FAIR_TEST_REFERENCE' if seed == '11' else 'C2_SPLIT_REFERENCE_FAIRNESS',
                            ok, f'identities_equal={ids_equal}; path_differences={path_diff}; actual_mask_sha256_differences={mask_diff}', core=seed == '11')

    def c3(self):
        fields = ['source_dataset', 'target_dataset', 'source_run_id', 'source_checkpoint', 'model', 'source_split_seed', 'training_seed', 'target_manifest', 'checkpoint_reused', 'additional_training']
        rows = self.check_matrix('registry/C3_EVALUATION_RUNS.csv', 'registry/C3_EVALUATION_MATRIX.csv', 'evaluation_id', 60, fields, 'C3')
        directions = Counter((x['source_dataset'], x['target_dataset']) for x in rows)
        self.record('C3', '', 'DIRECTION_MATRIX_COUNTS', len(directions) == 4 and set(directions.values()) == {15}, directions)
        target_maps = defaultdict(list)
        for row in rows:
            rid = row['evaluation_id']
            directory = self.source / 'evaluations/C3' / rid
            if row['status'] != 'COMPLETED' or not self.required(directory / 'run_summary.json', 'C3', rid):
                continue
            summary = self.read_json(directory / 'run_summary.json')
            source = self.registry.get(row['source_run_id'], {})
            keys = ['source_run_id', 'source_checkpoint', 'source_checkpoint_sha256', 'target_manifest', 'target_split_sha256', 'target_dataset', 'source_hash']
            self.record('C3', rid, 'SUMMARY_REGISTRY_IDENTITY', all(str(summary.get(k)) == str(row.get(k)) for k in keys))
            self.record('C3', rid, 'SOURCE_RUN_MAPPING', source.get('status') == 'COMPLETED' and all(row.get(k) == source.get(k) for k in ['model', 'training_seed']) and
                        source.get('split_seed') == row['source_split_seed'] == '11' and source.get('dataset') == row['source_dataset'] and
                        source.get('protocol') == ('A-P' if row['source_dataset'] == 'SMART-OM' else 'B-D') and source.get('checkpoint_path') == row['source_checkpoint'])
            self.verify_hash(self.source / row['source_checkpoint'], row['source_checkpoint_sha256'], 'C3', rid, 'ACTUAL_SOURCE_CHECKPOINT_HASH')
            self.verify_hash(self.source / row['target_manifest'], row['target_split_sha256'], 'C3', rid, 'ACTUAL_TARGET_SPLIT_HASH')
            self.record('C3', rid, 'FROZEN_EVALUATION_ONLY', row['checkpoint_reused'] == 'TRUE' and row['additional_training'] == 'FALSE' and
                        summary.get('additional_training') is False and summary.get('target_threshold_tuning') is False and
                        summary.get('target_checkpoint_selection') is False and summary.get('evaluation_only') is True and summary.get('threshold') == 0.5)
            split = self.read_csv(self.source / row['target_manifest'])
            expected = {}
            for record in split:
                if record['split'] == 'test':
                    expected.setdefault(identity(record), record)
            if row['target_dataset'] == 'SMART-OM':
                self.record('C3', rid, 'SMART_OPMD_SCOPE', {x['top_level_category'] for x in split} == {'03. OPMD'},
                            '实际冻结内容仅 OPMD；历史 C3_SCOPE 字符串不作为当前类别事实')
                self.record('C3', rid, 'SMART_PATIENT_MAPPING', all(self.smart_by_hash[identity(x)] == {x['subject_id_normalized']} and x['subject_id_reliable'] == 'YES' for x in expected.values()))
                memberships = defaultdict(set)
                for record in split:
                    memberships[record['subject_id_normalized']].add(record['split'])
                self.record('C3', rid, 'SMART_PATIENT_SPLIT_ISOLATION', all(len(v) == 1 for v in memberships.values()))
            refs = self.check_metrics(directory, rid, 'C3', expected, row['target_dataset'], summary)
            if refs:
                target_maps[row['target_dataset']].append(refs)
        for target, maps in target_maps.items():
            self.record('C3', target, 'SAME_TARGET_IDENTITIES_REFERENCE', len(maps) == 30 and all(x == maps[0] for x in maps), f'evaluations={len(maps)}; identities={len(maps[0])}')
        self.c3_rows = rows

    def save(self):
        issues = [x for x in self.checks if x['status'] != 'PASS']
        core_issues = [x for x in issues if x['core_required']]
        audit = dict(gate='HOLD' if issues else 'PASS', overall_gate='HOLD' if issues else 'PASS',
                     core_input_gate='HOLD' if core_issues else 'PASS', core_analysis_eligible=not core_issues,
                     formal_training_planned=95, formal_training_completed=sum(x['status'] == 'COMPLETED' for x in self.training_rows),
                     C1_completed=sum(x['status'] == 'COMPLETED' and x['contribution'] == 'C1' for x in self.training_rows),
                     C2_completed=sum(x['status'] == 'COMPLETED' and x['contribution'] == 'C2' for x in self.training_rows),
                     final_failed_runs=sum(x['status'] == 'FAILED' for x in self.training_rows),
                     c3_planned=60, c3_completed=sum(x['status'] == 'COMPLETED' for x in self.c3_rows),
                     aggregate_recomputation='PASS' if all(x['status'] == 'PASS' for x in self.recompute) else 'HOLD',
                     aggregate_checks=len(self.recompute), aggregate_max_absolute_error=max(x['absolute_error'] or 0 for x in self.recompute),
                     C2_FAIR_TEST_REFERENCE_MAIN='PASS' if all(x['status'] == 'PASS' for x in self.fairness if x['primary_split']) else 'FAIL',
                     C2_SPLIT_REFERENCE_FAIRNESS='HOLD' if any(x['status'] != 'PASS' for x in self.fairness) else 'PASS',
                     source_root=str(self.source), source_files_hashed=len(self.files), started_at_utc=self.started,
                     completed_at_utc=datetime.now(timezone.utc).isoformat(), check_count=len(self.checks), issue_count=len(issues),
                     issues=issues, core_issues=core_issues, tolerance=TOLERANCE,
                     exclusion_policy='仅 registry COMPLETED 的最终目录；attempt_*、failed_attempts、smoke_test、preliminary、QC 和 validation outputs 不纳入统计')
        csv_write(self.output / 'tables/d2_input_integrity.csv', self.checks)
        csv_write(self.output / 'tables/AGGREGATE_RECOMPUTATION.csv', self.recompute)
        csv_write(self.output / 'source_manifest/C2_REFERENCE_FAIRNESS.csv', self.fairness)
        csv_write(self.output / 'source_manifest/C2_REFERENCE_DIFFERENCES.csv', self.reference_differences,
                  list(self.reference_differences[0]) if self.reference_differences else ['split_seed', 'protocol_A', 'protocol_B', 'image_identity_sha256'])
        csv_write(self.output / 'source_manifest/SOURCE_FILES_SHA256.csv', sorted(self.files.values(), key=lambda x: x['path']))
        json_write(self.output / 'source_manifest/input_audit.json', audit)
        lines = ['# D2 输入完整性审计', '', f'主统计输入门禁：**{audit["core_input_gate"]}**。全阶段输入门禁：**{audit["overall_gate"]}**。', '',
                 '## 正式输入范围', '', f'- 唯一权威源：`{self.source}`。源目录保持只读。',
                 f'- 正式训练：{audit["formal_training_completed"]}/95；C1 {audit["C1_completed"]}/38；C2 {audit["C2_completed"]}/57；最终 failed {audit["final_failed_runs"]}。',
                 f'- C3：{audit["c3_completed"]}/60；四方向各 15 个正式 evaluation。',
                 '- 只从 registry 最终 COMPLETED 目录读取结果，未纳入 attempt、失败归档、smoke、preliminary 或 QC 结果。', '',
                 '## 哈希和逐图重算', '',
                 f'- 已为 {len(self.files)} 个正式源文件保存 SHA-256；包含正式统计输入、冻结映射、配置、实现及所用 checkpoint。',
                 '- registry 与冻结矩阵逐 run 比较模型、协议、seed、配置/划分/manifest/implementation hash。',
                 '- scientific config hash 按冻结脚本规则去除 run_id、training_seed、output_dir 后重新计算；未修改科学配置。',
                 '- C3 checkpoint 与 target split 直接读取文件重算 SHA-256；不加载模型、不重新推理。',
                 f'- 155 组 CSV/Parquet 逐字段一致性及指标范围检查；原 aggregate 的 mean、样本 SD、defined N、空预测数共 {len(self.recompute)} 项重算。',
                 f'- 重算状态：{audit["aggregate_recomputation"]}；最大绝对差 {audit["aggregate_max_absolute_error"]:.3g}；容差 1e-6。',
                 '- 原 aggregate 为图像身份宏平均；D2 C1/SMART target 的患者宏平均是另一个预先指定估计对象，不将口径变化误报为重算错误。',
                 '- Dice/IoU/Recall 不允许 NA；本批真实非空参考下 Precision/边界指标 NA 与空预测对应，空预测保留。', '',
                 '## 冻结映射与公平参考', '',
                 '- C1 依冻结 subject_id 映射核对患者归属；A-P 验证患者跨 split 隔离。',
                 '- C2 主 split 11 的 160 个 test identities 在三协议、五模型、三训练 seed 下使用相同 reference annotation 与 mask。',
                 '- C3 同 target 的两来源使用相同 test identity/reference；SMART 实际冻结内容仅 OPMD。历史 C3_SCOPE 字符串中的宽泛标签未用于扩大统计范围。',
                 '- OralTriD 患者身份不可用；duplicate identity 只能用作可核实图像簇，不能据此声称患者独立。', '',
                 '## 未解决的额外 split 参考差异', '',
                 '| split seed | contrast | 相同 test identity | 不同参考路径数 | 不同 mask SHA-256 数 | 状态 |',
                 '|---|---|---|---:|---:|---|']
        for row in self.fairness:
            lines.append(f'| {row["split_seed"]} | {row["protocol_B"]} − {row["protocol_A"]} | {row["test_identity_sets_equal"]} | {row["differing_reference_paths"]} | {row["differing_reference_masks"]} | {row["status"]} |')
        lines += ['', 'split 23/37 的差异由冻结 mask_cache manifest 中 mask_array_sha256 核实，确实是不同像素参考，并非仅文件名不同。',
                  '这些额外 split 不满足固定 reference 的协议比较条件，必须标记 NOT_COMPARABLE_FIXED_REFERENCE。不得把结果重写成公平配对效应，亦不得调整原指标或源划分。',
                  '主 split 11 与 C1/C3 合格输入仍可分析；上述计划敏感性未完整实现使最终 D2 gate 保持 HOLD。', '',
                  '## 可复核产物', '', '- `tables/d2_input_integrity.csv`：所有逐项检查。',
                  '- `tables/AGGREGATE_RECOMPUTATION.csv`：逐 run、逐 metric、逐 statistic 的原值与重算值。',
                  '- `source_manifest/C2_REFERENCE_DIFFERENCES.csv`：逐 identity 的参考路径、annotation hash、mask hash 差异。',
                  '- `source_manifest/SOURCE_FILES_SHA256.csv`：全部正式输入指纹。',
                  '- `source_manifest/input_audit.json`：机器可读门禁，区分 core_input_gate 与 overall_gate。', '']
        if core_issues:
            lines += ['## 核心阻塞', ''] + [f'- {x["scope"]} / {x["run_id"]} / {x["check"]}：{x["detail"]}' for x in core_issues]
        (self.output / 'reports/D2_INPUT_INTEGRITY_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
        print(json.dumps({k: audit[k] for k in ['gate', 'core_input_gate', 'overall_gate', 'formal_training_completed', 'c3_completed', 'aggregate_recomputation', 'issue_count', 'source_files_hashed']}, ensure_ascii=False))
        if core_issues:
            print(json.dumps(core_issues, ensure_ascii=False, indent=2))
        return audit

    def execute(self):
        self.frozen_registries()
        self.training()
        self.reference_fairness()
        self.c3()
        return self.save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2] / 'D1A_CUDA/checkout/D0_experiment_freeze')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--verify-source-manifest', action='store_true')
    args = parser.parse_args()
    if args.verify_source_manifest:
        differences = []
        manifest = csv_read(args.output / 'source_manifest/SOURCE_FILES_SHA256.csv')
        for row in manifest:
            path = args.source / row['path']
            if not path.is_file():
                differences.append(dict(path=row['path'], error='MISSING'))
                continue
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
            if h.hexdigest() != row['sha256']:
                differences.append(dict(path=row['path'], expected=row['sha256'], actual=h.hexdigest()))
        result = dict(status='PASS' if not differences else 'HOLD', source_files_verified=len(manifest), differences=differences,
                      verified_at_utc=datetime.now(timezone.utc).isoformat())
        json_write(args.output / 'source_manifest/source_immutability_verification.json', result)
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if not differences else 2)
    audit = Audit(args.source, args.output).execute()
    raise SystemExit(0 if audit['core_input_gate'] == 'PASS' else 2)


if __name__ == '__main__':
    main()
