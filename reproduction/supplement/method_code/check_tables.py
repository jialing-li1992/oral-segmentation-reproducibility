#!/usr/bin/env python3
"""检查公开聚合表内恒等式，并可比对本地授权重算产生的正式输出。"""
from argparse import ArgumentParser
from csv import DictReader
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

KEY = ('experiment', 'split', 'model', 'checkpoint', 'cohort', 'contrast', 'metric')
SEEDS = ('101', '202', '303')
PROPORTIONS = {'dice', 'iou', 'empty_failure', 'precision', 'recall'}
METRICS = PROPORTIONS | {'assd', 'hd95', 'assd_normalized', 'hd95_normalized'}
ARMS = ('control', 'exposure')


def require(test, message):
    if not test:
        raise ValueError(message)


def eq(a, b, context):
    if a == b:
        return
    x, y = float(a), float(b)
    require(isfinite(x) and isfinite(y) and abs(x-y) <= 1e-10, f'{context}: {x} vs {y}')


def load(path, key):
    ans = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in DictReader(f):
            k = tuple(row[col] for col in key)
            require(k not in ans, f'Duplicate key in {path.name}: {k}')
            ans[k] = row
    require(ans, f'Empty table: {path.name}')
    return ans


def run(folder, formal):
    def table(n, key):
        files = list(folder.glob(f'Controlled_S{n}_*.csv'))
        require(len(files) == 1, f'Expected one Controlled_S{n} CSV')
        return load(files[0], key)

    effect = table(1, KEY)
    seeds = table(2, KEY+('seed',))
    unit = KEY[:5]+('seed',)
    arms = table(3, unit+('arm',))
    counts = table(4, unit)
    require((len(effect), len(seeds), len(arms), len(counts)) == (312, 936, 192, 96), 'Incomplete tables')
    primaries = set()
    for k, row in effect.items():
        ex, split, model, cp, cohort, contrast, metric = k
        require(split == 'primary' and cp in ('best', 'final') and metric in METRICS, k)
        small = [seeds[k+(s,)] for s in SEEDS]
        scale = 100 if metric in PROPORTIONS else 1
        for r in [row, *small]:
            eq(float(r['right'])-float(r['left']), r['estimate'], k)
            eq(scale*float(r['estimate']), r['difference'], k)
        eq(stdev(float(s['estimate']) for s in small), row['seed_effect_sd'], k)
        eq(float(row['seed_effect_sd'])*scale, row['seed_sd'], k)
        if row['n_paired_defined'] == row['n_images_seed_pairs']:
            eq(mean(float(s['estimate']) for s in small), row['estimate'], k)
        eq(sum(int(s['n_units_defined']) for s in small), row['n_paired_units_seed'], k)
        require(float(row['ci_low']) <= float(row['ci_high']), k)
        for field, out in [('ci_low', 'lower_95'), ('ci_high', 'upper_95')]:
            eq(float(row[field])*scale, row[out], k)
        expected = (cp == 'best' and metric == 'dice' and contrast == 'arm_effect' and
                    (ex, cohort) in {('C1', 'full'), ('C2_A', 'registered_exposure')})
        require(row['primary'] == str(expected), k)
        if expected:
            primaries.add((ex, model))
            eq(row['simultaneous_ci_level'], .9875, k)
            for field, out in [('simultaneous_ci_low', 'lower_98_75'), ('simultaneous_ci_high', 'upper_98_75')]:
                eq(float(row[field])*scale, row[out], k)
            require(float(row['lower_98_75']) <= float(row['lower_95']) <=
                    float(row['upper_95']) <= float(row['upper_98_75']), k)
        else:
            require(row['lower_98_75'] == row['upper_98_75'] == '', k)
        if contrast != 'arm_effect':
            continue
        if (ex == 'C1' and cohort == 'registered_exposure') or cohort == 'alternate_reference_canonical_subset':
            duplicate = 'full' if ex == 'C1' else 'registered_exposure'
            eq(row['estimate'], effect[k[:4]+(duplicate, contrast, metric)]['estimate'], k)
            continue
        for which, result in zip(('pooled', *SEEDS), (row, *small)):
            idx = k[:5]+(which,)
            den = counts[idx]
            eq(den['units_total'], row['n_units'], idx)
            if metric in {'dice', 'iou', 'recall', 'empty_failure'}:
                for side, arm in zip(('left','right'), ARMS):
                    eq(arms[idx+(arm,)][metric], result[side], idx)
                eq(den['paired_dice_iou_recall_empty_units'], result['n_units_defined'], idx)
                if which == 'pooled':
                    eq(den['paired_dice_iou_recall_empty_n'], row['n_paired_defined'], idx)
            else:
                eq(den['paired_distance_precision_units'], result['n_units_defined'], idx)
                if which == 'pooled':
                    eq(den['paired_distance_precision_n'], row['n_paired_defined'], idx)
                    eq(den['control_distance_precision_n'], row['n_left_defined'], idx)
                    eq(den['exposure_distance_precision_n'], row['n_right_defined'], idx)
            if ex == 'C2_A' and cohort == 'full' and metric in {'dice','iou','recall','empty_failure'}:
                lookup = effect if which == 'pooled' else seeds
                tail = () if which == 'pooled' else (which,)
                parts = [lookup[k[:4]+(group, contrast, metric)+tail] for group in ('registered_exposure','not_registered')]
                eq((16*float(parts[0]['estimate'])+144*float(parts[1]['estimate']))/160, result['estimate'], k)
        if cohort == 'alternate_reference' and metric in {'dice','iou'}:
            canonical = effect[k[:4]+('registered_exposure', contrast, metric)]
            dif = effect[k[:5]+('reference_by_arm_difference_in_differences', metric)]
            eq(canonical['estimate'], dif['left'], k)
            eq(row['estimate'], dif['right'], k)
            for arm, side in zip(ARMS, ('left','right')):
                change = effect[k[:5]+(arm+'_alternate_minus_canonical', metric)]
                eq(float(row[side])-float(canonical[side]), change['estimate'], k)
    require(len(primaries) == 4, 'Incorrect primary family')
    for k, den in counts.items():
        n = int(den['image_seed_pairs'])
        for arm in ARMS:
            absolute = arms[k+(arm,)]
            eq(absolute['image_seed_n'], n, k)
            eq(absolute['n_units'], den['units_total'], k)
            empty = int(absolute['empty_n'])
            eq(empty, den[arm+'_empty_n'], k)
            eq(empty/n, absolute['empty_failure'], k)
            eq(100*empty/n, den[arm+'_empty_pct'], k)
            eq(n-empty, den[arm+'_distance_precision_n'], k)
            eq(n-empty, absolute['distance_precision_image_seed_n'], k)
            eq(absolute['zero_dice_n'], den[arm+'_zero_dice_n'], k)
            eq(empty+int(den[arm+'_nonempty_zero_dice_n']), absolute['zero_dice_n'], k)
            if k[0] == 'C2_B' and arm == 'control':
                shared = arms[('C2_A',)+k[1:]+(arm,)]
                for field in METRICS:
                    eq(shared[field], absolute[field], k)
    print('Aggregate consistency passed for Controlled S1 to S4.')
    if not formal:
        return
    for fname, data, key in [('effects.csv', effect, KEY), ('seed_effects.csv', seeds, KEY+('seed',))]:
        required = {k for k, r in data.items() if r['analysis'] == 'prespecified'}
        total = len(required)
        for directory in formal:
            for k, row in load(directory/fname, key).items():
                require(k in required, f'Unexpected formal row: {k}')
                required.remove(k)
                for field, value in row.items():
                    eq(data[k][field], value, k)
        require(not required, f'{len(required)} formal rows missing')
        print(f'Matched {total} archived rows in {fname}.')


if __name__ == '__main__':
    p = ArgumentParser(description='Check aggregate tables and optional outputs of the frozen analysis.')
    p.add_argument('--tables', type=Path, required=True)
    p.add_argument('--formal-dir', type=Path, action='append')
    args = p.parse_args()
    run(args.tables, args.formal_dir)
