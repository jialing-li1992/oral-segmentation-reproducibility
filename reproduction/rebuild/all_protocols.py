"""Reconstruct historical partitions, common references and optional controlled designs locally."""
from pathlib import Path
import argparse
import os
import json
import sys
import tempfile
from collections import Counter
from itertools import combinations
from verify_from_release import ROOT, check_smart, check_oral
import rebuild_oraltrid_history as oral
import rebuild_smart_om_history as smart

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/p) for p in ['major_revision/stage_r1/scripts', 'major_revision/stage_r2/scripts', 'D0_experiment_freeze']]
import cohort_audit as audit
from r2_manifest import build_manifest, digest
from r2_project_inputs import smart_catalog, oral_catalog
from src.data import read_reference_mask


def paths(rows):
    return [dict(image=r['image_path'], px=r['image_id']) for r in rows]


def get_near(first, second, images):
    pairs = audit.near_pairs(paths(first), paths(second), images, cross=first is not second)
    keys = set(tuple(sorted((images[a]['px'],images[b]['px']))) for a,b in pairs if images[a]['px'] != images[b]['px'])
    near = [dict(image_ids=list(key),status='PENDING',evidence='perceptual candidate only') for key in sorted(keys)]
    return near, dict(candidate_path_pairs=len(pairs), candidate_identity_pairs=len(near),
                      same_decoded_pixels=sum(v[2] for v in pairs.values()))


def design_fingerprint(value):
    arms = {a:{s:[(r['record_id'],r['image_id'],r['mask_sha256']) for r in arm[s]]
               for s in oral.ROLES} | {'weights':arm.get('sampling_weights')} for a,arm in value['arms'].items()}
    alt = [(item['test_record_id'], [r['record_id'] for r in item['records']]) for item in value['alternative_references']]
    return digest([arms,alt])


def controlled(path, authorizations, out, report):
    # 只重建已登记的历史设计，不在这里训练或运行测试集。
    a = smart_catalog(path, audit.chash, audit.diagnosis, Path, audit.site, read_reference_mask)[0]
    b, _, roles = oral_catalog(path, audit.chash, Path, read_reference_mask)
    images = {Path(r['image_path']):audit.inspect_image(Path(r['image_path'])) for r in a+b}
    near_a, stats_a = get_near(a,a,images)
    near_b, stats_b = get_near(b,b,images)
    report['near_candidates_eligible_pool'] = {'SMART':stats_a, 'OralTriD':stats_b, 'cross':get_near(a,b,images)[1]}
    frozen = json.loads((HERE/'expected_controlled.json').read_text())
    parent = None
    for ex in ['C1','C2_A','C2_B']:
        sm = ex=='C1'
        catalog,near = (a,near_a) if sm else (b,near_b)
        cfg = json.loads((ROOT/'major_revision/stage_r2/configs/experiment.json').read_text())
        exp = cfg['experiments'][ex]
        spec = dict(experiment=ex, dataset=exp['dataset'], data_mode='REAL', split_id=cfg['primary_split'],
                    matching_seed=cfg['allocation_seed'], n_train=exp['train'], n_validation=exp['validation'],
                    n_test=exp['test'], n_exposed=exp['test_exposed'], training_reference=exp['training_reference'],
                    catalog=catalog, near_pairs=near, near_catalog_status='COMPLETE_FOR_SCOPE')
        spec.update({'min_base_patients':35} if sm else roles)
        if ex=='C2_B':
            spec['n_weighted']=exp['upweighted']
        value = build_manifest(spec, authorizations[sm], parent if ex=='C2_B' else None)
        parent = value
        fp = design_fingerprint(value)
        if fp != frozen[ex]:
            raise ValueError(f'Controlled order, pairing, mask or weight differs from the archive: {ex}')
        (out/(ex+'.json')).write_text(json.dumps(value,ensure_ascii=False))
        report['controlled_'+ex] = dict(semantic_sha256=fp, registered_near_candidates=len(near))


def run(data,out,approvals):
    algo = oral.load_algorithm(ROOT/'C5A_pretraining_gate/scripts/build_c5a_gate.py')
    expected = json.loads((HERE/'expected_all_protocols.json').read_text())
    report = {}
    with tempfile.TemporaryDirectory(dir=out, prefix='.local-') as temp:
        d = Path(temp)
        folders = d/'manifests'
        splits = d/'frozen_splits'
        _, sm = check_smart(data,d/'smart',algo)
        _, om = check_oral(data,d/'oral',algo)
        for name,folder in [('smart_om_lesion_canonical','smart'),('smart_om_experiment_eligibility','smart'),('oraltrid_canonical','oral')]:
            algo.write_csv(folders/(name+'.csv'),algo.read_csv(d/folder/'tables'/(name+'.csv')))
        sp = smart.checked_pool(algo.read_csv(folders/'smart_om_experiment_eligibility.csv'),algo.read_csv(folders/'smart_om_lesion_canonical.csv'),algo)
        algo.write_csv(folders/'C1_SMART_PATIENT_POOL.csv',sp)
        oral_rows=algo.read_csv(folders/'oraltrid_canonical.csv')
        pool,_=oral.base_pool(oral_rows,algo.read_csv(d/'oral/tables/oraltrid_duplicate_annotation_comparison.csv'),algo)
        oral_root=data/'extracted/oraltrid/OralTriD.zip/OralTriD'
        def local(rows):
            return [{**r,**{k:str(oral_root/r[k]) for k in ('image_path','annotation_path')}} for r in rows]
        algo.write_csv(folders/'C2_ORALTRID_POOL.csv',local(pool))
        algo.write_csv(splits/'oraltrid_frozen_test_reference.csv',
                       [{**row,'selected_annotation_path':str(oral_root/row['selected_annotation_path'])} for row in om[2]])
        sm_by_id = {r['record_id']:r for r in sp}
        canonical = {h:g[0] for h,g in algo.group_hash(pool).items()}
        if set(canonical) & {r['original_sha256'] for r in sp}:
            raise ValueError('Cross-dataset exact image overlap')
        report['eligible_cross_dataset_exact_overlap'] = 0
        for seed in oral.SEEDS:
            ai = [{**r,'image_path':r['original_image_path'],'subject_id':r['subject_id_normalized'],
                   'category':r['top_level_category'],'split':s,'split_seed':seed,'image_identity_sha256':r['original_sha256']}
                  for r,s in algo.stratified(sp,seed,'top_level_category','record_id')]
            ap, c3 = sm['ap'][seed], sm['c3'][seed]
            br=algo.oral_assign(pool,seed)
            bg=algo.isolate(br)
            bd=om[1][seed]
            test=lambda rows: {r['image_identity_sha256'] for r in rows if r['split']=='test'}
            if not test(br)==test(bg)==test(bd):
                raise ValueError('B protocol test identity mismatch')
            keys=sorted(test(bd))
            refs=[(h,canonical[h]['annotation_relative_path']) for h in keys]
            refname=f'reference_seed{seed}.csv'
            if oral.semantic_digest(refs)!=expected[refname]:
                raise ValueError(f'Fixed reference mismatch: {seed}')
            algo.write_csv(out/refname,[dict(image_identity_sha256=h, image_path=str(oral_root/canonical[h]['image_path']),
                                           annotation_path=str(oral_root/ref)) for h,ref in refs])
            report[refname]=dict(records=len(refs),semantic_sha256=expected[refname])
            for tag,rows,key in [('smart_ai',ai,smart.ap_key),('smart_ap',ap,smart.ap_key),('C3_smart',c3,smart.c3_key),
                                ('oraltrid_br',br,oral.split_key),('oraltrid_bg',bg,oral.split_key),
                                ('oraltrid_bd',bd,oral.split_key),('C3_oraltrid',bd,oral.split_key)]:
                name=f'{tag}_seed{seed}.csv'
                if oral.semantic_digest(list(map(key,rows))) != expected[name]:
                    raise ValueError(f'Frozen partition mismatch: {name}')
                if key == oral.split_key:
                    prepared=local(rows)
                    if tag=='oraltrid_bd':
                        algo.write_csv(splits/name,prepared)
                    clean=[dict(dataset='OralTriD',record_id=r['canonical_relative_path'],record_index='',subject_id='',
                                image_path=r['image_path'],annotation_path=r['annotation_path'],split=r['split'],
                                image_identity_sha256=r['image_identity_sha256']) for r in prepared]
                else:
                    clean=[]
                    for row in rows:
                        r=sm_by_id[row['record_id']]
                        clean.append(dict(dataset='SMART-OM', record_id=r['record_id'],record_index=r['record_index'],
                                          subject_id=r['subject_id_normalized'], image_path=r['original_image_path'],
                                          annotation_path=r['lesion_annotation_path'],split=row['split'],
                                          image_identity_sha256=r['original_sha256']))
                detail = dict(records=len(clean), roles=dict(Counter(r['split'] for r in clean)), semantic_sha256=expected[name])
                for field in ['image_identity_sha256','subject_id']:
                    groups = [{r[field] for r in clean if r['split']==role and r[field]} for role in oral.ROLES]
                    detail[field+'_pair_overlaps'] = [len(x&y) for x,y in combinations(groups,2)] if any(groups) else 'unknown'
                report[name]=detail
                algo.write_csv(out/name,clean)
        if approvals:
            controlled(d,approvals,out,report)
    for filename in expected:
        report[filename]['file_sha256']=algo.sha(out/filename)
    report['status']='VERIFIED'
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('VERIFIED 21 historical partitions and 3 common-reference maps.' + (' Verified controlled designs.' if approvals else ''))


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--controlled',nargs=2,type=Path,metavar=('SMART_AUTHORIZATION','ORAL_AUTHORIZATION'))
    args=p.parse_args()
    data=args.data_root.resolve()
    out=args.output.resolve()
    for name in ('smart_om/SMART-OM.zip/SMART-OM','oraltrid/OralTriD.zip/OralTriD'):
        if not (data/'extracted'/name).is_dir():
            p.error(f'Missing input directory: extracted/{name}')
    if out.is_relative_to(data) or out.is_relative_to(ROOT) or out.exists():
        p.error('Specify a new output outside the source and release trees')
    out.mkdir(parents=True,mode=0o700)
    run(data,out,list(reversed(args.controlled)) if args.controlled else None)


if __name__=='__main__':
    main()
