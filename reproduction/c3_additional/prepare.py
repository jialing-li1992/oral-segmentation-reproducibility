"""在有权限的历史归档上验证来源、目标与检查点。"""
import argparse,sys,torch,itertools,collections
from c3io import *
def prepare(D,data,protocol,out,private,expected=None,near=None,candidates=None):
    sys.path.insert(0,str(D.resolve()))
    from src.models import build_model
    torch.set_num_threads(2)
    reg=D/'registry'
    plan=protocol/'C3_ADDITIONAL_SPLIT_MATRIX.csv'
    files=js(protocol/'C3_PROTOCOL_FINGERPRINT.json')['sha256']
    cache=D/'data_validation/frozen_mask_cache_manifest.csv'
    for p in [plan,protocol/'C3_ADDITIONAL_SPLIT_PROTOCOL.md',reg/'runs.csv',reg/'C3_EVALUATION_RUNS.csv',reg/'frozen_split_hashes.csv',cache,D/'scripts/c3_evaluate.py',*[D/'src'/(k+'.py') for k in ('models','data','dataset','metrics')]]:
        check(sha(p)==files[p.name],p.name)
    runs=index(read(reg/'runs.csv'),'run_id');frozen=index(read(reg/'frozen_split_hashes.csv'),'artifact_path')
    formal=index(read(reg/'FORMAL_RUN_MATRIX.csv'),'run_id')
    old=read(reg/'C3_EVALUATION_RUNS.csv')
    rows=read(plan);models=[];masks=read(cache)
    sm=index([r for r in masks if r['dataset']==S],'record_id')
    om=index([r for r in masks if r['dataset']==O],'annotation_relative_path')
    canonical={r['sha256']:r for r in sorted(read(D/'manifests/C2_ORALTRID_POOL.csv'),key=lambda a:(a['canonical_relative_path'],a['annotation_relative_path']),reverse=True)}
    for cell in rows:
        if cell['target']!=cell['source']:continue
        rid=cell['source_run_id'];r=runs[rid];p=D/r['checkpoint_path'];d=p.parents[1];cfg=js(d/'config.yaml');summary=js(d/'run_summary.json')
        check(all(str(cfg[k])==r[k]==cell[k] for k in ['protocol','split_seed','model','training_seed']) and cfg['dataset']==r['dataset']==cell['source'] and cfg['run_id']==rid==summary['run_id'])
        check(r['status']==summary['status']=='COMPLETED' and not summary['test_access_during_training'] and summary['test_evaluation']['source_validation_only_selection'])
        check(sha(d/'config.yaml')==r['config_hash']==formal[rid]['config_hash'] and sha(D/cfg['data_manifest_path'])==r['data_manifest_hash'])
        check(sha(d/'split_manifest.csv')==r['split_hash']==sha(D/r['split_manifest_path'])==frozen[r['split_manifest_path']]['sha256'])
        check(r['mask_cache_manifest_sha256']==files[cache.name] and r['implementation_hash']==sha(reg/'code_hashes.csv'))
        train=read(d/'training_log.csv');val=read(d/'validation_log.csv')
        check([int(a['step']) for a in train]==list(range(1,6001)) and [int(a['step']) for a in val]==list(range(100,6001,100)),'Training/validation trajectory')
        best=max(val,key=lambda a:float(a['validation_Dice']))
        x=torch.load(p,map_location='cpu',weights_only=True)
        check(x['config_hash']==r['config_hash'] and int(x['training_seed'])==101 and x['update']==int(best['step'])==summary['checkpoint_reload']['best_validation_dice']['update'] and abs(x['source_validation_dice']-float(best['validation_Dice']))<1e-10)
        model=build_model(r['model'],101);model.load_state_dict(x['model_state_dict'],strict=True)
        check(all(torch.isfinite(v).all() for v in model.state_dict().values()),'Nonfinite weight')
        ck=sha(p)
        if r['split_seed']=='11':check(sum(a['source_run_id']==rid and a['source_checkpoint_sha256']==ck for a in old)==2)
        models.append(dict(source_run_id=rid,model=r['model'],source=r['dataset'],protocol=r['protocol'],split_seed=r['split_seed'],training_seed=101,best_update=x['update'],validation_dice=x['source_validation_dice'],checkpoint_path=r['checkpoint_path'],bytes=p.stat().st_size,checkpoint_sha256=ck,config_sha256=r['config_hash'],split_sha256=r['split_hash'],train_log_sha256=sha(d/'training_log.csv'),validation_log_sha256=sha(d/'validation_log.csv'),updates=len(train),strict_load='PASS',initialization=cfg['initialization']))
        del x,model
    check(len(models)==12)
    save(out/'C3_ADDITIONAL_CHECKPOINT_MATRIX.csv',[r for r in models if r['split_seed']!='11']);save(out/'C3_ALL_CHECKPOINTS.csv',models)
    overlap=[];refs=[];counts=[];cohorts=[];between=[];excluded=[];by={};targets=[];roles=('train','validation','test')
    candidate_sets={}
    if candidates:
        review=read(candidates)
        for t,filename,col in [(S,'smart_om_lesion_canonical','original_sha256'),(O,'oraltrid_canonical','sha256')]:
            raw=read(D/'manifests'/(filename+'.csv'))
            candidate_sets[t]=[tuple(raw[int(a['source_csv_row_'+k])-2][col] for k in ('a','b')) for a in review if a['dataset_scope']==t]
        check(len(candidate_sets[S])==1 and len(candidate_sets[O])==35 and len(review)==36,'Incomplete candidate scope')
    for s in [11,23,37]:
        allsrc={};allref={}
        for t in (S,O):
            run=runs[next(r['source_run_id'] for r in rows if r['source']==t and int(r['split_seed'])==s)]
            parent=read(D/run['split_manifest_path']);p=manifest(D,t,s)
            check(sha(p)==frozen[p.relative_to(D).as_posix()]['sha256'])
            cand=read(p);key='record_id' if t==S else 'image_identity_sha256'
            elig=index([a for a in parent if t==O or a['category']=='03. OPMD'],key)
            check(set(elig)==set(index(cand,key)) and all(a['split']==elig[a[key]]['split'] and a['split_seed']==str(s) and a['source_protocol']==run['protocol'] for a in cand))
            if t==S:check(all(a['subject_id_normalized']==elig[a[key]]['subject_id'] and a['subject_id_reliable']=='YES' and a['source_split_sha256']==run['split_hash'] and a['original_sha256']==elig[a[key]]['image_identity_sha256'] for a in cand))
            else:check(set(elig)==set(canonical))
            byrole={z:{r['image_identity_sha256'] for r in parent if r['split']==z} for z in roles};allsrc[t]=byrole
            def mask(r):return sm[r['record_id']] if t==S else om[canonical[r['image_identity_sha256']]['annotation_relative_path']]
            allref[t]={role:{mask(r)['mask_array_sha256'] for r in parent if r['split']==role} for role in roles}
            for l,h in itertools.combinations(roles,2):
                pats=len({r['subject_id'] for r in parent if r['split']==l}&{r['subject_id'] for r in parent if r['split']==h}) if t==S else 'unknown'
                ref=len({mask(r)['mask_array_sha256'] for r in parent if r['split']==l}&{mask(r)['mask_array_sha256'] for r in parent if r['split']==h})
                eq=len(byrole[l]&byrole[h]);check(not ref and not eq and pats in [0,'unknown'],'Role overlap')
                n=sum({a['sha256_a'],a['sha256_b']}&byrole[l]!=set() and {a['sha256_a'],a['sha256_b']}&byrole[h]!=set() for a in read(near)) if t==O and near else 'not assessed'
                if candidates:
                    observed=sum(bool(set(pair)&byrole[l] and set(pair)&byrole[h]) for pair in candidate_sets[t])
                    if isinstance(n,int):check(n==observed,'Candidate conflict')
                    n=observed
                overlap.append(dict(split_seed=s,scope=t,left=l,right=h,exact_images=eq,reference_arrays=ref,patients=pats,near_candidates=n))
            subset=[r for r in cand if r['split']=='test']
            mapping={};cats=collections.Counter();binding=[];changes=0
            exp=index(read(expected/f'EXPECTED_FIXED_REFERENCE_SEED{s}.csv'),'image_identity_sha256') if t==O and s!=11 and expected else None
            for a in subset:
                r=elig[a[key]];i=r['image_identity_sha256'];u=r['subject_id'] if t==S else i;m=mask(r)
                check(i not in mapping and m['image_identity_sha256']==i and u and m['dataset']==t)
                if t==S:
                    check(m['record_index']==a['record_index'] and a['lesion_annotation_path'].endswith(m['annotation_relative_path']))
                    changes+=sum(q['image_identity_sha256']==i and q['category']!='03. OPMD' for q in parent)
                else:
                    check(a['annotation_relative_path']==m['annotation_relative_path'] and r['annotation_path'].endswith(m['annotation_relative_path']))
                    if s==11:check(a['frozen_reference_annotation_path'].endswith(m['annotation_relative_path']))
                    if exp:check(exp[i]['selected_reference_mask_hash']==m['mask_array_sha256'] and exp[i]['selected_reference_relative_path']==m['annotation_relative_path'])
                check(sha(data/t/m['image_relative_path'])==i,'Image integrity')
                load_reference(data,m)
                mapping[i]=u;cats['OPMD' if t==S else r['class_folder']]+=1
                binding.append((i,m['annotation_relative_path'],m['mask_array_sha256']))
                targets.append(dict(split_seed=s,target=t,unit_key=u,**m))
            by[s,t]=mapping
            tags=dict(split_seed=s,target=t)
            counts.append(dict(**tags,images=len(mapping),units=len(set(mapping.values())),patients=len(set(mapping.values())) if t==S else 'unknown',**{k:cats[k] for k in ['OPMD','OBU','OLK','OLP']}))
            cohorts.append(dict(**tags,parent=run['protocol'],test_records=sum(a['split']=='test' for a in parent),eligible_unique=len(mapping),unit='patient' if t==S else 'unique_image_identity',selection='OPMD before deduplication' if t==S else 'canonical B-D'))
            excluded.append(dict(**tags,outside_C3_scope=cohorts[-1]['test_records']-len(mapping),post_hoc_exclusions=0,reason='Variation from normal' if t==S else 'None in frozen B-D test'))
            refs.append(dict(**tags,validated_masks=len(mapping),dual_label_OPMD=changes,manifest_sha256=sha(p),binding_sha256=digest(binding),mismatch=0))
        for l,h in itertools.product(roles,repeat=2):
            eq=len(allsrc[S][l]&allsrc[O][h]);check(eq==0)
            identical=len(allref[S][l]&allref[O][h]);check(not identical,'Shared reference array')
            overlap.append(dict(split_seed=s,scope='SMART-OM vs OralTriD',left=l,right=h,exact_images=eq,reference_arrays=identical,patients='unknown',near_candidates=0 if candidates else 'not assessed'))
    for t in [S,O]:
        for x,y in itertools.combinations([11,23,37],2):
            a,b=by[x,t],by[y,t]
            between.append(dict(target=t,left=x,right=y,shared_images=len(set(a)&set(b)),shared_patients=len(set(a.values())&set(b.values())) if t==S else 'unknown',union_images=len(set(a)|set(b))))
    for k,ds in [('TARGET_COUNTS',counts),('TARGET_COHORTS',cohorts),('REFERENCE_SELECTION_AUDIT',refs),('OVERLAP_AUDIT',overlap),('BETWEEN_SPLIT_OVERLAP',between),('ELIGIBILITY_AND_EXCLUSIONS',excluded)]:save(out/('C3_'+k+'.csv'),ds)
    save(private/'C3_TARGET_COHORTS.csv',targets)
    print('Verified',len(models),'source fits and',len(targets),'test positions')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['archive','data','protocol','audit','private','d2','near','candidates']:ap.add_argument('--'+k,type=Path,required=k not in ['d2','near','candidates'])
    a=ap.parse_args();os.umask(0o077);prepare(a.archive,a.data,a.protocol,a.audit,a.private,a.d2,a.near,a.candidates)
