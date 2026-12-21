"""Post hoc paired source and replacement analyses. Run after all 60 new evaluations."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import csv, hashlib, itertools, json, math, os, re, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

HOME = Path(__file__).resolve().parent.parent
OLD = Path(os.getenv('V24', HOME.parents[1] / 'major_revision_v2_4')).resolve()
PRIVATE = HOME / 'private'
ROBUST = HOME.parent / '02_robustness/private'
DATA = Path(os.getenv('D0_DATA', OLD.parent / 'D1A_CUDA/data'))
LEGACY = Path(os.getenv('D0_ARCHIVE', OLD.parent / 'D1A_CUDA/checkout/D0_experiment_freeze'))
NEW = PRIVATE / 'evaluation/private/PRETRAINING_CASE_LEVEL_SCORES.csv'
CONTROL = OLD / '05_inference/private/PRETRAINING_CASE_LEVEL_SCORES.csv'
OUT = HOME / 'results'
S, O = TARGETS = ('SMART-OM', 'OralTriD')
SEEDS = ('101', '202', '303')
CPS = ('best', 'final')
ARMS = {'AP_LABEL': S, 'AP_MIX': S, 'BD_LABEL': O, 'BD_MIX': O, 'BD_REPLACE': O}
CTRL = 'BD_ORIGINAL'
COUNTS = {'AP_LABEL': 60, 'AP_MIX': 60, 'BD_LABEL': 154, 'BD_MIX': 154, 'BD_REPLACE': 447}
N = {(S, 'FULL'): (26, 16), (S, 'LABEL'): (21, 15), (O, 'FULL'): (160, 160), (O, 'LABEL'): (57, 57)}
RANDOM_SEED, REPS = 20260927, 5000
TOL = 1e-9
HASH = re.compile('[a-f0-9]{64}')
def require(condition, message):
    if not condition: raise ValueError(message)
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def js(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        require(len(reader.fieldnames or []) == len(set(reader.fieldnames or [])), 'Duplicate CSV headers')
        return list(reader)
def save(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def rid(arm,seed):
    return ('P24_SEGFORMER_B-D_SCRATCH_' if arm==CTRL else 'E241_'+arm+'_')+seed
def cohort(rows):
    lookup={}
    for z in rows:
        i,u,t=z['image_key'],z['unit_key'],z['target']
        require(t in TARGETS and HASH.fullmatch(i) and i not in lookup and u and (t!=O or i==u), 'Invalid target identity')
        require(str(z['label']) in {'0','1'},'Invalid subgroup flag')
        lookup[i]=(t,u,int(z['label']))
    for (t,subset), expected in N.items():
        units=[u for tt,u,label in lookup.values() if t==tt and (subset=='FULL' or label)]
        require((len(units),len(set(units)))==expected,'Wrong cohort size or unit count')
    return lookup
def metadata():
    lock=js(PRIVATE/'lock.json')
    require(sha(PRIVATE/'queue.csv')==lock['queue'] and sha(HOME/'public/extension.py')==lock['driver'],'Changed queue or driver')
    require(all(sha(OLD/p)==h for p,h in lock['code'].items()),'Changed evaluation or training code')
    queue=read(PRIVATE/'queue.csv')
    require(len(queue)==15 and {(r['arm'],r['seed']) for r in queue}==set(itertools.product(ARMS,SEEDS)), 'Incomplete queue')
    configs={}
    for r in queue:
        arm,s=r['arm'],r['seed']
        name=r['run_id']
        require(re.fullmatch('E241_'+arm+'_(?:SCRATCH_)?'+s,name),'Unexpected queue identifier')
        cfg=PRIVATE/'FROZEN_CONFIGS'/(name+'.json')
        require(r['run_id']==name and r['source']==ARMS[arm] and r['architecture']=='SEGFORMER' and r['init']=='SCRATCH', 'Queue arm mismatch')
        require(sha(cfg)==r['config_sha256'],'Modified frozen configuration')
        c=js(cfg)
        require(c['protocol_digest']==sha(HOME/'public/EXPLORATORY_PROTOCOL.md') and c['candidate_digest']==sha(ROBUST/'pairs.csv') and c['extension_digest']==lock['driver'],'Frozen input mismatch')
        require((c['arm'],c['run_id'],str(c['seed']),c['split_seed'],c['source'],c['init'],c['architecture'])==(arm,name,s,11,ARMS[arm],'SCRATCH','SEGFORMER'),'Configuration mismatch')
        require(int(r['train_count'])==COUNTS[arm]==len(set(c['train_indices']))==len(c['train_indices'])==c['train_count'] and len(c['replace'])==int(r['replaced']),'Training scope')
        require(c['baseline']=='P24_SEGFORMER_'+('A-P' if ARMS[arm]==S else 'B-D')+'_SCRATCH_'+s,'Wrong historical baseline')
        require(c['patients']=={'AP_LABEL':28,'AP_MIX':49}.get(arm) and c['updates']==6000 and c['draws']==48000,'Configuration counts')
        configs[name]=c
    members=cohort(read(ROBUST/'membership.csv'))
    # 根据原划分逐一复查名义标签和目标患者键，避免只凭相同样本量判定子组一致。
    files={r['artifact_name']:r['sha256'] for r in read(LEGACY/'registry/frozen_split_hashes.csv')}
    original={}
    for t,name in [(S,'C3_smart_seed11.csv'),(O,'C3_oraltrid_seed11.csv')]:
        p=LEGACY/'frozen_splits'/name
        require(sha(p)==files[name],'Frozen target file changed')
        for row in read(p):
            if row['split']!='test':continue
            i=row['original_sha256'] if t==S else row['image_identity_sha256']
            u=row['subject_id_normalized'] if t==S else i
            flag=('homogenous leukoplakia' in [x.casefold().strip() for x in row['official_diagnosis'].split('|')]) if t==S else row['class_folder']=='OLK'
            require(i not in original and row['dataset']==t,'Duplicate test identity')
            original[i]=(t,u,int(flag))
    require(members==original,'Changed original subgroup memberships')
    return queue,configs,members
def archived():
    doc=js(OLD/'06_statistics/PRETRAINING_ANALYSIS_RECORD.json')
    require(sha(CONTROL)==doc['source_sha256'],'Original case score file changed')
    ids={rid(CTRL,s) for s in SEEDS}
    rows=[z for z in read(CONTROL) if z['run_id'] in ids]
    require(len(rows)==1116,'Historical control coverage')
    return rows,doc
def bind(rows, members, old=False, references=None, queue=None):
    # 同一张图在不同来源、种子、选点和历史对照下必须绑定到同一个分析单位与参考。
    arms={CTRL:O} if old else ARMS
    lookup=({rid(CTRL,s):(CTRL,s) for s in SEEDS} if old else {r['run_id']:(r['arm'],r['seed']) for r in queue})
    require(len(lookup)==len(arms)*len(SEEDS) and set(lookup.values())==set(itertools.product(arms,SEEDS)), 'Missing arm or seed')
    keys={}; images=set(); references={} if references is None else references
    for z in rows:
        name=z['run_id']
        require(name in lookup,'Unexpected run or reused non-control fit')
        arm,s=lookup[name]
        cp,t,i=z['checkpoint'],z['target'],z['image_key']
        require((z['seed'],z['architecture'],z['init'],z['source'])==(s,'SEGFORMER','SCRATCH',arms[arm]) and cp in CPS,'Wrong source, architecture, seed or checkpoint')
        require(i in members and members[i][:2]==(t,z['unit_key']),'Image, patient or target changed')
        require(HASH.fullmatch(z['prediction_sha256']) and HASH.fullmatch(z['reference_sha256']),'Invalid mask SHA-256')
        require(references.setdefault(i,z['reference_sha256'])==z['reference_sha256'],'Reference content changed')
        path=('05_inference/private/' if old else 'evaluation/private/')+name+'/'+cp+'/'+t+'/'+i+'.png'
        require(path==z['prediction_path'] and path not in images,'Unexpected or duplicated prediction path')
        images.add(path)
        key=(arm,s,cp,i)
        dice=float(z['dice'])
        require(key not in keys and math.isfinite(dice) and 0<=dice<=1,'Duplicated row or invalid Dice')
        require(bool(int(z['zero_dice']))==(dice==0) and not (int(z['empty_prediction']) and dice>0),'Failure definition mismatch')
        keys[key]=dice
    require(set(keys)==set(itertools.product(arms,SEEDS,CPS,members)) and set(references)==set(members),'Missing image, seed, arm or checkpoint')
    return keys,references
def verify_fits(queue,configs,rows):
    # 读取训练记录和推理清单，不调用训练或推理入口。
    matrix=read(PRIVATE/'evaluation/PRETRAINING_INFERENCE_MATRIX.csv')
    grouped=defaultdict(dict)
    for r in rows: grouped[r['run_id'],r['checkpoint'],r['target']][r['image_key']]=r
    ix={(r['run_id'],r['checkpoint'],r['target']):r for r in matrix}
    require(len(matrix)==len(ix)==60 and set(ix)==set(grouped),'Evaluation matrix coverage')
    selected=[];paired={}
    for row in queue:
        name=row['run_id']; c=configs[name]
        fit=PRIVATE/'real'/name
        done=js(fit/'done.json'); init=js(fit/'initial.json')
        require(init['config']==c and done['config_sha256']==row['config_sha256'] and done['run_id']==name,'Training configuration changed')
        prior=js(OLD/'04_training/real'/c['baseline']/'initial.json')
        require(all(init[k]==prior[k] for k in ('encoder','head','seed')),'Initial states differ')
        require(init['environment']['mps'] and init['environment']['precision']=='FP32','Unexpected training device')
        if row['arm']=='BD_REPLACE':
            require(c['baseline']==rid(CTRL,row['seed']) and len(c['replace'])>0,'Wrong replacement comparator')
            encoded=json.dumps([prior['sampling_sha256'],c['train_indices'],c['replace']],sort_keys=True,separators=(',',':')).encode()
            require(init['sampling_sha256']==hashlib.sha256(encoded).hexdigest(),'Replacement stream mismatch')
        else:
            stream=init['sampling_sha256']
            require(paired.setdefault((row['source'],row['seed']),stream)==stream,'Mismatch in paired sampling streams')
        validation=read(fit/'validation.csv')
        require([int(v['step']) for v in validation]==list(range(100,6001,100)) and all(0<=float(v['dice'])<=1 for v in validation),'Validation history')
        first=max(validation,key=lambda x:float(x['dice']))
        require(done['steps']==6000 and done['draws']==48000 and int(first['step'])==done['best_step'] and float(first['dice'])==done['best_validation'] and float(validation[-1]['dice'])==done['final_validation'],'Selection or budget mismatch')
        for cp in CPS:
            digest=sha(fit/(cp+'.pt'))
            require(digest==done[cp+'_sha256'],'Checkpoint digest mismatch')
            for t in TARGETS:
                m=ix[name,cp,t]; block=grouped[name,cp,t]
                root=PRIVATE/'evaluation/private'/name/cp/t
                status=js(root/'done.json')
                require(status['scores']==sha(root/'scores.csv') and all(str(v)==m[k] for k,v in status['base'].items()),'Inference record mismatch')
                sub=read(root/'scores.csv')
                require(len(sub)==len(block) and {v['image_key']:v for v in sub}==block,'Combined scores differ from evaluation')
                require((m['status'],m['device'],m['precision'],m['checkpoint_digest'],m['cohort_digest'])==('Completed','mps','FP32',digest,c['reference_digest'][t]),'Checkpoint or target linkage')
                require(int(m['step'])==(done['best_step'] if cp=='best' else 6000) and (int(m['n_images']),int(m['n_units']))==N[t,'FULL'],'Evaluation counts')
        selected.append(dict(arm=row['arm'],source=row['source'],seed=row['seed'],train_images=row['train_count'],patients=row['patients'] or 'UNKNOWN',
            replaced_slots=row['replaced'],updates=done['steps'],draws=done['draws'],selected_step=done['best_step'],peak_validation_pct=done['best_validation']*100,
            final_validation_pct=done['final_validation']*100))
    return selected
def rescore(rows,members,references):
    # 按原始参考哈希和二值预测验证 Dice，避免把图像统计键当作临床标签。
    masks=read(LEGACY/'data_validation/frozen_mask_cache_manifest.csv')
    lookup={(r['image_identity_sha256'],r['mask_array_sha256']):r for r in masks}
    @lru_cache(maxsize=8)
    def ref(i):
        r=lookup[i,references[i]]
        path=DATA/'frozen_mask_cache_d0_exact'/r['mask_cache_relative_path']
        require(sha(path)==r['cache_file_sha256'] and r['dataset']==members[i][0],'Reference binding')
        a=np.load(path,allow_pickle=False)
        require(a.ndim==2 and a.dtype==np.uint8 and a.max()==1 and hashlib.sha256(a.tobytes()).hexdigest()==references[i],'Invalid reference pixels')
        return a.astype(bool)
    def measure(z):
        i=z['image_key']; a=ref(i)
        path=(OLD if z['run_id'].startswith('P24_') else PRIVATE)/z['prediction_path']
        require(sha(path)==z['prediction_sha256'],'Prediction SHA-256 mismatch')
        with Image.open(path) as im:
            data=np.asarray(im)
            require(data.shape==a.shape and np.all((data==0)|(data==255)),'Prediction mask shape or values')
            b=data>0
            require(int(z['empty_prediction'])==int(not b.any()),'Empty prediction mismatch')
            return abs(float(z['dice'])-(1-np.count_nonzero(a^b)/(np.count_nonzero(a)+np.count_nonzero(b))))
    with ThreadPoolExecutor(max_workers=3) as pool:
        error=max(pool.map(measure,sorted(rows,key=lambda z:z['image_key'])))
    require(error<1e-12,'Dice disagreement')
    return error

def contrasts():
    for subset in ('LABEL','FULL'):
        for target in (S,O):
            for source in ((O if target==S else S), target):
                code='AP' if source==S else 'BD'
                yield 'LABEL_MINUS_MIX',source,target,subset,code+'_MIX',code+'_LABEL'
    for target in (O,S):yield 'REPLACE_MINUS_ORIGINAL',O,target,'FULL',CTRL,'BD_REPLACE'
def plans(members,record):
    values={}
    for (t,subset),(count,n) in N.items():
        groups=defaultdict(list)
        for i,(target,u,label) in sorted(members.items()):
            if target==t and (subset=='FULL' or label):groups[u].append(i)
        units=[groups[x] for x in sorted(groups)]
        require((sum(map(len,units)),len(units))==(count,n),'Analysis units changed')
        draw=np.random.Generator(np.random.PCG64(RANDOM_SEED)).integers(0,n,size=(REPS,n))
        digest=hashlib.sha256(draw.astype('<i8').tobytes()).hexdigest()
        if subset=='FULL':
            require(digest==record['case_draw_indices_sha256_le64'][t],'Original bootstrap order mismatch')
        # 另一实现按重复次数汇总，复核整组抽样与点估计。
        rng=np.random.default_rng(RANDOM_SEED)
        freq=np.vstack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(REPS)])
        require(np.all(freq.sum(axis=1)==n) and np.array_equal(freq,np.array([np.bincount(x,minlength=n) for x in draw])),'Resample mismatch')
        values[t,subset]=units,draw,freq,digest
    return values
def analyze(scores,members,record):
    proc=plans(members,record)
    outputs={cp:[] for cp in CPS}
    worst=0.;checked=0
    for comparison,source,target,subset,control,test in contrasts():
        nimages,nunits=N[target,subset]
        units,draw,freq,digest=proc[target,subset]
        for cp in CPS:
            # 先平均患者内照片，再在单位内平均训练种子。
            table=np.array([[[np.mean([scores[a,s,cp,i] for i in imgs]) for a in (control,test)] for s in SEEDS] for imgs in units])
            m=100*np.concatenate([table,table.mean(axis=1,keepdims=True)],axis=1)
            values=np.concatenate([m,(m[:,:,1]-m[:,:,0])[:,:,None]],axis=2)
            point=values.mean(axis=0)
            # 直接对逐单位的配对差值重采样。
            bounds=np.percentile(values[draw].mean(axis=1),[2.5,97.5],axis=0,method='linear')
            sd=point[:3,:].std(axis=0,ddof=1)
            # 独立计算两种条件的均值再相减，按计数权重重算区间。
            alt=np.empty((4,3),dtype=float)
            boot=np.empty((REPS,4,3),dtype=float)
            for j,arm in enumerate((control,test)):
                vectors=[]
                for s in SEEDS:
                    perunit=np.array([math.fsum(scores[arm,s,cp,i] for i in images)/len(images) for images in units])
                    vectors.append(perunit)
                base=np.vstack(vectors+[sum(vectors)/3])
                alt[:,j]=base.sum(axis=1)*(100/nunits)
                boot[:,:,j]=(freq@base.T)*(100/nunits)
            alt[:,2]=alt[:,1]-alt[:,0]
            boot[:,:,2]=boot[:,:,1]-boot[:,:,0]
            qb=np.quantile(boot,[.025,.975],axis=0,method='linear')
            errors=np.concatenate([(alt-point).ravel(),(bounds-qb).ravel(),sd-np.std(alt[:3],axis=0,ddof=1)])
            worst=max(worst,float(np.max(np.abs(errors))))
            checked+=len(errors)
            require(np.isfinite(errors).all() and worst<TOL,'Point or interval verification failed')
            require(np.allclose(point[3],point[:3].mean(axis=0),atol=1e-10,rtol=0),'Unexpected seed aggregation')
            for j,s in enumerate((*SEEDS,'pooled')):
                outputs[cp].append(dict(comparison=comparison,source=source,target=target,
                    domain='within' if source==target else 'transfer',subset=subset,checkpoint=cp,seed=s,
                    images=nimages,units=nunits,unit='patient' if target==S else 'image',
                    control_arm=control,intervention_arm=test,
                    control_pct=point[j,0],control_lo95=bounds[0,j,0],control_hi95=bounds[1,j,0],
                    intervention_pct=point[j,1],intervention_lo95=bounds[0,j,1],intervention_hi95=bounds[1,j,1],
                    difference_pp=point[j,2],lo95=bounds[0,j,2],hi95=bounds[1,j,2],
                    seed_sd=sd[2] if j==3 else '',control_seed_sd=sd[0] if j==3 else '',intervention_seed_sd=sd[1] if j==3 else ''))
    require(all(len(v)==40 for v in outputs.values()),'Unexpected output count')
    return outputs,dict(draws=REPS,generator='NumPy PCG64',bootstrap_seed=RANDOM_SEED,
        draw_indices_sha256_le64={t+' '+sub:v[3] for (t,sub),v in proc.items()},
        checked_aggregate_values=checked,independent_max_abs_error_pp=worst,absolute_tolerance_pp=TOL)
def format_value(x):
    return f'{float(x):.2f}'.replace('-','−')
def report(outputs,checks,training):
    lines=['# Source composition and replacement of an empty training reference','',
       'This post hoc analysis used 15 new SegFormer MiT-B0 fits from random initialization. It retained split 11, the original validation and test populations, all 6,000 updates per fit, and the V2.4 normalization and MPS FP32 settings. We used the same three seeds (101, 202 and 303) in every arm. Each checkpoint analysis comprises 30 new evaluations. Only the replacement comparison reuses the three earlier B-D scratch controls, evaluated on both targets.', '',
       'The label comparison matched image counts within each source. Both groups excluded empty references and training photographs flagged against held-out images. SMART-OM contributed 60 images in each arm, from 28 patients in the restricted arm and 49 in the mixed arm. OralTriD contributed 154 images per arm. The target subset comprised 21 SMART-OM images from 15 patients with a homogeneous leukoplakia label, including one mixed diagnosis, and 57 OralTriD OLK images. Label overlap does not establish clinical equivalence. The full validation populations remained unchanged.', '',
       'The replacement comparison retained the original 48,000 training slots. In each affected slot a nonempty image from the same released OralTriD class replaced the record with the line-only reference. The 447 eligible images retained the historical similarity candidates. The contrast combines replacement content and altered sampling frequencies. The control comes from V2.4 B-D training with 448 images, including the empty reference.', '',
       'A difference is the restricted arm minus its matched mixed arm, or replacement minus the prior control. Absolute Dice is in percent. Differences, paired 95% limits and sample standard deviations (SD) over three seed-specific differences are in percentage points (pp). We averaged within SMART-OM patients, treated each OralTriD image as a unit, averaged seeds within units and weighted units equally. Pointwise percentile intervals used 5,000 paired draws from sorted units with PCG64 seed 20260927. The same draws served all conditions on each target subset. They condition on these fits and do not capture training variability or unknown patient clustering.','']
    for cp,title in [('best','Source-validation selection'),('final','Final update sensitivity')]:
        lines.extend(['## '+title,'',('The primary checkpoint was the earliest maximum of source validation Dice.' if cp=='best' else 'These estimates used update 6,000 throughout, regardless of validation scores.'),'',
            '| Comparison | Source | Target | Target set | Images / units | Control (%) | Alternative (%) | Change [95% CI] (pp) | Seed SD |',
            '|---|---|---|---|---:|---:|---:|---:|---:|'])
        for row in outputs[cp]:
            if row['seed']!='pooled':continue
            fmt=lambda k:format_value(row[k])
            kind='Restriction' if row['comparison']=='LABEL_MINUS_MIX' else 'Replacement'
            lines.append(f"| {kind} | {row['source']} | {row['target']} | {row['subset'].title()} | {row['images']} / {row['units']} | {fmt('control_pct')} | {fmt('intervention_pct')} | {fmt('difference_pp')} [{fmt('lo95')}, {fmt('hi95')}] | {fmt('seed_sd')} |")
        lines.append('')
    lines.extend(['## Reading the primary estimates',''])
    for z in outputs['best']:
        if z['seed']!='pooled':continue
        label=z['comparison']=='LABEL_MINUS_MIX'
        if label and not (z['subset']=='LABEL' and z['domain']=='transfer'):continue
        desc=('On the '+z['target']+' label subset, restricting training in '+z['source'] if label else 'On the full '+z['target']+' target, replacing the empty training reference')
        lines.append(f"- {desc} changed Dice by {format_value(z['difference_pp'])} pp (95% CI {format_value(z['lo95'])} to {format_value(z['hi95'])}).")
    affected=[x for x in training if x['arm']=='BD_REPLACE']
    slots=', '.join(f"{x['seed']} ({x['replaced_slots']} slots)" for x in affected)
    lines.extend(['','The numbers of altered positions were '+slots+'. The label-restricted comparisons concern one architecture and one mixed training sample per source. They cannot separate disease composition from patient composition, repeated sampling, acquisition or annotation differences. The replacement results cannot reconstruct what would have happened in the historical CUDA runs. Intervals spanning zero do not establish equivalence.','',
        '## Internal verification','',
        f"All {checks['new_score_rows']:,} new image scores and {checks['reused_score_rows']:,} prior control scores were linked by image identity, unit and reference digest. The maximum Dice discrepancy on recomputing the original masks was {checks['mask_dice_max_error']:.3g} on the 0–1 scale. A second computation using multiplicity weights reproduced {checks['checked_aggregate_values']} aggregate values with a maximum absolute difference of {checks['independent_max_abs_error_pp']:.3g} pp. The CSV tables provide separate estimates and intervals for each seed.",''])
    return '\n'.join(lines)
def export(out,outputs,checks,training):
    # 通过全部输入、预测及重采样检查后才写入成品目录。
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.extension-') as tmp:
        stage=Path(tmp)
        for cp in CPS:save(stage/('EXTENSION_DICE_'+cp.upper()+'.csv'),outputs[cp])
        save(stage/'EXTENSION_FIT_SUMMARY.csv',training)
        (stage/'EXTENSION_CHECKS.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
        (stage/'EXTENSION_REPORT.md').write_text(report(outputs,checks,training),encoding='utf-8')
        (stage/'EXTENSION_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(stage.iterdir())),encoding='utf-8')
        out.mkdir(mode=0o700,exist_ok=True)
        for p in sorted(stage.iterdir()):os.replace(p,out/p.name)
def main():
    os.umask(0o077)
    require(NEW.is_file(),'No complete extension score table. No results written.')
    queue,configs,members=metadata()
    old,record=archived()
    new=read(NEW)
    historical,refs=bind(old,members,old=True)
    current,_=bind(new,members,references=refs,queue=queue)
    training=verify_fits(queue,configs,new)
    err=rescore(old+new,members,refs)
    outputs,checks=analyze({**current,**historical},members,record)
    checks.update(new_fits=len(queue),reused_fits=3,new_score_rows=len(new),reused_score_rows=len(old),mask_dice_max_error=err,
        primary_evaluations=30,final_evaluations=30,prior_control_evaluations_each_checkpoint=6,
        protocol_sha256=sha(HOME/'public/EXPLORATORY_PROTOCOL.md'),queue_sha256=sha(PRIVATE/'queue.csv'),
        script_sha256=sha(Path(__file__)),status='PASS')
    export(OUT,outputs,checks,training)
    print('PASS. All 15 fits, 60 new evaluations and 12 previous control evaluations checked.')
if __name__=='__main__':main()
