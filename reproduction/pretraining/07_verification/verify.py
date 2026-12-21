"""独立回读 V2.4 保存的原尺寸二值预测，重建配对统计。仅输出汇总项。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

SMART, ORAL = 'SMART-OM', 'OralTriD'
TARGETS = (SMART, ORAL)
STRATEGIES = ('SCRATCH', 'PRETRAINED')
ARCHES = ('DEEPLABV3PLUS', 'SEGFORMER')
SEEDS = ('101', '202', '303')
METRICS = ('dice','iou','precision','recall','assd','hd95','normalized_assd','normalized_hd95','empty_prediction','zero_dice')
CONTRASTS = ('A','B','C','D','gain_in','gain_cross','gap_scratch','gap_pretrained','interaction')
LIMIT = 1e-9
D0_HASHES = {
    'frozen_splits/C3_smart_seed11.csv': '92c27973973ad3e014c39052282368e41d61d633811d2df92c622be2a69cf16a',
    'frozen_splits/C3_oraltrid_seed11.csv': '5ec7d1cf897ac9789bb64d54900dace07879905b624297de1dcf8fbc9ea5819b',
    'frozen_splits/oraltrid_frozen_test_reference.csv': 'e776ce35b0802698296ae5530df9f72b9be50c938effdf262f49c4e3de1add44',
    'data_validation/frozen_mask_cache_manifest.csv': 'b5f607bba15306c59037caa460751b968f229b4c9f0624b5d29d458b24eecacc',
}


class AuditError(ValueError):
    """出现身份、分组或数值异常时停止采信结果。"""


def require(ok, reason):
    if not ok:
        raise AuditError(reason)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        rr=csv.DictReader(f)
        require(rr.fieldnames and len(set(rr.fieldnames))==len(rr.fieldnames),'invalid_header')
        data=list(rr)
    require(data and all(None not in a and None not in a.values() for a in data),'missing_or_malformed_records')
    return data


def save(p,data,fields=None):
    tmp=p.with_suffix('.part')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or data[0].keys())
        w.writeheader()
        w.writerows(data)
    tmp.replace(p)


def index_unique(data, key):
    indexed={key(r):r for r in data}
    require(len(indexed)==len(data), 'ambiguous_identity')
    return indexed


class Ledger:
    """对每一类核验记录分母和最大差异，输出不包含患者键。"""
    def __init__(self):
        self.counts=defaultdict(lambda:[0,0,0,0.0])
        self.errors=[]
        self.meta={}
        self.analysis=[]
        self.failures=[]
        self.by_unit=defaultdict(lambda:defaultdict(list))
        self.phase='inputs'

    def problem(self, item, note, row='', expected='', reported='', delta=''):
        self.errors.append(dict(check=item,record_number=row,reason=note,
                                recomputed=expected,reported=reported,absolute_error=delta))

    def passed(self,item,n):
        self.counts[item][0]+=int(n)

    def compare(self,item,expected,reported,row):
        v=self.counts[item]
        v[0]+=1
        missing=lambda x: x is None or str(x).strip().lower() in ('','na','nan','none','null','n/a')
        if missing(expected) or missing(reported):
            v[1]+=1
            if missing(expected) and missing(reported):
                return
            v[2]+=1
            self.problem(item,'undefined_value_mismatch',row)
            return
        value={'true':'1','false':'0'}.get(str(reported).lower(),reported)
        try:
            x,y=float(expected),float(value)
        except (TypeError,ValueError):
            v[2]+=1
            self.problem(item,'invalid_number',row)
            return
        if not math.isfinite(x) or not math.isfinite(y):
            v[2]+=1
            self.problem(item,'nonfinite_number',row)
            return
        delta=abs(x-y)
        v[3]=max(v[3],delta)
        if delta>(0 if item.endswith(('empty_prediction','zero_dice')) else LIMIT):
            v[2]+=1
            self.problem(item,'numeric_mismatch',row,x,y,delta)

    def write(self,out):
        out.mkdir(mode=0o700,parents=True,exist_ok=True)
        success=not self.errors and self.phase=='complete'
        summary=[dict(check=k,observations=n,undefined_checks=na,failures=bad,max_abs_error=val,
                      status='FAIL' if bad else 'PASS') for k,(n,na,bad,val) in sorted(self.counts.items())]
        summary.append(dict(check='pipeline',observations=1,undefined_checks=0,
                       failures=len(self.errors),max_abs_error='',status='PASS' if success else 'FAIL'))
        save(out/'PRETRAINING_VERIFICATION.csv',summary)
        save(out/'PRETRAINING_DISCREPANCY_LOG.csv',self.errors,
             ['check','record_number','reason','recomputed','reported','absolute_error'])
        # 避免上次成功运行留下的汇总表误充本次复算。
        save(out/'INDEPENDENT_FAILURE_COUNTS.csv',self.failures,
             ['run_id','target','checkpoint','images','units','empty_prediction','zero_dice'])
        save(out/'INDEPENDENT_DICE_RESULTS.csv',self.analysis,
             ['architecture','target','checkpoint','seed','contrast','estimate','lo95','hi95','lo9875','hi9875','seed_sd'])
        lines=['# V2.4 项目内部独立程序复核','',
               '复核时间为 '+datetime.now().astimezone().isoformat(timespec='seconds')+'。本程序独立于推理、主统计和绘图程序，使用同一批已保存预测。没有重新训练模型，也没有外部团队参与。','',
               ('**通过。**' if success else '**未通过，禁止将本次输出视为已核实结果。**')+
               f'核验阶段为 {self.phase}，差异日志共有 {len(self.errors)} 条。','']
        if self.meta:
            lines+=['|核验项|记录|','|---|---|']+[f'|{k}|{v}|' for k,v in self.meta.items()]+['']
        lines+=['## 实际误差','',
                '数值核对使用绝对误差上限 1×10⁻⁹，身份、分组与离散计数要求完全一致。缺失值必须双方同时缺失。下表最大误差只包含有效数值对。','',
                '|项目|核对数|缺失核对数|不一致数|最大绝对误差|','|---|---:|---:|---:|---:|']
        for k,(n,na,bad,val) in sorted(self.counts.items()):
            error=f'{val:.12g}' if k.startswith(('score.','bootstrap.','derived.')) and n>na else '—'
            lines.append(f'|{k}|{n}|{na}|{bad}|{error}|')
        lines+=['','## 范围与方法','',
                '从 D0 冻结的 split 11 清单和口腔图像参考选择表重建两组目标，使用独立的图像和掩膜摘要核对预测文件。逐像素重建混淆计数。按八邻域提取表面，在联合前景外接框内用欧氏距离变换重算距离指标。闭合前景外的区域不会增加表面点。空预测的查准率与距离指标保持未定义。',
                '',
                'SMART-OM 先在患者内平均照片，OralTriD 按唯一图像汇总。每个完整四格对照先生成单位级估计，再在同一单位内平均已完成的训练种子，最后对分析单位等权平均。差中之差按跨库初始化收益减同库初始化收益计算。由未舍入的病例数据复算，绝对 Dice 报百分比，差值报百分点。训练种子离散度使用样本标准差，单个种子时未定义。',
                '',
                '目标内按单位键字符串排序，重建 PCG64 序列，从种子 20260927 生成 5,000 组配对抽样计数。所有模型、来源、初始化、选点和训练种子共用同一目标的抽样权重。直接排序并线性插值，使用 2.5% 和 97.5% 分位数，以及按原定四项比较保留的 0.625% 和 99.375% 分位数。区间刻画病例抽样不确定性，不能替代训练随机性的评估。',
                '',
                '复核主表及绘图共用的 Dice 数据源 PRETRAINING_BOOTSTRAP_RESULTS.csv，派生汇总表的核验状态逐表列于上方。Word、PDF、图形排版与坐标轴须另行核对。检查点选择、初始参数和采样轨迹由训练审计单独核验。没有据此推断 OralTriD 患者之间相互独立，也未复核临床标注正确性。']
        if self.errors:
            lines+=['','## 失败项','']+[f"- {e['check']}，{e['reason']}。详见差异日志。" for e in self.errors[:10]]
            if self.phase!='complete':
                lines+=['','此次核验提前停止，后续项目尚未复算，不能推定其通过。']
        tmp=out/'verification.tmp'
        tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        tmp.replace(out/'PRETRAINING_INDEPENDENT_VERIFICATION.md')
        return success


def frozen_cohorts(archive,data):
    for key,v in D0_HASHES.items():
        require(sha(archive/key)==v,'frozen_manifest_hash')
    old=archive/'frozen_splits'
    by_patient=index_unique([x for x in rows(archive/'data_validation/frozen_mask_cache_manifest.csv')
                             if x['dataset']==SMART],lambda r:r['record_id'])
    by_path=index_unique([x for x in rows(archive/'data_validation/frozen_mask_cache_manifest.csv')
                         if x['dataset']==ORAL],lambda r:r['annotation_relative_path'])
    named=index_unique(rows(old/'oraltrid_frozen_test_reference.csv'),lambda r:r['image_identity_sha256'])
    roster={}
    for target,file in [(SMART,'C3_smart_seed11.csv'),(ORAL,'C3_oraltrid_seed11.csv')]:
        cohort={}
        for row in rows(old/file):
            if row['split']!='test':
                continue
            require(row['dataset']==target and row['split_seed']=='11','split_or_target')
            if target==SMART:
                key,unit=row['original_sha256'],row['subject_id_normalized']
                m=by_patient[row['record_id']]
                require(row['top_level_category']=='03. OPMD' and row['subject_id_reliable']=='YES'
                        and unit and m['record_index']==row['record_index']
                        and row['lesion_annotation_path'].endswith(m['annotation_relative_path']),'patient_or_annotation')
            else:
                key=unit=row['image_identity_sha256']
                m=by_path[row['annotation_relative_path']]
                require(named[key]['selected_annotation_path']==row['frozen_reference_annotation_path']
                        and named[key]['selected_annotation_path'].endswith(m['annotation_relative_path'])
                        and named[key]['selected_canonical_relative_path']==m['image_relative_path'],'selected_annotation')
            image=data/target/m['image_relative_path']
            ann=data/target/m['annotation_relative_path']
            ref=data/'frozen_mask_cache_d0_exact'/m['mask_cache_relative_path']
            require(key not in cohort and key==m['image_identity_sha256']==sha(image)
                    and sha(ann)==m['annotation_sha256'] and sha(ref)==m['cache_file_sha256'],'source_file_binding')
            with Image.open(image) as im:
                shape=(im.height,im.width)
            cohort[key]=(unit,ref,m['mask_array_sha256'],shape)
        roster[target]=cohort
    require(len(roster[SMART])==26 and len({x[0] for x in roster[SMART].values()})==16
            and len(roster[ORAL])==160 and set(roster[ORAL])==set(named)
            and roster[SMART].keys().isdisjoint(roster[ORAL]),'frozen_target_size')
    return roster


def protocol(root):
    folder=root/'01_protocol'
    hashes={s.split(maxsplit=1)[1]:s.split()[0] for s in (folder/'PROTOCOL_SHA256SUMS.txt').read_text().splitlines() if s}
    for f in ['TRAINING_MATRIX.csv','PRETRAINING_ANALYSIS_PLAN.md','PRETRAINING_SENSITIVITY_PROTOCOL.md']:
        require(hashes[f]==sha(folder/f),'protocol_hash')
    planned=index_unique(rows(folder/'TRAINING_MATRIX.csv'),lambda r:r['run_id'])
    entries=set()
    for rid,r in planned.items():
        arch,source,init,seed=[r[x] for x in ('architecture','source','init','seed')]
        entries.add((arch,source,init,seed))
        require(r['split_seed']=='11' and r['protocol']=={SMART:'A-P',ORAL:'B-D'}[source],'training_protocol')
        filename=f'FROZEN_CONFIGS/{rid}.json'
        require(hashes[filename]==r['config_sha256']==sha(folder/filename),'config_hash')
        cfg=json.loads((folder/filename).read_text())
        require(all(str(cfg[k])==r[k] for k in ('run_id','source','architecture','init','seed','split_seed','protocol')),'config_binding')
    require(len(planned)==24 and entries==set(itertools.product(ARCHES,TARGETS,STRATEGIES,SEEDS)),'planned_grid')
    return planned


def prepare(root,planned,roster,source_rows):
    paths=set()
    seen=set()
    cells=defaultdict(set)
    jobs=defaultdict(list)
    for n,r in enumerate(source_rows,2):
        rid,t,cp,im=r['run_id'],r['target'],r['checkpoint'],r['image_key']
        require(rid in planned and t in TARGETS and cp in ('best','final'),'unexpected_run_or_selection')
        require(all(planned[rid][k]==r[k] for k in ('architecture','source','init','seed')),'run_binding')
        require(im in roster[t],'unexpected_image_key')
        u,_,h,_=roster[t][im]
        require(r['unit_key']==u and r['reference_sha256']==h,'unit_or_reference_binding')
        path=Path(r['prediction_path'])
        require(not path.is_absolute() and '..' not in path.parts,'invalid_prediction_path')
        p=(root/path).resolve()
        require(p.is_relative_to(root.resolve()) and p.suffix.lower()=='.png' and p.is_file(),'missing_prediction')
        require(path==Path('05_inference/private')/rid/cp/t/(im+'.png'),'filename_binding')
        require((rid,t,cp,im) not in seen and p not in paths,'duplicate_prediction')
        paths.add(p)
        seen.add((rid,t,cp,im))
        cell=(r['architecture'],r['seed'],cp,t,r['source'],r['init'])
        cells[cell].add(im)
        jobs[t,im].append((n,p,cell,r))
    require(cells,'no_predictions')
    for (arch,seed,cp,t,src,init),images in cells.items():
        require(images==set(roster[t]),'incomplete_target')
        for a,b,c in itertools.product(TARGETS,TARGETS,STRATEGIES):
            require((arch,seed,cp,a,b,c) in cells,'incomplete_four_cell_block')
        require((arch,seed,'best',t,src,init) in cells,'missing_primary_checkpoint')
    return jobs,cells


def verify_matrix(root,planned,observations,ledger):
    # 若受控目录具备运行登记，则核对实际纳入的完整配对及逐方向的推理凭据。
    folder=root/'05_inference'
    matrix_path=folder/'PRETRAINING_INFERENCE_MATRIX.csv'
    queue_path=root/'V2_4_TRAINING_QUEUE.csv'
    groups=defaultdict(dict)
    for r in observations:
        rid,t,cp,im=r['run_id'],r['target'],r['checkpoint'],r['image_key']
        groups[rid,t,cp][im]=r
    if queue_path.is_file():
        queue=index_unique(rows(queue_path),lambda r:r['run_id'])
        require(set(queue)==set(planned),'queue_coverage')
        good=defaultdict(set)
        for rid,r in queue.items():
            require(all(r[k]==v for k,v in planned[rid].items()),'queue_configuration')
            if r['status']=='Completed':
                good[r['architecture'],r['seed']].add(rid)
        included={rid for subset in good.values() if len(subset)==4 for rid in subset}
        require(included=={k[0] for k in groups},'completed_block_coverage')
        ledger.passed('completed_run_coverage',len(included))
    if not matrix_path.is_file():
        ledger.meta['推理登记']='未提供，未核验推理凭据'
        return
    matrix=index_unique(rows(matrix_path),lambda r:(r['run_id'],r['target'],r['checkpoint']))
    require(set(matrix)==set(groups),'inference_registration')
    for (rid,t,cp),g in groups.items():
        row=matrix[rid,t,cp]
        require(row['status']=='Completed' and row['device']=='mps' and row['precision']=='FP32','inference_device')
        require(len(g)==int(row['n_images']) and len({r['unit_key'] for r in g.values()})==int(row['n_units']),'inference_counts')
        require(all(row[k]==planned[rid][k] for k in ('architecture','source','init','seed')),'inference_metadata')
        per=folder/'private'/rid/cp/t
        registered=json.loads((per/'done.json').read_text())
        require(all(row[k]==str(v) for k,v in registered['base'].items()) and
                sha(per/'scores.csv')==registered['scores'],'inference_receipt')
        distinct={p.name for p in per.glob('*.png')}
        require(distinct=={f'{i}.png' for i in g},'prediction_folder_contents')
        require(index_unique(rows(per/'scores.csv'),lambda r:r['image_key'])==g,'merged_scores')
        cfg=json.loads((root/'01_protocol/FROZEN_CONFIGS'/(rid+'.json')).read_text())
        require(cfg['reference_digest'][t]==row['cohort_digest'],'inference_target_signature')
        source_record=root/'04_training/real'/rid/'done.json'
        if source_record.is_file():
            complete=json.loads(source_record.read_text())
            require(complete['run_id']==rid and complete['config_sha256']==planned[rid]['config_sha256']
                    and complete[cp+'_sha256']==row['checkpoint_digest']
                    and int(row['step'])==(6000 if cp=='final' else complete['best_step']),'checkpoint_receipt')
            ledger.passed('training_receipt_links',1)
    ledger.passed('inference_matrix_links',len(matrix))


def surface(z):
    # 像素有任一八邻居为背景，或位于图像边缘，就属于前景表面。
    h,w=z.shape
    pad=np.pad(z,1)
    inside=z.copy()
    for dy,dx in itertools.product(range(3),repeat=2):
        if (dy,dx)!=(1,1):
            inside &= pad[dy:dy+h,dx:dx+w]
    return z & ~inside


def quantile(sorted_sample,p):
    s=p*(len(sorted_sample)-1)
    j=int(s)
    frac=s-j
    return (1-frac)*float(sorted_sample[j])+frac*float(sorted_sample[min(j+1,len(sorted_sample)-1)])


def score(reference,prediction):
    n=int(np.count_nonzero(reference))
    m=int(np.count_nonzero(prediction))
    require(reference.shape==prediction.shape and reference.ndim==2 and n>0,'reference_dimensions_or_foreground')
    b=reference.astype(bool,copy=False)
    a=prediction.astype(bool,copy=False)
    wrong=np.count_nonzero(b!=a)
    tp=(m+n-wrong)//2
    require(2*tp==m+n-wrong and tp>=0,'invalid_confusion_counts')
    out=dict(dice=1-wrong/(m+n),iou=tp/(tp+wrong),precision=tp/m if m else None,
             recall=tp/n,empty_prediction=int(m==0),zero_dice=int(tp==0))
    if not m:
        return dict(out,assd=None,hd95=None,normalized_assd=None,normalized_hd95=None)
    if not wrong:
        return dict(out,assd=0.,hd95=0.,normalized_assd=0.,normalized_hd95=0.)
    foreground=b|a
    crop=[]
    for axis in (1,0):
        indices=np.flatnonzero(np.any(foreground,axis=axis))
        crop.append(slice(indices[0],indices[-1]+1))
    ref,pred=(surface(z[tuple(crop)]) for z in (b,a))
    # 最小外接框以外没有前景，欧氏距离变换在框内保留全部候选点。
    forward=distance_transform_edt(~ref)[pred]
    reverse=distance_transform_edt(~pred)[ref]
    assd=(math.fsum(forward)+math.fsum(reverse))/(len(forward)+len(reverse))
    hd=max(quantile(np.sort(x),.95) for x in (forward,reverse))
    diag=math.hypot(*a.shape)
    return dict(out,assd=assd,hd95=hd,normalized_assd=assd/diag,normalized_hd95=hd/diag)


def evaluate(job):
    (unit,ref_path,reference,shape),predictions=job
    mask=np.load(ref_path,allow_pickle=False)
    require(mask.dtype==np.uint8 and mask.shape==shape and mask.max()==1
            and hashlib.sha256(mask.tobytes()).hexdigest()==reference,'reference_array')
    results=[]
    for number,path,cell,r in predictions:
        require(sha(path)==r['prediction_sha256'],'prediction_sha256')
        with Image.open(path) as im:
            require(im.format=='PNG' and im.mode=='L' and im.n_frames==1,'prediction_format')
            arr=np.asarray(im)
        require(arr.shape==mask.shape and arr.dtype==np.uint8 and not ((arr!=255)&(arr!=0)).any(),'prediction_range')
        results.append((number,cell,unit,score(mask,arr),r))
    return results


def rescore(ledger,roster,jobs,workers):
    rebuilt=defaultdict(lambda:defaultdict(list))
    failures={}
    tasks=[(roster[t][i],batch) for (t,i),batch in sorted(jobs.items())]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k,observed in enumerate(pool.map(evaluate,tasks),1):
            for number,cell,unit,calc,saved in observed:
                rebuilt[cell][unit].append(calc['dice'])
                ledger.by_unit[cell][unit].append(calc)
                bucket=failures.setdefault(cell,dict(run_id=saved['run_id'],target=cell[3],checkpoint=cell[2],
                                    images=0,units=0,empty_prediction=0,zero_dice=0))
                bucket['images']+=1
                for name in METRICS:
                    ledger.compare('score.'+name,calc[name],saved[name],number)
                for name in ('empty_prediction','zero_dice'):
                    bucket[name]+=calc[name]
            if k%20==0 or k==len(tasks):
                print('Verified image groups',k,'/',len(tasks),flush=True)
    ledger.passed('prediction_file_and_pixel_binding',sum(r['images'] for r in failures.values()))
    cells={}
    for cell,data in sorted(rebuilt.items()):
        wanted={entry[0] for entry in roster[cell[3]].values()}
        require(set(data)==wanted,'analysis_unit_coverage')
        failures[cell]['units']=len(data)
        ledger.failures.append(failures[cell])
        cells[cell]=np.array([math.fsum(data[k])/len(data[k]) for k in sorted(data)],dtype=np.float64)
    ledger.passed('equal_weight_units',sum(map(len,cells.values())))
    return cells


def bootstrap_frequencies(n):
    g=np.random.Generator(np.random.PCG64(20260927))
    draws=g.integers(0,n,size=(5000,n))
    counts=np.empty((5000,n),dtype=np.float64)
    for k,x in enumerate(draws):
        counts[k]=np.bincount(x,minlength=n)
    require(np.all(counts.sum(1)==n),'resampling_size')
    return counts/n


def vectors(a,b,c,d):
    gains=(c-a,d-b)
    return np.column_stack((a,b,c,d,*gains,b-a,d-c,gains[1]-gains[0]))*100.


def bounds(samples):
    seq=np.sort(samples)
    return {k:quantile(seq,q) for k,q in zip(('lo95','hi95','lo9875','hi9875'),(.025,.975,.00625,.99375))}


def estimators(cells):
    # 目标内全部模型条件共用这一个频数矩阵，抽样单位为患者或图像。
    for target in TARGETS:
        domains=(target,ORAL if target==SMART else SMART)
        sizes={len(v) for k,v in cells.items() if k[3]==target}
        require(len(sizes)==1 and 0 not in sizes,'unmatched_units')
        weights=bootstrap_frequencies(next(iter(sizes)))
        for arch,cp in sorted({(k[0],k[2]) for k in cells if k[3]==target}):
            seeds=sorted({k[1] for k in cells if (k[0],k[2],k[3])==(arch,cp,target)})
            grouped={}
            for seed in seeds:
                grouped[seed]=vectors(*[cells[arch,seed,cp,target,source,init]
                          for init in STRATEGIES for source in domains])
            combined=sum(grouped.values())/len(seeds)
            grouped['pooled']=combined
            means={s:[statistics.fmean(x) for x in z.T] for s,z in grouped.items()}
            for seed,unit_values in grouped.items():
                samples=weights@unit_values
                for j,name in enumerate(CONTRASTS):
                    sd=statistics.stdev(means[s][j] for s in seeds) if seed=='pooled' and len(seeds)>1 else ''
                    yield dict(architecture=arch,target=target,checkpoint=cp,seed=seed,contrast=name,
                               estimate=means[seed][j],**bounds(samples[:,j]),seed_sd=sd)


def verify_table(ledger,results,reported):
    columns=('architecture','target','checkpoint','seed','contrast')
    def key(row):
        return tuple(row[k] for k in columns)
    reference=index_unique(results,key)
    dice=[r for r in reported if r['metric']=='dice']
    actual=index_unique(dice,key)
    require(set(reference)==set(actual),'bootstrap_row_coverage')
    ledger.passed('paired_contrast_rows',len(reference))
    for n,r in enumerate(reported,2):
        if r['metric']!='dice':
            continue
        expected=reference[key(r)]
        t=r['target']
        status=dict(bootstrap_seed='20260927',generator='PCG64',replicates='5000',valid_replicates='5000',family_size='4',
                    split_seed='11',images='26' if t==SMART else '160',units='16' if t==SMART else '160',
                    scale='percent' if r['contrast'] in CONTRASTS[:4] else 'percentage_points',
                    primary=str(int(r['seed']=='pooled' and r['checkpoint']=='best' and r['contrast']=='interaction')))
        require(all(r[k]==v for k,v in status.items() if k in r),'bootstrap_metadata')
        for name in ('estimate','lo95','hi95','lo9875','hi9875','seed_sd'):
            ledger.compare('bootstrap.'+name,expected[name],r[name],n)


def mean_defined(samples):
    valid=[x for x in samples if x is not None]
    return statistics.fmean(valid) if valid else None


def derived_rows(ledger):
    # 逐层检查各单位的缺失模式和有效分母，保留图像计数与单位加权率的差别。
    result=defaultdict(dict)
    fields=['architecture','target','checkpoint','seed']
    dicemap=defaultdict(dict)
    for row in ledger.analysis:
        dicemap[tuple(row[k] for k in fields)][row['contrast']]=row
    for block,comparisons in dicemap.items():
        a,t,c,s=block
        wide={}
        for name,r in comparisons.items():
            wide[name]=r['estimate']
            for k in ('lo95','hi95','lo9875','hi9875','seed_sd'):
                wide[name+'_'+k]=r[k]
        result['DICE_CONTRASTS'][block]=wide
        if s=='pooled':
            ie=comparisons['interaction']
            result['INTERACTION_EFFECTS'][block]={k:ie[k] for k in ('estimate','lo95','hi95','lo9875','hi9875','seed_sd')}
            result['INTERACTION_EFFECTS'][block].update({k:v['estimate'] for k,v in comparisons.items()})
        else:
            result['SEEDWISE_RESULTS'][block]=wide
        seeds=sorted({k[1] for k in ledger.by_unit if k[0]==a and k[2]==c and (s=='pooled' or k[1]==s)})
        if c=='best':
            others=sorted({k[1] for k in ledger.by_unit if k[0]==a and k[2]=='final' and (s=='pooled' or k[1]==s)})
            for name,r in comparisons.items():
                final=dicemap.get((a,t,'final',s),{}).get(name,{}).get('estimate')
                result['CHECKPOINT_COMPARISON'][a,t,s,name]=dict(best=r['estimate'],final=final,
                    final_minus_best_pp=final-r['estimate'] if seeds==others and final is not None else None)
        for src,init in itertools.product(TARGETS,STRATEGIES):
            cid=block+(src,init)
            chosen=[ledger.by_unit[a,seed,c,t,src,init] for seed in seeds]
            units=sorted(chosen[0])
            parts=[one for batch in chosen for u in units for one in batch[u]]
            n=len(parts)
            full=dict(images=n//len(seeds),units=len(units),n_seeds=len(seeds))
            for metric in METRICS:
                title=metric+'_rate' if metric in ('empty_prediction','zero_dice') else metric
                mult=1. if metric in ('assd','hd95','normalized_assd','normalized_hd95') else 100.
                grid=[[mean_defined(p[metric] for p in h[u]) for u in units] for h in chosen]
                avg_units=[mean_defined(col) for col in zip(*grid)]
                avg_seeds=[mean_defined(row) for row in grid]
                value=mean_defined(avg_units)
                estimate=value*mult if value is not None else None
                sd=statistics.stdev(avg_seeds)*mult if len(seeds)>1 and None not in avg_seeds else None
                defined=sum(p[metric] is not None for p in parts)
                nu=sum(x is not None for x in avg_units)
                full[title]=estimate
                full[title+'_defined_observations']=defined
                full[title+'_defined_units']=nu
                result['ALL_METRICS'][cid+(title,)]=dict(estimate=estimate,seed_sd=sd,image_seed_observations=n,
                    defined_observations=defined,defined_units=nu,defined_seeds=sum(x is not None for x in avg_seeds),
                    defined_unit_seed_cells=sum(x is not None for row in grid for x in row),
                    units_defined_all_seeds=sum(None not in col for col in zip(*grid)))
            result['FULL_METRICS'][cid]=full
            empty=sum(p['empty_prediction'] for p in parts)
            zero=sum(p['zero_dice'] for p in parts)
            result['FAILURE_COUNTS'][cid]=dict(image_seed_observations=n,empty_prediction_N=empty,
                empty_prediction_rate_pct=100*empty/n,zero_dice_N=zero,zero_dice_rate_pct=100*zero/n,
                unit_weighted_empty_rate_pct=full['empty_prediction_rate'],
                unit_weighted_zero_dice_rate_pct=full['zero_dice_rate'],
                units_any_empty=sum(any(p['empty_prediction'] for h in chosen for p in h[u]) for u in units),
                units_any_zero_dice=sum(any(p['zero_dice'] for h in chosen for p in h[u]) for u in units),
                precision_defined=n-empty,boundary_defined=n-empty,boundary_units=full['assd_defined_units'])
    return result


def check_derivatives(root,ledger):
    fields=('architecture','target','checkpoint','seed')
    by_condition=fields+('source','init')
    keys={'DICE_CONTRASTS':fields,'INTERACTION_EFFECTS':fields,'SEEDWISE_RESULTS':fields,
          'FULL_METRICS':by_condition,'FAILURE_COUNTS':by_condition,'ALL_METRICS':by_condition+('metric',),
          'CHECKPOINT_COMPARISON':('architecture','target','seed','contrast')}
    for tag,records in derived_rows(ledger).items():
        fname='PRETRAINING_'+tag+'.csv'
        sources=[root/p/fname for p in ('05_inference','06_statistics') if (root/p/fname).is_file()]
        if not sources:
            ledger.meta[tag]='缺少文件，未核验该派生表'
            continue
        for p in sources:
            data=rows(p)
            identity=lambda r:tuple(r[x] for x in keys[tag])
            require(set(index_unique(data,identity))==set(records),'coverage_'+tag)
            for n,r in enumerate(data,2):
                for col,x in records[identity(r)].items():
                    ledger.compare('derived.'+tag+'.'+col,x,r[col],n)
            ledger.meta[tag]=f'已核对 {len(data)} 行'


def verify(root,archive,data,out,workers):
    ledger=Ledger()
    caught=None
    try:
        ledger.phase='protocol'
        plan=protocol(root)
        ledger.passed('frozen_training_configurations',len(plan))
        ledger.phase='frozen_cohort'
        roster=frozen_cohorts(archive,data)
        for t,part in roster.items():
            ledger.passed('frozen_target.'+t,len(part))
            ledger.meta[t]=f'{len(part)} 张照片，{len({x[0] for x in part.values()})} 个分析单位'
        ledger.phase='scoring_inputs'
        scorefile=root/'05_inference/private/PRETRAINING_CASE_LEVEL_SCORES.csv'
        statfile=root/'06_statistics/PRETRAINING_BOOTSTRAP_RESULTS.csv'
        sig=sha(scorefile),sha(statfile)
        saved=rows(scorefile)
        reported=rows(statfile)
        jobs,cells=prepare(root,plan,roster,saved)
        verify_matrix(root,plan,saved,ledger)
        ledger.meta['纳入完整配对的训练数']=len({r['run_id'] for r in saved})
        ledger.meta['源验证最佳检查点评价数']=sum(k[2]=='best' for k in cells)
        ledger.meta['最终检查点评价数']=sum(k[2]=='final' for k in cells)
        ledger.meta['原尺寸预测数']=len(saved)
        for arch in sorted({r['architecture'] for r in saved}):
            for cp in ['best','final']:
                ledger.meta[arch+' / '+cp]='、'.join(sorted({r['seed'] for r in saved if r['architecture']==arch and r['checkpoint']==cp})) or '未执行'
        ledger.meta['病例表 SHA-256']=sig[0]
        ledger.meta['主统计表 SHA-256']=sig[1]
        ledger.meta['核验脚本 SHA-256']=sha(Path(__file__))
        ledger.passed('source_target_initialization_pairing',len(cells))
        ledger.phase='pixel_rescoring'
        values=rescore(ledger,roster,jobs,workers)
        ledger.phase='paired_bootstrap'
        ledger.analysis=list(estimators(values))
        verify_table(ledger,ledger.analysis,reported)
        ledger.phase='derived_tables'
        check_derivatives(root,ledger)
        require(sig==(sha(scorefile),sha(statfile)),'concurrent_input_change')
        ledger.meta['复算的 Dice 项数']=len(ledger.analysis)
        ledger.phase='complete'
    except Exception as exc:
        caught=exc
        ledger.problem(ledger.phase,str(exc) if isinstance(exc,AuditError) else type(exc).__name__)
    ok=ledger.write(out)
    if caught:
        raise caught
    return ok


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--archive',type=Path,default=os.environ.get('D0_ARCHIVE'))
    parser.add_argument('--data',type=Path,default=os.environ.get('D0_DATA'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,default=3,choices=range(1,9))
    args=parser.parse_args()
    base=args.root.resolve()
    history=base.parent/'D1A_CUDA'
    result=verify(base,args.archive or history/'checkout/D0_experiment_freeze',args.data or history/'data',
                  args.out or base/'07_verification',args.workers)
    print('PASS' if result else 'FAIL',flush=True)
    raise SystemExit(0 if result else 1)
