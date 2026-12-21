"""Portable historical training and evaluation, with a self-contained synthetic exercise."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
D0=ROOT/'D0_experiment_freeze'
sys.path[:0]=[str(D0),str(D0/'scripts'),str(ROOT/'major_revision/stage_r2/scripts')]
from src import trainer
from src.models import build_model
from src.dataset import ManifestDataset, read_csv, sha256_file
from r2_manifest import require_operation


def precision(device):
    # 实际历史正式环境采用 CUDA BF16；便携 CPU/MPS 回放使用 FP32。
    if device.type=='cuda':
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA BF16 is unavailable')
        trainer.autocast_context=lambda dev:torch.autocast('cuda',dtype=torch.bfloat16)
        trainer.precision_for_device=lambda dev:'bfloat16_autocast_fp32_master_parameters'
    else:
        if device.type=='mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable')
        trainer.autocast_context=lambda dev:torch.autocast('cpu',enabled=False)
        trainer.precision_for_device=lambda dev:'float32'


class Draw:
    """与原始 run_formal.batch_provider 共用打乱顺序，另保留可恢复状态。"""
    def __init__(self,data,seed,steps):
        self.rng=random.Random(seed)
        self.indices=[]
        self.pos=0
        self.data=data
        self.steps=steps

    def __call__(self):
        batch=[]
        for _ in range(self.steps):
            if self.pos==len(self.indices):
                self.indices=list(range(len(self.data)))
                self.rng.shuffle(self.indices)
                self.pos=0
            batch.append(self.data[self.indices[self.pos]])
            self.pos+=1
        return batch

    def state(self):
        return self.rng.getstate(),self.indices,self.pos,self.data.rng.getstate()

    def restore(self,saved):
        draw,self.indices,self.pos,aug=saved
        self.rng.setstate(draw)
        self.data.rng.setstate(aug)


def train(run,rows,output,device,smoke=False,resume=False,stop_at=None):
    seed=int(run['training_seed'])
    arch=run['model']
    torch.manual_seed(seed)
    random.seed(seed)
    steps,updates,interval=(1,2,1) if smoke else (8,6000,100)
    train=ManifestDataset([r for r in rows if r['split']=='train'],run['dataset'],'train',True,seed)
    val=ManifestDataset([r for r in rows if r['split']=='validation'],run['dataset'],'validation',False,seed)
    draw=Draw(train,seed,steps)
    model=build_model(arch,seed).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    best=-1.
    current=0
    trace=[]
    # 便携复跑单独登记，不能充当原始 CUDA 运行。
    binding=hashlib.sha256(json.dumps([run,rows,smoke,device.type,torch.__version__],sort_keys=True).encode()).hexdigest()
    if resume:
        cp=torch.load(output/'resume.pt',map_location='cpu',weights_only=True)
        if cp['binding']!=binding:
            raise ValueError('Resume configuration changed')
        model.load_state_dict(cp['model_state_dict'])
        opt.load_state_dict(cp['optimizer_state_dict'])
        draw.restore(cp['draw'])
        torch.set_rng_state(cp['cpu_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(cp['accelerator_rng'])
        if device.type=='mps':
            torch.mps.set_rng_state(cp['accelerator_rng'])
        current,best,trace=cp['update'],cp['best'],cp['trace']
    for i in range(current+1,updates+1):
        tick=trainer.one_optimizer_update(model,opt,draw,device,steps,i)
        if i%interval==0:
            preds=trainer.validate_original_space(model,val,device,output/'validation')
            score=trainer.validation_dice_macro(preds)
            tick['source_validation_dice']=score
            payload=trainer.checkpoint_payload(model,opt,i,seed,run['config_hash'])
            payload.update(binding=binding,portable_reconstruction=True,synthetic=smoke)
            if score>best:
                best=score
                trainer.atomic_torch_save(dict(payload,source_validation_dice=best),output/'best.pt')
        trace.append(tick)
        if i%interval==0:
            rng=torch.cuda.get_rng_state() if device.type=='cuda' else torch.mps.get_rng_state() if device.type=='mps' else None
            trainer.atomic_torch_save(dict(payload,draw=draw.state(),cpu_rng=torch.get_rng_state(),accelerator_rng=rng,
                                           trace=trace,best=best),output/'resume.pt')
            trainer.write_json(output/'training.json',trace)
        if i==stop_at and smoke:
            return
        if i==updates:
            trainer.atomic_torch_save(payload,output/'final.pt')
    print(json.dumps(dict(mode='synthetic' if smoke else 'portable_rerun',updates=updates,resumed_from=current)))


def load(run,path,device,smoke=False):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('config_hash')!=run['config_hash'] or int(payload['training_seed'])!=int(run['training_seed']):
        raise ValueError('Checkpoint/run binding mismatch')
    if payload.get('synthetic',False)!=smoke:
        raise ValueError('Synthetic and historical inputs cannot be mixed')
    model=build_model(run['model'],int(run['training_seed']))
    model.load_state_dict(payload['model_state_dict'],strict=True)
    print(json.dumps(dict(loaded=run['run_id'],update=int(payload['update']),device=device.type)))
    return model.to(device),payload


def evaluate(run,path,rows,dataset,out,device,smoke=False):
    model,payload=load(run,path,device,smoke)
    if payload.get('source_validation_dice') is None:
        raise ValueError('Historical testing requires the source validation winner')
    picked={}
    for row in rows:
        if row['split']=='test':
            picked.setdefault(row['image_identity_sha256'],row)
    selected=[picked[h] for h in sorted(picked)]
    data=ManifestDataset(selected,dataset,'test',False,int(run['training_seed']))
    results=trainer.validate_original_space(model,data,device,out)
    grouped={}
    for row,score in zip(selected,results,strict=True):
        key=row['subject_id'] if dataset=='SMART-OM' else row['image_identity_sha256']
        if not key:
            raise ValueError('Cannot form analysis units')
        grouped.setdefault(key,[]).append(score)
    fields=['dice','iou','precision','recall','assd_px','hd95_px','assd_normalized_diagonal','hd95_normalized_diagonal']
    def avg(values):
        finite=[v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(finite)) if finite else None
    unit_scores={metric:[avg(r[metric] for r in items) for items in grouped.values()] for metric in fields}
    report=dict(source_run=run['run_id'],target=dataset,images=len(results),units=len(grouped),
                analysis_unit='patient' if dataset=='SMART-OM' else 'unique_image_identity',
                empty_images=sum(row['empty_prediction_failure'] for row in results),
                zero_dice_images=sum(row['dice']==0 for row in results),
                calculable_images={m:sum(row[m] is not None for row in results) for m in fields},
                unit_means={k:avg(vals) for k,vals in unit_scores.items()},threshold=0.5,
                precision=trainer.precision_for_device(device),synthetic=smoke,
                checkpoint_sha256=sha256_file(path),update=payload['update'])
    trainer.write_json(out/'evaluation.json',report)
    print(json.dumps({k:report[k] for k in ['target','images','units','synthetic']}))


def exercise(out,device,run):
    sys.path.insert(0,str(ROOT/'major_revision/stage_r2/tests'))
    from smoke_pipeline import make_record
    rows=[]
    for i,role in enumerate(['train','validation','test']):
        r=make_record(out,run['dataset'],i+1,0,f'synthetic-{i}' if run['dataset']=='SMART-OM' else None)
        rows.append(dict(r,subject_id=r['patient_id'],split=role,image_identity_sha256=r['file_sha256']))
    train(run,rows,out,device,True,stop_at=1)
    train(run,rows,out,device,True,True)
    evaluate(run,out/'best.pt',rows,run['dataset'],out/'test',device,True)
    load(run,out/'final.pt',device,True)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['inspect','exercise','train','evaluate'])
    p.add_argument('--run',required=True,help='ID in configs/historical_runs.csv')
    p.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu')
    p.add_argument('--manifests',type=Path)
    p.add_argument('--authorization',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--c3-target',choices=['SMART-OM','OralTriD'])
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    reg={r['run_id']:r for r in read_csv(ROOT/'configs/historical_runs.csv')}
    if args.run not in reg:
        p.error('Unknown run ID')
    run=reg[args.run]
    device=torch.device(args.device)
    precision(device)
    if args.operation in ['inspect','evaluate'] and (not args.checkpoint or not args.checkpoint.is_file()):
        p.error('Checkpoint file required')
    if args.operation=='inspect':
        load(run,args.checkpoint,device)
        return
    if args.output is None or args.output.resolve().is_relative_to(ROOT):
        p.error('Output must be outside the release tree')
    if args.resume and args.operation!='train':
        p.error('Only training can resume')
    if args.operation=='exercise':
        args.output.mkdir(mode=0o700)
        exercise(args.output.resolve(),device,run)
        return
    if not args.authorization or not args.manifests:
        p.error('Approved inputs and manifests are required')
    action='train' if args.operation=='train' else 'inference'
    for dataset in {run['dataset'],args.c3_target or run['dataset']}:
        require_operation(dataset,action,args.authorization)
    seed=run['split_seed']
    tag={'A-I':'smart_ai','A-P':'smart_ap','B-R':'oraltrid_br','B-G':'oraltrid_bg','B-D':'oraltrid_bd'}[run['protocol']]
    target=run['dataset']
    if args.c3_target:
        if action!='inference' or run['protocol'] not in ['A-P','B-D']:
            p.error('C3 requires an A-P or B-D source and evaluation mode')
        target=args.c3_target
        tag='C3_smart' if target=='SMART-OM' else 'C3_oraltrid'
    name=f'{tag}_seed{seed}.csv'
    audit=json.loads((args.manifests/'report.json').read_text())
    expected=json.loads((ROOT/'rebuild/expected_all_protocols.json').read_text())
    if audit['status']!='VERIFIED' or audit[name]['semantic_sha256']!=expected[name]:
        raise ValueError('Unverified manifest')
    def verified(name):
        file=args.manifests/name
        if sha256_file(file)!=audit[name]['file_sha256']:
            raise ValueError('Manifest changed after reconstruction')
        return read_csv(file)
    rows=verified(name)
    if target=='OralTriD' and action=='inference':
        refs={r['image_identity_sha256']:r for r in verified(f'reference_seed{seed}.csv')}
        if set(refs)!={r['image_identity_sha256'] for r in rows if r['split']=='test'}:
            raise ValueError('Common-reference identity mismatch')
        for r in rows:
            if r['split']=='test':
                r.update(refs[r['image_identity_sha256']])
    if not args.resume:
        args.output.mkdir(mode=0o700)
    if action=='train':
        train(run,rows,args.output,device,resume=args.resume)
    else:
        evaluate(run,args.checkpoint,rows,target,args.output,device)


if __name__=='__main__':
    main()
