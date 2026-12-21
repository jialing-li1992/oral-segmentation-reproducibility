"""Strictly load all archived validation winners on the CPU, without inference."""
from pathlib import Path
import argparse
import csv
import json
import gc
import torch
from historical import ROOT, read_csv, build_model


def check(archive):
    torch.set_num_threads(1)
    rows=read_csv(ROOT/'configs/historical_runs.csv')
    if len(rows)!=95:
        raise ValueError('Expected 95 runs')
    report=[]
    for r in rows:
        target=archive/'experiments'/r['contribution']/r['protocol'].replace('-','_')/r['run_id']
        checkpoint=target/'checkpoint/best_validation_dice.pt'
        data=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if data['config_hash']!=r['config_hash'] or data['training_seed']!=int(r['training_seed']):
            raise ValueError('Wrong run binding: '+r['run_id'])
        scores=read_csv(target/'training_log.csv')
        validation=read_csv(target/'validation_log.csv')
        if [int(s['step']) for s in scores]!=list(range(1,6001)) or [int(s['step']) for s in validation]!=list(range(100,6001,100)):
            raise ValueError('Incomplete update sequence: '+r['run_id'])
        chosen=max(validation,key=lambda s:float(s['validation_Dice']))
        if data['update']!=int(chosen['step']) or abs(data['source_validation_dice']-float(chosen['validation_Dice']))>1e-10:
            raise ValueError('Checkpoint selection drift: '+r['run_id'])
        net=build_model(r['model'],data['training_seed'])
        net.load_state_dict(data['model_state_dict'],strict=True)
        report.append({'run_id':r['run_id'],'update':data['update'],'strict_load':True})
        del net,data,scores
        gc.collect()
    print(json.dumps(dict(status='VERIFIED',runs=len(report),checkpoints=report),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    check(p.parse_args().archive)
