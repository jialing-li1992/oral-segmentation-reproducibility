"""Exercise the portable checks without access to any real records."""
from pathlib import Path
import csv
import json
import os
import subprocess
import sys
import numpy as np
import torch
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'D0_experiment_freeze'))
from src.models import build_model
from src.metrics import calculate_metrics


@pytest.mark.parametrize('name',['U-Net','Attention U-Net','DeepLabV3+','SegNet','SegFormer MiT-B0'])
def test_model(name):
    torch.set_num_threads(1)
    m=build_model(name,101).eval()
    with torch.no_grad():
        result=m(torch.zeros(1,3,64,64))
    assert result.shape==(1,1,64,64) and torch.isfinite(result).all()


def test_missing_prediction():
    r=calculate_metrics(np.ones((4,5)),np.zeros((4,5)))
    assert r['dice']==r['iou']==0 and r['empty_prediction_failure']
    assert r['precision'] is None and r['assd_px'] is None and r['hd95_px'] is None


def test_known_distance():
    ref=np.zeros((3,4))
    pred=ref.copy()
    ref[1,1]=pred[1,2]=1
    r=calculate_metrics(ref,pred)
    assert r['assd_px']==r['hd95_px']==1
    assert r['assd_normalized_diagonal']==r['hd95_normalized_diagonal']==.2


def test_sources():
    def read(name):
        with (ROOT/'configs'/name).open() as f:
            return list(csv.DictReader(f))
    runs=read('historical_runs.csv')
    evaluations=read('historical_c3.csv')
    assert len(runs)==95 and len(evaluations)==60
    assert len({r['run_id'] for r in runs})==95
    for v in evaluations:
        r,=[r for r in runs if r['run_id']==v['source_run_id']]
        assert r['dataset']==v['source_dataset'] and r['protocol'] in ['A-P','B-D']
        assert r['model']==v['model'] and r['training_seed']==v['training_seed']
        assert r['split_seed']==v['source_split_seed']=='11'


@pytest.mark.parametrize('script,args,fragment',[
    ('rebuild/all_protocols.py',['--data-root','missing','--output','temporary'],'Missing input directory'),
    ('scripts/recalculate.py',['--scores','missing','--output','temporary'],'Missing restricted input'),
    ('scripts/historical.py',['inspect','--run','C1_AP_UNET_SPLIT11_TRAIN101'],'Checkpoint file required'),
    ('scripts/historical.py',['train','--run','unknown'],'Unknown run ID')])
def test_missing(tmp_path,script,args,fragment):
    p=subprocess.run([sys.executable,'-B',str(ROOT/script),*args],cwd=tmp_path,capture_output=True,text=True)
    assert p.returncode==2 and fragment in p.stderr
    assert not (tmp_path/'temporary').exists()
