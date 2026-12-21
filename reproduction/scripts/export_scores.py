"""Create a restricted, ordinal-key replay candidate from approved local archives."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ['Dice','IoU','Precision','Recall','ASSD_pixels','HD95_pixels','ASSD_normalized','HD95_normalized']
C = ['dice','iou','empty_failure','assd','hd95','assd_normalized','hd95_normalized','precision','recall']


def export(d2,verify,inputs,out):
    images=pd.read_parquet(d2/'intermediate/ALL_IMAGE_LEVEL_METRICS.parquet')
    fixed=pd.read_parquet(d2/'tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet')
    original=images[(images.contribution=='C2') & (images.split_seed!=11)]
    key=['run_id','image_identity_sha256']
    if len(images)!=16850 or len(fixed)!=1908 or set(fixed.set_index(key).index)!=set(original.set_index(key).index):
        raise ValueError('Unexpected historical run or reference coverage')
    def write(frame, name):
        frame.to_csv(out/name,index=False)
    # 保持有限次重采样依赖的确定性排序，只在同一分析和划分内连接。
    ranks={}
    for (c,s,t),frame in images.groupby(['contribution','split_seed','target_dataset']):
        ranks[c,s,t]={x:i for i,x in enumerate(sorted(set(frame.case_id)))}
        images.loc[frame.index,'case_rank']=frame.case_id.map(ranks[c,s,t])
        images.loc[frame.index,'image_rank']=frame.image_identity_sha256.map(
            {x:i for i,x in enumerate(sorted(set(frame.image_identity_sha256)))})
    for k in ['case_rank','image_rank']:
        images[k]=images[k].astype(int)
    earlier=images[(images.contribution=='C2') & (images.split_seed!=11)]
    write(earlier.groupby(['model','protocol','split_seed'],as_index=False)[M].mean(),'original_means.csv')
    updated=images.set_index(key)
    cols=M+['empty_prediction_failure']
    # 整行替换，避免仅更新非缺失值。
    updated.loc[fixed.set_index(key).index,cols]=fixed.set_index(key)[cols]
    updated=updated.reset_index()
    write(updated[['contribution','model','protocol_or_direction','split_seed','training_seed','case_rank',
                   'image_rank','aggregation_unit']+cols],'historical.csv')
    alts=pd.read_csv(d2/'tables/C2_REFERENCE_VERSION_SENSITIVITY.csv', float_precision='round_trip')
    alts=alts[alts.split_seed==11].copy()
    alts['case_rank']=alts.image_identity_sha256.map(ranks['C2',11,'OralTriD'])
    if alts.case_rank.isna().any():
        raise ValueError('Alternate references do not bind to the split')
    write(alts[['model','protocol','training_seed','case_rank','reference_Dice','reference_IoU','alternate_Dice','alternate_IoU']],
          'alternates.csv')
    records=[]
    for name in ('base','extra'):
        block=json.loads((verify/(name+'.json')).read_text())
        if block['meta']['program_sha256']!=hashlib.sha256((verify/'validate_masks.py').read_bytes()).hexdigest():
            raise ValueError('Independent score implementation changed')
        for fname,sha in block['meta']['scores'].items():
            matching=[p/fname for p in inputs if (p/fname).exists()]
            if len(matching)!=1 or hashlib.sha256(matching[0].read_bytes()).hexdigest()!=sha:
                raise ValueError('Score archive mismatch')
        for dims,values in block['values']:
            ex,cp,model,seed,arm,index,version=dims
            records.append([ex,cp,model,seed,arm,index,version,int(index in block['groups'][ex])]+values)
    if len(records)!=8664:
        raise ValueError('Controlled grid incomplete')
    write(pd.DataFrame(records, columns=['experiment','checkpoint','model','seed','arm','case_rank','version','registered']+C),
          'controlled.csv')
    print(json.dumps({'historical':len(images),'fixed_reference_substitutions':len(fixed),'controlled':len(records),
                      'alternate_pairs':len(alts),'scope':'RESTRICTED_ORDINAL_REPLAY'}))


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--d2',required=True,type=Path)
    p.add_argument('--verify',required=True,type=Path)
    p.add_argument('--inputs',required=True,nargs=2,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if any(a.output.resolve().is_relative_to(path.resolve()) for path in [ROOT,a.d2,a.verify,*a.inputs]):
        p.error('Use a secure output outside the source and release trees')
    a.output.mkdir(mode=0o700)
    export(a.d2,a.verify,a.inputs,a.output)
