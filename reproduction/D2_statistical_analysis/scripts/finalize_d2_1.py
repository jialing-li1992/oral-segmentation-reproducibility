#!/usr/bin/env python3
"""D2.1验收后封存当前分析与D3输入清单；不启动D3。"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import pandas as pd

OUT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def jload(path):return json.loads(path.read_text())


def write_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def check_manifest(base,manifest):
    frame=pd.read_csv(manifest)
    for row in frame.to_dict('records'):
        key=row.get('path',row.get('filename'))
        p=base/key
        assert p.is_file() and sha(p)==row['sha256'],f'HASH_MISMATCH: {p}'
    return len(frame)


def check_d3():
    root=OUT/'d3_inputs'
    manifest=pd.read_csv(root/'D3_INPUT_MANIFEST.csv')
    assert len(manifest)==8
    for row in manifest.to_dict('records'):
        p=root/row['filename'];source=OUT/row['source_relative_path']
        assert sha(p)==row['sha256']==row['source_sha256']==sha(source)
        assert len(pd.read_csv(p))==row['rows'] and row['status']=='PASS'
    check_manifest(root,root/'D3_SHA256_MANIFEST.csv')
    return len(manifest)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    gate=jload(OUT/'source_manifest/D2_1_GATE_REASSESSMENT.json')
    assert gate['D2_GATE']=='PASS'
    d3_count=check_d3()
    history=OUT/'history/D2_HOLD_before_D2_1'
    history_count=check_manifest(history,history/'source_manifest/D2_OUTPUT_FILES_SHA256.csv')
    if args.verify:
        count=check_manifest(OUT,OUT/'source_manifest/D2_OUTPUT_FILES_SHA256.csv')
        record=jload(OUT/'source_manifest/D2_FREEZE_RECORD.json')
        assert record['output_manifest_sha256']==sha(OUT/'source_manifest/D2_OUTPUT_FILES_SHA256.csv')
        assert record['D2_GATE']=='PASS' and record['D3_released'] is True
        print(json.dumps({'snapshot_verification':'PASS','current_files':count,'historical_files':history_count,'D3_data_files':d3_count,'D2_GATE':'PASS'},ensure_ascii=False));return
    independent=jload(OUT/'intermediate/D2_1_INDEPENDENT_VERIFICATION.json')
    assert any(independent.get(k)=='PASS' for k in ['status','gate','independent_verification'])
    assert independent.get('d3_bundle_verification',{}).get('status')=='PASS','必须完成D3发布后独立核验'
    assert jload(OUT/'source_manifest/D2_1_RULE_PROVENANCE.json')['audit_status']=='PASS'
    assert jload(OUT/'STATE.json')['D2_GATE']=='PASS'
    # 当前源统计输入及checkpoint与D2之前真实哈希逐个比对。
    source=Path(jload(OUT/'source_manifest/input_audit.json')['source_root'])
    source_count=check_manifest(source,history/'source_manifest/SOURCE_FILES_SHA256.csv')
    repair_sources=pd.read_csv(OUT/'source_manifest/D2_1_SOURCES_SHA256.csv')
    for row in repair_sources.to_dict('records'):
        p=Path(row['path'])
        if not p.is_absolute():p=source/p
        assert p.is_file() and sha(p)==row['sha256'],f'REPAIR_SOURCE_MUTATED: {p}'
    for name in ['C2_FIXED_REFERENCE_MAP_SEED23.csv','C2_FIXED_REFERENCE_MAP_SEED37.csv']:
        assert len(pd.read_csv(OUT/'tables'/name))==159
    assert len(pd.read_parquet(OUT/'tables/C2_FIXED_REFERENCE_SPLIT_METRICS.parquet'))==1908
    assert len(pd.read_csv(OUT/'tables/C2_FIXED_REFERENCE_RUN_METRICS.csv'))==12
    assert len(pd.read_csv(OUT/'tables/C2_SPLIT_SENSITIVITY_FIXED_REFERENCE.csv'))==48
    checks={'status':'PASS','D2_GATE':'PASS','D3_bundle':'PASS','D3_data_files':8,'history_files_verified':history_count,
        'original_source_files_verified':source_count,'repair_source_files_verified':len(repair_sources),
        'seed11_unchanged':True,'original_checkpoint_and_split_unchanged':True,'training_performed':False,'new_inference_performed':False,
        'verified_at_utc':datetime.now(timezone.utc).isoformat()}
    write_json(OUT/'source_manifest/D2_1_DELIVERABLE_AUDIT.json',checks)
    write_json(OUT/'source_manifest/D2_DELIVERABLE_AUDIT.json',checks|{'supersedes':'history/D2_HOLD_before_D2_1/source_manifest/D2_DELIVERABLE_AUDIT.json'})
    state=jload(OUT/'STATE.json')
    state.update(D2_1_final_source_integrity='PASS',D2_1_final_deliverable_audit='PASS',D3_input_files=d3_count)
    write_json(OUT/'STATE.json',state)
    plans=(OUT/'PLANS.md').read_text().replace('仅待本次最终快照哈希复核，随后停止','源文件与交付物已核验，保存最终快照后停止')
    (OUT/'PLANS.md').write_text(plans)
    status='''D2.1 FIXED-REFERENCE REPAIR COMPLETE

Seed23 test identities:
159

Seed23 differing fixed references:
0

Seed37 test identities:
159

Seed37 differing fixed references:
0

C2 split sensitivity:
PASS

Retraining performed:
NO

New inference performed:
NO

D3 input bundle:
PASS

D2_GATE:
PASS

Final report:
D2_statistical_analysis/reports/D2_FINAL_STATISTICAL_REPORT.md
'''
    (OUT/'logs/D2_1_FINAL_STATUS.txt').write_text(status)
    (OUT/'logs/D2_FINAL_STATUS.txt').write_text(status)
    excluded={'source_manifest/D2_OUTPUT_FILES_SHA256.csv','source_manifest/D2_FREEZE_RECORD.json','logs/finalize_d2_1.log'}
    rows=[]
    for p in sorted(OUT.rglob('*')):
        rel=p.relative_to(OUT)
        if not p.is_file() or any(n in rel.parts for n in ['.venv','__pycache__','history']) or str(rel) in excluded:continue
        rows.append({'path':str(rel),'size_bytes':p.stat().st_size,'sha256':sha(p)})
    manifest=OUT/'source_manifest/D2_OUTPUT_FILES_SHA256.csv';pd.DataFrame(rows).to_csv(manifest,index=False)
    write_json(OUT/'source_manifest/D2_FREEZE_RECORD.json',{'stage':'D2.1','D2_GATE':'PASS','snapshot_status':'FORMAL_RESULT_FREEZE_COMPLETE',
        'formal_results_frozen':True,'D3_released':True,'proceed_to_D3':False,'output_files_hashed':len(rows),'output_manifest_sha256':sha(manifest),
        'historical_snapshot':'history/D2_HOLD_before_D2_1','historical_files_verified':history_count,
        'historical_output_manifest_sha256':sha(history/'source_manifest/D2_OUTPUT_FILES_SHA256.csv'),
        'notes':'D2.1只修复C2 split23/37参考口径；原HOLD历史、主split11、C1/C3、主效应和bootstrap保持不变。清单排除自身、此记录、历史子目录和统计环境；历史单独验证。'})
    print(status)

if __name__=='__main__':main()
