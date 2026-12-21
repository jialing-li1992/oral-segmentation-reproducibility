"""Verify reconstructed partition checksums, exposure counts and shared patients (Table S4)."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def audit(folder):
    record=json.loads((folder/'report.json').read_text())
    expected=json.loads((ROOT/'rebuild/expected_all_protocols.json').read_text())
    for name,sha in expected.items():
        if record[name]['semantic_sha256']!=sha or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=record[name]['file_sha256']:
            raise ValueError(f'Manifest digest mismatch: {name}')
    overlap=[]
    for seed in (11,23,37):
        patients=[]
        pair=[]
        for protocol in ['A-I','A-P']:
            prefix='smart_ai' if protocol=='A-I' else 'smart_ap'
            data=read(folder/f'{prefix}_seed{seed}.csv')
            train,val,test=([r for r in data if r['split']==role] for role in ['train','validation','test'])
            a,b,c=({r['subject_id'] for r in group} for group in [train,val,test])
            patients.append(c)
            if protocol=='A-P' and (a&b or a&c or b&c):
                raise ValueError('A-P patient overlap')
            n=sum(r['subject_id'] in a for r in test)
            unique={r['image_identity_sha256']:r['subject_id'] for r in test}
            x=sum(u in a for u in unique.values())
            v=sum(u in a|b for u in unique.values())
            pair.append(dict(protocol=protocol,split_seed=seed,train_record_N=len(train),validation_record_N=len(val),
                test_record_image_N=len(test),train_patient_N=len(a),validation_patient_N=len(b),test_patient_N=len(c),
                train_validation_patient_overlap_N=len(a&b),train_test_patient_overlap_N=len(a&c),
                validation_test_patient_overlap_N=len(b&c),train_exposed_test_record_image_N=n,
                frozen_record_image_train_exposure_rate=round(n/len(test),8),unique_test_image_N=len(unique),
                train_exposed_unique_test_image_N=x,unique_image_train_exposure_rate=x/len(unique),
                patient_train_exposure_rate=len(a&c)/len(c),trainval_exposed_unique_test_image_N=v,
                unique_image_trainval_exposure_rate=v/len(unique)))
        for row in pair:
            row.update(shared_test_patient_N_AI_AP=len(patients[0]&patients[1]),union_test_patient_N_AI_AP=len(patients[0]|patients[1]))
            overlap.append(row)
        ref={r['image_identity_sha256'] for r in read(folder/f'reference_seed{seed}.csv')}
        for protocol in ['br','bg','bd']:
            data=read(folder/f'oraltrid_{protocol}_seed{seed}.csv')
            a,b,c=({r['image_identity_sha256'] for r in data if r['split']==k} for k in ('train','validation','test'))
            if c!=ref or (protocol!='br' and (a&b or a&c or b&c)):
                raise ValueError('OralTriD test identity mismatch or unexpected overlap')
    archived=read(next((ROOT/'supplement').glob('TableS4_*.csv')))
    errors=[]
    for row in overlap:
        expected,=[r for r in archived if r['protocol']==row['protocol'] and int(r['split_seed'])==row['split_seed']]
        errors.extend(abs(v-float(expected[k])) for k,v in row.items() if k!='protocol')
    if max(errors)>1e-10:
        raise ValueError('Patient overlap or exposure count mismatch')
    print(json.dumps({'status':'VERIFIED','partition_and_reference_files':24,'TableS4_fields':len(errors),
                      'max_absolute':max(errors),'TableS4':overlap},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifests',type=Path,required=True)
    audit(p.parse_args().manifests)
