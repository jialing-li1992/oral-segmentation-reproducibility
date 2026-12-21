"""Independent, standard-library checks of the shareable source extension tables."""
from pathlib import Path
from collections import Counter
from statistics import fmean, stdev
from itertools import product
import argparse, csv, hashlib, json, math

ROOT=Path(__file__).resolve().parent
S,O='SMART-OM','OralTriD'
SEEDS=('101','202','303')
ARMS={'AP_LABEL':(S,60,28),'AP_MIX':(S,60,49),'BD_LABEL':(O,154,None),'BD_MIX':(O,154,None),'BD_REPLACE':(O,447,None)}
DENOM={(S,'LABEL'):(21,15),(S,'FULL'):(26,16),(O,'LABEL'):(57,57),(O,'FULL'):(160,160)}
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(test,msg):
    if not test:raise ValueError(msg)
def verify(root=ROOT):
    manifest=root/'SOURCE_SHA256SUMS.txt'
    if manifest.exists():
        lines=[line.split(None,1) for line in manifest.read_text().splitlines()]
        check(len(lines)==len({k for h,k in lines}),'Repeated checksum entry')
        for h,k in lines:
            check(Path(k).name==k and (root/k).is_file() and sha(root/k)==h,'Changed package member')
    audit=json.loads((root/'EXTENSION_CHECKS.json').read_text())
    expected={'new_fits':15,'new_score_rows':5580,'reused_fits':3,'reused_score_rows':1116,'draws':5000,'bootstrap_seed':20260927,'primary_evaluations':30,'final_evaluations':30,'prior_control_evaluations_each_checkpoint':6,'status':'PASS'}
    check(all(audit[k]==v for k,v in expected.items()),'Inconsistent design counts or audit status')
    check(0<=audit['mask_dice_max_error']<1e-12 and 0<=audit['independent_max_abs_error_pp']<1e-9,'Recorded verification exceeded tolerance')
    fit=read(root/'EXTENSION_FIT_SUMMARY.csv')
    check(len(fit)==15 and {(r['arm'],r['seed']) for r in fit}==set(product(ARMS,SEEDS)),'Missing or duplicate fit')
    for r in fit:
        src,n,p=ARMS[r['arm']]
        check(r['source']==src and int(r['train_images'])==n and r['patients']==(str(p) if p else 'UNKNOWN'),'Wrong training scope')
        check(int(r['updates'])==6000 and int(r['draws'])==48000 and int(r['selected_step']) in range(100,6001,100),'Budget or selection step')
        check(0<=float(r['final_validation_pct'])<=float(r['peak_validation_pct'])<=100,'Validation range')
        check(int(r['replaced_slots'])==(107 if r['arm']=='BD_REPLACE' else 0),'Replacement count')
    tests=0;worst=0.0
    def equal(actual,expected):
        nonlocal tests,worst
        err=abs(float(actual)-float(expected))
        check(err<=1e-9,'Arithmetic disagreement')
        tests+=1;worst=max(worst,err)
    for cp in ('best','final'):
        rows=read(root/f'EXTENSION_DICE_{cp.upper()}.csv')
        index={(r['source'],r['target'],r['subset'],r['intervention_arm'],r['seed']):r for r in rows}
        combos={(source,t,sub,('AP_LABEL' if source==S else 'BD_LABEL')) for source in [S,O] for t,sub in DENOM}
        combos.update((O,t,'FULL','BD_REPLACE') for t in [S,O])
        check(len(rows)==len(index)==40 and set(index)=={(*k,seed) for k in combos for seed in (*SEEDS,'pooled')},'Incomplete analysis matrix')
        for key in sorted(combos):
            src,t,sub,arm=key
            ps=[index[key+(s,)] for s in SEEDS]
            pooled=index[key+('pooled',)]
            for z in [*ps,pooled]:
                check(z['checkpoint']==cp and z['domain']==('within' if src==t else 'transfer'),'Wrong checkpoint or direction')
                check((int(z['images']),int(z['units']))==DENOM[t,sub] and z['unit']==('patient' if t==S else 'image'),'Wrong sampling denominator')
                replacement=arm=='BD_REPLACE'
                check(z['comparison']==('REPLACE_MINUS_ORIGINAL' if replacement else 'LABEL_MINUS_MIX'),'Comparison')
                check(z['control_arm']==('BD_ORIGINAL' if replacement else arm.replace('LABEL','MIX')),'Comparator')
                check(0<=float(z['control_pct'])<=100 and 0<=float(z['intervention_pct'])<=100,'Absolute score')
                equal(z['difference_pp'],float(z['intervention_pct'])-float(z['control_pct']))
                for prefix in ['control_','intervention_','']:
                    lo,hi=[float(z[prefix+k]) for k in ['lo95','hi95']]
                    check((0 if prefix else -100)<=lo<=hi<=100,'Invalid percentile limits')
            for mean_field,sd_field in [('control_pct','control_seed_sd'),('intervention_pct','intervention_seed_sd'),('difference_pp','seed_sd')]:
                v=[float(z[mean_field]) for z in ps]
                check(all(z[sd_field]=='' for z in ps),'Single-seed SD present')
                equal(pooled[mean_field],fmean(v));equal(pooled[sd_field],stdev(v))
    check(tests==200,'Arithmetic coverage')
    return dict(status='PASS',fits=15,checkpoints=2,aggregate_rows=80,arithmetic_checks=tests,max_abs_error_pp=worst,
        scope='Aggregate values, pooled means, seed SDs, interval ordering and denominators. Reconstructing bootstrap limits requires authorized unit scores.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',type=Path,default=ROOT)
    print(json.dumps(verify(p.parse_args().tables),indent=2))
