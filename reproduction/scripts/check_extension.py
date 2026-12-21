"""无需原图的附加划分汇总一致性检查。"""
import csv,itertools,math,argparse
from pathlib import Path
def require(ok,label):
    if not ok:raise ValueError(label)
def audit(folder):
    def read(k):
        with (folder/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    def get(k,fields):
        rows=read('C3_ADDITIONAL_'+k)
        d={tuple(r[h] for h in fields.split()):r for r in rows}
        require(len(d)==len(rows),'Duplicate in '+k)
        return d
    S,O='SMART-OM','OralTriD';models=['U-Net','SegFormer MiT-B0'];seeds=['11','23','37'];ts=[S,O]
    levels=get('FULL_METRICS','model target split_seed source metric')
    failures=get('FAILURE_COUNTS','model target split_seed source')
    effects=get('FIXED_TARGET_EFFECTS','model target split_seed metric')
    boot=get('BOOTSTRAP_RESULTS','model target split_seed metric')
    dice=get('SPLIT_COMPARISON','model target split_seed')
    ranges=get('DIRECTION_STABILITY','model target')
    require(list(map(len,[levels,failures,effects,boot,dice,ranges]))==[192,24,96,96,12,4],'Incomplete grid')
    def eq(a,b):require(math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-11),f'Mismatch {a} versus {b}')
    metrics='dice iou precision recall assd hd95 normalized_assd normalized_hd95'.split()
    for m,t in itertools.product(models,ts):
        src=O if t==S else S
        v=[]
        for seed in seeds:
            key=m,t,seed;within=failures[key+(t,)];cross=failures[key+(src,)]
            n=26 if t==S else 160 if seed=='11' else 159
            u=16 if t==S else n
            def common(r):
                eq(r['training_seed'],101);eq(r['images'],n);eq(r['units'],u)
                require(r['unit']==('patient' if t==S else 'unique_image_identity'),'Unit mismatch')
            for f in (within,cross):
                common(f);e=int(f['empty_prediction_N'])
                eq(f['empty_prediction_rate'],e/n)
                require(0<=e<=int(f['zero_dice_N'])<=n,'Failure count')
                for k in ('assd_defined','hd95_defined','precision_defined'):eq(f[k],n-e)
            for j,k in enumerate(metrics):
                r=effects[key+(k,)];b=boot[key+(k,)];common(r);common(b)
                require((r['within_source'],r['cross_source'])==(t,src),'Direction')
                for name,h in [('within',t),('cross',src)]:
                    z=levels[key+(h,k)];f=failures[key+(h,)];common(z)
                    eq(z['estimate'],r[name]);eq(z['finite_units'],b['finite_units_'+name])
                    eq(z['finite_images'],n if k in ['dice','iou','recall'] else f['assd_defined'])
                    require(float(z['ci_low'])<=float(z['ci_high']) and z['run_id']==f['run_id'],'Level interval or key')
                eq(float(r['cross'])-float(r['within']),r['effect_raw'])
                for field in ['ci_low','ci_high','valid_replicates','replicates','bootstrap_seed']:eq(r[field],b[field])
                eq(r['replicates'],5000);eq(r['bootstrap_seed'],20260927)
                require(0<int(r['valid_replicates'])<=5000 and float(r['ci_low'])<=float(r['ci_high']),'Invalid bootstrap')
                for col,pp in [('effect_raw','effect_pp'),('ci_low','ci_low_pp'),('ci_high','ci_high_pp')]:
                    if j<4:eq(100*float(r[col]),r[pp])
                    else:require(r[pp]=='','Distance scale')
                if j==0:
                    q=dice[key];require(all(q[field]==x for field,x in r.items()),'Display mismatch')
                    eq(q['empty_within'],within['empty_prediction_N']);eq(q['empty_cross'],cross['empty_prediction_N']);v.append(float(q['effect_pp']))
            eq(ranges[m,t]['split'+seed+'_pp'],v[-1])
        for field,x in [('min_pp',min(v)),('max_pp',max(v)),('span_pp',max(v)-min(v)),('negative',sum(y<0 for y in v)),('positive',sum(y>0 for y in v)),('reversals_vs_11',sum(y*v[0]<0 for y in v[1:]))]:eq(ranges[m,t][field],x)
    print('Consistent aggregate cells: 24 evaluations, 192 levels, 96 paired contrasts, 12 Dice summaries. No case resampling performed.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Check the six extension tables');p.add_argument('folder',type=Path)
    audit(p.parse_args().folder)
