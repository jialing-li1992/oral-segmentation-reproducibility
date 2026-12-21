"""训练侧独立审计，校验每次提交的参数、配对计划及选点。"""
import csv,hashlib,sys,math,json,random,itertools
from pathlib import Path
from statistics import mean
import torch,numpy as np
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/'04_training'),str(R/'03_weight_mapping')]
from core.models import build_model
from mapping import load_encoder,APPROVED,ROOTS
F=R/'04_training/real'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def planned(seed,n):
    a,b=random.Random(seed),random.Random(seed);rows=[]
    while len(rows)<48000:
        order=list(range(n));a.shuffle(order)
        for i in order:rows.append([i,dict(horizontal_flip=b.random()<.5,rotation_degrees=b.uniform(-15.,15.),brightness_factor=b.uniform(.85,1.15),contrast_factor=b.uniform(.85,1.15))])
    return hashlib.sha256(json.dumps(rows[:48000],separators=(',',':')).encode()).hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def one(r):
    name=r['run_id'];d=F/name;arch=r['architecture'];seed=int(r['seed'])
    info=json.loads((d/'initial.json').read_text());done=json.loads((d/'done.json').read_text())
    cfg=R/'01_protocol/FROZEN_CONFIGS'/(name+'.json')
    assert done['config_sha256']==r['config_sha256']==sha(cfg)
    assert info['config']==json.loads(cfg.read_text())
    model=build_model(info['config']['model'],seed)
    if r['init']=='PRETRAINED':
        load_encoder(model,arch,R/'02_pretrained_weights'/('mit-b0.bin' if arch=='SEGFORMER' else 'resnet50-11ad3fa6.pth'))
    init=load(d/'initial.pt')
    assert init['plan']==info['sampling_sha256']==planned(seed,162 if r['protocol']=='A-P' else 448)
    assert all(torch.equal(v,init['model'][k]) for k,v in model.state_dict().items())
    train=read(d/'training.csv');val=read(d/'validation.csv')
    assert [int(z['step']) for z in train]==list(range(1,6001))
    assert [int(z['step']) for z in val]==list(range(100,6001,100))
    for i,z in enumerate(train,1):
        lr=i*1e-6 if i<=300 else 1e-6+.5*.000299*(1+math.cos(math.pi*(i-300)/5700))
        assert abs(float(z['lr'])-lr)<1e-15 and int(z['draws'])==i*8
        assert all(math.isfinite(float(z[k])) for k in ('loss','bce','soft_dice_loss','gradient_norm_max'))
        assert abs(float(z['loss'])-(float(z['bce'])+float(z['soft_dice_loss']))/2)<1e-5
    best=max(val,key=lambda z:float(z['dice']))
    assert int(best['step'])==done['best_step'] and float(best['dice'])==done['best_validation']
    enc=[k for k,v in model.named_parameters() if k.split('.')[0] in ROOTS[arch]]
    for tag,step in [('best',done['best_step']),('final',6000)]:
        path=d/(tag+'.pt');assert sha(path)==done[tag+'_sha256']
        obj=load(path);model.load_state_dict(obj['model'],strict=True)
        assert obj['info']==info and obj['step']==obj['scheduler']['step']==step and obj['cursor']==step*8
        assert all(torch.isfinite(v).all() for v in obj['model'].values())
        assert any(not torch.equal(obj['model'][k],init['model'][k]) for k in enc)
        assert len(obj['optimizer']['state'])==len(list(model.parameters()))
        assert all(x['step'].item()==step for x in obj['optimizer']['state'].values())
        assert all(torch.isfinite(v).all() for x in obj['optimizer']['state'].values() for v in x.values())
        assert len(obj['training'])==step and len(obj['validation'])==step//100
        assert set(obj['rng'])=={'torch_cpu','torch_mps','python','numpy'}
        del obj
    return dict(run_id=name,architecture=arch,source=r['source'],seed=seed,init=r['init'],steps=len(train),draws=int(train[-1]['draws']),validations=len(val),first_validation=float(val[0]['dice']),best_step=done['best_step'],best_validation=done['best_validation'],final_validation=done['final_validation'],last100_loss=mean(float(z['loss']) for z in train[-100:]),seconds=done['seconds'],completed=done['completed'],strict_load='PASS',optimizer='PASS',selection='PASS',initial='PASS',sampling='PASS')
def run():
    torch.set_num_threads(2)
    rows=read(R/'V2_4_TRAINING_QUEUE.csv')
    ready=[r for r in rows if r['status']=='Completed']
    results=[]
    for r in ready:
        results.append(one(r))
        if r['init']=='SCRATCH':
            p=F/r['run_id'];q=F/r['run_id'].replace('SCRATCH','PRETRAINED')
            x=load(p/'initial.pt');y=load(q/'initial.pt')
            assert torch.equal(x['rng']['torch_cpu'],y['rng']['torch_cpu']) and torch.equal(x['rng']['torch_mps'],y['rng']['torch_mps'])
            assert x['plan']==y['plan']
            diff={k for k,v in x['model'].items() if not torch.equal(v,y['model'][k])}
            assert diff and all(k.split('.')[0] in ROOTS[r['architecture']] for k in diff)
            del x,y
        print('verified',r['run_id'],flush=True)
    assert results and all(sum(y['architecture']==x['architecture'] and y['seed']==x['seed'] for y in results)==4 for x in results)
    save(R/'07_verification/FIT_AUDIT.csv',results)
if __name__=='__main__':run()
