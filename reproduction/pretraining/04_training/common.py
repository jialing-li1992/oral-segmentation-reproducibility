"""冻结输入、本地缓存和配对初始化。"""
import csv,hashlib,json,os,sys,random,platform,time,datetime as dt
from pathlib import Path
import numpy as np,torch,PIL,scipy
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'03_weight_mapping'))
from mapping import load_encoder,ROOTS,RESNET,MIT,APPROVED
from core import models
from core.augment import apply_synchronized_augmentation,sample_augment_params
from core.data import load_original_rgb,resize_and_pad,restore_mask_to_original
from core.metrics import masked_bce_dice_loss
from core.trainer import atomic_torch_save,learning_rate_at_update
S,O='SMART-OM','OralTriD'
MODEL={RESNET:'DeepLabV3+',MIT:'SegFormer MiT-B0'}
WEIGHT={RESNET:'resnet50-11ad3fa6.pth',MIT:'mit-b0.bin'}
D=Path(os.getenv('D0_ARCHIVE',R.parent/'D1A_CUDA/checkout/D0_experiment_freeze'))
DATA=Path(os.getenv('D0_DATA',R.parent/'D1A_CUDA/data'))
P=R/'01_protocol'
T=R/'04_training'
W=R/'02_pretrained_weights'
def now():return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(f'.{os.getpid()}.tmp')
    if p.suffix=='.csv':
        with q.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(obj[0]));w.writeheader();w.writerows(obj)
    else:q.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    q.replace(p)
def check(ok,msg='Integrity check failed'):
    if not ok:raise ValueError(msg)
def device_info():
    return dict(platform=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),pillow=PIL.__version__,numpy=np.__version__,scipy=scipy.__version__,mps=torch.backends.mps.is_available(),precision='FP32',fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK','0'))
def getref(m):
    p=DATA/'frozen_mask_cache_d0_exact'/m['mask_cache_relative_path']
    check(sha(p)==m['cache_file_sha256'])
    a=np.load(p,allow_pickle=False)
    check(a.dtype==np.uint8 and a.ndim==2 and a.max()<=1 and hashlib.sha256(a.tobytes()).hexdigest()==m['mask_array_sha256'])
    return a
def getimg(m):
    p=DATA/m['dataset']/m['image_relative_path']
    check(sha(p)==m['image_identity_sha256'])
    return load_original_rgb(p)
def manifest(source,role):
    check(role in ('train','validation') and source in (S,O))
    p=D/'frozen_splits'/('smart_ap_seed11.csv' if source==S else 'oraltrid_bd_seed11.csv')
    check(sha(p)=={S:'2c299905897a84351978f67977b79fc6e4aed6ce353a982e3906e20345b9e69e',O:'bbc7faebe449d8bf238d817b899d803f55bfbf6148a19afb432053bd3e407a9b'}[source])
    fp=D/'data_validation/frozen_mask_cache_manifest.csv'
    check(sha(fp)=='b5f607bba15306c59037caa460751b968f229b4c9f0624b5d29d458b24eecacc')
    masks={m['record_id' if source==S else 'annotation_relative_path']:m for m in read(fp) if m['dataset']==source}
    pool={r['canonical_relative_path']:r['annotation_relative_path'] for r in read(D/'manifests/C2_ORALTRID_POOL.csv')} if source==O else {}
    out=[]
    for a in read(p):
        if a['split']!=role:continue
        m=masks[a['record_id'] if source==S else pool[a['canonical_relative_path']]]
        check(a['split_seed']=='11' and m['image_identity_sha256']==a['image_identity_sha256'])
        if source==O:check(a['annotation_path'].endswith(m['annotation_relative_path']))
        out.append(m)
    check(len(out)=={(S,'train'):162,(S,'validation'):59,(O,'train'):448,(O,'validation'):157}[source,role])
    return out
def dataset(source,role,limit=None):
    out=[]
    for m in manifest(source,role)[:limit]:
        a=getref(m);x,y,v,meta=resize_and_pad(getimg(m),a)
        out.append((x,y,v,meta,a if role=='validation' else None))
    return out
def plan(n,seed,draws=48000):
    # 抽样和增强各使用一个独立随机流，与归档实现一致
    order=random.Random(seed);aug=random.Random(seed);arr=[]
    while len(arr)<draws:
        ids=list(range(n));order.shuffle(ids)
        for i in ids[:draws-len(arr)]:arr.append((i,sample_augment_params(aug)))
    return arr,hashlib.sha256(json.dumps([(i,vars(a)) for i,a in arr],separators=(',',':')).encode()).hexdigest()
def fingerprint(model,arch,encoder):
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        if (k.split('.')[0] in ROOTS[arch])==encoder:
            h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def initialize(arch,seed,init):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.mps.manual_seed(seed)
    m=models.build_model(MODEL[arch],seed)
    enc=fingerprint(m,arch,True);head=fingerprint(m,arch,False)
    if init=='PRETRAINED':load_encoder(m,arch,W/WEIGHT[arch])
    else:check(init=='SCRATCH')
    actual=fingerprint(m,arch,True)
    check((actual!=enc)==(init=='PRETRAINED') and fingerprint(m,arch,False)==head)
    check(all(p.requires_grad and p.dtype==torch.float32 for p in m.parameters()))
    torch.manual_seed(seed);torch.mps.manual_seed(seed)
    return m.to('mps'),dict(scratch_encoder=enc,encoder=actual,head=head,weight_sha256=APPROVED[arch] if init=='PRETRAINED' else '',seed=seed)
MEAN=torch.tensor([.485,.456,.406]).view(1,3,1,1)
STD=torch.tensor([.229,.224,.225]).view(1,3,1,1)
def norm(x):
    return ((torch.from_numpy(x.astype(np.float32).transpose(2,0,1))[None]/255.-MEAN)/STD)
def micro(data,item):
    i,aug=item
    x,y,v=apply_synchronized_augmentation(*data[i][:3],aug)
    return norm(x),torch.from_numpy(y[None,None].astype('f')),torch.from_numpy(v[None,None].astype('f'))
def update(model,opt,step,batches):
    model.train();opt.zero_grad(set_to_none=True)
    lr=learning_rate_at_update(step)
    for g in opt.param_groups:g['lr']=lr
    scores=[]
    for x,y,v in batches:
        loss,bce,dice=masked_bce_dice_loss(model(x.to('mps')),y.to('mps'),v.to('mps'))
        (loss/8).backward()
        scores.append(torch.stack((loss.detach(),bce.detach(),dice.detach())))
    check(len(scores)==8)
    # 无裁剪，检查每个参数梯度的范数
    grads=[p.grad for p in model.parameters()]
    check(all(t is not None for t in grads),'Missing gradient')
    compact=torch.stack([torch.linalg.vector_norm(g) for g in grads])
    a=torch.cat([torch.stack(scores).flatten(),compact]).cpu().numpy()
    if not np.isfinite(a).all():raise FloatingPointError('Nonfinite loss or gradient')
    check(a[24:].max()>0,'Zero gradients')
    opt.step()
    total,b,d=a[:24].reshape(8,3).mean(axis=0,dtype='float64')
    return dict(step=step,draws=8*step,lr=lr,loss=float(total),bce=float(b),soft_dice_loss=float(d),gradient_norm_max=float(a[24:].max()))
@torch.inference_mode()
def predict(model,x,meta):
    logits=model(norm(x).to('mps'))
    prob=logits.sigmoid()[0,0].cpu().numpy()
    check(prob.shape==(512,512) and bool(logits.isfinite().all().item()) and np.isfinite(prob).all())
    return restore_mask_to_original((prob>=.5).astype(np.uint8),meta)
def validate(model,data):
    model.eval();vals=[]
    for x,_,_,meta,a in data:
        b=predict(model,x,meta)
        vals.append(2*np.count_nonzero(a&b)/(np.count_nonzero(a)+np.count_nonzero(b)))
    return float(np.mean(vals))
