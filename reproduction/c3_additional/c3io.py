"""读写冻结的归档材料。"""
from pathlib import Path
import hashlib,datetime,csv,json,os
def sha(p):
    with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def digest(seq):return hashlib.sha256(json.dumps(sorted(seq),separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fields or list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(temp,path)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def index(rows,key):
    d={r[key]:r for r in rows}
    if len(d)!=len(rows) or '' in d:raise ValueError('Ambiguous '+key)
    return d
def js(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def check(ok,message='Frozen binding mismatch'):
    if not ok:raise ValueError(message)
def writejs(path,d):
    t=path.with_suffix('.partial');t.write_text(json.dumps(d,indent=2,ensure_ascii=False));os.replace(t,path)
S='SMART-OM';O='OralTriD'
def manifest(D,t,s):return D/'frozen_splits'/('C3_'+('smart' if t==S else 'oraltrid')+'_seed'+str(s)+'.csv')
def load_reference(data,r):
    import numpy as np
    p=data/'frozen_mask_cache_d0_exact'/r['mask_cache_relative_path']
    check(sha(p)==r['cache_file_sha256'],'Frozen mask file')
    a=np.load(p,allow_pickle=False)
    check(a.dtype==np.uint8 and a.ndim==2 and a.max()==1 and hashlib.sha256(a.tobytes()).hexdigest()==r['mask_array_sha256'],'Mask array')
    return a
