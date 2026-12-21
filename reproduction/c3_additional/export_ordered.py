"""仅供本地生成受限候选，去掉原标识、哈希及目录。保留每个划分内的配对和排序。"""
import argparse,collections
from c3io import *
def export(path,out):
    grouped=collections.defaultdict(list);output=[]
    for r in read(path):grouped[r['split_seed'],r['target']].append(r)
    for (s,t),rows in grouped.items():
        order={u:f'U{j:04d}' for j,u in enumerate(sorted({r['unit_key'] for r in rows}),1)}
        image={i:f'I{j:04d}' for j,i in enumerate(sorted({r['image_key'] for r in rows}),1)}
        ref={};ids={}
        for j,r in enumerate(rows,1):
            i=r['image_key'];u=r['unit_key']
            check(ref.setdefault(i,(u,r['reference']))==(u,r['reference']))
            ii=order[u] if t==O else image[i]
            check(t!=O or u==i)
            r.update(image_key=ii,unit_key=order[u],reference='R'+ii,prediction=f'P{j:04d}')
            output.append(r)
    check(not out.exists(),'Output already exists')
    save(out,output)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scores',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();os.umask(0o077);export(args.scores,args.out)
