"""按登记表检查外部权重，不反序列化文件，也不下载。"""
import hashlib,csv,argparse
from pathlib import Path
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',required=True,type=Path)
    d=ap.parse_args().directory
    with (Path(__file__).parent/'aggregate/PRETRAINED_WEIGHT_REGISTRY.csv').open() as h:
        for r in csv.DictReader(h):
            p=d/Path(r['local_path']).name
            if p.stat().st_size!=int(r['file_size']):raise ValueError("Length mismatch")
            with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
            if sha!=r['sha256']:raise ValueError('File digest mismatch')
            print(r['model_identifier'],sha,'PASS')
if __name__=='__main__':main()
