"""独立检查私有工作副本中的归档数据身份和历史审计凭据。"""
import argparse, os, sys, json, hashlib, shutil
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE/'04_training'),str(BASE/'07_verification')]
from verify import protocol, frozen_cohorts
def digest(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check(x,why):
    if not x:raise ValueError(why)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--audit',required=True,type=Path)
    args=ap.parse_args()
    os.umask(0o077)
    check(not (BASE.parent/'SHA256SUMS.txt').exists(),'Use a private working copy outside the release')
    d=Path(os.environ['D0_ARCHIVE'])
    data=Path(os.environ['D0_DATA'])
    check(d.is_absolute() and data.is_absolute(),'Use absolute external input roots')
    sig=json.loads((BASE/'input_digests.json').read_text())
    check(digest(args.audit)==sig["audit"],"Unrecognized audit receipt")
    for name,h in sig['archive'].items():
        check(digest(d/name)==h,'Unexpected archived manifest '+name)
    audit=json.loads(args.audit.read_text())
    check(audit['status']=='VERIFIED_WITH_LIMITATIONS','Unapproved data audit')
    protocol(BASE)
    import common
    roster=frozen_cohorts(d,data)
    for src in roster:
        for role in ('train','validation'):
            for r in common.manifest(src,role):
                common.getref(r)
                common.getimg(r)
                check(digest(data/src/r['annotation_relative_path'])==r['annotation_sha256'],'Changed annotation')
    for folder in ('00_recovery/data_audit','04_training/real','04_training/smoke','13_logs'):
        (BASE/folder).mkdir(parents=True,exist_ok=True)
    receipt=BASE/'00_recovery/data_audit/SPLIT11_AUDIT.json'
    if receipt.exists():check(digest(receipt)==sig['audit'],'Existing receipt differs')
    else:shutil.copyfile(args.audit,receipt)
    print("Verified the approved split-11 archive and protocol. No training was performed.")
if __name__=='__main__':main()
