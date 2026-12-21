"""完全合成，覆盖少量样本、部分缺失、重复或错配目标及序号化复算。"""
import itertools,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from c3io import *
from analyze import analyze,MODELS
from export_ordered import export
def fixture():
    rows=[]
    for j,(s,m,t,src) in enumerate(itertools.product([11,23,37],MODELS,[S,O],[S,O])):
        for i in range(3):
            empty=src!=t and i==2
            val=0 if empty else (.8 if t==src else .4)
            dist='' if empty else 1
            rows.append(dict(run_id='demo'+str(j),split_seed=s,training_seed=101,model=m,source=src,target=t,protocol='A-P' if src==S else 'B-D',unit_key=str(i//2 if t==S else i),image_key=str(i),reference='demo'+str(i),prediction='pred'+str(j)+'_'+str(i),dice=val,iou=val/(2-val),precision='' if empty else val,recall=val,empty_prediction=int(empty),zero_dice=int(empty),assd=dist,hd95=dist,normalized_assd='' if empty else .1,normalized_hd95='' if empty else .1))
    return rows
class TestExtension(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as w:
            d=Path(w);f=d/'demo.csv';save(f,fixture());export(f,d/'local.csv')
            for name in ('demo','local'):analyze(d/(name+'.csv'),d/name,synthetic=True)
            for p in (d/'demo').glob('*.csv'):self.assertEqual(p.read_bytes(),(d/'local'/p.name).read_bytes())
            table=read(d/'demo/C3_ADDITIONAL_SPLIT_COMPARISON.csv')
            self.assertAlmostEqual(float(table[0]['effect_raw']),-.6)
            self.assertTrue(all(float(r['effect_pp'])<0 for r in table))
            self.assertTrue(any(int(r['valid_replicates'])<5000 for r in read(d/'demo/C3_ADDITIONAL_BOOTSTRAP_RESULTS.csv')))
    def test_rejections(self):
        for k,v in [('reference','changed'),('image_key','1'),('training_seed','202'),('empty_prediction',1),('protocol','B-D')]:
            rows=fixture();rows[0][k]=v
            with tempfile.TemporaryDirectory() as w:
                f=Path(w)/'bad.csv';save(f,rows)
                with self.assertRaises(ValueError):analyze(f,Path(w)/'out',synthetic=True)
if __name__=='__main__':unittest.main()
