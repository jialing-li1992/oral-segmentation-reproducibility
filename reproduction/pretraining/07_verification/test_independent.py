"""全合成独立复核测试，不读取真实分数和临床图片。"""
import hashlib, io, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
import verify as v

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent/'06_statistics/analyze.py'


def synthetic(root):
    # 参考为 3×4 中的一个前景像素。五种预测包含完全匹配、部分重叠、不相交和空预测。
    ref=np.zeros((3,4),dtype=np.uint8)
    ref[1,1]=1
    refpath=root/'dummy.npy'
    np.save(refpath,ref)
    digest=hashlib.sha256(ref.tobytes()).hexdigest()
    cases=[
        ([(1,1)],(1,1,1,1,0,0,0,0,0,0)),
        ([(1,1),(1,2)],(2/3,1/2,1/2,1,1/3,.95,1/15,.19,0,0)),
        ([(1,3)],(0,0,0,0,2,2,.4,.4,0,1)),
        ([],(0,0,'',0,'','','','',1,1)),
        ([(1,1),(0,1),(2,1)],(.5,1/3,1/3,1,.5,1,.1,.2,0,0))]
    masks=[]
    for points,values in cases:
        y=np.zeros_like(ref)
        for i,j in points:
            y[i,j]=255
        f=io.BytesIO()
        Image.fromarray(y).save(f,format='PNG')
        masks.append((f.getvalue(),dict(zip(v.METRICS,values))))
    plan={}
    roster={}
    saved=[]
    for t,nt,n in [(v.SMART,26,16),(v.ORAL,160,160)]:
        roster[t]={}
        for i in range(nt):
            key=hashlib.sha256(f'{t}_{i}'.encode()).hexdigest()
            unit=f'patient_{i%n}' if t==v.SMART else key
            roster[t][key]=(unit,refpath,digest,ref.shape)
    for a in v.ARCHES:
        for j,seed in enumerate(v.SEEDS if a==v.ARCHES[0] else ['101']):
            for h,cp in enumerate(['best','final'] if a==v.ARCHES[0] else ['best']):
                for q,(source,init) in enumerate(v.itertools.product(v.TARGETS,v.STRATEGIES)):
                    rid=f'FAKE_{a}_{seed}_{source}_{init}'
                    plan[rid]=dict(run_id=rid,architecture=a,source=source,init=init,seed=seed)
                    for t in v.TARGETS:
                        folder=root/'05_inference/private'/rid/cp/t
                        folder.mkdir(parents=True,exist_ok=True)
                        for i,(image,(unit,_,_,_)) in enumerate(roster[t].items()):
                            choice=(j+i*(q+1)+q+h+int(source==t))%5
                            if a==v.ARCHES[1] and q==0:
                                choice=3
                            raw,vals=masks[choice]
                            path=folder/(image+'.png')
                            path.write_bytes(raw)
                            saved.append(dict(**plan[rid],checkpoint=cp,target=t,image_key=image,unit_key=unit,
                                   reference_sha256=digest,prediction_sha256=hashlib.sha256(raw).hexdigest(),
                                   prediction_path=path.relative_to(root).as_posix(),**vals))
    return plan,roster,saved


def registration(root,plan,saved):
    groups={}
    for r in saved:
        groups.setdefault((r['run_id'],r['target'],r['checkpoint']),[]).append(r)
    queue=[]
    matrix=[]
    configs=root/'01_protocol/FROZEN_CONFIGS'
    configs.mkdir(parents=True)
    for rid,p in plan.items():
        cfg=configs/(rid+'.json')
        cfg.write_text(json.dumps({'reference_digest':{d:'dummy'+d for d in v.TARGETS}}))
        p['config_sha256']=v.sha(cfg)
        rec=root/'04_training/real'/rid
        rec.mkdir(parents=True)
        (rec/'done.json').write_text(json.dumps(dict(run_id=rid,config_sha256=p['config_sha256'],
                            best_sha256='dummybest',final_sha256='dummyfinal',best_step=100)))
        queue.append(dict(**p,status='Completed'))
    v.save(root/'V2_4_TRAINING_QUEUE.csv',queue)
    for (rid,t,cp),samples in groups.items():
        outdir=root/'05_inference/private'/rid/cp/t
        v.save(outdir/'scores.csv',samples)
        base=dict(**plan[rid],target=t,checkpoint=cp,step=6000 if cp=='final' else 100,
                  cohort_digest='dummy'+t,checkpoint_digest='dummy'+cp)
        (outdir/'done.json').write_text(json.dumps(dict(base=base,scores=v.sha(outdir/'scores.csv'))))
        matrix.append(dict(**base,n_images=len(samples),n_units=len({r['unit_key'] for r in samples}),
                           device='mps',precision='FP32',status='Completed'))
    v.save(root/'05_inference/PRETRAINING_INFERENCE_MATRIX.csv',matrix)


class Independent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pass

    def test_direction_and_units(self):
        a,b,c,d=[np.array([k]) for k in (.8,.4,.5,.3)]
        actual=v.vectors(a,b,c,d)[0]
        np.testing.assert_allclose(actual,[80,40,50,30,-30,-10,-40,-20,20],atol=1e-11)

    def test_pairing_and_bootstrap(self):
        cells={}
        for t in v.TARGETS:
            for s in ('101','202'):
                x=np.array([.10,.25,.37,.52,.95])
                for src in v.TARGETS:
                    for init in v.STRATEGIES:
                        y=x if src==t else x/2
                        if init=='PRETRAINED' and src!=t:
                            y=y+(.1 if s=='101' else .2)
                        cells[v.ARCHES[0],s,'best',t,src,init]=y
        items=list(v.estimators(cells))
        for r in items:
            if r['contrast']=='interaction':
                for key in ('estimate','lo95','hi95','lo9875','hi9875'):
                    self.assertAlmostEqual(r[key],{'101':10,'202':20,'pooled':15}[r['seed']])
                if r['seed']=='pooled':
                    self.assertAlmostEqual(r['seed_sd'],50**.5)
                else:
                    self.assertEqual(r['seed_sd'],'')

    def test_geometry(self):
        ref=np.zeros((5,5),dtype=np.uint8)
        ref[:3,:3]=1
        pred=np.zeros_like(ref)
        pred[1,1]=1
        values=v.score(ref,pred)
        self.assertAlmostEqual(values['dice'],.2)
        self.assertAlmostEqual(values['iou'],1/9)
        self.assertAlmostEqual(values['hd95'],2**.5)
        self.assertAlmostEqual(values['assd'],(5+4*2**.5)/9)
        self.assertAlmostEqual(values['normalized_hd95'],.2)
        self.assertRaises(v.AuditError,v.score,np.zeros_like(ref),pred)

    def test_rejection(self):
        log=v.Ledger()
        log.compare('score.dice',.1,.2,2)
        log.compare('score.zero_dice',1,0,3)
        log.compare('score.precision',None,.1,4)
        log.compare('bootstrap.lo9875',1.,float('inf'),5)
        self.assertEqual(len(log.errors),4)
        with tempfile.TemporaryDirectory(prefix='synthetic_v24_') as tmp:
            self.assertFalse(log.write(Path(tmp)))
            self.assertEqual(len(v.rows(Path(tmp)/'PRETRAINING_DISCREPANCY_LOG.csv')),4)

    @unittest.skipUnless(MAIN.is_file(),'Primary CLI unavailable')
    def test_pipeline(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_v24_') as tmp:
            root=Path(tmp)
            plan,roster,saved=synthetic(root)
            out=root/'06_statistics'
            infer=root/'05_inference'
            scores=infer/'private/synthetic.csv'
            v.save(scores,saved)
            # 主程序只通过命令行生成待核对的合成数据表，独立程序不导入主函数。
            subprocess.run([sys.executable,'-B',str(MAIN),'--input',str(scores),'--out',str(out),
                            '--inference-out',str(infer)],check=True)
            data=v.rows(scores)
            jobs,cells=v.prepare(root,plan,roster,data)
            self.assertEqual(len(cells),56)
            for bad in [data[1:],data+[data[0]],[dict(data[0],unit_key='wrong')]+data[1:],
                        [dict(data[0],source='wrong')]+data[1:],[dict(data[0],prediction_path='../escape')]+data[1:]]:
                self.assertRaises(v.AuditError,v.prepare,root,plan,roster,bad)
            log=v.Ledger()
            registration(root,plan,data)
            v.verify_matrix(root,plan,data,log)
            self.assertEqual(log.counts['inference_matrix_links'][0],56)
            result=v.rescore(log,roster,jobs,3)
            log.analysis=list(v.estimators(result))
            stats=v.rows(out/'PRETRAINING_BOOTSTRAP_RESULTS.csv')
            v.verify_table(log,log.analysis,stats)
            v.check_derivatives(root,log)
            log.phase='complete'
            self.assertTrue(log.write(root/'check'),log.errors[:3])
            self.assertEqual(len(log.meta),7)
            self.assertTrue(all('已核对' in s for s in log.meta.values()))
            self.assertEqual(len(log.analysis),180)
            self.assertEqual(len(log.failures),56)
            print('Synthetic predictions',len(data),'rows',len(log.analysis),'max absolute difference',
                  max(n[3] for n in log.counts.values()),flush=True)
            stats[0]['lo9875']='1234'
            v.verify_table(log,log.analysis,stats)
            self.assertEqual(len(log.errors),1)
            self.assertRaises(v.AuditError,v.verify_table,log,log.analysis,stats[:-1])
            v.save(infer/'PRETRAINING_INFERENCE_MATRIX.csv',v.rows(infer/'PRETRAINING_INFERENCE_MATRIX.csv')[1:])
            self.assertRaises(v.AuditError,v.verify_matrix,root,plan,data,log)
            path=root/data[0]['prediction_path']
            path.write_bytes(b'invalid')
            slot=(data[0]['target'],data[0]['image_key'])
            self.assertRaises(v.AuditError,v.evaluate,(roster[slot[0]][slot[1]],jobs[slot]))


if __name__=='__main__':
    os.umask(0o077)
    pass
    unittest.main(verbosity=2)
