"""CPU tests with dummy checkpoint objects and synthetic arrays. No model or torch."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from checkpoint_contract import atomic_write, fingerprint, json_write, validate_resume
from metrics import counts, scores, stitch_uniform
class TestContracts(unittest.TestCase):
    def example(self):
        p={"seed":42,"split":"frozen"}
        s={k:{} for k in ("model","best_model","optimizer","scheduler","scaler","rng_cpu","rng_cuda")}
        s.update(schema=1,fingerprint=fingerprint(p),epoch=3,best_epoch=2,history=[
            {"epoch":1,"validation_loss":2.1},{"epoch":2,"validation_loss":1.9},{"epoch":3,"validation_loss":1.9}])
        return p,s
    def test_resume_and_earlier_tie(self):
        p,s=self.example()
        self.assertEqual(validate_resume(json.loads(json.dumps(s)),p),4)
        s["best_epoch"]=3
        with self.assertRaises(ValueError):validate_resume(s,p)
    def test_reject_changed_contract_and_gap(self):
        p,s=self.example()
        with self.assertRaises(ValueError):validate_resume(s,{"seed":43,"split":"frozen"})
        s["history"][1]["epoch"]=4
        with self.assertRaises(ValueError):validate_resume(s,p)
    def test_interrupted_save_preserves_latest(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"latest.pt"
            atomic_write(file,lambda f:f.write(b"epoch 1"))
            def fail(f):
                f.write(b"partial")
                raise OSError("simulated interruption")
            with self.assertRaises(OSError):atomic_write(file,fail)
            self.assertEqual(file.read_bytes(),b"epoch 1")
            self.assertEqual(list(Path(d).iterdir()),[file])
            atomic_write(file,lambda f:f.write(b"epoch 2"))
            self.assertEqual(file.read_bytes(),b"epoch 2")
            stat=Path(d)/"history.json"
            json_write(stat,{"epoch":2})
            self.assertEqual(json.loads(stat.read_text()),{"epoch":2})
    def test_fov_and_threshold_and_empty(self):
        prob=np.array([[.8,.8],[.5,.6]])
        mask=np.array([[255,0],[255,0]])
        fov=np.array([[255,0],[255,255]])
        self.assertEqual(counts(prob,mask,fov),(1,1,1))
        self.assertEqual(scores((1,1,1)),(.5,1/3))
        self.assertEqual(scores((0,0,0)),(None,None))
    def test_overlap_and_holes(self):
        tiles=np.stack([np.full((2,2),v) for v in (.1,.3,.5,.7)])
        coords=[(0,0),(0,1),(1,0),(1,1)]
        img=stitch_uniform(tiles,coords,(3,3))
        self.assertAlmostEqual(float(img[1,1]),.4)
        self.assertAlmostEqual(float(img[0,0]),.1)
        with self.assertRaises(ValueError):stitch_uniform(tiles[:1],coords[:1],(3,3))
if __name__=="__main__":unittest.main(verbosity=2)
