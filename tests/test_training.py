import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tempolam.models import TempoLAMCore
from tempolam.data import Episode,training_statistics
from tempolam.training import Trainer,replay_window

torch.set_num_threads(2)
class ToyFlow(nn.Module):
    """Synthetic gradient test, explicitly not an XR1 model or benchmark."""
    def __init__(self):
        super().__init__();self.model=nn.Linear(1,1).requires_grad_(False);self.finetune=False
    def loss(self,batch,event_residual=None,tempo_residual=None):
        target=batch["action"]
        pred=(event_residual[:60]+tempo_residual[:60]).expand_as(target)
        return .5*(pred-target).square().mean()

def batch_provider(ep,index):return {"action":ep.tensors["commands"][index:index+1]}

class TrainingTests(unittest.TestCase):
    def test_real_grad_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rng=np.random.default_rng(4);n=9
            arrays=dict(timestamps=np.arange(n)*.1,visual=rng.normal(size=(n,1536)).astype("f"),proprio=rng.normal(size=(n,60)).astype("f"),commands=rng.normal(size=(n,60)).astype("f"),language=rng.normal(size=2560).astype("f"),boundaries=np.array([0,4,8]),query_indices=np.array([0,2,4,6]))
            np.savez(root/"sample.npz",**arrays)
            entries=[dict(id="a",task="test",split="train",features="sample.npz"),dict(id="b",task="test",split="val",features="sample.npz")]
            stats=training_statistics(entries,root)
            torch.manual_seed(42);core=TempoLAMCore();bridge=ToyFlow()
            trainer=Trainer(core,bridge,entries,root,stats,root/"run",window=3,effective_batch=2,batch_provider=batch_provider)
            before=core.event_residual[-1].weight.detach().clone()
            trainer.fit(2,max_updates=1)
            self.assertFalse(torch.equal(before,core.event_residual[-1].weight))
            self.assertEqual(trainer.order[trainer.cursor],(0,1,3))
            trainer.fit(2,max_updates=2);expected={k:v.clone() for k,v in core.state_dict().items()}
            # Reproduce from the checkpoint after first update in a separate run.
            torch.manual_seed(42);c2=TempoLAMCore();b2=ToyFlow()
            t2=Trainer(c2,b2,entries,root,stats,root/"run2",window=3,effective_batch=2,batch_provider=batch_provider)
            t2.fit(2,max_updates=1)
            c3=TempoLAMCore();t3=Trainer(c3,ToyFlow(),entries,root,stats,root/"run3",window=3,effective_batch=2,batch_provider=batch_provider)
            t3.resume(root/"run2/last.pt")
            saved=torch.load(root/"run2/last.pt",map_location="cpu",weights_only=False)
            self.assertTrue(torch.equal(torch.get_rng_state(),saved["rng"]["torch"]))
            t3.fit(2,max_updates=2)
            for k,v in c3.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=1e-5,atol=1e-7)
            e=Episode(dict(entries[0],truncated=True),root);self.assertIsNone(e.endpoint(.5))
if __name__=="__main__":unittest.main()
