import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from tempolam.data import split_trajectories, simulation_splits, training_statistics
from tempolam.training import Trainer, LEGACY_EARLY_STOPPING

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from prepare_native_batches import action_targets
from prepare_data import main as prepare_data


class DataProtocolTests(unittest.TestCase):
    def test_simulation_cli_preserves_held_out_rows_and_produces_70_30(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            np.savez(root/"demo.npz",proprio=np.zeros((3,2)),visual=np.zeros((3,3)),boundaries=[0,2])
            entries=[dict(id=f"{task}-{i}",task=task,features="demo.npz")
                     for task in ("stack","clear","pair") for i in range(100)]
            for split in ("dev","test"):
                entries.append(dict(id=split,task="stack",features="held-out.npz",split=split))
            path=root/"rows.json";path.write_text(json.dumps(entries))
            with patch.object(sys,"argv",["prepare_data","--manifest",str(path),"--data-root",folder,
                                          "--output",str(root/"split"),"--benchmark","robocasa"]):
                prepare_data()
            result=json.loads((root/"split/manifest.json").read_text())
            for task in ("stack","clear","pair"):
                rows=[x["split"] for x in result if x["task"]==task]
                self.assertEqual((rows.count("train"),rows.count("val")),(70,30))
            splits={row["id"]:row["split"] for row in result}
            self.assertEqual([splits[k] for k in ("dev","test")],["dev","test"])
            self.assertEqual(simulation_splits(result),result)

    def test_truncated_tail_excluded_from_scale_and_all_truncated_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            entry={"split":"train","features":"e.npz","truncated":True}
            for bounds,scale in (([0,1,2],.001),([0,2],1.)):
                np.savez(root/"e.npz",proprio=np.zeros((3,2)),visual=np.array([[0.],[1.],[101.]]),
                         boundaries=bounds)
                np.testing.assert_allclose(training_statistics([entry],root)["effect_scale"],[scale])

    def test_continuous_action_values_survive_integer_processor_masks(self):
        commands=torch.tensor([[-.25,.75],[.1,-.8],[0.,0.]])
        for dtype in (torch.bool,torch.int64,torch.float32):
            mask=torch.ones((1,3,2),dtype=dtype)
            _,actions,valid=action_targets(commands,0,3,mask)
            torch.testing.assert_close(actions[0,:2],commands[:2])
            self.assertEqual(actions.dtype,torch.float32)
            self.assertTrue(valid[0,:2].all());self.assertFalse(valid[0,2].any())


class ReplayProtocolTests(unittest.TestCase):
    def test_native_finetune_steps_and_saves_backbone_with_empty_core(self):
        class NativeBridge(nn.Module):
            def __init__(self):
                super().__init__()
                self.model=nn.Linear(1,1,bias=False)
                nn.init.ones_(self.model.weight)
                self.finetune=True

            def loss(self,batch):
                return (self.model(batch["state"])-batch["action"]).square().mean()

        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            core=nn.Module();core.variant="native";core.config=SimpleNamespace()
            bridge=NativeBridge()
            rows=[dict(id="a",split="train"),dict(id="b",split="val")]
            batch={"state":torch.ones(1,1),"action":torch.zeros(1,1)}
            episode=SimpleNamespace(queries=range(2),native_batch=lambda index:batch)
            trainer=Trainer(core,bridge,rows,root,{},root,window=2,effective_batch=2)
            with patch("tempolam.training.Episode",return_value=episode):trainer.fit(1)
            saved=torch.load(root/"best.pt",weights_only=False)
            self.assertEqual(saved["core"],{})
            self.assertLess(saved["backbone"]["weight"].item(),1.)
            torch.testing.assert_close(saved["backbone"]["weight"],bridge.model.weight)

    def trainer(self,root,count,early_stopping=None):
        core=nn.Linear(1,1);core.config=SimpleNamespace(dim=1);core.variant="full"
        bridge=nn.Linear(1,1);bridge.finetune=False
        entries=[{"id":str(i),"task":"t","split":"train"} for i in range(count)]
        return Trainer(core,bridge,entries,root,{},root,window=2,effective_batch=3,early_stopping=early_stopping)

    def test_balanced_assignment_per_trajectory_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as folder, patch("tempolam.training.Episode",return_value=SimpleNamespace(queries=range(7))):
            root=Path(folder)
            for count in (4,5):
                trainer=self.trainer(root,count)
                predicted_counts=[]
                for epoch in range(3):
                    trainer.epoch=epoch
                    trainer.build_order()
                    predicted_counts.append(len(trainer.predicted_entries))
                    self.assertEqual({n for n,_,_ in trainer.order},set(range(count)))
                self.assertEqual(predicted_counts,[0,(count+1)//2,count//2])
                trainer.cursor=1;trainer.save("mid.pt")
                resumed=self.trainer(root,count);resumed.resume(root/"mid.pt")
                self.assertEqual((resumed.order,resumed.cursor,resumed.predicted_entries),
                                 (trainer.order,trainer.cursor,trainer.predicted_entries))

    def test_default_fixed_budget_and_legacy_checkpoint_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            fixed=self.trainer(root,2)
            for _ in range(5):fixed.update_validation(.5)
            self.assertFalse(fixed.early_stopped)
            early=self.trainer(root,2,LEGACY_EARLY_STOPPING)
            early.update_validation(.5);early.save("old.pt")
            state=torch.load(root/"old.pt",weights_only=False)
            del state["replay_protocol"],state["predicted_entries"]
            torch.save(state,root/"old.pt")
            with self.assertRaisesRegex(ValueError,"early-stopping protocol"):
                fixed.resume(root/"old.pt")
            resumed=self.trainer(root,2,LEGACY_EARLY_STOPPING)
            resumed.resume(root/"old.pt")
            self.assertEqual(resumed.replay_protocol,"legacy_bernoulli")

    def test_fit_reuses_one_mode_across_windows_and_resumes_the_same_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            def episode(entry,*args):
                return SimpleNamespace(id=entry["id"],queries=range(4))
            def run(trainer,limit):
                calls=[]
                def replay(core,bridge,ep,start,length,stats,predicted,*args):
                    calls.append((ep.id,start,length,predicted))
                    return {"loss":core.weight.square().sum(),"windows":length}
                with patch("tempolam.training.Episode",side_effect=episode), \
                     patch("tempolam.training.replay_window",side_effect=replay), \
                     patch.object(trainer,"validate",return_value=.5):
                    trainer.fit(epochs=2,max_updates=limit)
                return calls
            whole=self.trainer(root/"whole",4);whole.epoch=1
            expected=run(whole,None)
            for ident in map(str,range(4)):
                self.assertEqual(len({mode for key,_,_,mode in expected if key==ident}),1)
            self.assertEqual(len({key for key,_,_,mode in expected if mode}),2)
            partial=self.trainer(root/"partial",4);partial.epoch=1
            first=run(partial,2)
            resumed=self.trainer(root/"resumed",4)
            resumed.resume(root/"partial/last.pt")
            self.assertEqual(first+run(resumed,None),expected)

    def test_mid_epoch_budget_selects_best_once_and_preserves_epoch_patience(self):
        for protocol in (None,LEGACY_EARLY_STOPPING):
            with self.subTest(early_stopping=protocol), tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                trainer=self.trainer(root/"first",2,protocol)
                def replay(core,bridge,ep,start,length,*args):
                    return {"loss":core.weight.square().sum(),"windows":length}
                with patch("tempolam.training.Episode",return_value=SimpleNamespace(queries=range(4))), \
                     patch("tempolam.training.replay_window",side_effect=replay), \
                     patch.object(trainer,"validate",return_value=.2):
                    trainer.fit(2,max_updates=1)
                best=torch.load(root/"first/best.pt",weights_only=False)
                self.assertEqual((best["best"],best["epoch"],best["updates"]),(.2,0,1))
                resumed=self.trainer(root/"resumed",2,protocol);resumed.resume(root/"first/last.pt")
                with patch("tempolam.training.Episode",return_value=SimpleNamespace(queries=range(4))), \
                     patch("tempolam.training.replay_window",side_effect=replay), \
                     patch.object(resumed,"validate",return_value=.5) as validate:
                    resumed.fit(2,max_updates=1)
                    validate.assert_not_called()
                    resumed.fit(1)
                self.assertEqual((resumed.best,resumed.best_epoch_validation),(.2,.5))
                self.assertEqual((resumed.validation_checks,resumed.partial_validation_checks,resumed.bad_validations),(2,1,0))
                selected=torch.load(root/"resumed/best.pt",weights_only=False)
                self.assertEqual(selected["updates"],1)

    def test_simulation_training_configs_freeze_backbone(self):
        for path in (ROOT/"configs").glob("*.json"):
            cfg=json.loads(path.read_text())
            if "effective_batch" not in cfg:continue
            self.assertNotIn("early_stopping",cfg)
            self.assertIn(cfg["benchmark"],("robocasa","robodojo"))
            self.assertFalse(cfg["finetune_backbone"])


if __name__=="__main__": unittest.main()
