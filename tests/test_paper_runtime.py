import importlib.util
import json
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tempolam.models import TempoLAMCore
from tempolam.preprocessing import normalize_commands
from tempolam.policy import OnlinePolicy, ProfileReplay, instruction_cache, instruction_vector, load_policy_components
from tempolam.runtime import RuntimeState, step
from tempolam.xr1 import XR1Bridge


class PaperRuntimeTests(unittest.TestCase):
    def test_deployed_full_prunes_only_the_training_head(self):
        training = TempoLAMCore()
        deployed = TempoLAMCore().for_inference()
        deployed.load_state_dict(training.state_dict())
        self.assertFalse(hasattr(deployed, "effect_decoder"))
        self.assertEqual(sum(p.numel() for p in deployed.parameters()), 3561537)
        inputs = (torch.randn(1536), torch.randn(60), torch.randn(2560), 0)
        trained, _ = step(training, RuntimeState(), *inputs)
        online, _ = step(deployed, RuntimeState(), *inputs)
        self.assertIsNone(online["effect"])
        for key in ("held_z", "r", "event_residual", "tempo_residual"):
            torch.testing.assert_close(online[key], trained[key])

    def test_legacy_ablations_drop_the_disabled_branch(self):
        legacy = TempoLAMCore().state_dict()
        for variant, missing in (("ece_only", "motion_projection"), ("atm_only", "event_head")):
            core = TempoLAMCore(variant=variant).for_inference()
            core.load_state_dict(legacy)
            self.assertFalse(hasattr(core, missing))
            with self.assertRaises(RuntimeError):
                core.load_state_dict(dict(legacy, unknown_weight=torch.zeros(1)))
            state = RuntimeState()
            for i in range(2):
                out,state = step(core,state,torch.full((1536,),float(i)),torch.zeros(60),torch.zeros(2560),i*.8)
            if variant == "ece_only":
                self.assertIsNone(state.ema)
                self.assertIsNone(out["tempo_residual"])
            else:
                self.assertEqual(state.memory, [])
                self.assertIsNone(out["event_residual"])
                self.assertEqual(state.entry_time,0.)

    def test_load_finetuned_native_weights(self):
        model=torch.nn.Linear(1,1)
        trained=torch.nn.Linear(1,1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"native.pt"
            torch.save(dict(variant="native",backbone=trained.state_dict()),path)
            load_policy_components(dict(variant="native",finetuned_checkpoint=path),model,"cpu")
        torch.testing.assert_close(model.weight,trained.weight)

    def test_training_instruction_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"features.json"
            np.save(path.parent/"prompt.npy",[0.,1.])
            path.write_text(json.dumps({"open":"prompt.npy"}))
            cache=instruction_cache(path,2)
        torch.testing.assert_close(instruction_vector(cache,None,None,"open","cpu"),torch.tensor([0.,1.]))
        with self.assertRaises(ValueError):
            instruction_vector(cache,None,None,"close","cpu")

    def test_record_only_dispatched_coordinates(self):
        policy=OnlinePolicy.__new__(OnlinePolicy)
        policy.config={"robot_type":"test"}
        policy.device="cpu"
        policy.core=SimpleNamespace(has_atm=True,config=SimpleNamespace(action_dim=4))
        policy.commands=[]
        policy.processor=SimpleNamespace(action_config={"test":{"mean":[1.]*4,"std":[2.]*4}})
        policy.record_executed([3.,5.],0,.1)
        torch.testing.assert_close(policy.commands[0][2],torch.tensor([1.,2.,0.,0.]))

    def test_official_horizon_statistics_match_offline_history(self):
        policy=OnlinePolicy.__new__(OnlinePolicy)
        policy.config={"robot_type":"robocasa365"}
        policy.device="cpu"
        policy.core=SimpleNamespace(has_atm=True,config=SimpleNamespace(action_dim=60))
        policy.commands=[]
        stats={"mean":np.zeros((1,16,60)),
               "std":np.tile(np.r_[np.ones(12),np.zeros(48)],(1,16,1))}
        policy.processor=SimpleNamespace(action_config={"robocasa365":stats})
        issued=np.arange(12,dtype=np.float32)
        policy.record_executed(issued,0,.05)
        offline=normalize_commands(np.pad(issued,(0,48))[None],stats)[0]
        np.testing.assert_allclose(policy.commands[-1][2].numpy(),offline)
        policy.record_executed(np.pad(issued,(0,48)),.05,.1)
        np.testing.assert_allclose(policy.commands[-1][2].numpy(),offline)
        self.assertTrue(torch.isfinite(policy.commands[-1][2]).all())

    def test_euler_noise_uses_state_token_dtype_with_boolean_mask(self):
        bridge=SimpleNamespace(native_batch=lambda x:x,
                               prepare=lambda *args: {"state_embed":torch.zeros(1,1,3,dtype=torch.float32)},
                               velocity=lambda x,*args: torch.zeros_like(x))
        mask=torch.ones(1,4,3,dtype=torch.bool)
        action=XR1Bridge.predict(bridge,dict(vlm_inputs={},state=torch.zeros(1),action_mask=mask,action=mask))
        self.assertEqual(action.dtype,torch.float32)
        self.assertEqual(action.shape,mask.shape)

    def test_streaming_profile_replays_prior_decisions_outside_measured_chunk(self):
        events=[]
        policy=SimpleNamespace(reset=lambda:events.append("reset"),observe=lambda _,t:events.append(("observe",t)),
                               act=lambda:events.append("replan"),record_executed=lambda _,s,e:events.append(("command",s,e)))
        frames=[dict(timestamp=t,state=[0],images={},instruction="test") for t in (0,.5,1.)]
        commands=[dict(start=s,end=e,action=[1]) for s,e in ((0,.5),(.5,1.))]
        replay=ProfileReplay(policy,[dict(observations=frames,executed_commands=commands,prior_replan_timestamps=[0,.5])])
        replay.prepare()
        self.assertEqual(events,["reset",("observe",0),"replan",("command",0,.5),("observe",.5),"replan"])
        replay()
        self.assertEqual(events[-3:],[("command",.5,1.),("observe",1.),"replan"])

    def test_robodojo_policy_matches_training_frame_offsets(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location("test_robodojo_plugin",root/"integrations/robodojo/model.py")
        module=importlib.util.module_from_spec(spec)
        upstream=SimpleNamespace(Model=object,_extract_image=lambda *args:None)
        with patch.dict(sys.modules,{"XPolicyLab.policy.Xiaomi_Robotics_1.model":upstream}):
            spec.loader.exec_module(module)
        policy=module.Model.__new__(module.Model)
        for count,expected in ((8,[1,3,5,7]),(2,[0,0,0,1])):
            frames=[dict(messages=[{"content":[{"type":"image","image":i}]},{}],state=torch.tensor([[[i]]]))
                    for i in range(count)]
            policy.tempo_frames=deque(frames,maxlen=8)
            captured=[]
            def capture(batch):
                captured.append(batch[0])
                raise StopIteration
            policy._build_batch=capture
            with self.assertRaises(StopIteration):
                policy.get_action()
            self.assertEqual(captured[0]["state"].flatten().tolist(),expected)
            self.assertEqual(captured[0]["messages"][0]["content"][0]["video"],expected)
