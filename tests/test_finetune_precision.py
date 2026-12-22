import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from tempolam.models import TempoLAMCore
from tempolam.training import Trainer
from tempolam.xr1 import XR1Bridge


class TinyVLM(nn.Module):
    def forward(self, use_cache=True, skip_logits=True):
        return SimpleNamespace(position_ids=torch.zeros(3,1,1,dtype=torch.long),
                               attention_mask=torch.ones(1,1),past_key_values=[])


class TinyNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm=TinyVLM()
        self.state_projector=nn.Linear(1,1,bias=False)
        self.action_projector=nn.Linear(1,1,bias=False)
        with torch.no_grad():
            self.action_projector.weight.fill_(.1)

    def rotary_emb(self,*args):
        return None

    def dit_forward(self,noisy_action,timestep,action_mask,state_embed,
                    position_embeds,past_key_values,attn_mask,prefix_length):
        return self.action_projector(noisy_action)


class FineTunePrecisionTests(unittest.TestCase):
    def test_small_adamw_updates_survive_and_checkpoint_retains_fp32(self):
        backbone=TinyNative().to(torch.bfloat16)
        bridge=XR1Bridge(backbone,finetune=True)
        with tempfile.TemporaryDirectory() as folder:
            trainer=Trainer(TempoLAMCore(variant="native"),bridge,[],folder,{},folder,lr=2e-5)
            param=backbone.action_projector.weight
            original=param.detach().clone()
            self.assertEqual(param.dtype,torch.float32)
            action=torch.ones(1,1,1)
            batch=dict(vlm_inputs={},state=action,action=action,action_mask=torch.ones_like(action,dtype=torch.bool))
            for _ in range(100):
                trainer.optimizer.zero_grad(set_to_none=True)
                bridge.loss(batch,noise=action,time=torch.zeros(1)).backward()
                trainer.optimizer.step()
            self.assertGreater((original-param).item(),.001)
            trainer.save("precision.pt")
            checkpoint=torch.load(Path(folder)/"precision.pt",weights_only=False)
            saved=checkpoint["backbone"]["action_projector.weight"]
            self.assertEqual(saved.dtype,torch.float32)
            torch.testing.assert_close(saved,param)
            for state in checkpoint["optimizer"]["state"].values():
                self.assertEqual(state["exp_avg"].dtype,torch.float32)
                self.assertEqual(state["exp_avg_sq"].dtype,torch.float32)

    def test_frozen_native_keeps_its_stored_precision(self):
        bridge=XR1Bridge(TinyNative().to(torch.bfloat16))
        self.assertTrue(all(p.dtype==torch.bfloat16 and not p.requires_grad for p in bridge.parameters()))
