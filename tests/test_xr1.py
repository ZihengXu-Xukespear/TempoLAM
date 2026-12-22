import unittest
import torch
from torch import nn
from tempolam.xr1 import XR1Bridge

class NativeStub(nn.Module):
    def __init__(self):
        super().__init__();self.vlm=nn.Linear(1,1);self.state_projector=nn.Linear(3,8);self.action_projector=nn.Linear(3,8);self.out=nn.Linear(8,3)
    def rotary_emb(self,*a):return None
    def dit_forward(self,noisy_action,timestep,action_mask,state_embed,position_embeds,past_key_values,attn_mask,prefix_length):
        return self.out(self.action_projector(noisy_action)+state_embed.mean(1,keepdim=True))
class BridgeTests(unittest.TestCase):
    def test_native_batch_dtype_and_nested_inputs(self):
        bridge=XR1Bridge(NativeStub().to(dtype=torch.float64))
        original={"x":torch.ones(2,dtype=torch.float32),"tokens":torch.tensor([4,5]),"nested":[torch.tensor([True]),{"y":torch.ones(1)}],"text":"instruction"}
        converted=bridge.native_batch(original)
        self.assertEqual(converted["x"].dtype,torch.float64)
        self.assertEqual(converted["tokens"].dtype,torch.int64)
        self.assertEqual(converted["nested"][0].dtype,torch.bool)
        self.assertEqual(converted["nested"][1]["y"].dtype,torch.float64)
        self.assertEqual(original["x"].dtype,torch.float32)
        self.assertEqual(converted["text"],"instruction")
    def test_grad_parity_cleanup(self):
        torch.manual_seed(42);m=NativeStub();b=XR1Bridge(m)
        x=torch.randn(1,4,3);state=m.state_projector(torch.randn(1,2,3));time=torch.zeros(1,1,1)
        ctx=dict(action_mask=torch.ones_like(x),state_embed=state,position_embeds=None,past_key_values=None,attn_mask=None)
        a=b.velocity(x,time,ctx);z=torch.zeros(1,8,requires_grad=True)
        c=b.velocity(x,time,ctx,z);torch.testing.assert_close(a,c)
        c.sum().backward();self.assertIsNotNone(z.grad);self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertEqual(len(m.action_projector._forward_hooks),0)
        with self.assertRaises(ValueError):b.velocity(x,time,ctx,torch.zeros(1,7))
        self.assertEqual(len(m.action_projector._forward_hooks),0)
if __name__=="__main__":unittest.main()
