import unittest
import numpy as np
import torch
from tempolam.models import TempoLAMCore
from tempolam.runtime import RuntimeState,step,observe,command_summary
from tempolam.tempo import make_schedule,retime_actions
from tempolam.metrics import recall_at_one

torch.set_num_threads(2)
class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42);self.core=TempoLAMCore().eval();self.v=torch.randn(1536);self.p=torch.randn(60);self.l=torch.randn(2560)
    def test_parameter_count(self):
        n=self.core.parameter_counts();self.assertEqual(n["all_added"],3989313);self.assertEqual(n["online"],3561537)
    def test_future_state_cannot_change_past(self):
        h=torch.randn(1,8,256);m=torch.randn(1,3,128);l=self.l[None]
        y=self.core.encode_context(h,m,l);h[:,4:]+=100
        y2=self.core.encode_context(h,m,l)
        torch.testing.assert_close(y[:,:4],y2[:,:4])
    def test_hold_switch_and_memory(self):
        st=RuntimeState();o,st=step(self.core,st,self.v,self.p,self.l,0,force_entry=False);z=o["held_z"]
        o,st=step(self.core,st,self.v+1,self.p,self.l,.8,force_entry=False)
        self.assertIs(o["held_z"],z);self.assertEqual(len(st.memory),0)
        o,st=step(self.core,st,self.v+2,self.p,self.l,1.6,force_entry=True)
        self.assertTrue(o["switched"]);self.assertEqual(len(st.memory),1);self.assertIs(st.memory[0],z)
        self.assertEqual(len(st.states),3);self.assertEqual(float(st.ema.abs().sum()),0)
    def test_initial_residuals_zero_and_grad(self):
        o,st=step(self.core,RuntimeState(),self.v,self.p,self.l,0)
        self.assertTrue(torch.equal(o["event_residual"],torch.zeros(1024)))
        self.assertTrue(torch.equal(o["tempo_residual"],torch.zeros(1024)))
        (o["event_residual"].sum()+o["tempo_residual"].sum()).backward()
        self.assertGreater(float(self.core.event_residual[-1].weight.grad.abs().sum()),0)
    def test_executed_command_window(self):
        commands=[(0,.4,torch.ones(60)),(.4,.8,-torch.ones(60)),(1,2,100*torch.ones(60))]
        u=command_summary(commands,.8,0,.5,60,self.v)
        torch.testing.assert_close(u[:60],torch.full((60,),-.6));torch.testing.assert_close(u[60:],torch.ones(60))
    def test_ema_uses_elapsed_seconds(self):
        st=RuntimeState();_,st=step(self.core,st,self.v,self.p,self.l,0)
        observe(self.core,st,self.v+1,self.p,.1)
        d=self.core.motion_projection(torch.ones_like(self.v))/.1
        expected=(1-np.exp(-.1/.5))*torch.cat([d,d.abs()])
        torch.testing.assert_close(st.ema,expected)
        with self.assertRaises(ValueError):observe(self.core,st,self.v,self.p,.1)
    def test_zero_motion(self):
        torch.testing.assert_close(self.core.motion_projection(torch.zeros(1536)),torch.zeros(64))
    def test_ablations(self):
        for variant in ("ece_only","atm_only","native"):
            core=TempoLAMCore(variant=variant);o,st=step(core,RuntimeState(),self.v,self.p,self.l,0)
            if variant!="ece_only":self.assertEqual(float(o["held_z"].abs().sum()),0)
            if variant!="atm_only":self.assertEqual(float(o["r"].abs().sum()),0)
    def test_schedule_path(self):
        s=make_schedule(100,.75,3,6,42);np.testing.assert_array_equal(s,make_schedule(100,.75,3,6,42));self.assertEqual(s[0],1)
        cuts=np.flatnonzero(np.diff(s))+1;self.assertTrue(np.all(np.diff(np.r_[0,cuts])>=3))
        a=np.ones((16,3));a[:,2]=np.arange(16)//4%2
        for speed in (.75,1,1.25):
            b=retime_actions(a,speed,[0,1],[2]);np.testing.assert_allclose(b[:,:2].sum(0),a[:,:2].sum(0));self.assertEqual(b[-1,2],a[-1,2])
    def test_retrieval_disjoint(self):
        m=[dict(trajectory="q",task="a",semantic="grasp",target="red")];g=[dict(trajectory="d",task="a",semantic="grasp",target="red")]
        self.assertEqual(recall_at_one([[1,0]],[[1,0]],m,g),100)
        with self.assertRaises(ValueError):recall_at_one([[1,0]],[[1,0]],m,m)
if __name__=="__main__":unittest.main()
