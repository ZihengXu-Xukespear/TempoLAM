import unittest

import torch
from torch.nn import functional as F

from tempolam.training import _BatchLoss


class LossReductionTests(unittest.TestCase):
    def test_matches_one_balanced_batch_with_unlabelled_windows(self):
        core=torch.nn.Linear(1,1,bias=False)
        core.weight.data.fill_(1.3)
        weight=core.weight
        reducer=_BatchLoss(core,legacy=False)
        # Each unroll has 16 valid action windows. Positive and negative
        # counts differ; only one unroll has an observed regression target.
        for positives,negatives,effects in ((8,0,0),(1,1,2),(0,3,0),(0,0,0)):
            x=weight.squeeze()
            action=(x+1).square()
            terms={}
            if positives:
                terms["positive"]=(positives*F.softplus(-x),positives)
            if negatives:
                terms["negative"]=(negatives*F.softplus(x),negatives)
            if effects:
                terms["effect"]=(effects*x.square(),effects)
            reducer.add(dict(loss=action,action=action,windows=16,auxiliary=terms))
        actual=reducer.finish(core.parameters())
        ref=weight.detach().clone().requires_grad_()
        expected=(ref+1).square()+.05*(F.softplus(-ref)+F.softplus(ref))+.1*ref.square()
        expected.backward()
        self.assertEqual(reducer.windows,64)
        self.assertEqual(reducer.counts,dict(positive=9,negative=4,effect=2))
        self.assertAlmostEqual(actual,expected.item(),places=5)
        torch.testing.assert_close(weight.grad,ref.grad)

    def test_one_class_retains_its_full_weight(self):
        core=torch.nn.Linear(1,1,bias=False)
        reducer=_BatchLoss(core,legacy=False)
        x=core.weight.squeeze()
        reducer.add(dict(loss=0*x,action=0*x,windows=5,
                         auxiliary={"negative":(3*F.softplus(x),3)}))
        loss=reducer.finish(core.parameters())
        self.assertAlmostEqual(loss,.1*F.softplus(x).item(),places=6)
        torch.testing.assert_close(core.weight.grad,.1*core.weight.detach().sigmoid())

    def test_legacy_checkpoint_mode_preserves_per_unroll_weighting(self):
        core=torch.nn.Linear(1,1,bias=False)
        reducer=_BatchLoss(core,legacy=True)
        for scale,windows in ((.5,3),(2.,1)):
            value=scale*core.weight.squeeze()
            reducer.add(dict(loss=value,action=0*value,windows=windows))
        loss=reducer.finish(core.parameters())
        self.assertAlmostEqual(loss,.875*core.weight.item(),places=6)
        torch.testing.assert_close(core.weight.grad,torch.full_like(core.weight,.875))
