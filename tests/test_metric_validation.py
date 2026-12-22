import unittest
import numpy as np
from tempolam.metrics import aggregate, aggregate_robodojo, recall_at_one


class MetricValidationTests(unittest.TestCase):
    def test_group_aliases_share_one_mean(self):
        rows=[dict(task="a",group="CS",success=True),
              dict(task="b",group="Composite-Seen",success=False)]
        result=aggregate(rows)
        self.assertEqual(result["groups"],{"CS":50.})

    def test_retrieval_rejects_undefined_cosine(self):
        query=[dict(trajectory="q",task="a",semantic="grasp",target="cup")]
        gallery=[dict(query[0],trajectory="g")]
        for vector in ([np.nan,1.],[0.,0.],[np.inf,1.]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                recall_at_one([vector],[[1.,0.]],query,gallery)
            with self.subTest(gallery=vector), self.assertRaises(ValueError):
                recall_at_one([[1.,0.]],[vector],query,gallery)

    def test_robodojo_ledger_matches_planned_seed(self):
        plan=[dict(id=str(i),task="a",group="Precision",seed=42+i) for i in range(50)]
        rows=[dict(item,score=.5,success=True) for item in plan]
        self.assertTrue(aggregate_robodojo(rows,plan)["seeds_verified"])
        rows[0]["seed"]=999
        with self.assertRaisesRegex(ValueError,"seed differs"):
            aggregate_robodojo(rows,plan)


if __name__ == "__main__":
    unittest.main()
