"""A challenger has to show a positive gain again after it becomes the baseline."""
import unittest

from ascend950_agent.tests.test_tl_policy import example, record
from ascend950_agent.tl import frontier, policy


def confirm(*new_costs):
    settings = dict(seed=950, batches=32, rounds=1 + len(new_costs), order=list(range(8)),
                    device="test", frequency="fixed", min_gain=0.005)
    checks = {str(i): dict(status="pass", build=f"test/v{i}",
                           checks=[dict(dataset=dict(inputs="fixture"))]) for i in range(8)}

    def read(label, order, frozen=None):
        cost = 99 if not frozen else (99, *new_costs)[frozen["context"]["round"]]
        return record(order, [100, cost] + [110] * 6)

    return policy.confirmation(example("fused"), settings, dict(backend="pto", aiv=56, arch=3510), checks, read)


class PromotionTests(unittest.TestCase):
    def test_reverse_non_inferiority_cannot_certify_a_gain(self):
        for cost in (100.4, 100, 99.7, 99.5):
            with self.subTest(cost=cost):
                result = confirm(cost)
                self.assertFalse(result["complete"])
                self.assertEqual(result["judge"]["search_action"], "CONTINUE")
                self.assertIn("v1 相对 v0", result["judge"]["pending"][0])

    def test_new_holdout_can_resolve_an_inconclusive_promotion(self):
        result = confirm(100.4, 99.25)
        self.assertEqual([(r["version"], r["batches"], r["action"]) for r in result["rounds"]],
                         [(0, 32, "VALIDATE_CANDIDATE"), (1, 32, "CONTINUE"), (1, 64, "STOP_SEARCH")])
        self.assertTrue(result["complete"])
        self.assertEqual(result["judge"]["pending"], [])

    def test_joint_recheck_can_reopen_search_even_with_a_bound(self):
        history = [dict(action="VALIDATE_CANDIDATE", version=0)]
        pairs = {0: [(100, 100)] * 7 + [(99, 100)] * 25}
        def checks(alpha):
            return policy.promotion_checks(history, 1, pairs, alpha, 0.005)
        self.assertTrue(checks(0.004)[0]["passed"])
        run = dict(promotions=checks(0.002), bound_status="NEAR_BOUND", drift=False, gaps=[],
                   timing_digests=True, compatible_us=98, pending=[], joint_action="STOP_NEAR_BOUND")
        self.assertFalse(run["promotions"][0]["passed"])
        cross = dict(stable=True, distinct_seeds=2)
        self.assertEqual(frontier._decision([run], cross)[0], "REMEASURE")

    def test_every_superseded_version_must_be_confirmed(self):
        history = [dict(action="VALIDATE_CANDIDATE", version=i) for i in (0, 1)]
        pairs = {0: [(99, 100)] * 32, 1: [(99, 99)] * 32}
        checks = policy.promotion_checks(history, 2, pairs, 0.001, 0.005)
        self.assertEqual([(c["previous"], c["passed"]) for c in checks], [(0, True), (1, False)])


if __name__ == "__main__":
    unittest.main()
