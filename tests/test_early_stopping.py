import unittest

from maskrcnn_benchmark.engine.early_stopping import EarlyStopping


class EarlyStoppingTests(unittest.TestCase):
    def test_diminishing_returns_stop_but_small_record_gains_are_saved(self):
        policy = EarlyStopping(patience=2, min_delta=0.01)
        self.assertEqual(policy.update(0.40, 10, (0.003,)), (True, False))
        self.assertEqual(policy.update(0.405, 20, (0.003,)), (True, False))
        self.assertEqual(policy.update(0.406, 30, (0.003,)), (True, True))
        self.assertEqual(policy.state_dict()['best_score'], 0.406)

    def test_resume_preserves_patience_and_lr_reduction_gives_another_chance(self):
        policy = EarlyStopping(2, 0.01)
        policy.update(0.4, 10, (0.003,))
        policy.update(0.39, 20, (0.003,))
        resumed = EarlyStopping(2, 0.01, state=policy.state_dict())
        self.assertEqual(resumed.update(0.38, 30, (0.0003,)), (False, False))
        self.assertEqual(resumed.update(0.38, 40, (0.0003,)), (False, False))
        self.assertEqual(resumed.update(0.38, 50, (0.0003,)), (False, True))

    def test_warmup_does_not_consume_patience_and_nonfinite_scores_fail(self):
        policy = EarlyStopping(1, min_iterations=30)
        policy.update(0.4, 10, (0.003,))
        self.assertEqual(policy.update(0.39, 20, (0.003,)), (False, False))
        self.assertEqual(policy.update(0.39, 30, (0.003,)), (False, True))
        with self.assertRaises(ValueError):
            policy.update(float('nan'), 40, (0.003,))


if __name__ == '__main__':
    unittest.main()
