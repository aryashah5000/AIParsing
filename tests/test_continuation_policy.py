import unittest
from tools.continuation_policy import PlateauPolicy


class ContinuationPolicyTests(unittest.TestCase):
    def test_retains_small_records_but_requires_accumulated_meaningful_gain(self):
        p = PlateauPolicy(.1, .4)
        self.assertTrue(p.observe(.1006, .4)['new_best'])
        result = p.observe(.1012, .4)
        self.assertTrue(result['meaningful'])
        self.assertEqual(result['stale'], 0)

    def test_common_degradation_cannot_reset_patience(self):
        p = PlateauPolicy(.1, .4)
        for _ in range(2):
            self.assertFalse(p.observe(.2, .39999)['stop'])
        self.assertTrue(p.observe(.2, .39999)['stop'])
        self.assertEqual(p.best, .1)

    def test_resume_preserves_patience_and_best(self):
        p = PlateauPolicy(.1, .4)
        p.observe(.1005, .4)
        p = PlateauPolicy.from_state(p.state_dict())
        self.assertEqual(p.best, .1005)
        self.assertFalse(p.observe(.1, .4)['stop'])
        self.assertTrue(p.observe(.1, .4)['stop'])

    def test_declining_validation_stops_despite_any_training_loss(self):
        p = PlateauPolicy(.1, .4)
        for score in (.099, .098, .097):
            result = p.observe(score, .4)
        self.assertTrue(result['stop'])
        self.assertEqual(p.best, .1)


if __name__ == '__main__':
    unittest.main()
