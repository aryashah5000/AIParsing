"""The overnight allowance must not relax experimental comparability."""
import copy
import unittest

from tools.select_overnight_study import select


class OvernightSelectionTests(unittest.TestCase):
    def pair(self):
        plan = dict(deadline='2026-11-19T20:00:00-05:00', updates=60000,
                    evaluation_updates=[10000, 60000], lr=.001)
        candidate = dict(variant='combined', plan=plan, initialization_sha256='same-init',
                         comparison=dict(plan=copy.deepcopy(plan), initialization_sha256='same-init',
                                         runner_sha256='same-runner'), completed_updates=60000,
                         evaluations=[dict(iteration=10000, metrics=dict(miou=dict(common=.4, disability=.1))),
                                      dict(iteration=60000, metrics=dict(miou=dict(common=.5, disability=.2)))])
        baseline = copy.deepcopy(candidate)
        baseline['variant'] = 'baseline'
        for value in (baseline['plan'], baseline['comparison']['plan']):
            value['deadline'] = '2026-11-20T08:00:00-05:00'
        baseline['evaluations'][1]['metrics']['miou'] = dict(common=.45, disability=.15)
        return baseline, candidate

    def test_selects_under_exact_baseline_floor_and_records_exception(self):
        baseline, candidate = self.pair()
        result = select(baseline, candidate)
        self.assertTrue(result['success'])
        self.assertEqual(result['common_floor'], .45)
        self.assertEqual(result['candidate']['iteration'], 60000)
        self.assertEqual(result['approved_operational_exception']['field'], 'plan.deadline')

    def test_rejects_other_recipe_changes(self):
        baseline, candidate = self.pair()
        baseline['plan']['lr'] = baseline['comparison']['plan']['lr'] = .002
        with self.assertRaisesRegex(ValueError, 'provenance differs'):
            select(baseline, candidate)

    def test_rejects_incomplete_validations(self):
        baseline, candidate = self.pair()
        baseline['evaluations'].pop()
        with self.assertRaisesRegex(ValueError, 'validation'):
            select(baseline, candidate)

    def test_does_not_report_improvement_below_common_floor(self):
        baseline, candidate = self.pair()
        candidate['evaluations'][1]['metrics']['miou']['common'] = .44
        result = select(baseline, candidate)
        self.assertFalse(result['success'])
        self.assertIsNone(result['candidate'])


if __name__ == '__main__':
    unittest.main()
