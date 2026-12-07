import unittest
import torch
from molgen.generation.distributions import CompactLogits, sample_compact


class SamplingDistributionTests(unittest.TestCase):
    def test_only_listed_actions_are_sampled_and_completed_pf_is_zero(self):
        target = CompactLogits([torch.tensor([-1000.]), torch.tensor([1.]), torch.tensor([0.])],
                               [(1,), (2,), (2,)])
        actions, pf, _ = sample_compact(target, target, torch.ones(3), torch.ones(3),
                                       torch.tensor([False, False, True]))
        self.assertEqual(actions.tolist(), [1, 2, 2])
        self.assertEqual(pf.tolist(), [0., 0., 0.])

    def test_empty_active_action_set_is_an_error(self):
        target = CompactLogits([torch.empty(0)], [()])
        with self.assertRaises(ValueError):
            sample_compact(target, target, torch.ones(1), torch.zeros(1), torch.tensor([False]))


if __name__ == "__main__":
    unittest.main()
