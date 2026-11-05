"""Scheduling and coverage contracts, including sequential reference changes."""
import unittest
import torch
from stereohand.slam.factor_cache import required_pairs, temporal_edges
from stereohand.slam.history_keyframes import coverage_counts


class FactorScheduling(unittest.TestCase):
    def test_history_order_and_reference_switch(self):
        ids = [17, 12, 8, 18, 19, 20, 21]
        selected = {19, 21}
        actual = required_pairs(ids, 3, selected, True)
        local = [0, 3, 4, 5, 6]
        expected = {(2*i+e, 2*i+1-e) for i in local for e in (0, 1)}
        # Local adjacency and sequential reference edges (0 -> 4, 4 -> 6).
        for i, j in [(0, 3), (3, 4), (4, 5), (5, 6), (0, 4), (4, 6)]:
            expected.update(temporal_edges(i, j))
        history_and_keys = [0, 1, 2, 4, 6]
        for k, i in enumerate(history_and_keys):
            expected.update(((2*i, 2*i+1), (2*i+1, 2*i)))
            for j in history_and_keys[k+1:]:
                expected.update(temporal_edges(i, j))
        self.assertEqual(actual, expected)
        self.assertNotIn((2*3, 2*6), actual)  # discarded non-KF cross-link

    def test_all_new_frames_are_keys(self):
        ids = [20, 16, 7, 21, 22]
        actual = required_pairs(ids, 3, {21, 22}, True)
        self.assertEqual(len(actual), 2*len(ids)**2)

    def test_local_only_omits_extra_history(self):
        actual = required_pairs([5, 3, 1, 6, 7], 3, set(), False)
        self.assertTrue(all(s//2 not in (1, 2) and t//2 not in (1, 2) for s, t in actual))


class Coverage(unittest.TestCase):
    def test_duplicates_empty_and_threshold_boundaries(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            for n in (0, 1, 999, 8192):
                gen = torch.Generator().manual_seed(123+n)
                target = torch.randint(1000, (n,), generator=gen).to(device)
                for kind in ('all', 'none', 'random'):
                    keep = (torch.rand(n, generator=gen) > .3).to(device)
                    if kind == 'all':keep.fill_(True)
                    if kind == 'none':keep.fill_(False)
                    expected = [int(keep.sum()), len(torch.unique(target[keep]))]
                    self.assertEqual(coverage_counts(target, keep, 1000), expected)
                    score = min(expected)/1000
                    for threshold in (score, score+1e-9, max(0., score-1e-9)):
                        actual = min(coverage_counts(target, keep, 1000))/1000 < threshold
                        self.assertEqual(actual, score < threshold)


if __name__ == '__main__':unittest.main()
