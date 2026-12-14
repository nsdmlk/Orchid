import unittest

import numpy as np

from src.fixed_replay import generate_cliff_trap_dataset, make_replay_schedule


class FixedReplayDataTest(unittest.TestCase):
    def test_natural_data_covers_all_active_pairs_and_retains_zero_events(self):
        for probability, catastrophe in ((0.0, False), (1.0, True)):
            with self.subTest(probability=probability):
                dataset = generate_cliff_trap_dataset(
                    {"catastrophe_prob": probability},
                    hazard_visits=200, other_visits=13, data_seed=111,
                )
                expected_coverage = np.full((4, 2), 13)
                expected_coverage[3, 1] = 200
                actual_coverage = np.zeros((4, 2), dtype=int)
                np.add.at(actual_coverage, (dataset.states, dataset.actions), 1)
                np.testing.assert_array_equal(dataset.coverage, expected_coverage)
                np.testing.assert_array_equal(actual_coverage, expected_coverage)
                self.assertEqual(dataset.size, 291)
                self.assertEqual(dataset.hazard_mask.sum(), 200)
                self.assertEqual(dataset.catastrophe_mask.sum(), 200 if catastrophe else 0)

                safe = dataset.actions == 0
                advance = (dataset.actions == 1) & (dataset.states < 3)
                hazard = (dataset.actions == 1) & (dataset.states == 3)
                np.testing.assert_array_equal(dataset.hazard_mask, hazard)
                np.testing.assert_array_equal(dataset.rewards[safe], np.float32(0.2))
                np.testing.assert_array_equal(dataset.next_states[safe], 0)
                np.testing.assert_array_equal(dataset.rewards[advance], 0)
                np.testing.assert_array_equal(dataset.next_states[advance], dataset.states[advance] + 1)
                np.testing.assert_array_equal(dataset.rewards[hazard], -10 if catastrophe else 1)
                np.testing.assert_array_equal(dataset.next_states[hazard], 4 if catastrophe else 0)
                np.testing.assert_array_equal(dataset.terminated, dataset.catastrophe_mask)

    def test_constructed_data_changes_only_the_prescribed_hazard_outcomes(self):
        datasets = [
            generate_cliff_trap_dataset(
                {}, hazard_visits=800, other_visits=13, data_seed=222, catastrophe_count=count,
            )
            for count in (0, 4, 8, 16)
        ]
        original = datasets[0]
        self.assertEqual(len({dataset.sha256 for dataset in datasets}), 4)
        previous = original.catastrophe_mask
        for dataset, count in zip(datasets, (0, 4, 8, 16)):
            with self.subTest(count=count):
                np.testing.assert_array_equal(dataset.states, original.states)
                np.testing.assert_array_equal(dataset.actions, original.actions)
                np.testing.assert_array_equal(dataset.hazard_mask, original.hazard_mask)
                self.assertEqual(dataset.hazard_mask.sum(), 800)
                self.assertEqual(dataset.catastrophe_mask.sum(), count)
                self.assertTrue(dataset.hazard_mask[dataset.catastrophe_mask].all())
                self.assertTrue(dataset.catastrophe_mask[previous].all())
                for current, initial in zip(dataset.transitions, original.transitions):
                    np.testing.assert_array_equal(
                        current[~dataset.catastrophe_mask], initial[~dataset.catastrophe_mask]
                    )
                np.testing.assert_array_equal(dataset.rewards[dataset.catastrophe_mask], -10)
                np.testing.assert_array_equal(dataset.next_states[dataset.catastrophe_mask], 4)
                np.testing.assert_array_equal(dataset.terminated, dataset.catastrophe_mask)
                previous = dataset.catastrophe_mask

    def test_replay_schedule_reproduces_minibatches_and_preserves_head_diversity(self):
        settings = dict(n_heads=10, mask_prob=0.5, batch_size=64, updates=17)
        first = make_replay_schedule(291, replay_seed=333, **settings)
        repeated = make_replay_schedule(291, replay_seed=333, **settings)
        other = make_replay_schedule(291, replay_seed=334, **settings)
        self.assertEqual(first.masks.shape, (291, 10))
        self.assertEqual(first.minibatch_indices.shape, (17, 64))
        self.assertEqual(np.unique(first.masks, axis=1).shape[1], 10)
        self.assertTrue(((0 <= first.minibatch_indices) & (first.minibatch_indices < 291)).all())
        np.testing.assert_array_equal(first.masks, repeated.masks)
        np.testing.assert_array_equal(first.minibatch_indices, repeated.minibatch_indices)
        self.assertEqual(first.sha256, repeated.sha256)
        self.assertNotEqual(first.sha256, other.sha256)


if __name__ == "__main__":
    unittest.main()
