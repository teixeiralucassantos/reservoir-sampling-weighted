import random

import pytest

from reservoir_sampling_weighted import ReservoirSampler, weighted_reservoir_sample


class TestReservoirSampler:
    def test_reservoir_never_exceeds_k(self):
        sampler = ReservoirSampler(k=3, rng=random.Random(1))
        for i in range(100):
            sampler.add(f"item{i}", weight=1.0)
            assert len(sampler) <= 3
        assert len(sampler) == 3

    def test_reservoir_holds_everything_when_stream_is_shorter_than_k(self):
        sampler = ReservoirSampler(k=10, rng=random.Random(2))
        for i in range(5):
            sampler.add(f"item{i}", weight=1.0)
        assert len(sampler) == 5

    def test_selection_frequency_matches_weight_proportional_probability(self):
        """The strongest available correctness check: this is the
        defining statistical property of weighted reservoir
        sampling - over many independent trials with k=1, each
        item's selection frequency must converge to its share of
        total weight. Verified against the known closed-form
        expected probabilities within a generous statistical
        tolerance."""
        items_weights = [("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)]
        expected_probs = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}
        counts = {"a": 0, "b": 0, "c": 0, "d": 0}
        trials = 40000
        rng = random.Random(42)

        for _ in range(trials):
            result = weighted_reservoir_sample(items_weights, k=1, rng=rng)
            counts[result[0]] += 1

        for key, expected_p in expected_probs.items():
            observed_p = counts[key] / trials
            assert abs(observed_p - expected_p) <= 0.02, (key, observed_p, expected_p)

    def test_same_seed_produces_the_same_sample(self):
        items = [("x", 1.0), ("y", 2.0), ("z", 3.0)]
        sample1 = weighted_reservoir_sample(items, k=2, rng=random.Random(99))
        sample2 = weighted_reservoir_sample(items, k=2, rng=random.Random(99))
        assert sorted(sample1) == sorted(sample2)

    def test_non_positive_weight_raises(self):
        sampler = ReservoirSampler(k=1)
        with pytest.raises(ValueError):
            sampler.add("x", 0)
        with pytest.raises(ValueError):
            sampler.add("x", -5)

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            ReservoirSampler(k=0)
        with pytest.raises(ValueError):
            ReservoirSampler(k=-1)
