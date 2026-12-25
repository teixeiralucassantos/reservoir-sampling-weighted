"""Weighted reservoir sampling via the A-ES algorithm (Efraimidis
and Spirakis) - built from scratch - selects a fixed-size random
sample from a stream of weighted items, seen one at a time, where
each item's probability of ending up in the final sample should be
proportional to its weight, all without knowing the stream's total
length in advance and without storing more than `k` items at once.

## Why each item is assigned a "key" of `uniform_random() **
(1 / weight)` rather than, say, just `uniform_random() * weight` or
`uniform_random() / weight`

The A-ES algorithm's correctness proof specifically establishes that
keeping the `k` items with the *largest* values of
`u^(1/w)` (where `u` is drawn uniformly from `(0, 1)` and `w` is the
item's weight) produces a sample where each item's inclusion
probability is proportional to its weight - this is a real
mathematical result about the distribution of order statistics of
transformed uniform random variables, not an arbitrary scoring
formula. A simpler-looking formula like `u * w` does not have this
property: it does not yield weight-proportional inclusion
probabilities under the specific sampling-without-replacement
semantics this algorithm targets, so substituting it would silently
produce a biased sample.

## Why the reservoir keeps exactly the `k` items with the
*largest* keys seen so far (via a min-heap that evicts the smallest
key once full), rather than the `k` items with the smallest keys

This is purely a consequence of how the key formula orients the
math: the A-ES construction proves the *largest*-key items are the
ones distributed as a weight-proportional sample. Using a min-heap
specifically (not a max-heap) is what makes maintaining "the top k
by key" efficient while streaming: the heap's root is always the
*current weakest* member of the reservoir, so a new item only needs
one comparison against that root to decide whether it's strong
enough to displace the weakest current member - exactly the
operation a min-heap exposes in O(log k).

## Why a weight of exactly zero (or negative) is rejected outright
rather than silently assigning it some default key

The key formula `u^(1/w)` requires `w` to be strictly positive: a
zero weight would need `1/0`, undefined, and a negative weight
would invert the exponent's effect on probability in a way the
algorithm's proof doesn't cover at all. An item that genuinely
should never be selectable belongs in the caller's filtering logic
before sampling, not smuggled into the stream with a weight the
math itself cannot interpret.
"""

from __future__ import annotations

import heapq
import random

__all__ = ["ReservoirSampler"]


class ReservoirSampler:
    """Maintains a size-`k` weighted random sample over a stream
    of `(item, weight)` pairs added one at a time, using the A-ES
    algorithm (Efraimidis & Spirakis, 2006)."""

    def __init__(self, k, rng=None):
        if k < 1:
            raise ValueError("k must be at least 1")
        self._k = k
        self._rng = rng if rng is not None else random.Random()
        self._heap = []  # list of (key, tie_breaker, item)
        self._tie_breaker_counter = 0

    def add(self, item, weight):
        if weight <= 0:
            raise ValueError("weight must be strictly positive")

        u = self._rng.random()
        key = u ** (1.0 / weight)

        self._tie_breaker_counter += 1
        entry = (key, self._tie_breaker_counter, item)

        if len(self._heap) < self._k:
            heapq.heappush(self._heap, entry)
        elif key > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)

    def sample(self):
        """Returns the current sample as a list of items (order
        not meaningful)."""
        return [item for _key, _tie, item in self._heap]

    def __len__(self):
        return len(self._heap)


def weighted_reservoir_sample(items_with_weights, k, rng=None):
    """Convenience one-shot function: samples `k` items from an
    iterable of `(item, weight)` pairs."""
    sampler = ReservoirSampler(k, rng=rng)
    for item, weight in items_with_weights:
        sampler.add(item, weight)
    return sampler.sample()
