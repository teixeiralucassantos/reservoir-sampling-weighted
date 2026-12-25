# reservoir-sampling-weighted

Weighted reservoir sampling via the A-ES algorithm (Efraimidis and
Spirakis) - built entirely from scratch - selects a fixed-size
random sample from a stream of weighted items, seen one at a time,
where each item's probability of ending up in the final sample is
proportional to its weight, without knowing the stream's total
length in advance and without storing more than `k` items at once.

## Decisions worth knowing

- **Each item gets a key of `uniform_random() ** (1 / weight)`**,
  not a simpler formula like `u * weight`: the A-ES correctness
  proof specifically establishes that keeping the items with the
  *largest* such keys produces weight-proportional inclusion
  probabilities - a different-looking formula doesn't have this
  property and would silently bias the sample.
- **The reservoir keeps the `k` largest keys via a min-heap that
  evicts the smallest**, not the `k` smallest keys: this follows
  directly from how the key formula orients the math, and a
  min-heap specifically makes "is this new item strong enough to
  displace the current weakest member" an O(log k) operation.
- **A weight of zero or negative is rejected outright**: the key
  formula requires a strictly positive weight (`1/0` is undefined,
  and a negative weight inverts the exponent in a way the proof
  doesn't cover), so an item that should never be selectable
  belongs in the caller's filtering logic, not in the stream.

## Usage

```python
from reservoir_sampling_weighted import ReservoirSampler

sampler = ReservoirSampler(k=3)
for item, weight in stream_of_weighted_items():
    sampler.add(item, weight)

sampler.sample()  # 3 items, each selected with probability proportional to its weight
```

## Tests

`pytest` (6 tests) plus an end-to-end demo sampling featured
products from a large catalog by popularity weight.

- `test_selection_frequency_matches_weight_proportional_probability`
  is the strongest available correctness check: the defining
  statistical property of this algorithm, verified across 40,000
  trials against the known closed-form expected probabilities
  within a generous tolerance.

## Known limitations

- Uses `heapq`, so each insertion is `O(log k)`; for very large `k`
  relative to stream throughput this is still the standard
  trade-off for this algorithm, not a shortcut taken here.
- Not cryptographically secure randomness; uses Python's own
  `random.Random`, suitable for statistical sampling, not for
  security-sensitive selection.
