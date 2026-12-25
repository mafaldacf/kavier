"""Job categories by GPU count."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field

# name -> minimum GPUs of the category (it ends before the next one's minimum; the last one is unbounded).
# The first must be 1; order = ascending.
DEFAULT_CATEGORIES: dict[str, int] = {
    "XS": 1,
    "S": 3,
    "M": 9,
    "L": 17,
    "XL": 33,
}


@dataclass(frozen=True)
class Categories:
    """Job categories by GPU count: ``names[i]`` covers ``bounds[i-1] < gpus <= bounds[i]``; the last is unbounded."""

    names: tuple[str, ...]
    bounds: tuple[int, ...]  # inclusive upper bound of every category but the last
    # GPU count -> category index, filled by ``index``. GPU counts are small integers, so it stays tiny. It is left
    # out of equality and hashing, so two equal categories stay equal whatever they have looked up.
    _index_cache: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, int]) -> Categories:
        """Build from ``{name: min_gpus}`` in ascending order: a category covers ``min_gpus <= gpus < next min_gpus``.

        The first ``min_gpus`` must be 1; the last category has no upper bound.
        """
        if not isinstance(spec, Mapping) or not spec:
            raise ValueError("admission categories must be a non-empty mapping of name: min_gpus")
        names = tuple(str(name) for name in spec)
        minimums = list(spec.values())
        previous = 0
        for name, low in zip(names, minimums):
            if isinstance(low, bool) or not isinstance(low, int) or low <= previous:
                raise ValueError(
                    f"admission category {name!r}: min_gpus must be an integer greater than the previous "
                    f"category's ({previous}), got {low!r}"
                )
            previous = low
        if minimums[0] != 1:
            raise ValueError(f"the first admission category ({names[0]!r}) must start at 1 GPU, got {minimums[0]!r}")
        return cls(names, tuple(low - 1 for low in minimums[1:]))

    def index(self, gpus: int) -> int:
        """Index of the category of a ``gpus``-GPU job."""
        # Memoized, since the admission policies look up every queued job on every arrival (tens of millions of calls)
        try:
            return self._index_cache[gpus]
        except KeyError:
            idx = self._index_cache[gpus] = bisect_left(self.bounds, gpus)
            return idx

    def name(self, gpus: int) -> str:
        """Name of the category of a ``gpus``-GPU job."""
        return self.names[self.index(gpus)]

    def upper_bound(self, idx: int) -> int:
        """Most GPUs a job of category ``idx`` has; the unbounded last category counts as twice the previous bound."""
        if idx < len(self.bounds):
            return self.bounds[idx]
        return 2 * (self.bounds[-1] if self.bounds else 1)

    def __len__(self) -> int:
        return len(self.names)
