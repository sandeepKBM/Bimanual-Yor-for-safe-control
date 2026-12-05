"""core/interval.py -- a closed interval [lo, hi] of floats (one field of a parameter box)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __post_init__(self):
        if not (self.lo <= self.hi):            # also rejects NaN
            raise ValueError(f"empty/invalid interval [{self.lo}, {self.hi}]")

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def contains(self, x: float) -> bool:
        return self.lo <= x <= self.hi

    def intersect(self, o: "Interval") -> "Interval | None":
        lo, hi = max(self.lo, o.lo), min(self.hi, o.hi)
        return Interval(lo, hi) if lo <= hi else None

    def to_json(self) -> list:
        return [self.lo, self.hi]

    @staticmethod
    def from_json(d) -> "Interval":
        return Interval(float(d[0]), float(d[1]))
