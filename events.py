"""Event files of the two networks and record counts per edge and day."""

import hashlib
from pathlib import Path

import numpy as np

DATA = Path("data")
FILES = {
    "CollegeMsg": "CollegeMsg.txt.gz",
    "Email-EU": "email-Eu-core-temporal.txt.gz",
}
SHA256 = {
    "CollegeMsg": "50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa",
    "Email-EU": "f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6",
}
DAY = 86400  # seconds


def read_events(name):
    """Rows (sender, recipient, second) of one network."""
    path = DATA / FILES[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise SystemExit(f"{path} differs from the SNAP file used in the article")
    return np.loadtxt(path, dtype=np.int64)


class EventLog:
    """Record counts of all edges. Day 0 starts with the first record of the file."""

    def __init__(self, events, directed=True):
        ends = events[:, :2] if directed else np.sort(events[:, :2], axis=1)
        self.edges, edge = np.unique(ends, axis=0, return_inverse=True)
        edge = edge.ravel()

        day = (events[:, 2] - events[:, 2].min()) // DAY
        self.days = int(day.max())  # the last day is incomplete and is dropped
        kept = day < self.days
        daily = np.zeros((self.days + 1, len(self.edges)), dtype=np.int64)
        np.add.at(daily, (day[kept] + 1, edge[kept]), 1)
        self.before = np.cumsum(daily, axis=0)  # before[t] counts days 0, ..., t-1

    def records(self, a, b):
        """Number of records of each edge on days a, ..., b-1."""
        return self.before[b] - self.before[a]

    def long_gaps(self):
        """Runs of at least 28 days without a record, given by first and last day."""
        per_day = np.diff(self.before.sum(axis=1))
        busy = np.append(np.flatnonzero(per_day), self.days)
        return [(int(a) + 1, int(b) - 1) for a, b in zip(busy, busy[1:]) if b - a > 28]

    def queries(self):
        """Query days of the primary sample (Section 3.6)."""
        gaps = self.long_gaps()
        return [t for t in range(28, self.days + 1)
                if all(t <= first or t - 28 > last for first, last in gaps)]
