"""Bounds on the recurrence count F (Section 3 of the article).

Arrays have one entry per edge. If several releases are given, the first axis is time.
A window spans K blocks and an update q blocks.
"""

import numpy as np


def pair_limits(x, y):
    """Smallest and largest entering count of each edge for an isolated pair, Eq. (4)."""
    return np.maximum(y - x, 0), y


def recurrence(low, high, common):
    """Range of F if every entering count can take any value from low to high."""
    return int((common & (low > 0)).sum()), int((common & (high > 0)).sum())


def excess(low, high, common, c):
    """d, h, g and the partial sums S of Eq. (5) for a total of c new records."""
    optional = common & (low == 0) & (high > 0)
    d = int((common & (low > 0)).sum())
    h = int(c - low.sum())
    g = int((high - low)[~optional].sum())
    w = np.sort(high[optional])[::-1]
    return d, h, g, np.concatenate([[0], np.cumsum(w)])


def recurrence_with_total(low, high, common, c):
    """Range of F if the entering counts also add up to c, Proposition 2."""
    d, h, g, S = excess(low, high, common, c)
    if not 0 <= h <= g + S[-1]:
        raise ValueError(f"a total of {c} is not compatible with the releases")
    fewest = int(np.searchsorted(S, h - g))  # smallest k with S[k] >= h - g
    return d + fewest, d + min(len(S) - 1, h)


class Archive:
    """Algorithm 1 for a growing archive of count releases, all edges at once."""

    def __init__(self, K, q):
        self.K, self.q = K, q
        self.j = -1

    def add(self, N):
        self.j += 1
        if self.j == 0:
            self.a = np.zeros((self.K, len(N)), dtype=np.int64)  # one row per class
            self.mu = np.zeros_like(self.a)
            self.T = N.copy()
        else:
            r = (self.j - 1) % self.K  # step 1
            self.a[r] += N - self.N
            drop = np.maximum(self.mu[r] - self.a[r], 0)  # step 2
            self.mu[r] -= drop
            self.T -= drop
            if (self.T < 0).any():  # step 3
                raise ValueError(f"release {self.j} contradicts the earlier releases")
        self.N = N

    def limits(self):
        """Smallest and largest count of each edge in the last q blocks (steps 4 and 5)."""
        update = [(self.j + self.K - i) % self.K for i in range(1, self.q + 1)]
        low = (self.a[update] - self.mu[update]).sum(axis=0)
        return low, low + self.T


def complete_limits(N, K, q):
    """The same limits if all releases N[0], ..., N[n-1] are used for every query.

    Row i of the first result belongs to the comparison of releases i and i+q.
    The second result is T.
    """
    n = len(N)
    beta = np.zeros((n + K - 1, N.shape[1]), dtype=np.int64)
    for j in range(n - 1):
        beta[j + K] = beta[j] + N[j + 1] - N[j]
    for r in range(K):
        beta[r::K] -= beta[r::K].min(axis=0)
    T = N[0] - beta[:K].sum(axis=0)
    if (T < 0).any():
        raise ValueError("the releases contradict each other")
    low = np.array([beta[j + K - q:j + K].sum(axis=0) for j in range(q, n)])
    return low, T


def binary_limits(present, K, q):
    """Proposition 4 for a complete archive of edge sets.

    present[j] marks the edges in release j. The results tell for every comparison of
    releases i and i+q whether an edge must recur and whether it can recur, provided
    that it is common to both.
    """
    n, m = present.shape
    absent = np.zeros((n + 1, m), dtype=np.int32)
    absent[1:] = np.cumsum(~present, axis=0)
    # A block is admissible if none of the windows that cover it is negative.
    # free[i] is the number of admissible blocks among blocks 0, ..., i-1.
    free = np.zeros((n + K, m), dtype=np.int32)
    for i in range(n + K - 1):
        free[i + 1] = free[i] + (absent[min(i, n - 1) + 1] == absent[max(i - K + 1, 0)])

    certain = np.zeros((n - q, m), dtype=bool)
    possible = np.zeros((n - q, m), dtype=bool)
    for j in range(q, n):
        start, stop = j + K - q, j + K  # the update
        possible[j - q] = free[stop] > free[start]
        for w in range(j - q + 1, min(stop, n)):  # windows that meet the update
            inside = free[min(w + K, stop)] - free[max(w, start)]
            certain[j - q] |= present[w] & (free[w + K] - free[w] == inside)
    return certain, possible


def joint_totals(N):
    """Attainable sums of F over all queries of a complete archive with K = 2, q = 1."""
    low, T = complete_limits(N, 2, 1)
    common = (N[:-1] > 0) & (N[1:] > 0)
    sums = {int((common & (low > 0)).sum())}
    for e in np.flatnonzero(T):
        free = common[:, e] & (low[:, e] == 0)
        n0, n1 = int(free[::2].sum()), int(free[1::2].sum())  # even and odd update blocks
        steps = {n0, n1} if T[e] == 1 else {n0, n1, n0 + n1}
        sums = {a + b for a in sums for b in steps}
    return sorted(sums)
