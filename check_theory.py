"""Checks of the propositions by enumeration of small cases (Appendix A.1).

The event files are not needed.
"""

import random
from collections import defaultdict
from itertools import combinations_with_replacement, product

import numpy as np

from bounds import (Archive, binary_limits, complete_limits, excess, joint_totals, pair_limits,
                    recurrence, recurrence_with_total)


def examples():
    """The examples in Sections 3.3 and 3.4."""
    # Figure 1: two edges with counts (2, 2) and two new records
    x = y = np.array([2, 2])
    low, high = pair_limits(x, y)
    assert recurrence_with_total(low, high, np.array([True, True]), 2) == (1, 2)

    # window counts 2, 3, 2 with K = 3
    archive = Archive(3, 1)
    for count in (2, 3, 2):
        archive.add(np.array([count]))
    assert archive.T == 1 and archive.limits() == (0, 1)
    low, high = pair_limits(np.array([3]), np.array([2]))
    assert (low, high) == (0, 2)


def pairs():
    """Propositions 1 and 2 and Corollary 1 for three edges with counts up to 3."""
    cases = 0
    for counts in product(range(4), repeat=6):
        x, y = np.array(counts[:3]), np.array(counts[3:])
        common = (x > 0) & (y > 0)
        found = defaultdict(set)  # total -> values of F
        for shared in product(*[range(min(a, b) + 1) for a, b in zip(x, y)]):
            r = y - shared
            found[int(r.sum())].add(int((common & (r > 0)).sum()))

        low, high = pair_limits(x, y)
        lo, hi = recurrence(low, high, common)
        assert set().union(*found.values()) == set(range(lo, hi + 1))
        for c, values in found.items():
            lo, hi = recurrence_with_total(low, high, common, c)
            assert values == set(range(lo, hi + 1))
            d, h, g, S = excess(low, high, common, c)
            v = min(len(S) - 1, h)
            assert (lo == hi) == (v == 0 or h > g + S[v - 1])
            cases += 1
    return cases


def histories(K, n, largest):
    """All block sequences of one edge with block and window counts up to the given value."""
    for x in product(range(largest + 1), repeat=n + K - 1):
        N = tuple(sum(x[j:j + K]) for j in range(n))
        if max(N) <= largest:
            yield N, x


def count_archives():
    """Proposition 3, complete and growing, for one edge with window counts up to 2."""
    cases = 0
    for K in (2, 3, 4):
        for n in (K + 1, K + 2):
            groups = defaultdict(list)
            for N, x in histories(K, n, 2):
                groups[N].append(x)
            for q in range(1, K):
                growing = defaultdict(set)  # what remains possible after releases 0, ..., j
                for N, group in groups.items():
                    for j in range(q, n):
                        growing[N[:j + 1]].update(sum(x[j + K - q:j + K]) for x in group)
                for N, group in groups.items():
                    low, T = complete_limits(np.array(N)[:, None], K, q)
                    archive = Archive(K, q)
                    for j in range(n):
                        archive.add(np.array([N[j]]))
                        if j < q:
                            continue
                        found = {sum(x[j + K - q:j + K]) for x in group}
                        assert found == set(range(low[j - q, 0], low[j - q, 0] + T[0] + 1))
                        a, b = archive.limits()
                        assert growing[N[:j + 1]] == set(range(a[0], b[0] + 1))
                        cases += 1
    return cases


def binary_archives():
    """Proposition 4 and Corollary 3 for one edge."""
    cases = 0
    for K in (2, 3, 4):
        for n in (K + 1, K + 2):
            groups = defaultdict(list)
            for x in product((0, 1), repeat=n + K - 1):
                groups[tuple(any(x[j:j + K]) for j in range(n))].append(x)
            for q in range(1, K):
                growing = defaultdict(set)
                for seen, group in groups.items():
                    for j in range(q, n):
                        growing[seen[:j + 1]].update(any(x[j + K - q:j + K]) for x in group)
                for seen, group in groups.items():
                    certain, possible = binary_limits(np.array(seen)[:, None], K, q)
                    for j in range(q, n):
                        found = {any(x[j + K - q:j + K]) for x in group}
                        assert found == {bool(certain[j - q, 0]), bool(possible[j - q, 0])}
                        if seen[j - q] and seen[j]:
                            absent_between = not all(seen[j - q + 1:j])
                            assert growing[seen[:j + 1]] == {absent_between, True}
                        cases += 1
    return cases


def block_totals():
    """Corollary 2 for two edges, K + 2 releases and window counts up to 2."""
    cases = 0
    for K in (2, 3, 4):
        groups = defaultdict(list)
        for N, x in histories(K, K + 2, 2):
            groups[N].append(x)
        for q in range(1, K):
            for first, second in product(groups.values(), repeat=2):
                with_c, with_all = defaultdict(set), defaultdict(set)
                for x, y in product(first, second):
                    entering = sum(x[-q:]), sum(y[-q:])
                    blocks = tuple(a + b for a, b in zip(x, y))
                    with_c[sum(entering)].add(entering)
                    with_all[blocks].add(entering)
                for blocks, vectors in with_all.items():
                    assert vectors == with_c[sum(blocks[-q:])]
                    cases += 1
    return cases


def sums_over_queries():
    """The attainable sums of Section 3.5 for two edges and four releases."""
    values = defaultdict(set)
    for N, x in histories(2, 4, 2):
        values[N].add(sum(N[j] > 0 and N[j + 1] > 0 and x[j + 2] > 0 for j in range(3)))
    cases = 0
    for first, second in combinations_with_replacement(values, 2):
        found = {a + b for a in values[first] for b in values[second]}
        assert joint_totals(np.array([first, second]).T) == sorted(found)
        cases += 1
    return cases


def direct(N, K, q):
    """Limits of one edge at every release, computed from Eq. (10) each time."""
    a = [0] * K
    for j in range(len(N) - 1):
        a.append(a[j] + N[j + 1] - N[j])
    for j in range(len(N)):
        seen = a[:j + K]
        least = [min(seen[r::K]) for r in range(K)]
        beta = [value - least[i % K] for i, value in enumerate(seen)]
        T = N[0] - sum(beta[:K])
        yield sum(beta[-q:]), sum(beta[-q:]) + T


def random_sequences(number=20000):
    """Algorithm 1 against the direct calculation."""
    rng = random.Random(5)
    releases = queries = 0
    for _ in range(number):
        K = rng.randint(2, 14)
        q, n = rng.randint(1, K - 1), rng.randint(1, 4 * K)
        x = [rng.choice([0, 0, 0, 1, 1, 2, 5]) for _ in range(n + K - 1)]
        N = [sum(x[j:j + K]) for j in range(n)]
        archive = Archive(K, q)
        for j, expected in enumerate(direct(N, K, q)):
            archive.add(np.array([N[j]]))
            low, high = archive.limits()
            assert (low[0], high[0]) == expected
            assert archive.T[0] == sum(min(x[r:j + K:K]) for r in range(K))  # Eq. (13)
            releases += 1
            if j >= q:
                common = np.array([N[j - q] > 0 and N[j] > 0])
                lo, hi = recurrence(low, high, common)
                assert lo <= (common[0] and sum(x[j + K - q:j + K]) > 0) <= hi
                assert (lo, hi) == (common[0] and expected[0] > 0, common[0] and expected[1] > 0)
                queries += 1
    return releases, queries


if __name__ == "__main__":
    examples()
    print("Examples in Sections 3.3 and 3.4: correct")
    print("Pairs of count snapshots and totals:", pairs())
    print("Count archives:", count_archives())
    print("Binary archives:", binary_archives())
    print("Groups of two-edge histories for Corollary 2:", block_totals())
    print("Pairs of edges for the sums in Section 3.5:", sums_over_queries())
    print("Random sequences, releases and queries:", *random_sequences())
