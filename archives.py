"""Archives of snapshots with seven-day updates (Sections 4.3 to 4.6).

Writes results/archives.csv (one row per archive and query day) and
results/schedules.csv (one row per release schedule).
"""

import numpy as np
import pandas as pd

from bounds import (Archive, binary_limits, complete_limits, joint_totals, recurrence,
                    recurrence_with_total)
from events import FILES, EventLog, read_events

UPDATE = 7  # days


def releases(log, first, last, step):
    days = range(first, last + 1, step)
    return days, np.array([log.records(t - 14, t) for t in days])


# Each of the following functions goes through the queries of one archive. It yields the
# query day and the limits of every edge that follow from the releases available then.

def growing(log, first, last, step, W=14):
    archive = Archive(W // step, UPDATE // step)
    for t in range(first, last + 1, step):
        archive.add(log.records(t - W, t))
        if t >= 28:
            yield t, *archive.limits()


def four_weeks(log, last, step):
    for t in range(49, last + 1):
        archive = Archive(14 // step, UPDATE // step)
        for day in range(t - 28, t + 1, step):
            archive.add(log.records(day - 14, day))
        yield t, *archive.limits()


def complete(log, first, last, step):
    days, N = releases(log, first, last, step)
    q = UPDATE // step
    low, T = complete_limits(N, 14 // step, q)
    for t, edge_low in zip(days[q:], low):
        yield t, edge_low, edge_low + T


def binary_growing(log, first, last, step):
    days, N = releases(log, first, last, step)
    q = UPDATE // step
    for j in range(q, len(days)):
        # Corollary 3: an edge must recur if it was absent between the two snapshots
        certain = (N[j - q + 1:j] == 0).any(axis=0)
        yield days[j], certain, np.ones_like(certain)


def binary_complete(log, first, last, step):
    days, N = releases(log, first, last, step)
    q = UPDATE // step
    certain, possible = binary_limits(N > 0, 14 // step, q)
    yield from zip(days[q:], certain, possible)


def evaluate(log, archive, first, queries, W=14, total=False):
    """Bounds on F for all queries of an archive, checked against the event log."""
    rows = []
    for t, low, high in queries:
        common = (log.records(t - UPDATE - W, t - UPDATE) > 0) & (log.records(t - W, t) > 0)
        new = log.records(t - UPDATE, t)
        # limits from binary releases only say whether an edge has a new record
        true = new > 0 if low.dtype == bool else new
        assert ((low <= true) & (true <= high))[common].all()
        if total:
            lo, hi = recurrence_with_total(low, high, common, new.sum())
        else:
            lo, hi = recurrence(low, high, common)
        rows.append(dict(
            archive=archive, window=W, first=t - 28 if first is None else first, day=t,
            C=common.sum(), F=(common & (new > 0)).sum(), lo=lo, hi=hi,
            unresolved=(low < high).sum(),
        ))
    return pd.DataFrame(rows)


def primary_sample(log):
    last = log.queries()[-1]
    yield evaluate(log, "daily counts, growing", 21, growing(log, 21, last, 1))
    yield evaluate(log, "daily counts, growing, total", 21, growing(log, 21, last, 1), total=True)
    yield evaluate(log, "daily counts, growing, early", 14, growing(log, 14, last, 1))
    for W in (13, 15):
        yield evaluate(log, "daily counts, growing", 21, growing(log, 21, last, 1, W), W)
    yield evaluate(log, "daily counts, complete", 21, complete(log, 21, last, 1))
    yield evaluate(log, "daily counts, four weeks", None, four_weeks(log, last, 1))
    yield evaluate(log, "daily binary, growing", 21, binary_growing(log, 21, last, 1))
    yield evaluate(log, "daily binary, complete", 21, binary_complete(log, 21, last, 1))
    for first in range(21, 28):
        yield evaluate(log, "weekly counts, growing", first, growing(log, first, last, 7))
        yield evaluate(log, "weekly counts, complete", first, complete(log, first, last, 7))
        yield evaluate(log, "weekly binary, growing", first, binary_growing(log, first, last, 7))
        yield evaluate(log, "weekly binary, complete", first, binary_complete(log, first, last, 7))
    yield evaluate(log, "weekly counts, four weeks", None, four_weeks(log, last, 7))


def full_series(log):
    """The archives of Section 4.6, which do not exclude the long gap."""
    last = log.days
    yield evaluate(log, "daily counts, growing", 21, growing(log, 21, last, 1))
    yield evaluate(log, "daily binary, complete", 21, binary_complete(log, 21, last, 1))
    for first in range(21, 28):
        yield evaluate(log, "weekly counts, growing", first, growing(log, first, last, 7))
        yield evaluate(log, "weekly binary, complete", first, binary_complete(log, first, last, 7))


def schedule(log, first, step):
    """Edges seen in a schedule and, for weekly releases, the attainable sums of F."""
    days, N = releases(log, first, log.queries()[-1], step)
    seen = N > 0
    row = dict(step=step, first=first, last=days[-1], edges=seen.any(axis=0).sum(),
               in_every_release=seen.all(axis=0).sum())
    if step == 7:
        row["attainable"] = " ".join(map(str, joint_totals(N)))
    return row


def main():
    tables, schedules = [], []
    for name in FILES:
        log = EventLog(read_events(name))
        tables += [d.assign(network=name, series="primary") for d in primary_sample(log)]
        if log.long_gaps():
            tables += [d.assign(network=name, series="full") for d in full_series(log)]
        schedules.append(dict(network=name, **schedule(log, 21, 1)))
        for first in range(21, 28):
            schedules.append(dict(network=name, **schedule(log, first, 7)))
        print(name, "done")
    pd.concat(tables).to_csv("results/archives.csv", index=False)
    pd.DataFrame(schedules).to_csv("results/schedules.csv", index=False)


if __name__ == "__main__":
    main()
