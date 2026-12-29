"""Checks against the event files (Appendix A.1)."""

import numpy as np

from bounds import Archive, joint_totals
from events import FILES, EventLog, read_events


def last_active_day(log):
    """Row t holds the last day before t on which each edge had a record."""
    day = np.full_like(log.before, -1000)  # -1000: no record so far
    for t in range(1, log.days + 1):
        day[t] = np.where(log.records(t - 1, t) > 0, t - 1, day[t - 1])
    return day


def compare_counts(log):
    """U, C and F from the edge sets of the intervals and from the last active days."""
    last = last_active_day(log)
    primary = set(log.queries())
    cases = 0
    for s in (1, 7, 14):
        days = np.arange(28, log.days + 1)
        first, second = [], []
        for t in days:
            leaving = log.records(t - 14 - s, t - 14) > 0
            shared = log.records(t - 14, t - s) > 0
            entering = log.records(t - s, t) > 0
            earlier, later = leaving | shared, shared | entering
            first.append([(earlier | later).sum(), (earlier & later).sum(),
                          (earlier & entering).sum()])

            was_present = last[t - s] >= t - 14 - s
            second.append([(last[t] >= t - 14 - s).sum(),
                           (was_present & (last[t] >= t - 14)).sum(),
                           (was_present & (last[t] >= t - s)).sum()])
        first, second = np.array(first), np.array(second)

        # all days, primary sample, and the seven days of the week
        samples = [days > 0, np.isin(days, list(primary))]
        samples += [(days - 28) % 7 == k for k in range(7)]
        for sample in samples:
            assert (first[sample] == second[sample]).all()
            cases += 1
    return cases


def compare_archive(log, first, step):
    """Algorithm 1, which sees only the releases, against the block counts in the log."""
    K, q = 14 // step, 7 // step
    archive = Archive(K, q)
    least = np.array([log.records(d, d + step) for d in range(first - 14, first, step)])
    queries = 0
    for j, t in enumerate(range(first, log.queries()[-1] + 1, step)):
        archive.add(log.records(t - 14, t))
        if j > 0:
            r = (j - 1) % K
            least[r] = np.minimum(least[r], log.records(t - step, t))
        assert (archive.T == least.sum(axis=0)).all()  # Eq. (13)
        if j >= q:
            low, high = archive.limits()
            new = log.records(t - 7, t)
            update = [(j + K - i) % K for i in range(1, q + 1)]
            assert (low == new - least[update].sum(axis=0)).all()
            assert ((low <= new) & (new <= high)).all()
            queries += 1
    return queries


def list_histories(N):
    """Attainable sums of F for K = 2, from all histories of every edge."""
    sums = {0}
    for count in N.T.tolist():
        values = set()
        for x0 in range(count[0] + 1):  # the first block fixes the others
            x = [x0]
            for c in count:
                x.append(c - x[-1])
            if min(x) >= 0:
                values.add(sum(count[j - 1] > 0 and count[j] > 0 and x[j + 1] > 0
                               for j in range(1, len(count))))
        sums = {a + b for a in sums for b in values}
    return sorted(sums)


def main():
    cases = schedules = 0
    for name in FILES:
        events = read_events(name)
        log = EventLog(events)
        cases += compare_counts(log) + compare_counts(EventLog(events, directed=False))
        print(f"{name}: daily archive, {compare_archive(log, 21, 1)} queries agree")
        weekly = sum(compare_archive(log, first, 7) for first in range(21, 28))
        print(f"{name}: weekly archives, {weekly} queries agree")
        for first in range(21, 28):
            days = range(first, log.queries()[-1] + 1, 7)
            N = np.array([log.records(t - 14, t) for t in days])
            assert joint_totals(N) == list_histories(N)
            schedules += 1
    print("Combinations of network, direction, update and dates with equal U, C and F:", cases)
    print("Weekly schedules with equal joint totals:", schedules)


if __name__ == "__main__":
    main()
