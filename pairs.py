"""Isolated pairs of 14-day windows (Sections 4.1, 4.2 and 4.6).

Writes results/networks.csv (Table 1) and results/pairs.csv (one row per pair).
"""

import numpy as np
import pandas as pd

from bounds import pair_limits, recurrence_with_total
from events import FILES, EventLog, read_events

W = 14


def compare(log, s, **labels):
    """The windows ending on days t-s and t, for every t."""
    primary = set(log.queries())
    rows = []
    for t in range(28, log.days + 1):
        x = log.records(t - s - W, t - s)
        y = log.records(t - W, t)
        r = log.records(t - s, t)
        common = (x > 0) & (y > 0)
        recurring = common & (r > 0)
        # without overlap every record of the later window is new
        low, high = pair_limits(x, y) if s < W else (y, y)
        lo, hi = recurrence_with_total(low, high, common, r.sum())
        rows.append(dict(
            **labels, update=s, day=t, primary=int(t in primary),
            A=(x > 0).sum(), B=(y > 0).sum(), R=(r > 0).sum(), U=((x > 0) | (y > 0)).sum(),
            C=common.sum(), F=recurring.sum(),
            D=(common & (y > x)).sum(), falling=(recurring & (y < x)).sum(),
            total=r.sum(), h=r.sum() - low.sum(), lo=lo, hi=hi,
        ))
    return pd.DataFrame(rows)


def main():
    networks, tables = [], []
    for name in FILES:
        events = read_events(name)
        log = EventLog(events)
        distinct = np.unique(events, axis=0)
        queries = log.queries()
        networks.append(dict(
            network=name,
            nodes=len(np.unique(events[:, :2])),
            edges=len(log.edges),
            records=len(events),
            retained=log.before[-1].sum(),
            days=log.days,
            repeated=len(events) - len(distinct),
            gap=" ".join(f"{a}-{b}" for a, b in log.long_gaps()),
            first_query=queries[0],
            last_query=queries[-1],
        ))
        for s in (1, 7, 14):
            tables.append(compare(log, s, network=name, data="original"))
        # Section 4.6: direction ignored, and identical records counted once
        undirected, merged = EventLog(events, directed=False), EventLog(distinct)
        tables.append(compare(undirected, 7, network=name, data="undirected"))
        tables.append(compare(merged, 7, network=name, data="merged"))
        print(name, "done")

    pd.DataFrame(networks).to_csv("results/networks.csv", index=False)
    pd.concat(tables).to_csv("results/pairs.csv", index=False)


if __name__ == "__main__":
    main()
