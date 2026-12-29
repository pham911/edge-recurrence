"""Tables 2, 3, 4 and A1 and the other numbers quoted in Section 4.

Needs only the files written by pairs.py and archives.py.
"""

import pandas as pd

NETWORKS = ["CollegeMsg", "Email-EU"]

pairs = pd.read_csv("results/pairs.csv")
archives = pd.read_csv("results/archives.csv")
schedules = pd.read_csv("results/schedules.csv")


def pair(network, update, data="original", series="primary"):
    d = pairs[(pairs.network == network) & (pairs["update"] == update) & (pairs.data == data)]
    if series == "primary":
        d = d[d.primary == 1]
    return d.set_index("day")


def archive(network, name, window=14, series="primary"):
    d = archives[(archives.network == network) & (archives.archive == name)
                 & (archives.window == window) & (archives.series == series)]
    return d.set_index("day").sort_index()


def settled(d):
    """Do the limits decide whether more than half of the common edges recurred?"""
    return (2 * d.lo > d.C) | (2 * d.hi <= d.C)


def summary(d):
    d = d[d.C > 0]
    width = d.hi - d.lo
    return dict(
        queries=len(d),
        exact=(width == 0).sum(),
        settled=settled(d).sum(),
        lower=100 * d.lo.sum() / d.C.sum(),
        upper=100 * d.hi.sum() / d.C.sum(),
        mean_width=width.mean(),
        width=100 * width.sum() / d.C.sum(),
    )


def resolution(d):
    """First query day on which T = 0 for all edges."""
    days = d.index[d.unresolved == 0]
    return days[0] if len(days) else "none"


def table2():
    rows = []
    for net in NETWORKS:
        for s in (1, 7, 14):
            z = pair(net, s).sum(numeric_only=True)
            row = {"network": net, "update": s, "Jaccard": z.C / z.U, "F/C": z.F / z.C,
                   "F/A": z.F / z.A, "F/R": z.F / z.R}
            if s < 14:
                row |= {"D/C": z.D / z.C, "lower": z.lo / z.C, "upper": z.hi / z.C}
            rows.append(row)
    return (100 * pd.DataFrame(rows).set_index(["network", "update"])).round(2)


def table3():
    rows = []
    for net in NETWORKS:
        p = pair(net, 7)
        daily = archive(net, "daily counts, growing")
        total = archive(net, "daily counts, growing, total")
        for label, d in [
            ("Two count snapshots", p.assign(lo=p.D, hi=p.C)),
            ("Two snapshots with total", p),
            ("Daily binary, growing", archive(net, "daily binary, growing")),
            ("Daily binary, complete", archive(net, "daily binary, complete")),
            ("Weekly binary, complete", archive(net, "weekly binary, complete")),
            ("Weekly counts, growing", archive(net, "weekly counts, growing")),
            ("Daily counts, growing", daily),
            ("  days 28-34", daily.loc[:34]),
            ("  day 35 onward", daily.loc[35:]),
            ("  days 28-34, with total", total.loc[:34]),
            ("  day 35 onward, with total", total.loc[35:]),
            ("  starting on day 14", archive(net, "daily counts, growing, early")),
            ("Daily counts, complete", archive(net, "daily counts, complete")),
        ]:
            rows.append({"network": net, "information": label, **summary(d)})
    columns = ["queries", "exact", "settled", "lower", "upper"]
    return pd.DataFrame(rows).set_index(["network", "information"])[columns].round(2)


def table4():
    rows = []
    for net in NETWORKS:
        for step in ("daily", "weekly"):
            for history in ("growing", "four weeks"):
                d = archive(net, f"{step} counts, {history}").loc[49:]
                rows.append(dict(network=net, releases=step, history=history, **summary(d)))
    columns = ["queries", "exact", "settled", "mean_width", "width"]
    table = pd.DataFrame(rows).set_index(["network", "releases", "history"])[columns]
    return table.round({"mean_width": 1, "width": 2})


def table_a1():
    rows = []
    for net in NETWORKS:
        weekly = archive(net, "weekly counts, growing")
        for first, d in weekly.groupby("first"):
            rows.append(dict(network=net, offset=first - 21, releases=f"{first}-{d.index[-1]}",
                             exact=(d.lo == d.hi).sum(), queries=len(d),
                             resolution=resolution(d)))
    return pd.DataFrame(rows).set_index(["network", "offset"])


# Numbers in the text, one function per section

def section_4_2(net):
    p, one = pair(net, 7), pair(net, 1)
    missed = p.F.sum() - p.D.sum()
    exact = pd.concat([p[p.lo == p.hi], one[one.lo == one.hi]])
    return {
        "recurrences certified by an increase": p.D.sum(),
        "recurrences not recognized, %": 100 * missed / p.F.sum(),
        "of these with a falling count, %": 100 * p.falling.sum() / missed,
        "summed width removed by the total, %":
            100 * (1 - (p.hi - p.lo).sum() / (p.C - p.D).sum()),
        "exact with total, seven-day update": (exact["update"] == 7).sum(),
        "exact with total, one-day update": (exact["update"] == 1).sum(),
        "of all these with h = 0": (exact.h == 0).sum(),
    }


def section_4_3(net):
    p = pair(net, 7)
    daily = archive(net, "daily counts, growing")
    total = archive(net, "daily counts, growing, total")
    early = archive(net, "daily counts, growing, early")
    width, early_width = daily.hi - daily.lo, early.hi - early.lo
    only_pair = daily.index[settled(p) & ~settled(daily)]
    a, b = p.loc[51], daily.loc[51]
    n = {
        "width on days 28-34, % of the summed width": 100 * width.loc[:34].sum() / width.sum(),
        "width on day 34": width[34],
        "width on day 35": width[35],
        "pooled width from day 35, %": summary(daily.loc[35:])["width"],
        "resolution": resolution(daily),
        "days from the first release to resolution": resolution(daily) - 21,
        "last inexact query": width.index[width > 0][-1],
        "unresolved edges on days 66 and 77": f"{daily.unresolved[66]} {daily.unresolved[77]}",
        "width on days 66 and 77": f"{width[66]} {width[77]}",
        "resolution, first release on day 14": resolution(early),
        "summed width, first release on day 21": width.sum(),
        "summed width, first release on day 14": early_width.sum(),
        "inexact queries, first release on day 21": (width > 0).sum(),
        "inexact queries, first release on day 14": (early_width > 0).sum(),
        "same queries": ((width > 0) == (early_width > 0)).all(),
    }
    for W in (13, 15):
        other = archive(net, "daily counts, growing", window=W)
        n[f"resolution, window of {W} days"] = resolution(other)
    n |= {
        "day 51, common edges": a.C,
        "day 51, new records": a.total,
        "day 51, two snapshots with total": f"{a.lo}-{a.hi}",
        "day 51, archive": f"{b.lo}-{b.hi}",
        "day 51, smallest strict majority": a.C // 2 + 1,
        "day 51, true count": a.F,
        "decisions left open by the pair with total": (~settled(p)).sum(),
        "of these settled by the archive": (~settled(p) & settled(daily)).sum(),
        "days settled only by the pair with total": " ".join(map(str, only_pair)),
        "pooled width on days 28-34, %": summary(daily.loc[:34])["width"],
        "pooled width on days 28-34 with total, %": summary(total.loc[:34])["width"],
        "exact counts added by the total from day 35":
            summary(total.loc[35:])["exact"] - summary(daily.loc[35:])["exact"],
    }
    schedule = schedules[(schedules.network == net) & (schedules.step == 1)].iloc[0]
    n["edges present in every daily release"] = schedule.in_every_release
    for step in ("daily", "weekly"):
        binary = summary(archive(net, f"{step} binary, complete"))
        n[f"pooled width, complete {step} binary archive, %"] = binary["width"]
    return n


def section_4_4(net):
    d = archive(net, "daily counts, four weeks")
    return {
        "four weeks of daily releases, majority": (2 * d.lo > d.C).sum(),
        "four weeks of daily releases, no majority": (2 * d.hi <= d.C).sum(),
        "four weeks of daily releases, open": (~settled(d)).sum(),
        "weekly schedules resolved": (table_a1().resolution[net] != "none").sum(),
    }


def section_4_5(net):
    d = archive(net, "weekly counts, complete")
    d = d[d["first"] == 23]
    joint = schedules[(schedules.network == net) & (schedules["first"] == 23)].iloc[0]
    return {
        "schedule from day 23, queries": len(d),
        "schedule from day 23, inexact queries": (d.lo < d.hi).sum(),
        "schedule from day 23, edges with T > 0": d.unresolved.iloc[0],
        "schedule from day 23, sums of the separate limits": f"{d.lo.sum()}-{d.hi.sum()}",
        "schedule from day 23, attainable sums": joint.attainable,
        "schedule from day 23, true sum": d.F.sum(),
    }


def section_4_6(net):
    n = {}
    if net == "Email-EU":
        p = pair(net, 7, series="full")
        exact = p[(p.C > 0) & (p.lo == p.hi)]
        n |= {
            "full series, eligible queries": (p.C > 0).sum(),
            "full series, F/C in %": 100 * p.F.sum() / p.C.sum(),
            "full series, exact with total": len(exact),
            "full series, of these with an empty update": (exact.total == 0).sum(),
        }
        for step in ("daily", "weekly"):
            binary = archive(net, f"{step} binary, complete", series="full")
            days = binary.index[(binary.C > 0) & (binary.lo == binary.hi)]
            counts = summary(archive(net, f"{step} counts, growing", series="full"))
            n |= {
                f"full series, {step} binary, exact": len(days),
                f"full series, {step} binary, days": f"{days[0]}-{days[-1]}",
                f"full series, {step} counts, exact": counts["exact"],
                f"full series, {step} counts, pooled width in %": counts["width"],
            }
    for s in (1, 7):
        d = pair(net, s)
        z = d.groupby(d.index % 7)[["F", "C"]].sum()
        share = 100 * z.F / z.C
        n[f"F/C by weekday, update of {s}, %"] = f"{share.min():.2f}-{share.max():.2f}"
    z = pair(net, 7, "undirected").sum(numeric_only=True)
    n["F/C without direction, %"] = 100 * z.F / z.C
    z = pair(net, 7, "merged").sum(numeric_only=True)
    n["recurrences not recognized, records merged, %"] = 100 * (z.F - z.D) / z.F
    return n


def main():
    for name, table in [("table2", table2()), ("table3", table3()), ("table4", table4()),
                        ("tableA1", table_a1())]:
        table.to_csv(f"results/{name}.csv")
        print(f"\n{name}\n{table.to_string(na_rep='')}")

    with open("results/numbers_in_text.txt", "w") as out:
        for section, numbers in [("4.2", section_4_2), ("4.3", section_4_3), ("4.4", section_4_4),
                                 ("4.5", section_4_5), ("4.6", section_4_6)]:
            columns = [numbers(net) for net in NETWORKS]
            lines = [f"Section {section:<46}{NETWORKS[0]:>14}{NETWORKS[1]:>14}"]
            for key in columns[1]:
                values = [c.get(key, "") for c in columns]
                values = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in values]
                lines.append(f"{key:<54}{values[0]:>14}{values[1]:>14}")
            print("\n" + "\n".join(lines))
            out.write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()
