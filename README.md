# Edge recurrence in overlapping network snapshots

Code and aggregate results for the article "Bounds on Edge Recurrence from Pairs and Sequences of Overlapping Network Snapshots".

If two snapshots of a temporal network cover overlapping time windows, an edge can appear in both although it had no new contact. The recurrence count F is the number of common edges that received a new record. The programs determine which values of F are compatible with the released snapshots: for two snapshots, for two snapshots and the total number of new records, and for regular archives of snapshots. They are applied to the networks CollegeMsg and Email-EU.

## Data

The event files are not part of the repository. Download them from the Stanford Network Analysis Project and put them into a folder `data` without unpacking them:

* https://snap.stanford.edu/data/CollegeMsg.txt.gz
* https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz

`events.py` compares the files with these SHA-256 checksums and stops if they differ:

```
50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa  CollegeMsg.txt.gz
f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6  email-Eu-core-temporal.txt.gz
```

## Running the programs

```
pip install -r requirements.txt
python pairs.py
python archives.py
python tables.py
python figures.py
python check_theory.py
python check_data.py
```

Run them in this order from the folder that contains this file. All six together take about a minute and up to 1 GB of memory. `tables.py`, `figures.py` and `check_theory.py` also run without the event files. The stored results were computed with Python 3.12, numpy 2.3.5, pandas 2.2.3 and matplotlib 3.10.8.

| Program | Purpose | Output |
| --- | --- | --- |
| `events.py` | reads the event files, counts records per edge and day, selects the query days (Section 3.6) | |
| `bounds.py` | Propositions 1 to 4, Algorithm 1, sums over several queries (Section 3) | |
| `pairs.py` | isolated pairs of windows (Sections 4.1, 4.2 and 4.6) | `networks.csv`, `pairs.csv` |
| `archives.py` | archives of snapshots (Sections 4.3 to 4.6) | `archives.csv`, `schedules.csv` |
| `tables.py` | Tables 2, 3, 4 and A1, other numbers in Section 4 | `table*.csv`, `numbers_in_text.txt` |
| `figures.py` | Figures 1 and 2 | `figures/` |
| `check_theory.py` | enumeration of small cases and random sequences (Appendix A.1) | screen |
| `check_data.py` | second count of U, C and F, archives against the event log (Appendix A.1) | screen |

The tables are in `results/`, with Table 1 in `networks.csv`. The screen output of the two checks is stored in `logs/`.

## Example

Two edges, windows of three blocks and updates of one block. The first edge has the counts 2, 3, 2 discussed in Section 3.4.

```python
import numpy as np
from bounds import Archive, recurrence, recurrence_with_total

archive = Archive(K=3, q=1)
for counts in [2, 1], [3, 1], [2, 2]:
    archive.add(np.array(counts))

low, high = archive.limits()        # new records per edge: 0 to 1 and 1 to 2
common = np.array([True, True])
recurrence(low, high, common)                 # F is 1 or 2
recurrence_with_total(low, high, common, 1)   # one new record in total: F is 1
```

## Columns

Letters have the same meaning as in the article. Days are counted from the first record of a file, and `day` is the query day t.

* `pairs.csv`: `data` is `original`, `undirected` (direction ignored) or `merged` (identical records counted once). `update` is the length of the update in days. `primary` marks the queries of the primary sample. `falling` counts the recurring edges with a lower count in the later window, `total` is the number of new records c, and `lo` and `hi` bound F if both count snapshots and c are known.
* `archives.csv`: `series` is `primary`, or `full` for Email-EU with the long gap. `window` is the window length and `first` the day of the first release. `lo` and `hi` bound F. `unresolved` counts the edges whose limits differ, which for count archives are the edges with T > 0.
* `schedules.csv`: `step` is the number of days between releases, `edges` the number of edges seen in any release, `in_every_release` the number present in all of them, and `attainable` lists the possible sums of F over all queries of a weekly schedule (Section 4.5).
