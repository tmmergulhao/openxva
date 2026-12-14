"""DTCC directly linked full ETRM events for uncleared USD 3–5y swap cohorts.

Run from the project root. Rate denominators are open trades at each landmark,
including those that subsequently exit for another reason in the age band.
Exclude IDs marked erroneous or revived (ambiguous history). The clean subset
also excludes any linked correction. No inference of client identities.
"""

import csv
import io
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

MONTHS = ("2025-03", "2025-05", "2025-07", "2025-09")
PRODUCTS = {"NA/Swap OIS USD": "OIS", "NA/Swap Fxd Flt USD": "Fixed-floating"}
OUTPUT = Path(__file__).resolve().parents[1] / "output/full-termination-cohorts.csv"


def read_day(day: date) -> list[tuple]:
    url = (
        "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_RATES_"
        + day.strftime("%Y_%m_%d.zip")
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=50) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
            break
        except (OSError, zipfile.BadZipFile):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)
    rows = []
    with archive, archive.open(archive.namelist()[0]) as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        fields = next(reader)
        ai, ei, ci, pi, ii, oi, ti, mi = [
            fields.index(k)
            for k in (
                "Action type",
                "Event type",
                "Cleared",
                "UPI FISN",
                "Dissemination Identifier",
                "Original Dissemination Identifier",
                "Event timestamp",
                "Expiration Date",
            )
        ]
        for r in reader:
            action, event = r[ai], r[ei]
            if (
                action == "NEWT"
                and event == "TRAD"
                and r[ci] == "N"
                and r[pi] in PRODUCTS
                and r[ti][:7] in MONTHS
                and r[mi]
            ):
                origin = date.fromisoformat(r[ti][:10])
                tenor = (date.fromisoformat(r[mi][:10]) - origin).days
                if 1095 <= tenor <= 1828:
                    rows.append((r[ii], "origin", PRODUCTS[r[pi]], origin))
            elif action in ("TERM", "EROR", "REVI", "CORR") and r[oi] and r[ti]:
                rows.append((r[oi], action, event, date.fromisoformat(r[ti][:10])))
    return rows


def summarise(origins: dict, events: dict) -> list[dict]:
    counts = defaultdict(lambda: [0, 0, 0])
    for ident, (product, origin) in origins.items():
        history = [
            (a, e, (d - origin).days)
            for a, e, d in events.get(ident, [])
            if 0 <= (d - origin).days < 364
        ]
        if any(a in ("EROR", "REVI") for a, _, _ in history):
            continue
        corrected = any(a == "CORR" for a, _, _ in history)
        exits = [(age, e) for a, e, age in history if a == "TERM"]
        age, event = min(exits, default=(364, ""))
        for lower in (0, 182):
            if age < lower:
                break
            for subset in ("all", "uncorrected"):
                if corrected and subset == "uncorrected":
                    continue
                row = counts[(origin.isoformat()[:7], product, lower, subset)]
                row[0] += 1
                if age < lower + 182:
                    row[1 if event == "ETRM" else 2] += 1
    return [
        {
            "cohort": m,
            "product": p,
            "age_start_days": a,
            "subset": s,
            "at_risk": n,
            "full_terminations": k,
            "other_exits": o,
        }
        for (m, p, a, s), (n, k, o) in sorted(counts.items())
    ]


def main() -> None:
    first, last = date(2025, 3, 1), date(2026, 10, 7)
    days = (first + timedelta(i) for i in range((last - first).days + 1))
    origins, events = {}, defaultdict(list)
    with ThreadPoolExecutor(8) as pool:
        for daily in pool.map(read_day, days):
            for ident, act, event, dt in sorted(daily, key=lambda x: x[1] != "origin"):
                if act == "origin":
                    origins[ident] = (event, dt)
                elif ident in origins:
                    events[ident].append((act, event, dt))
    rows = summarise(origins, events)
    with OUTPUT.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(origins)} origins, {len(rows)} cohort cells written to {OUTPUT}")


if __name__ == "__main__":
    main()
