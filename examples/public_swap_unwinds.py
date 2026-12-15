"""Count distinct new USD uncleared swaps with a directly linked early termination.

Run with Python 3.12. Reads the public DTCC CFTC rates archives, keeping only
cohort origins and matching lifecycle messages in memory. The 182-day event
window includes trade date. CORR is flagged without replaying amended terms.
The estimand is a reported trade lifecycle event, across all participant types.
"""

import collections
import csv
import io
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

start = date(2025, 12, 1)
days = [start + timedelta(i) for i in range(214)]


def extract(day: date) -> tuple[date, list[tuple[str, ...]] | str]:
    url = (
        "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/CFTC_CUMULATIVE_RATES_"
        + day.strftime("%Y_%m_%d")
        + ".zip"
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=45) as f:
                z = zipfile.ZipFile(io.BytesIO(f.read()))
            with z.open(z.namelist()[0]) as f:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                headers = next(reader)
                indices = [
                    headers.index(k)
                    for k in (
                        "Dissemination Identifier",
                        "Original Dissemination Identifier",
                        "Action type",
                        "Event type",
                        "Cleared",
                        "UPI FISN",
                        "Effective Date",
                        "Expiration Date",
                        "Event timestamp",
                    )
                ]
                records = []
                for row in reader:
                    a, b, act, event, clear, product, _effective, end, ts = [
                        row[j] for j in indices
                    ]
                    if (
                        day.month == 12
                        and act == "NEWT"
                        and event == "TRAD"
                        and clear == "N"
                        and product in ("NA/Swap OIS USD", "NA/Swap Fxd Flt USD")
                    ) and (
                        end
                        and ts
                        and ts[:7] == "2025-12"
                        and date.fromisoformat(end[:10]) - date.fromisoformat(ts[:10])
                        > timedelta(days=182)
                    ):
                        records.append((a, "origins", product, ts[:10], end[:10]))
                    if b and (event == "ETRM" or act in ("EROR", "CORR", "TERM")):
                        records.append((b, act, event, ts[:10], ""))
            return day, records
        except (OSError, zipfile.BadZipFile, csv.Error) as e:
            if attempt == 2:
                return day, str(e)
            time.sleep(0.3)


def main() -> None:
    origins = {}
    events = collections.defaultdict(list)
    missing = []
    with ThreadPoolExecutor(6) as pool:
        for d, rows in pool.map(extract, days):
            if isinstance(rows, str):
                missing.append((str(d), rows))
                continue
            for ident, act, ev, ts, end in sorted(
                rows, key=lambda row: row[1] != "origins"
            ):
                if act == "origins":
                    origins[ident] = (
                        ev,
                        date.fromisoformat(ts),
                        date.fromisoformat(end),
                    )
                elif ident in origins:
                    events[ident].append((act, ev, ts))
    if missing:
        raise RuntimeError(f"Incomplete archive coverage: {missing}")
    for product in ("NA/Swap OIS USD", "NA/Swap Fxd Flt USD"):
        ids = {i for i, (p, t, end) in origins.items() if p == product}

        def marked(i, pred):
            return any(
                pred(a, e)
                and ts
                and 0 <= (date.fromisoformat(ts) - origins[i][1]).days <= 182
                for a, e, ts in events[i]
            )

        errors = {i for i in ids if marked(i, lambda a, e: a == "EROR")}
        ids -= errors
        term = {
            i
            for i in ids
            if marked(i, lambda a, e: a in ("TERM", "MODI") and e == "ETRM")
        }
        corrections = {i for i in ids if marked(i, lambda a, e: a == "CORR")}
        print(
            product,
            len(ids),
            "ETRM",
            len(term),
            "corrected",
            len(corrections),
            "overlap",
            len(corrections & term),
            "errors removed",
            len(errors),
            flush=True,
        )

        for label, group in [
            ("all", ids),
            (
                "3-5 years",
                {
                    i
                    for i in ids
                    if 3 * 365 <= (origins[i][2] - origins[i][1]).days <= 5 * 365.25 + 2
                },
            ),
        ]:
            print(
                label,
                "total",
                len(group),
                "early",
                len(term & group),
                "TERM",
                sum(marked(i, lambda a, e: a == "TERM" and e == "ETRM") for i in group),
                "MODI",
                sum(marked(i, lambda a, e: a == "MODI" and e == "ETRM") for i in group),
            )


if __name__ == "__main__":
    main()
