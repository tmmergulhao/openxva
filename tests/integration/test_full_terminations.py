from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest


def test_age_band_denominators(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from examples.full_termination_cohorts import summarise

    start = date(2025, 3, 1)
    origins = {str(i): ("OIS", start) for i in range(6)}
    events = {
        "0": [("TERM", "ETRM", start)],
        "1": [("TERM", "ETRM", start + timedelta(days=182))],
        "2": [("TERM", "COMP", start + timedelta(days=50))],
        "3": [("CORR", "TRAD", start), ("TERM", "ETRM", start + timedelta(days=363))],
        "4": [("EROR", "", start)],
    }
    rows = {(r["age_start_days"], r["subset"]): r for r in summarise(origins, events)}
    assert [
        (rows[k]["at_risk"], rows[k]["full_terminations"])
        for k in [(0, "all"), (182, "all"), (182, "uncorrected")]
    ] == [(5, 1), (3, 2), (2, 1)]


def test_full_exit_and_quote_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from examples.price_full_terminations import price, value_books

    trees = tuple(
        value_books(8, 0.02, t, prior_unwind=p, full_termination=True)
        for t, p in ((0.5, False), (1.0, False), (1.0, True))
    )
    six, _, closed = trees
    assert six.orders[-1].signed_notional == pytest.approx(0.8)
    assert all(o.kind != "unwind" for o in closed.orders)
    early = six.pre_cva + np.einsum("n,nba->ba", six.state_pv, six.post_cva[..., -1])
    late = closed.pre_cva + np.einsum(
        "n,nba->ba", closed.state_pv, closed.post_cva[..., 0]
    )
    np.testing.assert_allclose(early, late, atol=1e-12)
    assert price(trees, (0.0, 0.0), "mixed")[1] == pytest.approx(0.0)
    assert price(trees, (1.0, 0.0), "mixed") == pytest.approx(
        price(trees, (1.0, 1.0), "mixed")
    )
    assert price(
        trees, (0.1, 0.2), "receiver", rebate=1.0, margin_bp=0.0
    ) == pytest.approx((0.0, 0.0), abs=1e-10)
