"""Event study: what the side and the returns may see, session targets, the null."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.research.event_study import StudySpec, cluster_events, measure, run_event_study

H = 5  # minutes per bar
NY = "America/New_York"


def _bars(start: str, days: int, path=None) -> pd.DataFrame:
    """24h, 5-minute bars; ``path(close_times)`` gives the mid at each bar close."""
    times = pd.date_range(start, periods=days * 24 * 60 // H, freq=f"{H}min", tz="UTC")
    closes = times + pd.Timedelta(minutes=H)
    mid = np.full(len(times), 100.0) if path is None else path(closes)
    return pd.DataFrame({"time": times, "close": mid - 0.005, "close_ask": mid + 0.005})


def _et(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=NY).tz_convert("UTC")


def _step(at: pd.Timestamp, size: float):
    return lambda closes: np.where(closes > at, 100.0 * (1 + size), 100.0)


def test_reaction_uses_only_bars_closed_by_entry():
    release = _et("2024-03-05 16:20")
    late = release + pd.Timedelta(minutes=40)  # moves after the 10-minute entry
    bars = _bars("2024-03-04", 4, _step(late, 0.01))
    out = measure(bars, H, pd.DatetimeIndex([release]), StudySpec())

    row = out.iloc[0]
    assert row["valid"]
    assert row["entry_time"] == release + pd.Timedelta(minutes=10)
    assert row["reaction"] == pytest.approx(0.0)  # the later jump is not part of the side
    assert row["ret_1h"] == pytest.approx(np.log(1.01))
    assert row["spread_bps"] == pytest.approx(1.0, rel=1e-3)


def test_reaction_counts_a_move_just_before_the_filing_stamp():
    release = _et("2024-03-05 16:20")
    bars = _bars("2024-03-04", 4, _step(release - pd.Timedelta(minutes=5), -0.02))
    row = measure(bars, H, pd.DatetimeIndex([release]), StudySpec(pre_minutes=15)).iloc[0]
    assert row["reaction"] == pytest.approx(np.log(0.98))


@pytest.mark.parametrize(
    ("release", "next_open", "next_close", "day2_close"),
    [
        ("2024-03-05 16:20", "2024-03-06 09:30", "2024-03-06 16:00", "2024-03-07 16:00"),
        (
            "2024-03-08 16:20",
            "2024-03-11 09:30",
            "2024-03-11 16:00",
            "2024-03-12 16:00",
        ),  # Fri, DST
        ("2024-03-05 06:30", "2024-03-05 09:30", "2024-03-05 16:00", "2024-03-06 16:00"),  # pre
        ("2024-11-01 16:20", "2024-11-04 09:30", "2024-11-04 16:00", "2024-11-05 16:00"),  # DST end
    ],
)
def test_session_windows_land_on_cash_open_and_close(release, next_open, next_close, day2_close):
    start = _et(release)
    marks = {
        name: _et(t)
        for name, t in {
            "next_open": next_open,
            "next_close": next_close,
            "day2_close": day2_close,
        }.items()
    }

    def path(closes):  # price steps up by 1 at each target, so each exit sees its own level
        level = np.full(len(closes), 100.0)
        for k, at in enumerate(marks.values(), start=1):
            level = np.where(closes >= at, 100.0 + k, level)
        return level

    bars = _bars(start.normalize() - pd.Timedelta(days=1), 10, path)
    row = measure(bars, H, pd.DatetimeIndex([start]), StudySpec()).iloc[0]
    assert row["ret_next_open"] == pytest.approx(np.log(101 / 100))
    assert row["ret_next_close"] == pytest.approx(np.log(102 / 100))
    assert row["ret_day2_close"] == pytest.approx(np.log(103 / 100))


def test_cluster_events_merges_same_evening_releases():
    events = pd.DataFrame(
        {
            "ticker": ["MSFT", "GOOGL", "META", "AAPL"],
            "accepted": [
                _et("2024-04-25 16:05"),
                _et("2024-04-25 16:01"),
                _et("2024-04-24 16:03"),
                _et("2024-05-02 16:30"),
            ],
        }
    )
    clusters = cluster_events(events, 90)
    assert list(clusters["tickers"]) == ["META", "GOOGL,MSFT", "AAPL"]
    assert clusters["release"].iloc[1] == _et("2024-04-25 16:01")


def test_study_finds_planted_continuation_and_none_without_it():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2024-01-02", periods=60, tz=NY)
    releases = [d + pd.Timedelta(hours=16, minutes=20) for d in days[::3]]
    sides = rng.choice([-1.0, 1.0], len(releases))

    def path(drift_after: float):
        def make(closes):
            logp = np.zeros(len(closes))
            for r, s in zip(releases, sides, strict=True):
                at = r.tz_convert("UTC")
                logp += np.where(closes > at, s * 0.004, 0.0)  # first reaction
                logp += np.where(closes > at + pd.Timedelta(minutes=60), s * drift_after, 0.0)
            return 100.0 * np.exp(logp)

        return make

    events = pd.DataFrame({"ticker": "X", "accepted": [r.tz_convert("UTC") for r in releases]})
    spec = StudySpec(windows=("2h",), bootstrap=500, placebo_per_event=40)

    drift = run_event_study(_bars("2024-01-01", 95, path(0.003)), H, events, spec)
    row = drift["all"][0]
    assert drift["events"]["measured"] == len(releases)
    assert drift["events"]["placebos"] > 0
    assert row["mean_cont_bps"] == pytest.approx(30.0, rel=0.05)
    assert row["hit_rate"] == 1.0

    flat = run_event_study(_bars("2024-01-01", 95, path(0.0)), H, events, spec)
    assert flat["all"][0]["mean_cont_bps"] == pytest.approx(0.0, abs=1e-6)
