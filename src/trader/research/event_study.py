"""Does an index keep moving after an earnings release, once you could act?

The question this answers: an earnings release hits, the index reacts within
seconds, and by the time a slow trader can act (``lag_minutes`` later) part of
the move is done. From that point on, does the index keep going in the
direction of the first reaction, or reverse, and by more than the spread?

Measurement, per release ``R`` (the EDGAR acceptance instant):

* ``pre``: the mid price at the last bar close at or before ``R - pre_minutes``.
  The 8-K can be stamped a few minutes after the press release, so the
  reference sits a little earlier to catch a move that starts before the stamp.
* ``entry``: the mid price at the first bar close at or after ``R + lag_minutes``.
  Nothing after that close is used to decide the side, so this is a price a
  trader acting on closed bars could have traded near.
* ``reaction = log(entry / pre)``; the trade's side is ``sign(reaction)``.
* For each exit window, ``ret = log(exit / entry)`` and
  ``continuation = side * ret``. Positive means the move kept going.

Fixed windows (``15m``, ``1h`` ...) are measured from the entry bar's close.
Session windows are clock times in ``session_tz``: ``next_open`` is the first
cash open after entry (the close of the bar ending at 09:30, i.e. the price just
before the open), ``next_close`` the cash close of that same session, and
``day2_close`` the close one business day later.

Each exit takes the first bar close at or after its target. When a target falls
in the CFD's daily maintenance break, that is the first bar after it reopens.

The null is the same measurement at the same clock time on days with no release
(``placebo``): an index has its own short-term momentum or mean reversion at
any hour, and only the difference from that is attributable to earnings. Each
event is compared with placebos at its own time of day, The p-value is a permutation
test that shuffles the reaction's side across events; placebos are reported
next to it so the event numbers can be read against an ordinary evening.

Releases closer together than ``cluster_minutes`` (several mega-caps reporting
the same evening) are one event, timed at the earliest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

__all__ = ["StudySpec", "cluster_events", "measure", "run_event_study"]

_FIXED = {"15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}
_SESSION = ("next_open", "next_close", "day2_close")
DEFAULT_WINDOWS: tuple[str, ...] = (*_FIXED, *_SESSION)


@dataclass(frozen=True)
class StudySpec:
    lag_minutes: int = 10
    pre_minutes: int = 15
    windows: tuple[str, ...] = DEFAULT_WINDOWS
    cluster_minutes: int = 90
    max_stale_minutes: int = 360  # the pre bar must have closed this recently
    max_entry_delay_minutes: int = 120
    max_exit_delay_minutes: int = 360
    session_tz: str = "America/New_York"
    cash_open: str = "09:30"
    cash_close: str = "16:00"
    placebo_exclusion_hours: float = 36.0
    placebo_per_event: int = 300
    bootstrap: int = 2000  # permutations for the p-value
    seed: int = 0
    profile_bars: tuple[int, int] = (-6, 12)  # bar offsets around release for the timing profile
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = [w for w in self.windows if w not in _FIXED and w not in _SESSION]
        if unknown:
            raise ValueError(f"unknown windows {unknown}; choose from {list(DEFAULT_WINDOWS)}")


# ------------------------------------------------------------------ prices


def _ns(index: pd.DatetimeIndex) -> np.ndarray:
    """Epoch nanoseconds, whatever unit the index stores (the lake uses microseconds)."""
    return pd.DatetimeIndex(index).tz_convert("UTC").as_unit("ns").asi8.astype(np.int64)


@dataclass(frozen=True)
class _Prices:
    close_ns: np.ndarray  # bar close instants, int64 ns UTC, ascending
    mid: np.ndarray
    spread_bps: np.ndarray  # full bid/ask spread in bps of mid (NaN when no ask)


def _stamps(ns: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(ns, dtype=np.int64).astype("datetime64[ns]")).tz_localize(
        "UTC"
    )


def _prices(bars: pd.DataFrame, horizon_minutes: int) -> _Prices:
    bars = bars.sort_values("time")
    close_time = _ns(pd.DatetimeIndex(bars["time"]) + pd.Timedelta(minutes=horizon_minutes))
    bid = bars["close"].to_numpy(float)
    ask = bars["close_ask"].to_numpy(float)
    has_ask = np.isfinite(ask) & (ask >= bid)
    mid = np.where(has_ask, (bid + ask) / 2.0, bid)
    spread = np.where(has_ask, (ask - bid) / mid * 1e4, np.nan)
    ok = np.isfinite(mid) & (mid > 0)
    return _Prices(close_time[ok], mid[ok], spread[ok])


def _first_close_at_or_after(p: _Prices, target_ns: np.ndarray, max_delay_ns: int):
    idx = np.searchsorted(p.close_ns, target_ns, side="left")
    valid = idx < len(p.close_ns)
    idx = np.minimum(idx, len(p.close_ns) - 1)
    valid &= (p.close_ns[idx] - target_ns) <= max_delay_ns
    return idx, valid


def _last_close_at_or_before(p: _Prices, target_ns: np.ndarray, max_stale_ns: int):
    idx = np.searchsorted(p.close_ns, target_ns, side="right") - 1
    valid = idx >= 0
    idx = np.maximum(idx, 0)
    valid &= (target_ns - p.close_ns[idx]) <= max_stale_ns
    return idx, valid


def _session_targets(entry_ns: np.ndarray, spec: StudySpec) -> dict[str, np.ndarray]:
    """UTC ns of the next cash open, that session's close, and the close a day later."""
    local = (
        pd.DatetimeIndex(entry_ns.astype("datetime64[ns]"))
        .tz_localize("UTC")
        .tz_convert(spec.session_tz)
        .tz_localize(None)
    )
    open_off = pd.Timedelta(spec.cash_open + ":00")
    close_off = pd.Timedelta(spec.cash_close + ":00")
    day = local.normalize()
    # an entry at or after today's open belongs to tomorrow's session
    after_open = (local - day) >= open_off
    dates = day.values.astype("datetime64[D]") + after_open.astype(int)
    dates = np.busday_offset(dates, 0, roll="forward")
    day2 = np.busday_offset(dates, 1)

    def at(d: np.ndarray, off: pd.Timedelta) -> np.ndarray:
        naive = pd.DatetimeIndex(d.astype("datetime64[ns]")) + off
        return _ns(naive.tz_localize(spec.session_tz, nonexistent="shift_forward"))

    return {
        "next_open": at(dates, open_off),
        "next_close": at(dates, close_off),
        "day2_close": at(day2, close_off),
    }


def measure(
    bars: pd.DataFrame, horizon_minutes: int, releases: pd.DatetimeIndex, spec: StudySpec
) -> pd.DataFrame:
    """Reaction and per-window returns for each release instant (vectorised).

    Returns one row per release with ``reaction``, ``spread_bps`` (at entry),
    ``valid``, and for every window ``ret_<w>`` / ``cost_<w>`` (round-trip cost
    in log units: half the spread at entry plus half at exit), NaN when the
    window could not be measured.
    """
    p = _prices(bars, horizon_minutes)
    minute = 60 * 10**9
    rel = _ns(releases)
    i_pre, ok_pre = _last_close_at_or_before(
        p, rel - spec.pre_minutes * minute, spec.max_stale_minutes * minute
    )
    i_in, ok_in = _first_close_at_or_after(
        p, rel + spec.lag_minutes * minute, spec.max_entry_delay_minutes * minute
    )
    valid = ok_pre & ok_in & (i_in > i_pre)
    out = pd.DataFrame(
        {
            "release": _stamps(rel),
            "entry_time": _stamps(p.close_ns[i_in]),
            "reaction": np.where(valid, np.log(p.mid[i_in] / p.mid[i_pre]), np.nan),
            "spread_bps": np.where(valid, p.spread_bps[i_in], np.nan),
            "valid": valid,
        }
    )
    entry_ns = p.close_ns[i_in]
    targets = {w: entry_ns + m * minute for w, m in _FIXED.items() if w in spec.windows}
    if any(w in spec.windows for w in _SESSION):
        sessions = _session_targets(entry_ns, spec)
        targets.update({w: sessions[w] for w in _SESSION if w in spec.windows})
    for w in spec.windows:
        i_out, ok_out = _first_close_at_or_after(
            p, targets[w], spec.max_exit_delay_minutes * minute
        )
        ok = valid & ok_out & (i_out > i_in)
        out[f"ret_{w}"] = np.where(ok, np.log(p.mid[i_out] / p.mid[i_in]), np.nan)
        half = (p.spread_bps[i_in] + p.spread_bps[i_out]) / 2.0 / 1e4
        out[f"cost_{w}"] = np.where(ok, half, np.nan)
    return out


def _profile(
    bars: pd.DataFrame, horizon_minutes: int, releases: pd.DatetimeIndex, spec: StudySpec
) -> pd.DataFrame:
    """Mean |bar return| by bar offset from the release: is the spike where we think?"""
    p = _prices(bars, horizon_minutes)
    rel = _ns(releases)
    step = horizon_minutes * 60 * 10**9
    base = np.searchsorted(p.close_ns, rel, side="left")  # first bar closing at/after R
    lo, hi = spec.profile_bars
    rows = {}
    for k in range(lo, hi + 1):
        i = base + k
        ok = (i >= 1) & (i < len(p.close_ns))
        i = np.clip(i, 1, len(p.close_ns) - 1)
        # only count the bar when it sits where it should (no gap in between)
        ok &= (
            np.abs(p.close_ns[i] - (p.close_ns[np.clip(base, 0, len(p.close_ns) - 1)] + k * step))
            < step
        )
        r = np.abs(np.log(p.mid[i] / p.mid[i - 1]))
        rows[k] = np.where(ok, r, np.nan)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ events


def cluster_events(events: pd.DataFrame, cluster_minutes: int) -> pd.DataFrame:
    """Merge releases within ``cluster_minutes`` of a cluster's first one."""
    events = events.sort_values("accepted").reset_index(drop=True)
    gap = pd.Timedelta(minutes=cluster_minutes)
    clusters: list[dict] = []
    for row in events.itertuples(index=False):
        if clusters and row.accepted - clusters[-1]["release"] <= gap:
            clusters[-1]["tickers"].append(row.ticker)
            continue
        clusters.append({"release": row.accepted, "tickers": [row.ticker]})
    frame = pd.DataFrame(clusters, columns=["release", "tickers"])
    frame["tickers"] = frame["tickers"].map(lambda t: ",".join(sorted(set(t))))
    return frame


def _placebos(
    releases: pd.DatetimeIndex, first: pd.Timestamp, last: pd.Timestamp, spec: StudySpec
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Same-clock-time instants on release-free weekdays, and the event each belongs to."""
    tz = spec.session_tz
    rng = np.random.default_rng(spec.seed)
    days = pd.bdate_range(first.tz_convert(tz).date(), last.tz_convert(tz).date())
    rel_ns = _ns(releases)
    excl = int(spec.placebo_exclusion_hours * 3600 * 10**9)
    stamps: list[np.ndarray] = []
    owner: list[np.ndarray] = []
    for k, release in enumerate(releases):
        local = release.tz_convert(tz)
        clock = local - local.normalize()
        naive = days + clock
        cand = naive.tz_localize(tz, nonexistent="shift_forward", ambiguous="NaT")
        cand = _ns(cand[~cand.isna()])
        pos = np.searchsorted(rel_ns, cand)
        near = np.full(len(cand), np.inf)
        for shift in (-1, 0):
            j = np.clip(pos + shift, 0, len(rel_ns) - 1)
            near = np.minimum(near, np.abs(cand - rel_ns[j]))
        cand = cand[near > excl]
        if len(cand) > spec.placebo_per_event:
            cand = rng.choice(cand, spec.placebo_per_event, replace=False)
        stamps.append(cand)
        owner.append(np.full(len(cand), k))
    flat = np.concatenate(stamps) if stamps else np.array([], dtype=np.int64)
    return _stamps(flat), np.concatenate(owner) if owner else np.array([])


def _summarise(
    ev: pd.DataFrame, pl: pd.DataFrame, owner: np.ndarray, spec: StudySpec, rng
) -> list[dict]:
    rows = []
    ev_side = np.sign(ev["reaction"].to_numpy())
    pl_side = np.sign(pl["reaction"].to_numpy())
    for w in spec.windows:
        cont = ev_side * ev[f"ret_{w}"].to_numpy()
        cost = ev[f"cost_{w}"].to_numpy()
        ok = np.isfinite(cont)
        n = int(ok.sum())
        pl_cont = pl_side * pl[f"ret_{w}"].to_numpy()
        row = {"window": w, "n": n}
        if n < 2:
            rows.append(row)
            continue
        c = cont[ok]
        mean = float(c.mean())
        # Permutation test: under "no continuation", the side the first reaction
        # picked is unrelated to what follows, so shuffling sides across events
        # gives the null. It keeps each event's own (high) volatility and any
        # post-event drift, which a placebo built from quieter days would not.
        ret = ev[f"ret_{w}"].to_numpy()[ok]
        side = ev_side[ok]
        perm = np.array([(rng.permutation(side) * ret).mean() for _ in range(spec.bootstrap)])
        centre = perm.mean()
        p_two = float((np.abs(perm - centre) >= abs(mean - centre)).mean())
        # Placebos, same clock time on release-free days: what the index does anyway.
        matched = [
            np.nanmean(v) if np.isfinite(v := pl_cont[owner == k]).any() else np.nan
            for k in np.flatnonzero(ok)
        ]
        pl_mean = float(np.nanmean(matched)) if np.isfinite(matched).any() else float("nan")
        pl_abs = float(np.nanmean(np.abs(pl[f"ret_{w}"].to_numpy())))
        row.update(
            {
                "mean_cont_bps": mean * 1e4,
                "t_stat": float(mean / (c.std(ddof=1) / np.sqrt(n))) if c.std() > 0 else None,
                "hit_rate": float((c > 0).mean()),
                "mean_abs_ret_bps": float(np.abs(ev[f"ret_{w}"].to_numpy()[ok]).mean() * 1e4),
                "mean_cost_bps": float(np.nanmean(cost[ok]) * 1e4),
                "net_bps": float((mean - np.nanmean(cost[ok])) * 1e4),
                "placebo_mean_cont_bps": pl_mean * 1e4,
                "placebo_abs_ret_bps": pl_abs * 1e4,
                "p_value": p_two,
            }
        )
        rows.append(row)
    return rows


def run_event_study(
    bars: pd.DataFrame,
    horizon_minutes: int,
    events: pd.DataFrame,
    spec: StudySpec | None = None,
) -> dict:
    """The full study: events vs same-clock placebos, for all events and big reactions.

    Args:
        bars: lake bars for the traded instrument (``time`` = bar open, UTC).
        horizon_minutes: the bar size.
        events: rows with ``ticker`` and ``accepted`` (UTC instant), e.g.
            :func:`trader.data.edgar.read_earnings`.
    """
    spec = spec or StudySpec()
    rng = np.random.default_rng(spec.seed)
    first, last = bars["time"].min(), bars["time"].max()
    events = events[(events["accepted"] > first) & (events["accepted"] < last)]
    clusters = cluster_events(events, spec.cluster_minutes)
    releases = pd.DatetimeIndex(clusters["release"])

    ev = measure(bars, horizon_minutes, releases, spec)
    ev["tickers"] = clusters["tickers"].to_numpy()
    placebo_times, owner = _placebos(releases, first, last, spec)
    pl = measure(bars, horizon_minutes, placebo_times, spec)

    measured = ev[ev["valid"]]
    big_cut = float(measured["reaction"].abs().median()) if len(measured) else float("nan")
    big = ev["valid"] & (ev["reaction"].abs() >= big_cut)
    # keep placebo ownership aligned when subsetting events
    big_idx = np.flatnonzero(big.to_numpy())
    remap = {old: new for new, old in enumerate(big_idx)}
    big_mask = np.isin(owner, big_idx)
    big_owner = np.array([remap[o] for o in owner[big_mask]], dtype=int)

    profile_ev = _profile(bars, horizon_minutes, releases[ev["valid"].to_numpy()], spec)
    profile_pl = _profile(bars, horizon_minutes, placebo_times[pl["valid"].to_numpy()], spec)

    pl_valid = pl["valid"].to_numpy()
    return {
        "spec": {k: v for k, v in asdict(spec).items() if k != "extra"},
        "horizon_minutes": horizon_minutes,
        "bars": {"first": str(first), "last": str(last), "rows": len(bars)},
        "events": {
            "releases": int(len(events)),
            "clusters": int(len(clusters)),
            "measured": int(ev["valid"].sum()),
            "placebos": int(pl_valid.sum()),
        },
        "reaction": {
            "event_mean_abs_bps": float(measured["reaction"].abs().mean() * 1e4),
            "placebo_mean_abs_bps": float(pl.loc[pl_valid, "reaction"].abs().mean() * 1e4),
            "big_threshold_bps": big_cut * 1e4,
            "mean_spread_bps": float(measured["spread_bps"].mean()),
        },
        "all": _summarise(ev, pl, owner, spec, rng),
        "big": _summarise(
            ev[big].reset_index(drop=True),
            pl[big_mask].reset_index(drop=True),
            big_owner,
            spec,
            rng,
        ),
        "profile": {
            "offset_bars": [int(k) for k in profile_ev.columns],
            "event_abs_ret_bps": [float(v) * 1e4 for v in profile_ev.mean()],
            "placebo_abs_ret_bps": [float(v) * 1e4 for v in profile_pl.mean()],
        },
        "event_rows": [
            {
                "release": str(r.release),
                "tickers": r.tickers,
                "reaction_bps": None if not r.valid else round(r.reaction * 1e4, 2),
                **{
                    w: (
                        None
                        if not np.isfinite(getattr(r, f"ret_{w}"))
                        else round(getattr(r, f"ret_{w}") * 1e4, 2)
                    )
                    for w in spec.windows
                },
            }
            for r in ev.itertuples(index=False)
        ],
    }
