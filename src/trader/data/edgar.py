"""Earnings-release timestamps from SEC EDGAR, stored as point-in-time events.

A US company announcing results files a Form 8-K with **Item 2.02** ("Results of
Operations and Financial Condition") at, or within minutes of, its press
release. EDGAR stamps each filing with the instant it was accepted
(``acceptanceDateTime``, genuinely UTC: NVIDIA's 16:20 ET releases show as
21:20Z in winter and 20:20Z in summer). That stamp is the earliest moment the
filing was public, so it is the time an event study may treat the news as known.

Data comes from EDGAR's free JSON API (no key). The SEC asks automated clients
to identify themselves in the ``User-Agent`` header and to stay under 10
requests a second; set ``SEC_USER_AGENT`` to override the generic default.

Events live in ``<data_dir>/events/earnings.parquet``, one row per filing, keyed
by accession number, so re-running an import only adds what is new. This is the
first non-bar dataset in the lake: bars are keyed by (asset type, uic, horizon),
events by the instant they became known.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - typing only
    import httpx

log = logging.getLogger(__name__)

__all__ = [
    "EVENT_COLUMNS",
    "earnings_path",
    "earnings_releases",
    "import_earnings",
    "read_earnings",
    "ticker_ciks",
]

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
DEFAULT_USER_AGENT = "trader-research/0.1 (personal research)"
EARNINGS_ITEM = "2.02"
_PAUSE = 0.15  # seconds between requests; the SEC's limit is 10 per second

EVENT_COLUMNS: tuple[str, ...] = (
    "ticker",
    "cik",
    "accession",
    "form",
    "items",
    "filing_date",
    "accepted",
)


def _client() -> httpx.Client:
    import httpx

    agent = os.environ.get("SEC_USER_AGENT", DEFAULT_USER_AGENT)
    return httpx.Client(timeout=30.0, headers={"User-Agent": agent})


def _get_json(client: httpx.Client, url: str) -> dict:
    for attempt in range(5):
        response = client.get(url)
        if response.status_code in (429, 503):  # throttled: back off and retry
            time.sleep(1.0 + attempt)
            continue
        response.raise_for_status()
        time.sleep(_PAUSE)
        return response.json()
    response.raise_for_status()
    return {}


def ticker_ciks(client: httpx.Client | None = None) -> dict[str, int]:
    """Every listed ticker mapped to its SEC Central Index Key."""
    own = client is None
    client = client or _client()
    try:
        data = _get_json(client, TICKERS_URL)
    finally:
        if own:
            client.close()
    return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}


def _rows(block: dict) -> pd.DataFrame:
    """One ``filings`` block (the ``recent`` part or an older page) as a frame."""
    wanted = {
        "accessionNumber": "accession",
        "form": "form",
        "items": "items",
        "filingDate": "filing_date",
        "acceptanceDateTime": "accepted",
    }
    if not block.get("accessionNumber"):
        return pd.DataFrame(columns=list(wanted.values()))
    return pd.DataFrame({new: block.get(old, []) for old, new in wanted.items()})


def earnings_releases(ticker: str, cik: int, *, client: httpx.Client | None = None) -> pd.DataFrame:
    """Every 8-K carrying Item 2.02 that ``cik`` has filed, oldest first.

    EDGAR returns the latest ~1000 filings inline and older ones in extra pages;
    both are read. Amendments (8-K/A) are left out: they restate an earlier
    release rather than announce anything new.
    """
    own = client is None
    client = client or _client()
    try:
        data = _get_json(client, SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json"))
        filings = data.get("filings", {})
        blocks = [_rows(filings.get("recent", {}))]
        for page in filings.get("files", []):
            blocks.append(_rows(_get_json(client, SUBMISSIONS_URL.format(name=page["name"]))))
    finally:
        if own:
            client.close()

    frame = pd.concat(blocks, ignore_index=True)
    items = frame["items"].fillna("").astype(str)
    has_item = items.str.split(",").map(lambda parts: EARNINGS_ITEM in [p.strip() for p in parts])
    frame = frame[(frame["form"] == "8-K") & has_item].copy()
    frame["ticker"] = ticker.upper()
    frame["cik"] = int(cik)
    frame["accepted"] = pd.to_datetime(frame["accepted"], utc=True)
    frame["filing_date"] = pd.to_datetime(frame["filing_date"]).dt.date
    frame = frame.drop_duplicates("accession").sort_values("accepted")
    return frame[list(EVENT_COLUMNS)].reset_index(drop=True)


def earnings_path(data_dir: Path) -> Path:
    return Path(data_dir) / "events" / "earnings.parquet"


def read_earnings(data_dir: Path, tickers: list[str] | None = None) -> pd.DataFrame:
    """Stored earnings events, optionally for some tickers only, oldest first."""
    path = earnings_path(data_dir)
    if not path.exists():
        return pd.DataFrame(columns=list(EVENT_COLUMNS))
    frame = pd.read_parquet(path)
    if tickers:
        frame = frame[frame["ticker"].isin([t.upper() for t in tickers])]
    return frame.sort_values("accepted").reset_index(drop=True)


def import_earnings(
    data_dir: Path, tickers: list[str], *, client: httpx.Client | None = None
) -> pd.DataFrame:
    """Fetch earnings releases for ``tickers`` and merge them into the event store.

    Returns the newly fetched rows. A ticker EDGAR does not know is skipped with
    a warning.
    """
    own = client is None
    client = client or _client()
    try:
        ciks = ticker_ciks(client)
        fetched = []
        for ticker in tickers:
            cik = ciks.get(ticker.upper())
            if cik is None:
                log.warning("%s: not in EDGAR's ticker list; skipped", ticker)
                continue
            rows = earnings_releases(ticker, cik, client=client)
            log.info("%s: %d earnings releases", ticker.upper(), len(rows))
            fetched.append(rows)
    finally:
        if own:
            client.close()

    if not fetched:
        return pd.DataFrame(columns=list(EVENT_COLUMNS))
    new = pd.concat(fetched, ignore_index=True)
    path = earnings_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = pd.concat([read_earnings(data_dir), new], ignore_index=True)
    merged = merged.drop_duplicates("accession", keep="last").sort_values("accepted")
    tmp = path.with_suffix(".tmp")
    merged.reset_index(drop=True).to_parquet(tmp, index=False)
    tmp.replace(path)
    return new
