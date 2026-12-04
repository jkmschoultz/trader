"""EDGAR import: Item 2.02 filtering, older pages, UTC stamps, and idempotent merges."""

from __future__ import annotations

import httpx
import pandas as pd
import pytest

from trader.data import edgar

TICKERS = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}
RECENT = {
    "accessionNumber": ["a-3", "a-2", "a-amend", "a-other"],
    "form": ["8-K", "8-K", "8-K/A", "8-K"],
    "items": ["2.02,9.01", "2.02,9.01", "2.02", "5.02"],
    "filingDate": ["2024-11-20", "2024-08-28", "2024-08-29", "2024-06-01"],
    "acceptanceDateTime": [
        "2024-11-20T21:21:20.000Z",
        "2024-08-28T20:21:16.000Z",
        "2024-08-29T12:00:00.000Z",
        "2024-06-01T12:00:00.000Z",
    ],
}
OLDER = {
    "accessionNumber": ["a-1"],
    "form": ["8-K"],
    "items": ["9.01, 2.02"],
    "filingDate": ["2019-11-14"],
    "acceptanceDateTime": ["2019-11-14T21:25:00.000Z"],
}


def _client(seen: list[str]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        assert request.headers["User-Agent"]
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json=TICKERS)
        if request.url.path.endswith("CIK0001045810.json"):
            files = [{"name": "CIK0001045810-submissions-001.json"}]
            return httpx.Response(200, json={"filings": {"recent": RECENT, "files": files}})
        if request.url.path.endswith("submissions-001.json"):
            return httpx.Response(200, json=OLDER)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": "test"})


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch):
    monkeypatch.setattr(edgar, "_PAUSE", 0.0)


def test_keeps_only_original_8k_item_202_across_pages():
    frame = edgar.earnings_releases("nvda", 1045810, client=_client([]))

    assert list(frame["accession"]) == ["a-1", "a-2", "a-3"]  # oldest first, no 8-K/A, no 5.02
    assert (frame["ticker"] == "NVDA").all()
    assert str(frame["accepted"].dt.tz) == "UTC"
    assert frame["accepted"].iloc[-1] == pd.Timestamp("2024-11-20 21:21:20", tz="UTC")


def test_import_merges_without_duplicates(tmp_path):
    first = edgar.import_earnings(tmp_path, ["NVDA", "NOPE"], client=_client([]))
    again = edgar.import_earnings(tmp_path, ["NVDA"], client=_client([]))

    stored = edgar.read_earnings(tmp_path)
    assert len(first) == len(again) == 3
    assert len(stored) == 3 and stored["accession"].is_unique
    assert stored["accepted"].is_monotonic_increasing
    assert edgar.read_earnings(tmp_path, ["MSFT"]).empty
