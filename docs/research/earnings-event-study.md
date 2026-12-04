# Earnings releases and the index: is there a move left after the first one?

The idea under test: a mega-cap reports after the close, index CFDs and futures
react within seconds, and a trader who is minutes late can still ride the rest
of the move. If the index kept going in the direction of its first reaction,
that would be the edge a "reports model" could build on. If it doesn't, reading
the reports faster or better cannot help an index trade on this stack.

## Data

- **Release times:** `trader data edgar` pulls every 8-K with Item 2.02
  (results of operations) from SEC EDGAR for the 12 default mega-caps: NVDA,
  AAPL, MSFT, AMZN, GOOGL, META, AVGO, TSLA, JPM, LLY, NFLX, ORCL. The
  acceptance stamp is real UTC; NVIDIA's 16:20 ET releases read 21:20Z in winter
  and 20:20Z in summer. Stored in `data/events/earnings.parquet`, keyed by
  accession number. TSLA's 09:00 ET 2.02 filings are delivery reports, kept
  because they move the stock. JPM and LLY report before the open, the rest
  after the close.
- **Index:** US500.I (`CfdOnIndex` 4913). 5-minute bars run from 2023-09 to
  2026-09; hourly bars from 2010. The CFD trades 23 h a day with a 17:00–18:00
  ET break. Before 2022, the hourly series has no bars from 16:00 to 18:00 ET.
  After-close releases in those years can't be entered within two hours, so the
  hourly study mostly measures pre-market releases before 2022.

## Method (`trader research earnings`, `trader.research.event_study`)

Per release `R`:

- the reference is the mid at the last bar close at or before `R − 15 min`,
  which catches a press release that runs a few minutes ahead of the 8-K stamp;
- the entry is the mid at the first bar close at or after `R + 10 min`, i.e. a
  slow trader acting on closed bars;
- the **side** is the sign of the move between the two;
- **continuation** = side × log return from entry to each exit: +15m, +30m,
  +1h, +2h, +4h, the next cash open (09:30 ET), that session's close, and the
  close a day later.

Releases within 90 minutes of each other are one event. The p-value comes from
a permutation test: shuffle sides across events and recompute the mean. That
keeps each event's own volatility, which is about 1.5× an ordinary evening's.
**Placebos** are the same clock time on weekdays more than 36 h from any
release. They show what the index does at that hour anyway. Costs are half the
stored bid/ask spread at entry plus half at exit.

## Results

5-minute bars, 2023-09 to 2026-09: 157 releases, 129 events, all measured.
Spread about 1.6 bp. The reaction from reference to entry averages 15.4 bp,
against 9.0 bp for placebos.

| window | n | continuation bp | t | hit | \|ret\| bp | placebo \|ret\| bp | p |
|---|---|---|---|---|---|---|---|
| 15m | 129 | −0.2 | −0.23 | 0.47 | 6.4 | 4.0 | 0.77 |
| 30m | 129 | −0.3 | −0.25 | 0.53 | 10.3 | 6.1 | 0.76 |
| 1h | 128 | +0.6 | 0.29 | 0.52 | 14.8 | 9.0 | 0.84 |
| 2h | 128 | +2.8 | 0.95 | 0.56 | 21.5 | 12.3 | 0.38 |
| 4h | 128 | +6.5 | 1.55 | 0.59 | 31.5 | 19.8 | 0.13 |
| next open | 128 | −2.2 | −0.45 | 0.47 | 41.0 | 30.9 | 0.60 |
| next close | 128 | −11.6 | −1.39 | 0.41 | 76.9 | 57.5 | 0.18 |
| day-2 close | 127 | −3.3 | −0.26 | 0.46 | 110.5 | 84.9 | 0.79 |

The half of events with the biggest reactions (≥ 12 bp) showed +12.2 bp at 4h
(t 2.18, p 0.04, hit 63%) and nothing elsewhere.

Hourly bars, 2010 to 2026: 680 events, 348 measured. No window showed
continuation. The only nominally significant cell was a *reversal* into the next
open on big reactions (−13.2 bp, p 0.02). The 5-minute sample doesn't show it
(−1.7 bp, p 0.69).

## Reading

- **Direction: no edge.** 32 cells were tested (8 windows × 2 subsets × 2 bar
  sizes). About 1.6 would clear p < 0.05 by chance; two did, and with opposite
  signs (continuation at 4h on 5m bars, reversal into the open on hourly bars).
  Neither survives a multiple-testing correction, and neither is backed by the
  other sample. Being 10 minutes late on a mega-cap release, the index from
  there on is a coin flip.
- **Volatility: yes, as expected.** After a release the index moves 1.3–1.7×
  as much as at the same hour on a quiet day, in every window and for days.
  This is predictable from the calendar alone, before any text is read. With
  CFDs it is useful for sizing and stops, not as a trade by itself.
- **Timing check:** the mean absolute 5-minute return spikes in the bar that
  closes at or after the release (8.4 bp against 3.2 bp for placebos), so the
  EDGAR stamps line up with the market's reaction.

## Not tested yet

- **Single stocks rather than the index**, e.g. NVDA itself after its own
  release, or AMD after NVDA. Saxo's CFDs on stocks follow cash hours, so the
  entry would be the next open, and the question becomes drift over days. This
  is the classic post-earnings drift, reported to have faded for large caps.
- **Text-conditioned sides.** This study takes the side from the price. A
  reports model would take it from the release (surprise against expectations,
  guidance), which is a different signal. The result above says the price's
  first reaction carries no follow-through. It does not rule out a text signal
  the first reaction missed, but it sets the bar: such a signal has to predict
  something the first few minutes of trading did not price.
- Macro releases (CPI, payrolls, FOMC), which move the index far more than any
  single company.
