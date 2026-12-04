# Systematic (daily-to-monthly) strategies with the strongest long-run, out-of-sample evidence, and their accessibility to a European retail algo trader

Scope note: these notes cover the slower-frequency alternative to day trading. Research was done in December 2026 using about 18 web searches/fetches. Many figures come from secondary summaries (Alpha Architect, CXO Advisory, Top Traders Unplugged) rather than the original PDFs; that is flagged where it applies. Items marked "[background, unverified this session]" are well-known results I did not re-verify with a fetched source. The report writer should treat them as lower confidence or leave them out.

---

## 1. Time-series momentum / trend following (TSMOM, CTA indices, simple retail versions)

### Takeaway
Trend following on diversified futures has the longest and broadest evidence base of any systematic strategy: more than 100 years of backtests across dozens of markets, plus about 25 years of live CTA index data. The live record shows long, painful flat-to-down stretches, though, including a roughly 20% drawdown in 2024-25. Its real value is diversification and "crisis alpha" (2008, 2022) rather than a high standalone Sharpe. After a weak 2023-2025 it recovered in 2026.

### Cited Findings
**Long-run evidence (backtest)**
- Hurst, Ooi & Pedersen, "A Century of Evidence on Trend-Following Investing" (AQR, published in the Journal of Portfolio Management). It uses monthly returns for 67 markets across four asset classes (equity indices, bonds, commodities, currencies) back to 1880. Every market had a positive average return; the average single-market Sharpe ratio was about 0.4; the diversified portfolio Sharpe was 0.76 *net of simulated fees and costs*, with strong diversification benefits — [Alpha Architect summary](https://alphaarchitect.com/2018/02/time-series-momentum-aka-trend-following-the-historical-evidence/); [AQR paper page](https://www.aqr.com/library/journal-articles/a-century-of-evidence-on-trend-following-investing); [PDF copy](https://fairmodel.econ.yale.edu/ec439/hurst.pdf)
- Same paper: a "trend smile". Trend has done particularly well in extreme up or down years for equities — [Alpha Architect](https://alphaarchitect.com/2018/02/time-series-momentum-aka-trend-following-the-historical-evidence/)
- Follow-up "Trends Everywhere" (Babu, Levine, Ooi, Pedersen, Stamelos): the gross Sharpe of 12-month TSMOM was 1.17 on traditional assets and 1.34 on alternative assets. These are *gross* backtest figures, so don't mix them up with Hurst et al. — [Alpha Architect](https://alphaarchitect.com/2020/04/23/trend-following-is-everywhere/)
- [background, unverified this session] Moskowitz, Ooi & Pedersen (2012, JFE), "Time Series Momentum": 58 liquid futures/forwards, 1985-2009. The past 12-month excess return predicts the next month's return in every asset class. The diversified TSMOM portfolio had a Sharpe of about 1+ gross and did best in extreme markets (including 2008). Hurst et al. also report positive performance in every decade, with roughly 11% net annualised return at 10% vol. Verify against the PDFs before quoting the numbers.

**Live record (SG Trend Index = 10 largest trend-following CTAs, since 2000)**
- 2008: SG Trend +20.9% vs MSCI ACWI −42.2%. 2022: SG Trend +27.4% vs MSCI ACWI −18.4% — [Cambridge Associates, Aug 2025](https://publishedresearch.cambridgeassociates.com/?p=19140)
- May 2024 to May 2025: SG Trend −20.4%, its "second largest drawdown since inception in 2000". Over the same period HFRI Equity Hedge returned +10.9% and MSCI ACWI +18.3% — [Cambridge Associates](https://publishedresearch.cambridgeassociates.com/?p=19140)
- Since 2000: 16 drawdowns greater than 10%, roughly one every 18-24 months. Cambridge Associates' verdict is that trend is "not broken", just cyclical, and that signal strength was below average in mid-2025 — [Cambridge Associates](https://publishedresearch.cambridgeassociates.com/?p=19140)
- June 2025: SG Trend +1.52%, with a 12-month trailing return of −15.05% and max drawdown of 20.61%. September 2025: +5.73%. The broader SG CTA Index was down more than 8% YTD by late May 2025 — [AlternativesWatch Jun 2025](https://www.alternativeswatch.com/2025/06/02/trend-following-hedge-funds-endure-more-pain-societe-generale-indices/); [AlternativesWatch Sep 2025](https://www.alternativeswatch.com/2025/09/02/ctas-trend-following-hedge-funds-rebound-h1-rout-societe-generale-indices/)
- Full-year 2025 (provisional, single third-party source): SG Trend Index +2.39%, December +1.92%. BTOP50 trailing 12 months +2.81%. BarclayHedge CTA Index provisional +3.16% for 2025 — [Top Traders Unplugged](https://www.toptradersunplugged.com/?p=20381); [TheFullFX](https://thefullfx.com/ctas-end-2025-on-a-positive-note/). Not confirmed against Société Générale's own data. The year was a deep H1 loss followed by an H2 recovery.
- 2026 YTD: SG Trend +7.33% to end-May 2026 (May −0.18%), versus SG CTA +5.00% and SG Short-Term Traders +1.87% — [Wisdom Trading May 2026 recap](https://wisdomtrading.com/insights/managed-futures-may-2026-trend-recap/). Top Traders Unplugged reported SG Trend reaching double-digit YTD returns by April 2026 — [TTU April 2026](https://www.toptradersunplugged.com/trend-following-performance-report-april-2026/). The June 2026 figures conflict between sources, and I found no H2-2026 data.
- The 2025 SG Trend constituents include AQR, Aspect, PIMCO, Systematica/BlueTrend, Transtrend, Winton and others — [SocGen constituents PDF](https://wholesale.banking.societegenerale.com/fileadmin/indices_feeds/SG_CTA_Index_Constituents.pdf)
- [background, unverified this session] SG Trend had a very poor 2023 (roughly −4% to −5%) and a modestly positive 2024. Taken together, 2023-2025 was a weak stretch after the 2022 peak.

**Simple retail versions (Faber 10-month SMA tactical allocation)**
- Rule: hold the asset when the monthly close is above its 10-month SMA, otherwise hold cash. The original in-sample period was 1972-2005, with out-of-sample extensions through 2008 and 2012 and a 2018 JPM "Revisited 10 Years Later" update — [CXO Advisory](https://www.cxoadvisory.com/technical-trading/long-term-outperformance-from-trends-defined-by-moving-averages); [Alpha Architect](https://alphaarchitect.com/are-uber-simple-asset-allocation-systems-robust/)
- Skeptical evidence: an out-of-sample test on 1927-1977 data suggests the simple TAA strategy is "not robust", and that a fixed allocation achieves similar performance — [Alpha Architect, "Are uber-simple asset allocation systems robust?"](https://alphaarchitect.com/are-uber-simple-asset-allocation-systems-robust/)
- Faber acknowledged that the 10-month window may itself have been optimised on the test period, which is why he tested on other markets — [CXO Advisory](https://www.cxoadvisory.com/technical-trading/long-term-outperformance-from-trends-defined-by-moving-averages)

**Dispersion between CTAs**
- CTA returns vary widely by trend horizon and manager (CFM, AIMA, CFA Institute 2026 pieces on short- vs long-term trend). One 2025 arXiv paper re-evaluates short- vs long-term trend factors in CTA replication — [CFM](https://www.cfm.com/steady-trends-the-reality-of-cta-return-dispersion/); [AIMA](https://www.aima.org/journal/aima-journal---edition-144/article/a-trend-following-deep-dive-the-dynamics-of-dispersion.html); [CFA Institute 2026](https://rpc.cfainstitute.org/blogs/enterprising-investor/2026/decoding-cta-allocations-by-trend-horizon); [arXiv 2507.15876](https://arxiv.org/html/2507.15876v1) (not read in detail)

### Inferences
- For an individual, a realistic forward expectation for diversified trend is a net Sharpe of roughly 0.3-0.7. The century backtest gives 0.76 net. The live SG Trend over 2000-2026 has clearly delivered less, with multi-year flat periods. The main selling point is low or negative correlation to equities in crashes and inflation shocks (2008, 2022), not maximum return.
- Single-asset MA timing of equities (Faber-style) mostly cuts drawdowns rather than raising returns. Its robustness is debated, and taxable switching makes it worse for a European individual. Multi-asset, multi-market diversification is where most of the trend Sharpe comes from (single-market Sharpe ~0.4 vs portfolio 0.76).
- 2023-2025 is a live reminder that a retail trend system can lose ~20% and stay underwater for one to two years even when it is "working as designed".

### Gaps
- Official SG Trend annual figures for 2023, 2024 and 2025, and 2026 YTD to November, were not verified from Société Générale directly. Only third-party figures were found.
- No verified out-of-sample figures from Faber's 2018 update.
- Exact MOP (2012) and Hurst et al. return/vol tables were not fetched (paywall/PDF not parsed).

---

## 2. Cross-sectional equity factors: momentum, value, carry, low-volatility/quality, multi-factor

### Takeaway
Equity factor premia (value, momentum, quality/low-vol) are well documented over long histories. Returns have been much weaker since publication, though, and they come with brutal multi-year drawdowns: value in 2018-2020 and momentum crashes in 1932 and 2009. As standalone retail strategies they are weaker-evidenced *net* than diversified trend, and the realistic route to them is cheap UCITS factor ETFs rather than a self-built long/short book.

### Cited Findings
**Post-publication decay**
- McLean & Pontiff (2016, JF), 97 predictors: long-short returns are 26% lower out-of-sample (pre-publication but outside the sample period) and 58% lower post-publication. The roughly 32% difference is attributed to publication-informed trading. Declines are bigger for predictors with high in-sample returns, and post-publication returns are lower for predictors that are cheaper to arbitrage — [McLean & Pontiff PDF](https://Www.Gwern.net/doc/economics/2016-mclean.pdf); [Ivey copy](https://ivey.uwo.ca/media/3775549/pontiff.pdf)
- Jacobs & Müller, 241 anomalies across 39 markets: the US is the only country with a reliable post-publication decline, estimated at 62% equal-weighted and 66% value-weighted — [Jacobs & Müller working paper](https://www.wiwi.hu-berlin.de/en/Professorships/bwl/finance/seminars/papers-fin-acc-res-seminars/17s/jacobs.pdf)

**Momentum crashes**
- Daniel & Moskowitz, "Momentum Crashes" (JFE 2016, vol. 122(2)). The two worst months for winners-minus-losers momentum were consecutive: July-August 1932, when the past-loser decile rose 232%. From March to May 2009 the past-loser decile rose about 156-163% while winners gained about 8%. Crashes happen in market rebounds after bear markets, because shorting losers then behaves like a short call option — [NBER w20439](https://www.nber.org/papers/w20439); [Columbia PDF](https://business.columbia.edu/sites/default/files-efs/pubfiles/4607/mom11.pdf)
- Cumulative crash losses are cited as about 91% (June-August 1932) per Alpha Architect, or 89% (1932) and 66% (2009) over two-month windows per an Erasmus thesis. The figures differ by window and method — [Alpha Architect](https://alphaarchitect.com/momentum-trends/); [Erasmus thesis](https://thesis.eur.nl/pub/67665/Thesis-564345-Oren-Justin-Ventura.pdf)

**Value: drawdown and recovery**
- In Q4 2025, value returned +8.34% versus momentum +0.77% (Morningstar factor monitor). Momentum had led in 2024 — [Morningstar](https://global.morningstar.com/en-gb/stocks/amid-messy-us-value-stock-comeback-investors-shouldnt-turn-away)
- Assenagon: value was the top factor in 2025. Its "Pure Value" (sector/country neutral) strategy earned about 6% excess return, while a Value Index strategy with country/sector tilts earned about 15%. How value is measured changes the answer a lot — [Assenagon, Mar 2026](https://www.assenagon.com/en/news-events/newsroom/detail/factor-performance-2025-value-in-focus)
- AQR value spreads (as summarised by Morningstar, data to Sept 2026) were still historically wide: 80th percentile in the US and 62nd in EM, but only 42nd (below average) in developed international — [Morningstar](https://www.morningstar.com/financial-advisors/valuation-spreads-continue-favor-value-stocks)
- International value outperformed US growth in 2025 per MSCI — [MSCI](https://www.msci.com/research-and-insights/blog-post/international-value-has-outshone-us-growth)
- [background, unverified this session] Fama-French HML had a drawdown from around 2007 to 2020, peaking at roughly −50% or more by late 2020. AQR documented the 2018-2020 "value bust" as one of the worst in history before a sharp 2021-22 rebound.

**Carry, low-vol, quality, multi-factor**
- No specific 2020-2026 sources were fetched this session. See Gaps.

### Inferences
- Treat published long-run factor premia as upper bounds. Halving them (per McLean & Pontiff) is a reasonable starting haircut for US equity factors, before retail implementation costs.
- Momentum is the factor most at risk of sudden crashes. It is the stock-level cousin of trend and should not be the only position a small account holds.
- Long/short single-stock factor portfolios are hard for a retail investor to run (shorting costs, borrow, many positions). Long-only factor ETFs capture only part of the premium and add market beta.

### Gaps
- No verified long-run Sharpe or drawdown figures for carry (FX/bond/commodity), betting-against-beta/low-vol, or quality (e.g., Koijen et al. "Carry"; Frazzini & Pedersen BAB; Asness et al. QMJ).
- No verified live track record of multi-factor funds (e.g., AQR style premia, which fell sharply in 2018-2020 [background, unverified]).
- No list of specific UCITS factor ETF TERs was gathered.

---

## 3. Trend following and momentum in crypto

### Takeaway
Academic evidence supports time-series momentum in crypto (Liu & Tsyvinski, RFS 2021). The effect is concentrated in bull markets, though, rests on a short (~10-15 year) and highly regime-dependent history, and cross-sectional crypto momentum is weaker. This matches the user's own finding that daily crypto TSMOM was the only surviving signal, but it should be treated as fragile.

### Cited Findings
- Liu & Tsyvinski, "Risks and Returns of Cryptocurrency" (NBER w24877, 2018; RFS 2021): strong time-series momentum in bitcoin, ripple and ethereum at daily and weekly horizons (weaker for ethereum). Investor-attention proxies forecast returns — [NBER](https://nber.org/papers/w24877); [SSRN](https://papers.ssrn.com/abstract=3226806)
- Liu, Tsyvinski & Wu, "Common Risk Factors in Cryptocurrency": three factors (market, size, momentum) capture the cross-section of crypto returns — [Yale Cowles PDF](https://cowles.yale.edu/sites/default/files/2022-10/LiuTsyvinskiWu2019%20COMMON%20RISK%20FACTORS.pdf)
- Han, Kang & Ryu: evidence of time-series momentum is strong but evidence of cross-sectional momentum is weak. TSMOM is concentrated in bullish markets: buying after market falls yields negative profits in most cases. Altcoins co-move with bitcoin because they lack fundamentals — [AUT/ACFR paper](https://acfr.aut.ac.nz/__data/assets/pdf_file/0009/918729/Time_Series_and_Cross_Sectional_Momentum_in_the_Cryptocurrency_Market_with_IA.pdf)
- Fieberg et al. "CTREND": a trend factor built from 28 technical signals across more than 3,000 coins, 2015-2022 — [JFQA/Cambridge](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/S0022109024000747)

### Inferences
- The crypto sample contains only a handful of independent bull/bear cycles. A strong backtest Sharpe may largely reflect "long during the 2017, 2020-21 and 2024 bull runs". Out-of-sample decay should be expected as the market institutionalises (spot ETFs since 2024).
- Crypto trend is best treated as a small satellite, sized by volatility, inside a broader diversified trend book, not as a core strategy.
- Costs (exchange fees and spreads) and EU tax treatment (often taxed as private disposals, varying by country) can eat much of the edge for frequent daily rebalancing.

### Gaps
- No live (non-backtest) crypto trend fund track records found.
- No published crypto TSMOM performance for 2022-2026 found this session.

---

## 4. Volatility risk premium (option selling / short vol)

### Takeaway
The volatility risk premium is real and long-lived: implied volatility has exceeded realised volatility by about 4 vol points on average since 1990. Systematic index put-writing has historically earned roughly equity-like returns with lower volatility. The return distribution is short-tail, though. The way the trade is structured (leveraged, path-dependent short-VIX products) can turn a premium into a wipe-out, as XIV showed in February 2018. It is a risk premium with crash exposure, not "alpha".

### Cited Findings
- Cboe PUT (S&P 500 PutWrite) index, Dec 1990 to Mar 2017: 9.9% annualised vs 10.1% for the S&P 500; volatility 9.7% vs 14.2%; max drawdown −33% vs −50% — [Neuberger Berman](https://www.nb.com/documents/public/en-us/uncovering_the_equity_index_putwrite_strategy.pdf)
- Bondarenko (via Cboe): average implied vol 19.3% vs realised 15.1% over 1990-2018, a 4.2-point volatility risk premium. PUT had higher Sharpe, Sortino and Stutzer ratios than the other indices studied. Cboe is not neutral here — [Cboe](https://www.cboe.com/insights/posts/white-paper-shows-volatility-risk-premium-facilitated-higher-risk-adjusted-returns-for-put-index)
- GMO (Feb 2018): put-writing can deliver equity-like long-run returns with smaller drawdowns and less sensitivity to valuations — [GMO](https://www.gmo.com/globalassets/articles/insights/global-equity/2018/ncvl_value-of-short-volatility-strategies_2-18.pdf)
- XIV (inverse VIX ETN, Credit Suisse) had about $1.9bn in assets and lost about 96% on 5 Feb 2018. Its value fell to 20% or less of the prior close, which triggered an "acceleration event" and termination. The VIX jumped 115.6% (17.31 to 37.32) in one day — [ETF.com](https://www.etf.com/sections/news/inverse-vix-etn-shuts-down); [BIS Quarterly Review, Mar 2018](https://www.bis.org/publ/qtrpdf/r_qt1803t.htm) (BIS cites an 84% fall; SLCG cites 97%, about $2bn — [SLCG](https://www.slcg.com/resources/blog/686))
- XIV was a daily-rebalanced short VIX-futures product, structurally different from cash-secured put-writing. Its collapse is not a verdict on put-writing — [WisdomTree](https://www.wisdomtree.com/gb/insights/blog/option-selling-put)

### Inferences
- For an individual, VRP harvesting means selling index options, with costs and margin. Its tail risk correlates with equity crashes, so it *adds* to equity-crash exposure rather than diversifying it, which is the opposite of trend.
- Sizing and avoiding leverage matter more than the signal. Most retail blow-ups come from leverage and short-dated (including 0DTE) positions.
- In Europe, US-listed options-income ETFs are generally unavailable to retail. Direct options trading (e.g., Eurex or US index options via a broker such as IBKR, subject to suitability/derivatives permissions) is the realistic route.

### Gaps
- No verified data on PUT/BXM performance 2020-2026, on 0DTE-era effects on the volatility risk premium, or on the 2020 COVID and Aug 2024 VIX-spike drawdowns for put-writing.

---

## 5. Realistic Sharpe ratios after costs; the backtest-to-live gap; multiple testing

### Takeaway
Backtested Sharpe ratios shrink dramatically once a strategy goes live. Bank "alternative beta" products lost about 73% of their median backtest Sharpe (1.20 to 0.31), and roughly two-thirds of published equity anomalies fail to replicate under value-weighting. A realistic after-cost Sharpe for a well-built, diversified retail systematic portfolio is about 0.3-0.6. A self-made backtest above 1.0 at daily or lower frequency should be treated as likely overfit.

### Cited Findings
- Suhonen, Lennkh & Perez, "Quantifying Backtest Overfitting in Alternative Beta Strategies" (JPM 2017): about 215 strategies from 15-17 banks, with average backtest length 10.7 years and live 4.6 years. Median Sharpe was 1.20 in backtest and 0.31 live, a 73% drop. Only 18 matched or beat their backtests and 65 had a negative live Sharpe. The most complex strategies decayed more than 30 percentage points more than the simplest — [Alpha Architect](https://alphaarchitect.com/?p=36892); [CXO Advisory](https://www.cxoadvisory.com/big-ideas/live-performance-of-alternative-beta-products/)
- Same source: the industry habit of haircutting backtest Sharpe by 50% is "not conservative enough". Some of the gap may not be overfitting (e.g., regime change) — [CXO Advisory](https://www.cxoadvisory.com/big-ideas/live-performance-of-alternative-beta-products/)
- Hou, Xue & Zhang, "Replicating Anomalies" (RFS 2020): with NYSE breakpoints and value-weighted returns, 65% of 452 anomalies fail |t| ≥ 1.96 (96% of trading-friction anomalies), and 82% fail at the multiple-testing hurdle of t = 2.78. Microcaps (about 3% of market cap) drive many claimed anomalies — [IDEAS/RePEc](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html); [NBER w23394](https://www.nber.org/papers/23394)
- Counterpoint: Chen & Zimmermann (Fed FEDS 2021-037) note that the HXZ failure rate drops to 43.1% with equal-weighted returns and NYSE-Amex-NASDAQ breakpoints. The "replication crisis" headline depends on methodology — [Federal Reserve FEDS](https://www.federalreserve.gov/econres/feds/files/2021-037pap.pdf)
- Harvey, Liu & Zhu, "...and the Cross-Section of Expected Returns" (RFS 2016): a new factor should clear t > 3.0, and "most claimed research findings in financial economics are likely false" — [NBER w20592](https://nber.org/papers/w20592); [SSRN](https://papers.ssrn.com/abstract=2513152)
- Hurst et al. trend portfolio: Sharpe 0.76 net of assumed fees and costs (backtest), against a live SG Trend record with drawdowns greater than 10% every 18-24 months — [Alpha Architect](https://alphaarchitect.com/2018/02/time-series-momentum-aka-trend-following-the-historical-evidence/); [Cambridge Associates](https://publishedresearch.cambridgeassociates.com/?p=19140)

### Inferences
- Rule of thumb for the user's own research: haircut in-sample Sharpe by at least 50-75%, demand t > 3 for any new signal, and prefer simple rules shared across many markets over tuned single-market rules. This matches the user's own finding that intraday ML models showed no edge.
- Simplicity is protective: complex strategies decayed about 30 percentage points more live (Suhonen et al.).

### Gaps
- No single authoritative source on the typical live net Sharpe of retail systematic traders (no large-sample retail data found).

---

## 6. Passive buy-and-hold global index versus these strategies, after costs and taxes, for an individual

### Takeaway
Over most recent periods, a cheap global equity UCITS ETF has beaten trend and factor strategies on absolute return. In May 2024 to May 2025, MSCI ACWI returned +18.3% while SG Trend lost 20.4%. Systematic strategies earn their place mainly as *diversifiers* in equity crashes or inflation shocks (2008, 2022). They are rarely a replacement for the equity premium once an individual's costs and taxes are included.

### Cited Findings
- MSCI ACWI vs SG Trend: 2008 −42.2% vs +20.9%; 2022 −18.4% vs +27.4%; May 2024 to May 2025 +18.3% vs −20.4% — [Cambridge Associates](https://publishedresearch.cambridgeassociates.com/?p=19140)
- Long-run PUT vs S&P 500: similar returns (9.9% vs 10.1%) at lower volatility, 1990-2017 — [Neuberger Berman](https://www.nb.com/documents/public/en-us/uncovering_the_equity_index_putwrite_strategy.pdf)
- The managed-futures UCITS ETF (iMGP DBi) charges a 0.75% product cost — [Deutsche Börse](https://www.cashmarket.deutsche-boerse.com/cash-en/Stay-Informed/newsroom/press-releases/Deutsche-B-rse-Welcomes-iM-Global-Partner-as-New-ETF-Issuer-4934364). [background, unverified] Global equity UCITS ETFs (e.g., MSCI World/ACWI/FTSE All-World trackers) typically charge about 0.07-0.22% TER.

### Inferences
- Taxes: in many EU jurisdictions, frequent rebalancing realises gains each year, while buy-and-hold accumulating ETFs defer tax (country-specific, e.g., Germany's Vorabpauschale, Dutch Box 3 deemed-return regime). This structurally favours passive holding for individuals. It needs country-specific confirmation.
- A defensible retail framing: core passive global equity plus a 10-30% sleeve of diversified trend (DIY or via UCITS ETF/fund). This uses trend's crisis-alpha property rather than expecting it to beat equities.

### Gaps
- No sourced long-run head-to-head comparison (e.g., 1990-2026 CAGR/Sharpe/max DD) of MSCI World vs SG Trend vs a 60/40 or trend-overlay blend.
- No country-specific tax analysis gathered.
- No SPIVA-type evidence for European active funds fetched this session.

---

## 7. Minimum capital and instruments for an individual in Europe (futures, micro futures, UCITS ETFs)

### Takeaway
A properly diversified DIY futures trend system needs about $100k or more (Carver's recommended minimum). Below that, position discreteness ("lumpiness") prevents proper diversification even with micro contracts. Smaller European accounts are better served by a UCITS managed-futures ETF (available since March 2025), UCITS CTA mutual funds, or a coarse ETF-based trend rotation. US-domiciled ETFs are generally not purchasable by EU retail investors under PRIIPs.

### Cited Findings
- Carver recommends a minimum of $100,000 to trade futures systematically. UK traders can use less via CFDs and spread bets (which are restricted or unavailable in some EU countries) — [Harriman House interview](https://harriman.house/?p=1768634)
- Carver's blog ("Diversification and small account size") discusses the difficulty of holding a properly diversified futures portfolio without large capital because of discretisation, and suggests a minimum of about 4 contracts as a "natural" maximum position per instrument — [qoppac blog](https://qoppac.blogspot.com.es/2016/03/diversification-and-small-account-size.html)
- Forum comment attributed to Carver: the absolute minimum is "probably around the 50k mark", though he was unsure whether he uses 50k or 100k (weak evidence) — [Elite Trader](https://test.elitetrader.com/et/threads/fully-automated-futures-trading.289589/page-405)
- Micro futures are one-tenth the size of their E-mini counterparts. Broker minimums of $500-$2,500 are not the binding constraint; risk-based sizing is (e.g., about $5k minimum equity for 1 MES at 1% risk with a 10-point stop) — [NinjaTrader](https://ninjatrader.com/futures/blogs/minimum-capital-required-for-futures-trading/); [StoneX](https://futures.stonex.com/trade-micro-futures-contracts); [NexusFi](https://nexusfi.com/a/risk-management/futures-trading-minimum-capital-requirements)
- iMGP DBi Managed Futures Fund R USD UCITS ETF launched March 2025 (Paris). It is Europe's first managed-futures UCITS ETF and replicates the US DBMF approach of targeting the pre-fee performance of leading CTAs using liquid futures. Product cost is 0.75% and the class is accumulating. It listed on Xetra (DBMF:GY) in February 2026 and has a EUR-hedged class (MFEH); sources conflict on the hedged class's listing date (Deutsche Börse 18 May 2026 vs Paris 21 Sept 2026) — [HedgeNordic](https://hedgenordic.com/2025/03/europe-gets-its-managed-futures-ucits-etf-with-imgp-dbi-launch); [ETF Express Feb 2026](https://etfexpress.com/2026/02/03/imgp-dbi-now-available-on-deutsche-borse-xetra/); [Deutsche Börse](https://www.cashmarket.deutsche-boerse.com/cash-en/Stay-Informed/newsroom/press-releases/Deutsche-B-rse-Welcomes-iM-Global-Partner-as-New-ETF-Issuer-4934364); [RankiaPro](https://rankiapro.com/en/news/imgp-dbi-managed-futures-eur-hedged-etf-euronext-paris/)
- Other UCITS trend vehicles are mutual funds rather than ETFs, from AQR, Winton, Man AHL, PIMCO and Deka — [HedgeNordic](https://hedgenordic.com/2025/03/europe-gets-its-managed-futures-ucits-etf-with-imgp-dbi-launch)

### Inferences
- Practical tiers for a European individual:
  - (a) Under about €25k: a UCITS managed-futures ETF/fund, or a monthly ETF trend rotation across UCITS equity/bond/gold ETFs (coarse, with fewer markets and lower Sharpe).
  - (b) About €25k-100k: micro futures (equity indices, gold, some FX, Treasuries via micro yield contracts) with a reduced instrument set. Expect lumpy positions and a higher tracking error to "true" trend.
  - (c) Over about €100k: a Carver-style diversified futures system with 15-30+ instruments. The user's existing Saxo-based data layer (UICs) suggests Saxo is the broker. Check Saxo's micro-futures availability and per-contract commissions.
- PRIIPs means the classic US managed-futures/trend ETFs (DBMF, KMLM, CTA) are not directly buyable by EU retail. The UCITS DBi clone is the main ETF exception. Futures and options themselves are not subject to the PRIIPs KID restriction in the same way.

### Gaps
- No verified current EU-broker commission or margin figures for micro futures.
- No verified Carver capital-per-instrument formula figures from his books ("Systematic Trading", "Leveraged Trading", "Advanced Futures Trading Strategies").
- No live performance data for the iMGP DBi UCITS ETF since its March 2025 launch.

---

## 8. Overall ranking by strength of evidence (synthesis)

### Takeaway
Ranked by strength of long-run, out-of-sample and live evidence, with retail practicality in mind: (1) diversified multi-asset trend following, (2) passive global equity beta as the benchmark to beat, (3) value/momentum/quality factor tilts via UCITS ETFs, (4) index put-writing/VRP, (5) crypto trend. Intraday/day-trading strategies have no comparable public evidence base.

### Cited Findings
- Trend: 67 markets, back to 1880, net Sharpe 0.76 (backtest); live SG Trend since 2000 with crisis alpha in 2008 (+20.9%) and 2022 (+27.4%), but a −20.4% drawdown in 2024-25 — [Alpha Architect](https://alphaarchitect.com/2018/02/time-series-momentum-aka-trend-following-the-historical-evidence/); [Cambridge Associates](https://publishedresearch.cambridgeassociates.com/?p=19140)
- Equity anomalies: 58% post-publication decay (McLean & Pontiff); 65% fail replication (HXZ) — [McLean & Pontiff](https://Www.Gwern.net/doc/economics/2016-mclean.pdf); [HXZ](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html)
- VRP: equity-like returns at lower vol since 1990, with crash tails (XIV −96% in one day) — [Neuberger Berman](https://www.nb.com/documents/public/en-us/uncovering_the_equity_index_putwrite_strategy.pdf); [ETF.com](https://www.etf.com/sections/news/inverse-vix-etn-shuts-down)
- Crypto TSMOM: real in the academic data but concentrated in bull markets — [Han, Kang & Ryu](https://acfr.aut.ac.nz/__data/assets/pdf_file/0009/918729/Time_Series_and_Cross_Sectional_Momentum_in_the_Cryptocurrency_Market_with_IA.pdf)

### Inferences
| Rank | Strategy | Evidence strength | Realistic net Sharpe (my estimate) | Worst-case behaviour | Retail EU practicality |
|---|---|---|---|---|---|
| 1 | Diversified futures trend (TSMOM) | Very strong: 100+ yr backtest, 25 yr live indices | ~0.3-0.7 | −20% DD, 1-2 yr underwater (2024-25) | Good above ~$100k DIY; UCITS ETF below |
| 2 | Passive global equity (benchmark) | Very strong | ~0.3-0.4 [background] | −40% to −50% (2008) | Trivial, cheapest, tax-efficient |
| 3 | Equity factors (value/mom/quality) | Strong in-sample, roughly halved post-publication | ~0.2-0.4 as a long-only tilt | Value 2018-20; momentum crashes up to ~−90% (1932) | Easy via UCITS factor ETFs; long/short hard |
| 4 | Index put-writing / VRP | Moderate-strong premium; tail-heavy | ~0.4-0.6 but negative skew | Equity-crash-correlated losses; leveraged short-vol wipe-out | Requires options access/permissions |
| 5 | Crypto trend | Weak-moderate: short sample, regime-dependent | Unknown live; backtests inflated | Bull-market dependence | Easy access, high costs/tax friction |

- The "Realistic net Sharpe" column is my judgement from the cited backtest and live figures, not a sourced number.
- Direct answer to the user's underlying question: no public, peer-reviewed or live-audited evidence was found of a *day-trading* algorithm with a durable edge available to individuals. The best-evidenced systematic edge is slow, diversified trend following, and even that delivers modest Sharpe with long dry spells.

### Gaps
- No direct academic evidence was gathered in this workstream on retail day-trader profitability (e.g., Barber, Lee, Liu & Odean on Taiwanese day traders; Chague et al. on Brazilian day traders). Another workstream may cover it.
