# Empirical Evidence on Day Trading Profitability and Intraday Strategies with Documented Edge

Research date: 4 December 2026. Evidence labels used below: [PEER] = peer-reviewed journal; [WP] = working paper (SSRN/NBER/central bank); [REG] = regulator statistics; [PRAC] = practitioner/blog/vendor; [BT] = backtest only; [LIVE] = live or audited record.

## 1. What do large-sample studies of retail day traders find?

### Takeaway
Every large, complete-population study finds the same thing. Most retail day traders lose money: roughly 70-97% depending on market, horizon and instrument. The losses persist over time, and in the leveraged-derivative venues a European retail trader would use (CFDs, options, futures), the loss share is 74-91%. No large-sample study I found contradicts this, and newer data (SEBI FY2025, 0DTE work 2023-2025) agrees with the older Taiwan and Brazil results.

### Cited Findings
**Taiwan (Barber, Lee, Liu & Odean). This is the gold-standard dataset: complete TWSE transaction records for 1992-2006.**
- [PEER] "The cross-section of speculator skill: Evidence from day trading," *Journal of Financial Markets* 18 (2014) 1-24. Covers all Taiwan day traders, 1992-2006. Traders are ranked on year-y returns and evaluated in year y+1. The top 500 earn 61.3 bp/day before fees and 37.9 bp/day after fees, and the bottom-ranked lose money on both measures. Abstract: "Less than 1% of the day trader population is able to predictably and reliably earn positive abnormal returns net of fees." — [EconPapers record](https://econpapers.repec.org/RePEc:eee:finmar:v:18:y:2014:i:c:p:1-24)
- [WP, older] An earlier draft (2004/2011) reports that more than eight in ten day traders lose money in a typical semiannual period. — [Barber et al., "Day Trading Skill" draft, Berkeley](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/Day%20Trading%20Skill%20110523.pdf)
- [WP] Losers keep trading. Experienced day traders (50+ days of experience) have a 95.3% probability of day trading again in the next 12 months, against 96.4% for previously profitable traders, so poor results barely reduce persistence. — [Barber, Lee, Liu, Odean, Zhang, "Learning fast or slow?", AEA 2019](https://aeaweb.org/conference/2019/preliminary/paper/ZKnGb4Zh); [eScholarship version](https://www.escholarship.org/content/qt7k75v0qx/qt7k75v0qx.pdf?t=ohrd1z)
- [PEER, context] The same group's "Just how much do individual investors lose by trading?" (*RFS* 2009) is the companion paper on aggregate Taiwanese retail losses. — [PDF](https://faculty.haas.berkeley.edu/odean/papers%20current%20versions/justhowmuchdoindividualinvestorslose_rfs_2009.pdf)

**Brazil (Chague, De-Losso & Giovannetti, "Day Trading for a Living?", 2019 WP, FGV EESP TD 525 / SSRN 3423101). Covers mini-index (WIN) futures.**
- [WP] The sample is every individual who began day trading Brazilian equity-index mini futures in 2013-2015. Among those who persisted more than 300 days, 97% lost money. Only about 1.1% earned more than the Brazilian minimum wage, and about 0.5% (0.4% in an earlier draft) earned more than a bank teller's starting salary. The best individual made about US$310/day with high risk. — [SSRN 3423101](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101); [IDEAS/RePEc](https://ideas.repec.org/p/fgv/eesptd/525.html); [Bloomberg coverage](https://www.bloombergquint.com/onweb/day-traders-in-brazil-study-would-ve-done-better-with-9-to-5-job)
- [PEER, 2025 follow-up] Chague & Giovannetti, *Brazilian Review of Finance* (2025), "The COVID-19 and day-trade pandemics in Brazil," documents a COVID-era surge to roughly 100,000 active individual day traders per day. — [RBFin](https://periodicos.fgv.br/rbfin/article/view/94291)
- [PRAC summary] Quantpedia's summary of the Brazil paper: "Retail Day Trading is an Uphill Battle." — [Quantpedia](https://quantpedia.com/retail-day-trading-is-an-uphill-battle/)

**EU retail CFDs (ESMA). This is the most directly relevant evidence for a European retail trader.**
- [REG] ESMA's March 2018 product-intervention decision cites national competent authority analyses showing that "74-89% of retail accounts typically lose money," with average losses per client of €1,600 to €29,000. This led to leverage caps (30:1 down to 2:1), margin close-out, negative-balance protection, and a mandatory firm-specific "% of retail accounts lose money" warning. — [ESMA press release](https://www.esma.europa.eu/node/84933); [ESMA notice of PI decisions](https://www.esma.europa.eu/sites/default/files/library/esma35-43-1135_notice_of_pi_decisions_on_cfds_and_binary_options.pdf); [CNMV (Spain) summary](https://www.cnmv.es/DocPortal/Aldia/medidascfdyopciones_ingles.pdf)
- [REG] Definition used in the warning: an account has "lost money" if the sum of realised and unrealised net CFD P&L over the 12-month calculation period is negative. — [ESMA renewal notice](https://www.esma.europa.eu/sites/default/files/library/esma35-43-1912_cfd_renewal_3_-_notice_en.pdf)
- [REG] FCA (UK) statement on the same measures. — [FCA](https://www.fca.org.uk/news/statements/fca-statement-esma-temporary-product-intervention-retail-cfd-binary-options)

**India (SEBI). This is the largest recent dataset, at roughly 9.6 million traders.**
- [REG] SEBI's July 2025 study found that about 91% of individual equity F&O traders lost money in FY2025, nearly the same as FY2024. Aggregate individual losses were ₹1,05,603 crore (about ₹1.06 lakh crore), up 41% from ₹74,812 crore in FY2024. The study covered the top 13 brokers, about 96 lakh (9.6 million) unique traders. — [Business Standard](https://www.business-standard.com/markets/news/net-losses-of-traders-in-fo-widens-in-fy25-sebi-study-125070701221_1.html); [Moneylife](https://moneylife.in/article/91-percentage-of-retail-traders-lost-money-in-derivatives-losses-in-fo-surged-41-percentage-to-rs105-lakh-crore-in-fy25-sebi-study/77613.html)
- [REG] SEBI's September 2024 study found that 93% of individual F&O traders lost money over FY22-FY24, with about ₹1.8 trillion in aggregate losses. — [Tribune India](https://www.tribuneindia.com/news/business/93-retail-traders-lost-money-in-fo-in-3-years-sebi-study/amp); [Business Standard](https://www.business-standard.com/markets/news/india-s-retail-derivatives-traders-lost-rs-1-8-trn-in-three-years-sebi-124092300832_1.html)
- [REG, secondary report] Intraday equity cash segment: of 6.9 million cash-segment traders, 36% did intraday trading, and 65-71% of those lost money between FY20 and FY24. — [Outlook Business](https://www.outlookbusiness.com/amp/story/ampstories/markets/sebi-flags-90-loss-rate-in-fo-trades-by-retail-investorsheres-what-data-shows) (secondary; I did not read the primary SEBI document)
- [WP] Agarwal, Ghosh, Prabhala & Zhao (2025) find that Indian retail activity is dominated by short-duration directional option bets escalating toward 0DTE, with significant losses. They cite SEBI's figure of INR 550 bn (about US$6.9 bn) lost in 2024. — [AEA 2026 program](https://www.aeaweb.org/conference/2026/program/paper/StD8aadb)

**US options and 0DTE (2022-2025)**
- [WP] Beckmeyer, Branger & Gayda (2023), "Retail traders love 0DTE options... but should they?" finds that retail lost money on 0DTE SPX options. Press coverage cites about $358k/day in losses (Bloomberg, Apr 2023) and an aggregate of about $70m-$125m depending on sample cutoff. About 60% of losses were attributed to transaction costs. — [Bloomberg](https://www.bloomberg.com/news/articles/2023-04-21/day-traders-lose-358-000-per-day-gambling-on-zero-day-options); [Neudata literature review](https://neudata.co/literature-reviews/zero-day-to-expiry-options-a-losing-bet-for-retail-traders). Coverage figures differ ($70m vs $125m) because of different sample windows.
- [WP] de Silva, Smith & So (2022), "Losing is Optional": US retail traders lost about $3bn on options trades from January 2010 to February 2021. — cited in [Neudata review](https://neudata.co/literature-reviews/zero-day-to-expiry-options-a-losing-bet-for-retail-traders)
- [PRAC/industry] Cboe's May 2025 analysis of 0DTE positioning shows that retail participation in SPX 0DTE kept growing through 2025. — [Cboe](https://www.cboe.com/insights/posts/0-dt-es-decoded-positioning-trends-and-market-impact)

**Crypto**
- [WP, BIS] Auer, Cornelli, Doerr, Frost & Gambacorta (BIS, 2022) built a database of crypto-exchange app users in 95 countries, 2015-2022. They estimate that 73-81% of retail investors lost money on their initial Bitcoin investments. This is model-based (it assumes $100/month purchases from the install month), not observed P&L, and it covers buyers in general, not day traders. — [Bloomberg](https://www.bloomberg.com/news/articles/2022-11-16/vast-majority-of-retail-investors-in-bitcoin-lost-money-bis-says); [The Register](https://www.theregister.com/2022/11/16/bitcoin_investors_lose/)
- [PRAC, weak] The often-repeated "95% of crypto day traders lose" figure (Cointelegraph) rests on secondary statistics and has no primary dataset. — [Cointelegraph](https://cointelegraph.com/news/day-trading-bitcoin-why-95-of-traders-lose-money-and-fail)

### Inferences
- The range across venues is narrow: 65-71% (Indian intraday cash equities, low leverage), 74-89% (EU CFDs), about 91-93% (Indian F&O), and 97% (Brazil persistent futures day traders). Loss rates rise with leverage, instrument complexity, and the time horizon measured (multi-year persistence is worse than single-year snapshots).
- Taiwan, Brazil, the EU, India and the US are different market structures across 1992-2025, and they produce the same picture. That makes "day trading is negative-sum for the typical retail participant" one of the most robust facts in empirical finance.
- The ESMA figures matter most for the user. Any EU CFD broker's legally mandated landing-page warning (typically 70-80%+ in my general knowledge; see Gaps) is a live, regulator-audited loss statistic.

### Gaps
- I did not retrieve the exact Brazil sample counts (I recall about 19,646 starters and about 1,551 who persisted more than 300 days, but did not verify this in this session).
- There is no consolidated ESMA dataset of current (2024-2026) firm-level CFD loss percentages. Individual broker disclosures exist, but I did not compile them.
- I found no peer-reviewed study that measures crypto *day-trader* (as opposed to buyer) profitability from exchange account data.
- I found no peer-reviewed 2024-2026 US study with account-level 0DTE retail P&L comparable to Beckmeyer et al.

## 2. What fraction of day traders are persistently profitable, and is past profitability predictive?

### Takeaway
Less than 1% of day traders are predictably profitable after fees (Taiwan), and about 1% earn even a minimum wage (Brazil). Past performance *is* modestly predictive at the extreme top tail: the top 500 Taiwanese traders by prior-year return go on to earn positive net returns the next year. But this skill is rare and concentrated, and most people cannot tell whether they belong to it before paying heavy tuition.

### Cited Findings
- [PEER] Taiwan: the top 500 traders ranked by year-y performance earn 37.9 bp/day after fees in year y+1, and less than 1% of the population is predictably profitable net of fees. Performance persistence exists, but only in the extreme right tail. — [Barber et al. 2014, JFM](https://econpapers.repec.org/RePEc:eee:finmar:v:18:y:2014:i:c:p:1-24)
- [WP] Taiwan: only the top ~4,000 day traders from the prior year (under 1% of the population) earn reliably positive returns after costs. — [Barber et al. draft](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/Day%20Trading%20Skill%20110523.pdf)
- [WP] Losing traders keep trading at nearly the same rate as winners (95.3% vs 96.4% continuation), so they learn slowly or not at all. — [Learning fast or slow?](https://aeaweb.org/conference/2019/preliminary/paper/ZKnGb4Zh)
- [WP] Brazil: 1.1% of persistent day traders earned more than minimum wage and about 0.5% more than a bank teller's starting salary. The top individual earned about US$310/day while bearing high risk. — [SSRN 3423101](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101)
- [PRAC] A practitioner essay arguing against day trading as a career, built mainly on the above studies. — [What Works in Trading (Substack)](https://whatworksintrading.substack.com/p/this-is-why-i-dont-believe-in-day)

### Inferences
- The base rate for "persistently profitable after costs" is about 1%. A new entrant should assume a prior of about 1% that they will be in the persistent-profit tail, and require strong out-of-sample evidence before believing otherwise.
- Persistence among the top traders (Taiwan) suggests that real skill exists. These are typically discretionary or semi-professional traders in a 1990s-2000s market with wider spreads and less HFT competition. Whether it carries over to modern, HFT-dominated markets is untested in these papers.

### Gaps
- No study I found tracks *algorithmic* retail day traders specifically (as opposed to all retail day traders).
- No equivalent persistence study for EU CFD accounts.

## 3. Which intraday strategies have published evidence, and how robust is it?

### Takeaway
Three families have serious published evidence: (i) **market intraday momentum** (first-half-hour or rest-of-day return predicts the last half hour), (ii) **opening-range breakout / intraday trend** (Zarattini-Aziz-Barbon), and (iii) **overnight/intraday return decomposition** effects. The academic evidence for (i) is strong and replicated across 60+ futures, but the predictable move is small (R² about 1-3%). The (ii) papers are working papers with optimistic cost assumptions, and an independent replication finds the ORB edge disappears after realistic spreads. (iii) is mostly a descriptive asset-pricing finding, not a tradeable intraday strategy. No published intraday strategy has a public, audited live track record for a retail-sized account.

### Cited Findings
**A. Market intraday momentum (peer-reviewed, replicated)**
- [PEER] Gao, Han, Li & Zhou, "Market intraday momentum," *Journal of Financial Economics* 129(2) (2018) 394-414. SPY 1993-2013. The first half-hour return (measured from the prior close) predicts the last half-hour return. Out-of-sample R² is about 1.2% (2.6% when the 12th half-hour return is added). The effect is stronger on volatile days, high-volume days, recession days and macro-news days. — [EconPapers](https://econpapers.repec.org/RePEc:eee:jfinec:v:129:y:2018:i:2:p:394-414); [WUSTL profile](https://profiles.wustl.edu/en/publications/market-intraday-momentum/); [Alpha Architect summary of SSRN version (2014)](https://alphaarchitect.com/2014/08/attention-prop-traders-the-first-half-hour-of-trading-predicts-the-last-half-hour/)
- [PEER] Baltussen, Da, Lammers & Martens, "Hedging demand and market intraday momentum," *JFE* 142 (2021) 377-403. More than 60 futures (equities, bonds, commodities, FX), 1974-2020. The rest-of-day return predicts the last-30-minute return in all asset classes, and the effect reverts over following days. The mechanism is gamma hedging by short-gamma option market makers and leveraged-ETF rebalancing. When net gamma exposure is positive, there is no significant intraday momentum. — [Notre Dame PDF](https://www3.nd.edu/~zda/intramom.pdf); [EconPapers](https://econpapers.repec.org/RePEc:eee:jfinec:v:142:y:2021:i:1:p:377-403); [Alpha Architect](https://alphaarchitect.com/hot-topic-does-gamma-hedging-actually-affect-stock-prices/)
- [WP] Decomposition: intraday predictability stems mainly from the *overnight* component of the first-half-hour return, not the opening half hour. — [Hull repository paper](https://hull-repository.worktribe.com/OutputFile/3016448)
- [WP] The effect has also been documented in China's CSI 300 ("last-hour momentum"). — [SJTU paper](https://www.acem.sjtu.edu.cn/ueditor/jsp/upload/file/20230705/1688558855821058862.pdf)
- [WP, 2025] A Da et al. paper on end-of-day reversals in individual stocks treats index-gamma-driven market intraday momentum as established. — [Notre Dame EOD.pdf](https://www3.nd.edu/~zda/EOD.pdf)
- [PRAC] Alpha Architect reported in-house backtests that did *not* support the original intraday momentum result (mentioned in their summary of Lou-Polk-Skouras). — [Alpha Architect](https://alphaarchitect.com/2015/02/overnight-momentum-vs-intraday-momentum/)

**B. Opening Range Breakout (ORB) and intraday trend-following (Zarattini, Aziz, Barbon). These are working papers, backtest only; the authors are linked to a trading-education business (Aziz/Bear Bull Traders) and a quant vendor (Concretum Group).**
- [WP/BT] Zarattini & Aziz, "Can Day Trading Really Be Profitable?" (SSRN 4416622, April 2023). 5-minute ORB on QQQ, 2016-2023. If the first 5-min bar is up (down), go long (short) at the open of the 2nd bar, with a stop at the other side of bar 1 and a target of 10R or the close. Reported: 24% hit rate, +0.13R per trade, about 33%/yr with 4x leverage. Commission is included, but no spread and no slippage, and there is no out-of-sample period. — [SSRN](https://papers.ssrn.com/abstract=4416622); [CXO Advisory review](https://www.cxoadvisory.com/technical-trading/day-trading-with-an-opening-range-breakout-strategy)
- [PRAC, independent replication] MQL5 blog (2026), "gross reproduced, net zero." Same rule on NQ, SPX, Dow, DAX and FTSE CFDs, January 2015 to June 2026, about 2,900 sessions each. Gross average R: NQ +0.131 (t=2.9), SPX +0.119 (t=2.4), DAX +0.116 (t=2.4), Dow +0.048, FTSE +0.050. Net of spread and slippage (NQ 2.5 pt, SPX 0.8 pt, Dow 4.0 pt, DAX 2.5 pt, FTSE 1.5 pt round trip): NQ +0.002, SPX −0.081, Dow −0.081, DAX −0.038, FTSE −0.079. "Net of costs no market is distinguishable from zero and four of five are negative." Costs consumed 6-12% of risk per trade. 2015-2017 was negative in every market, and 2021-2026 was at best +0.06R (NQ). A small directional edge versus a random-direction benchmark survives (about +0.10-0.13R, t≈2, in NQ, DAX and FTSE), but it is about the size of the round-trip cost. — [MQL5 blog](https://www.mql5.com/en/blogs/post/776235). Caveat: this is a blog with CFD costs, and futures with commission-only costs were not tested.
- [WP/BT] Zarattini, Barbon & Aziz, "A Profitable Day Trading Strategy for the U.S. Equity Market" (SSRN 4729284, 2024). Extends the 5-min ORB to "stocks in play" (high relative volume) across more than 7,000 US stocks, and finds 5 minutes is the best opening-range length. — [Univ. St. Gallen repository](https://alexandria.unisg.ch/server/api/core/bitstreams/a99aba00-f967-49b3-aceb-f544dc386e0b/content); [QuantConnect replication thread](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/p1) (community replications; results vary with cost and fill assumptions)
- [WP/BT] Zarattini, Aziz & Barbon, "Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)" (SFI Research Paper 24-97, May 2024, revised February 2025). A "Noise Area" band built from the average intraday move over the prior 14 days. The strategy trades breakouts beyond the band, uses trailing stops, and is flat at the close. Reported May 2007 to early 2024: 1,985% total return net of costs, 19.6% annualised, Sharpe 1.33. Cost assumptions: $0.0035/share commission plus $0.001/share slippage (secondary source). No live track record is mentioned. The paper won 4th place in the Quantpedia Awards 2025. — [Concretum summary](https://concretumgroup.com/beat-the-market-an-effective-intraday-momentum-strategy-for-sp500-etf-spy/); [SFI](https://www.sfi.ch/de/publications/n-24-97-beat-the-market-an-effective-intraday-momentum-strategy-for-s-p500-etf-spy); [CXO Advisory](https://www.cxoadvisory.com/momentum-investing/complex-intraday-time-series-momentum-strategy-applied-to-spy/); [HSG news on Quantpedia award](https://fsi.unisg.ch/de/newsdetail/news/quantpedia-awards-2025-fsis-barbon-and-team-secure-4th-place-with-intraday-momentum-strategy/)
- [PRAC] Quantified Strategies notes that slippage on such strategies can be significant and did not run its own backtest. — [Quantified Strategies](https://quantifiedstrategies.substack.com/p/systematic-intraday-trend-following)

**C. Overnight vs intraday return decomposition**
- [PEER] Lou, Polk & Skouras, "A tug of war: overnight versus intraday expected returns," *JFE* 134 (2019) 192-213. Across 14 cross-sectional strategies, profits are earned either entirely overnight or entirely intraday, typically with opposite signs. 100% of momentum's abnormal return is earned overnight, and the intraday component is insignificant. Reversal and other strategies earn their profits intraday. The explanation is clientele: individuals trade at the open, institutions during the day. The authors note that "trading costs will make the actual profitability of a trading strategy exploiting these overnight/intraday patterns much less attractive." — [LSE PDF](https://personal.lse.ac.uk/polk/research/TugOfWar.pdf); [LSE Research Online](https://researchonline.lse.ac.uk/id/eprint/87481)

**D. Short-term reversal / intraday mean reversion**
- [PEER/WP] de Groot, Huij & Zhou: standard weekly reversal on a broad European universe earns about 50 bp/week gross but is "highly negative" net of costs. Restricted to the largest stocks with turnover-reducing construction, it earns up to about 20 bp/week net. — [Quantpedia screener summary](https://quantpedia.com/Screener/Details/13); [EFMA 2011 paper](https://efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2011-Braga/papers/0259_update.pdf)
- [WP] Reversal returns proxy the returns to *liquidity provision*. They rise with VIX (close to 1%/day in high-VIX periods in one study), so the payoff accrues to whoever supplies liquidity cheaply, which is market makers rather than spread-paying retail. — [NBER w17653](https://www.nber.org/papers/w17653.pdf); [Dai, Medhat, Novy-Marx & Rizova, "Reversals and the returns to liquidity provision"](https://mysimon.rochester.edu/novy-marx/research/RRLP.pdf)
- [WP] In crypto, reversal (liquidity provision) returns are concentrated in less-active trading pairs. — [Riksbank WP 413](https://www.riksbank.se/globalassets/media/rapporter/working-papers/2022/no.-413-trading-volume-and-liquidity-provision-in-cryptocurreny-markets.pdf)

### Inferences
- **Intraday momentum is the most credible intraday effect**: peer-reviewed in the *JFE* twice, out of sample across 60+ futures over 1974-2020, and with a structural explanation (dealer gamma hedging) that is not obviously arbitraged away by publication. But it is a once-a-day, roughly 30-minute trade with low R², so per-trade expectancy is small relative to the cost of index futures or ETFs. Its sign depends on dealer gamma positioning, which is now heavily affected by the growth of 0DTE.
- **ORB claims are fragile.** The original QQQ paper omits spreads and slippage. An independent replication across 5 indices reproduces the gross edge but finds net expectancy of about zero or negative, with the effect weaker after publication (2021-2026). The "Beat the Market" SPY strategy reports costs, but per-share commission and slippage assumptions of $0.0045/share total are institutional-grade and optimistic for a European retail broker.
- Reversal and mean-reversion edges are mainly compensation for providing liquidity. A retail trader crossing the spread is on the wrong side of that trade.
- None of these results comes with a live, audited track record. All are backtests.

### Gaps
- I did not find a formal post-2018 out-of-sample update of Gao et al. (2013-2026 performance of first-half-hour to last-half-hour on SPY/ES).
- Not covered with primary sources in this session: VWAP-based strategies, gap trading/gap fade, end-of-day/close-auction effects, and FX intraday seasonality. I found no peer-reviewed evidence of retail-accessible VWAP or gap strategies with net-of-cost profitability.
- Full performance tables (max drawdown, cost sensitivity) for "Beat the Market" were not verified from the primary PDF.

## 4. How sensitive are intraday strategies to transaction costs?

### Takeaway
The sensitivity is extreme. Intraday edges are typically measured in single-digit basis points or about 0.1R per trade, the same order of magnitude as a retail round-trip spread plus slippage. Costs routinely turn gross-significant strategies into net-zero or net-negative ones.

### Cited Findings
- [PRAC] ORB on index CFDs: costs consumed 6-12% of risk per trade, which turned gross +0.05 to +0.13R into net −0.08 to +0.002R. — [MQL5 replication](https://www.mql5.com/en/blogs/post/776235)
- [WP] In the 0DTE study, about 60% of retail daily losses came from transaction costs (bid-ask spreads), not adverse direction. — [Neudata review of Beckmeyer et al.](https://neudata.co/literature-reviews/zero-day-to-expiry-options-a-losing-bet-for-retail-traders)
- [PEER/WP] Weekly reversal: 50 bp/week gross becomes highly negative net on a broad universe, and positive only on large caps with turnover control. — [Quantpedia summary of de Groot et al.](https://quantpedia.com/Screener/Details/13)
- [PEER] Lou-Polk-Skouras explicitly warn that trading costs make overnight/intraday patterns much less attractive. — [LSE PDF](https://personal.lse.ac.uk/polk/research/TugOfWar.pdf)
- [WP] "Beat the Market" assumes $0.0035/share commission plus $0.001/share slippage on SPY. — [CXO/secondary summaries](https://www.cxoadvisory.com/momentum-investing/complex-intraday-time-series-momentum-strategy-applied-to-spy/)
- [PEER] Taiwan: the top 500 day traders' daily return falls from 61.3 bp gross to 37.9 bp net, so fees and taxes consumed about 38% of the best traders' gross profits. — [Barber et al. 2014](https://econpapers.repec.org/RePEc:eee:finmar:v:18:y:2014:i:c:p:1-24)

### Inferences
- Rule of thumb from the cited figures: a strategy trading once a day, about 250 times a year, at a round-trip cost of c bp needs a gross edge of more than c bp per trade just to break even. For example, at a 1-2 bp round trip on ES/SPY, more than 2.5-5% a year of gross alpha is consumed by costs alone. On CFDs with wider spreads, or on single stocks, the hurdle is several times higher.
- To test robustly in a backtest, use a random-direction benchmark with the same bracket and costs (as in the MQL5 replication), and stress-test at 2x assumed costs.

### Gaps
- I did not find a systematic published table of breakeven costs across intraday anomalies. The rule of thumb above is my own arithmetic, not a cited result.
- Current (2026) retail all-in cost data for EU brokers (IBKR vs CFD providers) was not gathered.

## 5. Anomaly decay after publication

### Takeaway
The publication effect is robust. Across 97 published cross-sectional predictors, returns are 26% lower out-of-sample and 58% lower after publication. The decline is larger for strategies with stronger in-sample results and for those concentrated in liquid stocks, which is exactly the profile of a widely-read intraday SPY/QQQ strategy.

### Cited Findings
- [PEER] McLean & Pontiff, "Does Academic Research Destroy Stock Return Predictability?" *Journal of Finance* 71(1) (2016) 5-32. Abstract: "We study the out-of-sample and post-publication return predictability of 97 variables... Portfolio returns are 26% lower out-of-sample and 58% lower post-publication... We estimate a 32% (58%–26%) lower return from publication-informed trading. Post-publication declines are greater for predictors with higher in-sample returns, and returns are higher for portfolios concentrated in stocks with high idiosyncratic risk and low liquidity." Predictor portfolios also become more correlated with other published predictors after publication. — [Published PDF (gwern mirror)](https://Www.Gwern.net/doc/economics/2016-mclean.pdf); [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32)
- [WP, older draft] An earlier draft ("The Observation Effect") using 82 characteristics put the post-publication decay at about 35% and the out-of-sample statistical-bias decay at about 10%. These were superseded by the published 26%/58%. — [Ivey draft PDF](https://ivey.uwo.ca/media/3775549/pontiff.pdf)
- [PRAC] The MQL5 ORB replication found that 2021-2026, after the 2023 paper, was at best +0.06R net on NQ, consistent with decay or no net edge. — [MQL5](https://www.mql5.com/en/blogs/post/776235)
- [PRAC] Alpha Architect could not reproduce the intraday momentum result in-house after its working-paper release. — [Alpha Architect](https://alphaarchitect.com/2015/02/overnight-momentum-vs-intraday-momentum/)

### Inferences
- McLean-Pontiff covers *cross-sectional* (mostly monthly) anomalies, so no direct intraday-specific decay estimate exists. The mechanism (arbitrage capital attracted by publication) should act *faster* on liquid, cheap-to-trade intraday index signals.
- Market intraday momentum may resist decay better than most because it is driven by mechanically forced hedging flows, not mispricing. Even so, its strength varies with dealer gamma positioning.

### Gaps
- I found no study that measures post-publication decay specifically for intraday or high-frequency anomalies.

## 6. Who earns the intraday edge, and why is it structurally hard for retail?

### Takeaway
Short-horizon profits accrue to a small number of low-latency HFT and market-making firms whose edge comes from speed (colocation), spread capture and order-flow information. Profits are concentrated, Sharpe ratios are very high (median 4.5 to 9+), and small latency differences translate into large performance differences. A retail participant pays the spread that these firms earn.

### Cited Findings
- [PEER] Baron, Brogaard, Hagströmer & Kirilenko, "Risk and Return in High-Frequency Trading," *JFQA* 54(3) (2019) 993-1024. Swedish equities 2010-2014 (25 largest stocks). Small latency differences are associated with large differences in trading performance, and firms that improve their latency rank via colocation upgrades see better performance. The earlier CFTC version on E-mini S&P 500 futures found that revenue is concentrated among a small number of HFT firms, with aggressive (liquidity-taking) HFTs earning more than passive ones. HFTs collectively earned more than $23m in E-mini trading profits in August 2010 alone, with a median Sharpe of 4.5 (an average of 9.2 is also reported). — [CFTC working paper](https://www.cftc.gov/idc/groups/public/@economicanalysis/documents/file/oce_riskandreturn0414.pdf); [IDEAS (JFQA)](https://ideas.repec.org/a/cup/jfinqa/v54y2019i03p993-1024_00.html)
- [WP] Reversal profits are returns to liquidity provision and rise with volatility. Whoever posts liquidity (market makers) earns them, not the liquidity taker. — [NBER w17653](https://www.nber.org/papers/w17653.pdf)
- [WP] In the 0DTE study, about 60% of retail losses were transaction costs. In practice this is a transfer to market makers via spreads. — [Neudata](https://neudata.co/literature-reviews/zero-day-to-expiry-options-a-losing-bet-for-retail-traders)
- [WP, BIS] In crypto, large holders ("whales") sold as retail bought into rising prices, "making a return at the smaller users' expense." — [Bloomberg on BIS paper](https://www.bloomberg.com/news/articles/2022-11-16/vast-majority-of-retail-investors-in-bitcoin-lost-money-bis-says)
- [PEER] Intraday momentum itself is driven by dealer gamma hedging. The only well-documented intraday price pattern is an echo of *institutional* hedging flows. — [Baltussen et al. 2021](https://www3.nd.edu/~zda/intramom.pdf)

### Inferences
- At horizons from seconds to minutes, retail competes against firms with colocation, direct feeds, maker rebates and order-flow information. The research shows that latency rank alone drives large performance differences among the HFTs themselves, so a home setup with retail latency is at a structural disadvantage at those horizons.
- The more defensible space for an individual is lower frequency (once-daily intraday signals like last-half-hour momentum, or daily and longer horizons), where latency matters little and costs are a smaller share of the expected move. This agrees with the user's own project memory: intraday models showed no edge, and only daily crypto time-series momentum survived.
- **Answer to "what is the most successful proven strategy?"** No intraday strategy has *proven* (live, audited, net-of-retail-cost, post-publication) persistent edge in the public literature. The best-evidenced effect is market intraday momentum (peer-reviewed in the *JFE* in 2018 and 2021, across 60+ futures, 1974-2020), but its per-trade edge is small and cost-sensitive. The best-marketed (ORB / "Beat the Market") is backtest-only, and an independent replication found it net-zero after costs.

### Gaps
- Payment for order flow (PFOF) economics were not researched with primary sources in this session. PFOF is being banned in the EU under the MiFIR review (my knowledge, unverified here), so it is less relevant for a European trader.
- Specific EU retail latency and cost comparisons against professional participants were not found.
