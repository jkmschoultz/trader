# Retail / Independent Algorithmic, ML and AI Trading: Track Record and Why "Proven" Strategies Fail Live

Notes compiled 2026-12-04. Evidence labels used throughout:
- **[PEER]** peer-reviewed or formal academic working paper
- **[PRAC]** practitioner / platform data (self-reported, not audited)
- **[MKT]** marketing or vendor claim (treat as advertising)
- **[REG]** regulator statement
- **[RECALL]** a figure recalled from the cited paper but not re-fetched during this session. The citation is the canonical paper URL; check the exact number before quoting it.

---

## Q1. What evidence exists about the actual results of independent/retail algo traders and crowdsourced quant platforms?

### Takeaway
No independent audit shows that retail algo traders, or the platforms that serve them, make money consistently. The best large-sample evidence comes from Quantopian (888 algorithms), and it shows that backtest Sharpe ratios barely predict live results. Day-trading population studies show that almost everyone who persists loses money. Prop-firm and copy-trading statistics are self-reported, but even they show only small minorities reaching payouts or long-term profit.

### Cited Findings

**Quantopian ("All that Glitters Is Not Gold", Wiecki, Campbell, Lent & Stauth, 2016) [PEER/PRAC: Quantopian working paper, SSRN 2745220]**
- The authors started with 7,152 user algorithms and cut them to 888 after preprocessing. Each was backtested over 2010–2015 and had at least 6 months of true out-of-sample (OOS) live/paper performance. — [CXO Advisory summary](https://www.cxoadvisory.com/big-ideas/in-sample-vs-out-of-sample-performance-of-888-trading-strategies); [Quantpedia summary](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/)
- In-sample (backtest) Sharpe ratio, and other return-based metrics, explained only about 1–2% of the variance in OOS Sharpe (R² ≈ 0.01–0.02). — [Quantpedia](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/); [CXO Advisory](https://www.cxoadvisory.com/big-ideas/in-sample-vs-out-of-sample-performance-of-888-trading-strategies)
- Risk metrics carried over much better than return metrics: annual volatility had IS→OOS R² ≈ 0.67 and max drawdown ≈ 0.34. In other words, a backtest tells you roughly how risky a strategy is, not whether it earns money. — [Quantpedia](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/)
- The more backtests a user ran while developing an algorithm, the larger the gap between IS and OOS performance. This is direct evidence of overfitting through repeated trials, and the paper's abstract states it. Snippet-level summaries did not repeat it. — [Paper mirror (PDF)](https://c.mql5.com/forextsd/forum/208/All%20that%20Glitters%20Is%20Not%20Gold%20-%20Comparing%20Backtest%20and%20Out-of-Sample%20Performance%20on%20a%20Large%20Cohort%20o.pdf); [Quantopian forum archive thread](https://quantopian-archive.netlify.app/forum/threads/q-paper-all-that-glitters-is-not-gold-comparing-backtest-and-out-of-sample-performance-on-a-large-cohort-of-trading-algorithms)
- A non-linear ML classifier trained on many backtest features reached OOS-Sharpe R² ≈ 0.17. Wiecki himself noted it was "not clear yet if this makes a difference in reality". — [Quantpedia](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/); [Wiecki guest blog](https://cur.at/nG81N76)
- The most predictive single metric was the Sharpe ratio over the **last** in-sample year. This fits the idea that edges decay, so recent performance matters more than long backtests. — [Quantpedia](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/)
- Quantopian, the largest crowdsourced quant platform, shut down in late 2020 after its crowdsourced fund struggled. The only source found this session is a low-quality forum discussion, so the reasons should not be treated as verified. — [Motley Fool discussion board (low quality)](https://discussion.fool.com/t/why-quantopian-shut-down/88667)

**Numerai (crowdsourced ML hedge fund) [PRAC, self-reported]**
- Numerai reports 2024 net return of 25.45% with a Sharpe ratio of 2.75, which it calls its best year. — [Numerai blog](https://blog.numer.ai/jpmorgan-secures-500m-capacity/)
- Up about 6% net YTD as of August 2025. JPMorgan committed up to $500M of capacity. — [Hedgeweek](https://hedgeweek.com/news/quant-hedge-fund-numerai-secures-500m-jpmorgan-allocation); [The Block](https://www.theblock.co/news/business/2025-08-26-ai-hedge-fund-numerai-secures-up-to-500-million-from-jpmorgan-368342)
- AUM was about $560M at end-2025 and about $700M by July 2026 (press release). — [Decrypt/Chainwire press release](https://decrypt.co/373781/numerai-completes-third-strategic-nmr-buyback-bringing-total-repurchases-to-3-2-million/)
- No full-year 2025 return was found. 13F-derived proxies (−6.27% in 26Q1 per HedgeFollow) reflect long holdings only and are **not** fund returns. — [HedgeFollow](https://hedgefollow.com/funds/Numerai+GP+LLC/Performance-History)
- Relevance: Numerai is the best-known case where crowdsourced ML works. It works because Numerai supplies cleaned, obfuscated, point-in-time data, combines thousands of models into an ensemble, and runs a market-neutral, institutionally executed, mid-horizon equity book. An individual's day-trading bot has none of these features.

**Day-trader population studies [PEER]**
- Brazil, all individuals who started day-trading equity index futures in 2013–2015: **97% of those who persisted for more than 300 days lost money**. Only 1.1% earned more than the minimum wage and 0.5% earned more than a bank teller's starting salary. The authors found no evidence of learning. — [Chague, De-Losso & Giovannetti, "Day Trading for a Living?" (SSRN/RePEc)](https://ideas.repec.org/p/spa/wpaper/2019wpecon47.html)
- A 2025 follow-up found that COVID-19 caused an abrupt rise in Brazilian day trading. The authors conclude day trading is "a persistent mechanism for the transfer of wealth from individuals to financial institutions." — [Chague & Giovannetti, Brazilian Review of Finance](https://periodicos.fgv.br/rbfin/article/view/94291)

**Prop-firm challenges (2023–2026) [PRAC, self-reported, often marketing-adjacent]**
- Industry estimates put pass rates at about 5–20%. A Fortunly roundup puts reaching funded status at about 14%. A widely repeated claim is that "1 in 20" pass. — [Fortunly](https://fortunly.com/statistics/prop-firm-challenge-pass-rate-statistics/); [Finance Magnates](https://tr.tradingview.com/news/financemagnates%3Ab64d2ea39094b%3A0-80-fail-in-prop-trading-globally-south-american-traders-aim-to-reverse-the-trend)
- FPFX Tech (a back-office provider to prop firms) data: of about 300,000 evaluated accounts, only about 7% ever received a payout. — [Fortunly summary](https://fortunly.com/statistics/prop-firm-challenge-pass-rate-statistics/)
- ATFunded, June 2025: 22.6% passed Phase 1→2 and 26.9% of Phase 2 traders reached funded status (about 6% end to end). — [Finance Magnates](https://www.financemagnates.com/forex/prop-firm-atfunded-reports-6-of-traders-reached-funded-status-in-june-trading-data/)
- Topstep 2025: 16.8% of Trading Combines passed. Of funded traders, 33.3% (Topstep), 28.5% (Tradeify) and 39.2% (My Funded Futures) received **at least one** payout. These figures come via a third-party compilation and were not checked against firm disclosures. — [Thor Trade Copier compilation](https://thortradecopier.com/blog/prop-firm-challenge-pass-rate)
- Pass rates depend heavily on method: the same firm's rate reads as 17% or 52% depending on whether you count accounts or people. Most large firms (e.g. FTMO, Apex) publish no pass-rate disclosure. One firm reported that 78.7% of failed evaluations breached the daily loss limit. — [Thor Trade Copier](https://thortradecopier.com/blog/prop-firm-challenge-pass-rate)
- Note: the retail prop-firm model earns most of its revenue from challenge fees, so these firms have little reason to publish unflattering data. Hyrotrader's "live numbers" dashboard comes from a firm that sells challenges. — [Hyrotrader (MKT)](https://www.hyrotrader.com/pt/blog/prop-firm-pass-rates/)

**Copy trading (eToro) [PRAC/MKT]**
- eToro said 79% of its Popular Investors were profitable in 2021, a strong bull year, and that only 19% beat the S&P 500 that year. This is self-reported and about 5 years old. — [eToro](https://etoro.com/news-and-analysis/copytrader/popular-investors-with-3-or-more-years-profit)
- In a Traders Union survey of copy-traders with at least 6 months' use, 24% said they were consistently profitable, 18% profitable but unstable, 9% break-even, 39% unprofitable and 10% had stopped tracking. This is self-reported survey data, not an audit. — [Traders Union](https://tradersunion.com/interesting-articles/copy-trading-smart-investing-or-hidden-risk-tu-research/)
- eToro had more than 3,300 Popular Investors at end-2024, about 0.1% of funded accounts. The pool of "signal providers" is a heavily filtered survivor set. — [Sacra summary](https://sacra.com/chat/h/d9dcbcc5-e54d-4699-b54a-c12461eb1977/)

**EU retail leveraged trading [REG]**
- Since ESMA's 2018 product-intervention measures, EU CFD providers must display the percentage of retail accounts that lose money. Displayed figures have typically ranged from about 70% to 80%+. These are the most broadly audited retail-loss statistics in Europe. [RECALL] The ESMA measures are documented at [ESMA CFD product intervention](https://www.esma.europa.eu/press-news/esma-news/esma-agrees-prohibit-binary-options-and-restrict-cfds-protect-retail-investors). Check the exact ranges on current broker disclosures.

**AI-bot scam environment [REG]**
- CFTC Customer Advisory "AI Won't Turn Trading Bots into Money Machines" (25 Jan 2024): scammers exploit AI hype to sell bots, signal algorithms and "crypto arbitrage" AI. "AI technology cannot predict the future." Guaranteed or high returns are fraud red flags. — [CFTC](https://www.cftc.gov/LearnandProtect/AdvisoriesAndArticles/AITradingBots.html)
- CFTC follow-up advisory (March 2025): criminals are increasingly using generative AI to commit fraud. — [CFTC release 9056-25](https://cftc.gov/node/254726)
- ESMA plus national authorities, investor factsheet "Using Artificial Intelligence for Investing" (25 Mar 2025): don't rely blindly on AI, beware AI apps generating "stock signals" and returns that are too good to be true. — [ESMA warning (PDF)](https://www.esma.europa.eu/sites/default/files/2025-03/ESMA_Warning_on_the_use_of_AI_-_EN.pdf); [CONSOB repost](https://www.consob.it/web/consob-and-its-activities/-/esma-warning-of-2025-03-25)
- ESMA statement to firms (May 2025): firms using AI for retail investment services remain bound by MiFID II best-interest duties. — [CMS legal update](https://cms.law/en/gbr/legal-updates/esma-issues-first-formal-guidance-on-use-of-ai-in-retail-financial-services)
- European Stability Mechanism economists (July 2025, not ESMA) warned about "vibe trading", meaning retail acting on AI-generated strategies without critical evaluation. — [Paperjam](https://en.paperjam.lu/article/how-genai-could-trigger-the-next-financial-crisis-esm-economists)

### Inferences
- Across every crowdsourced or retail dataset found, the pattern is the same: a few winners, mostly identified after the fact, and a large majority who break even or lose. The one crowdsourced success, Numerai, comes from institutional infrastructure and ensembling, not from any single participant's strategy.
- Quantopian's finding (backtest Sharpe barely predicts live Sharpe, and more backtests mean a larger gap) is the most directly relevant evidence for someone building a backtested home algorithm. It came from a population of mostly technically skilled users on a platform with good data and a decent backtester.
- Prop-firm and copy-trading statistics are survivorship-filtered and self-reported. Even so, they show single-digit to low-teens percentages ever getting paid. The true rates of sustained profitability are probably lower.

### Gaps
- No independent statistics were found on profitability for users of crypto bot platforms (3Commas, Pionex, freqtrade/Hummingbot communities) or the MQL5/MetaTrader signal marketplace. These platforms do not publish aggregate user P&L. The 3Commas API-key leak (Dec 2022) is widely reported but was not sourced this session.
- No public aggregate data on QuantConnect user live-trading outcomes or WorldQuant BRAIN consultant earnings distributions was found.
- The exact current ESMA-mandated CFD loss percentages per broker were not re-fetched.

---

## Q2. What is the state of evidence on ML and LLM/AI-based trading for return prediction?

### Takeaway
ML has real, peer-reviewed value for **cross-sectional, monthly** equity return prediction, but the out-of-sample R² values are tiny (well under 1%). A large share of the profit sits in microcaps and hard-to-arbitrage stocks, and much of it disappears after realistic trading costs. Evidence that ML predicts **intraday direction** is weak and has poor replicability. LLMs showed a real news-reaction signal in academic tests (Lopez-Lira & Tang), but the authors themselves document that it decays as adoption rises. Live LLM trading contests in 2025 mostly lost money.

### Cited Findings

**Cross-sectional ML (where it works) [PEER]**
- Gu, Kelly & Xiu (2020, *Review of Financial Studies*), "Empirical Asset Pricing via Machine Learning": on about 30,000 US stocks from 1957 to 2016 with 94 characteristics, trees and neural nets roughly doubled the predictive performance of linear regression. Monthly OOS R² was only about 0.3–0.4% for the best models. Long-short decile portfolios sorted on NN forecasts had high Sharpe ratios before costs, much higher equal-weighted than value-weighted. [RECALL] — [Gu, Kelly & Xiu, RFS 2020](https://academic.oup.com/rfs/article/33/5/2223/5758276)
- Avramov, Cheng & Metzker (2023, *Management Science*): ML strategies "extract profitability primarily from difficult-to-arbitrage stocks and during alleviated limits-to-arbitrage market states". Excluding microcaps, distressed firms and non-rated firms "considerably attenuates" profits, and performance deteriorates further with reasonable trading costs because turnover is high. Deep-learning signals still showed some profit in long positions and recent years. — [SSRN 3450322](https://papers.ssrn.com/abstract=3450322); [Management Science DOI](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2022.4449)
- More generally, published anomalies decay. McLean & Pontiff (2016, *Journal of Finance*) found anomaly returns about 26% lower out of sample and about 58% lower after publication. [RECALL] — [McLean & Pontiff, JF 2016](https://onlinelibrary.wiley.com/doi/10.1111/jofi.12365)
- Hou, Xue & Zhang (2020, *RFS*), "Replicating Anomalies": with microcaps controlled, most of 452 anomalies fail a single-test t>1.96 hurdle (about 65%), and more fail at t>3 (about 82%). [RECALL] — [Hou, Xue & Zhang, RFS 2020](https://academic.oup.com/rfs/article/33/5/2019/5236964)

**Deep learning / intraday price prediction (where it struggles) [PEER]**
- Prata et al. (LOBCAST benchmark, 2023) re-ran 15 state-of-the-art deep-learning limit-order-book trend-prediction models across different datasets to test robustness and generalisation. Performance on new data fell well below the originally published results. [RECALL on magnitude] — [arXiv 2308.01915](https://ar5iv.labs.arxiv.org/html/2308.01915)
- A systematic survey of DL-for-trading papers (Olorunnimbe & Viktor, 2022, *AI Review*) restricted itself to papers that included backtesting. It lists reproducibility, explainability and longer horizons as open challenges. — [Springer](https://link.springer.com/article/10.1007/s10462-022-10226-0)
- Surveys of ML/DL quant trading flag look-ahead bias, including leakage from adjusted price data, as a recurrent data-preparation flaw. — [Springer AI Review 2024](https://link.springer.com/article/10.1007/s10462-024-10715-4)

**LLMs / ChatGPT [PEER + PRAC]**
- Lopez-Lira & Tang, "Can ChatGPT Forecast Stock Price Movements?": GPT-4 headline scores predict next-day returns, especially for small stocks and negative news. Early drafts reported more than 500% cumulative long-short return from Oct 2021 to Dec 2022, **before transaction costs**. The October 2025 version (v6) reports that **strategy returns decline as LLM adoption rises**, consistent with improving price efficiency, though some predictability persists in equilibrium because of limits to arbitrage. — [arXiv 2304.07619 (v6)](https://arxiv.org/abs/2304.07619v6); [earlier version](https://arxiv.org/abs/2304.07619v3)
- Glasserman & Lin (2023) assessed look-ahead bias in GPT sentiment return predictions. LLMs trained on data covering the test period may "know" outcomes, and their trained knowledge of company names can distract the model. Anonymising firm names reduced the problem in-sample, and the paper found the distraction effect mattered more than look-ahead. [RECALL on details] — [arXiv 2309.17322](https://arxiv.org/abs/2309.17322); cited in [arXiv 2512.06607](https://arxiv.org/pdf/2512.06607)
- A 2025 paper testing ChatGPT and DeepSeek for market and macro prediction checks explicitly whether outperformance is confined to the model's training window, which is a standard look-ahead diagnostic. — [arXiv 2502.10008](https://arxiv.org/pdf/2502.10008)

**Live LLM trading contests (Nof1 "Alpha Arena") [PRAC, small-sample]**
- Season 1 (crypto perpetuals on Hyperliquid, about 18 Oct to 3 Nov 2025, $10,000 each): Qwen3 Max +$2,232 (+22%), DeepSeek +$489, Claude Sonnet −$3,081, Grok −$4,531, Gemini −$5,671, GPT-5 −$6,267 (−63%). Win rates were 25–30% for all six models. Gemini made 238 trades and Claude 38. Qwen paid $1,654 in fees. Nof1: agents "over-traded and took quick, tiny gains that fees erased". Founder Jay Azhang: LLMs "don't really handle numerical time series data very well". — [Protos](https://protos.com/llm-crypto-trading-contest-finds-llms-cant-trade-crypto); [SCMP](https://www.scmp.com/tech/tech-trends/article/3329784/deepseek-outperforms-ai-rivals-real-money-real-market-crypto-showdown)
- Midway through Season 1 (27 Oct), Qwen and DeepSeek had roughly doubled their money before giving much of it back. This shows how path-dependent and noisy a 2-week leaderboard is. — [Protos](https://protos.com/llm-crypto-trading-contest-finds-llms-cant-trade-crypto)
- Season 1.5 (US tech stocks, about 20 Nov to 3 Dec 2025): 8 models in 4 prompt variants, 32 accounts of $10k each. A "Mystery Model" later revealed as Grok 4.20 averaged +12% and was profitable in all four variants. GPT-5.1 came second and Gemini 3 third. Across all 32 accounts only 6 finished positive, ranging from +34.6% to −96.2%. No buy-and-hold benchmark or significance test was published, and one account put the aggregate portfolio at about −33%. Qwen made 1,418 trades and another model 158 under the same prompt. — [Forklog](https://forklog.com/en/ai-model-grok-4-2-triumphs-in-trading-tournament/); [aihola](https://aihola.com/article/grok-wins-alpha-arena-trading); [KuCoin news](https://www.kucoin.com/news/flash/ai-trading-models-struggle-in-live-market-tests-majority-of-systems-report-losses). Sources disagree somewhat on figures; the official leaderboard at nof1.ai was not fetched.
- Bloomberg's Justina Lee (via ThinkAdvisor, 6 May 2026): public AI-vs-AI investing contests have produced an "unflattering" verdict. Experts say they are too short and noisy to support conclusions. A hedge-fund data-science lead says none of the AI trading bots he tracks has shown a lasting edge. — [ThinkAdvisor](https://www.thinkadvisor.com/amp/2026/05/06/why-ai-bots-arent-ready-to-replace-your-fund-manager/)

### Inferences
- ML's documented edge comes from combining weak signals across thousands of stocks at monthly horizons, where diversification turns a 0.4% R² into a usable portfolio. A single-instrument intraday direction model has no such diversification, and costs take a much larger share of each trade's expected gain.
- LLMs are useful for processing text, such as news and filings, into features. As standalone autonomous traders they had not shown skill as of late 2025 to 2026. Their known failure modes in live contests (overtrading, fee bleed, poor numerical time-series handling) are the same ones that hurt retail day-traders.
- Any LLM backtest on periods inside the model's training data is contaminated by look-ahead bias unless explicitly controlled for.

### Gaps
- No peer-reviewed study was found showing persistent, after-cost, live profitability of retail intraday ML/DL directional strategies.
- Official Nof1 leaderboard data and any 2026 Alpha Arena seasons (Season 2) were not verified. Secondary sources conflict on some figures.
- The exact Gu-Kelly-Xiu R² and Sharpe values are marked [RECALL] and should be checked against the paper.

---

## Q3. Why do backtested strategies fail out of sample (overfitting, multiple testing, biases)?

### Takeaway
With enough trials, a strategy with zero true skill will reliably produce an impressive backtest. On 5 years of daily data, trying about 45 or more independent configurations is enough to expect an in-sample Sharpe of about 1 from pure noise. Academic finance now asks for t-stats above 3 rather than 2, plus deflated Sharpe ratios that account for every trial run. Look-ahead, survivorship and cost-modelling errors add further false performance on top.

### Cited Findings
- Bailey, Borwein, López de Prado & Zhu (2014, *Notices of the AMS*), "Pseudo-Mathematics and Financial Charlatanism": with 5 years of daily data, **no more than about 45 independent strategy variations** should be tried. Beyond that, at least one is expected to show an in-sample Sharpe of 1.0 or more even when the true Sharpe is zero. With 2 years of data the limit is about 7. They introduce the Minimum Backtest Length (MinBTL). Most published backtests do not report how many trials were run, so investors cannot judge how overfit they are. — [Paper (PDF)](https://carmamaths.org/jon/backtest.pdf); [EurekAlert release](https://www.eurekalert.org/news-releases/817304); [Berkeley CDAR slides](https://cdar.berkeley.edu/sites/default/files/dhb-risk-2022.pdf)
- Bailey, Borwein, López de Prado & Zhu, "The Probability of Backtest Overfitting" (*Journal of Computational Finance*, 2017): the PBO is estimated with Combinatorially Symmetric Cross-Validation (CSCV). The data is split into S blocks, and every combination of half the blocks serves as in-sample with the rest as OOS. PBO is the share of splits where the in-sample-best configuration ranks below median out of sample. [RECALL] — [SSRN 2326253](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253)
- Bailey & López de Prado (2014, *Journal of Portfolio Management*), "The Deflated Sharpe Ratio": corrects an observed Sharpe for the number of trials, the variance of Sharpe across trials, sample length, and non-normal returns (skew and kurtosis). — [SSRN 2460551](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551); referenced in [escholarship](https://escholarship.org/content/qt4hn4t174/qt4hn4t174_noSplash_2bb6c5b6dbbb66bcadbc3d0a05e3af6b.pdf)
- Harvey, Liu & Zhu (2016, *RFS*), "...and the Cross-Section of Expected Returns": after cataloguing more than 300 published factors, they argue a new factor needs a **t-stat above about 3.0**, not 2.0, to account for multiple testing, and many published factors are likely false. [RECALL] — [RFS 2016](https://academic.oup.com/rfs/article/29/1/5/1843824)
- Quantopian evidence: more backtests per algorithm meant a worse IS→OOS gap, and backtest Sharpe had R² ≈ 0.01–0.02 for OOS Sharpe. — [Quantpedia](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/)
- Arnott, Harvey & Markowitz (2019), "A Backtesting Protocol in the Era of Machine Learning": a checklist covering an economic rationale written before testing, logging every trial, holding back OOS data that is never touched, and treating results skeptically when cross-validation is repeated. [RECALL] — [SSRN 3275654](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3275654)
- López de Prado (2018), "The 10 Reasons Most Machine Learning Funds Fail": the failures include the backtest-as-research-tool fallacy, cross-validation leakage from overlapping labels (which calls for purging and embargo), non-stationary inputs, and ignoring multiple testing. [RECALL] — [SSRN 3104816](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3104816)
- Look-ahead bias also arises in subtle ways: from adjusted price series (split/dividend adjustment computed with future information), and in LLMs whose training data overlaps the test period. — [Springer survey 2024](https://link.springer.com/article/10.1007/s10462-024-10715-4); [Glasserman & Lin](https://arxiv.org/abs/2309.17322)
- Anomaly decay after publication (about −58%) and failed replication of most anomalies at strict hurdles show that even peer-reviewed "proven" strategies weaken. — [McLean & Pontiff](https://onlinelibrary.wiley.com/doi/10.1111/jofi.12365); [Hou, Xue & Zhang](https://academic.oup.com/rfs/article/33/5/2019/5236964)
- Live LLM contests show the cost channel directly: overtrading and small gains "erased" by fees. — [Protos](https://protos.com/llm-crypto-trading-contest-finds-llms-cant-trade-crypto)

### Inferences
- The main failure modes for a home intraday system, in roughly descending order of impact:
  1. Selection bias from many trials across features, hyperparameters, symbols and thresholds.
  2. Underestimated costs: spread, slippage, fees, borrow, latency. Intraday edges are often smaller than one spread.
  3. Leakage or look-ahead: bar-close fills, adjusted data, overlapping labels in cross-validation, features computed with future bars.
  4. Survivorship: delisted symbols, symbol lists picked today.
  5. Regime non-stationarity and edge decay.
  6. Too few independent observations, since intraday trades are highly autocorrelated and the effective sample is far smaller than the bar count.
- "Proven most-successful strategy" is ill-posed: any strategy publicly known to be proven is arbitraged, crowded, or shown to have decayed.

### Gaps
- No independently audited dataset was found that measures the backtest-to-live gap specifically for retail intraday systems beyond Quantopian, whose algorithms were mostly daily-frequency US equities.
- PBO, Harvey-Liu-Zhu and the López de Prado papers were not re-fetched, so specific numbers are marked [RECALL].

---

## Q4. What practitioner evidence exists on live vs backtest gaps, and on whether professionals beat benchmarks?

### Takeaway
Well-funded professionals with better data, co-location and execution still find that most active strategies fail to beat benchmarks after fees. Their own research shows edges shrinking after publication. Professional intraday profits come mostly from market-making and latency or infrastructure advantages that an at-home trader cannot reproduce.

### Cited Findings
- A hedge-fund data-science lead reports that none of the AI trading bots he tracks has shown a lasting edge (May 2026). — [ThinkAdvisor/Bloomberg](https://www.thinkadvisor.com/amp/2026/05/06/why-ai-bots-arent-ready-to-replace-your-fund-manager/)
- Even at institutional scale, ML stock-selection profits shrink considerably once microcaps are excluded and trading costs are applied. — [Avramov, Cheng & Metzker](https://papers.ssrn.com/abstract=3450322)
- Brazilian evidence frames retail day trading as a wealth transfer to financial institutions, which are the counterparties and intermediaries. — [Chague & Giovannetti 2025](https://periodicos.fgv.br/rbfin/article/view/94291)
- The Nof1 founder on 2025 LLM agents: "giving an LLM money right now and just having it go — that's not a thing yet." — [Yahoo/Decrypt coverage](https://finance.yahoo.com/news/ai-crypto-trading-showdown-deepseek-202512124.html)

### Inferences
- The structural reasons institutions struggle intraday also apply to individuals, only more strongly: tiny signal-to-noise, crowding by HFT firms with latency advantages, costs that are large relative to the gross edge, and rapid decay.
- For an individual in Europe, the realistic comparison is a low-cost UCITS index ETF. Any algorithm should be judged on whether it beats that after all costs and taxes, not on whether it is profitable in absolute terms.

### Gaps
- Current SPIVA Europe figures and hedge-fund/CTA benchmark-beating rates (e.g. HFR, BarclayHedge, academic hedge-fund persistence studies) were not fetched this session. Other researchers or the report writer should source them before quoting specific percentages.
- No source was found that quantifies a typical backtest-to-live Sharpe haircut for professional quant funds. Practitioners often mention a "50% haircut" rule of thumb (Harvey & Liu, "Backtesting", 2015 [RECALL]), but it was not verified here.

---

## Q5. What validation practice is recommended for an individual?

### Takeaway
The literature agrees on a protocol: write down an economic hypothesis first, log every trial, use purged walk-forward cross-validation, keep an untouched final holdout, deflate the Sharpe for the number of trials, model costs conservatively, then go through paper trading and small-size live trading with pre-set kill criteria. Size up only after live results match the backtest's statistical expectations.

### Cited Findings
- Limit the number of configurations to the data length (about 45 on 5 years of daily data, about 7 on 2 years), or compute MinBTL for the trial count actually used. — [Bailey et al. 2014](https://carmamaths.org/jon/backtest.pdf); [Berkeley CDAR slides](https://cdar.berkeley.edu/sites/default/files/dhb-risk-2022.pdf)
- Report and correct for every trial with the Deflated Sharpe Ratio, and estimate PBO with CSCV. — [DSR, SSRN 2460551](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551); [PBO, SSRN 2326253](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253)
- Require t-stat above about 3 for a new signal. — [Harvey, Liu & Zhu](https://academic.oup.com/rfs/article/29/1/5/1843824)
- Use a backtesting protocol: economic prior, a trial log, holdout discipline, and skepticism toward results that needed iteration. — [Arnott, Harvey & Markowitz, SSRN 3275654](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3275654)
- Use purged and embargoed cross-validation for overlapping labels. — [López de Prado, SSRN 3104816](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3104816)
- Expect risk metrics (volatility, drawdown) to carry over from backtest to live much better than returns. Use backtests mainly to size risk, and weight recent performance. — [Quantpedia on Wiecki et al.](https://quantpedia.com/quantopians-academic-paper-about-in-vs-out-of-sample-performance-of-trading-alg/)
- Prop-firm data shows the most common failure is breaching the daily loss limit (78.7% of failed evaluations at one firm). Hard, automated daily loss limits and kill switches address the most frequent way accounts blow up. — [Thor Trade Copier](https://thortradecopier.com/blog/prop-firm-challenge-pass-rate)
- Model fees explicitly and penalise turnover. LLM agents in Alpha Arena lost mostly through overtrading and fees. — [Protos](https://protos.com/llm-crypto-trading-contest-finds-llms-cant-trade-crypto)
- Regulators: be skeptical of AI signal apps and guaranteed-return bots, and verify that providers are licensed. — [ESMA](https://www.esma.europa.eu/sites/default/files/2025-03/ESMA_Warning_on_the_use_of_AI_-_EN.pdf); [CFTC](https://www.cftc.gov/LearnandProtect/AdvisoriesAndArticles/AITradingBots.html)

### Inferences
A practical checklist synthesised from the sources above:
1. **Pre-register**: state the hypothesis, universe, horizon and cost model before looking at results.
2. **Trial log**: count every variant run. Use the count in DSR/PBO.
3. **Data hygiene**: point-in-time data, survivorship-free universe, unadjusted prices for fills, fills at the next bar's open or a realistic quote plus slippage, no features using the current bar's close unless the trade fills after it.
4. **Purged walk-forward CV** for development, plus a **final holdout you touch once**. If it fails, the idea is discarded, not re-tuned.
5. **Costs**: model spread, commission, slippage (pessimistically double the estimate), and for EU traders FX conversion, financing and taxes. Check whether the edge survives at 2× costs.
6. **Baselines**: beat no-skill baselines (buy-and-hold, random entry with the same turnover, simple trend rule) and a UCITS index ETF.
7. **Paper trading** for weeks to months to validate execution and data pipelines, not to prove edge, since the sample is too small.
8. **Small-size live** trading with a pre-set evaluation rule. For example: stop if the live Sharpe or drawdown falls outside the backtest's 95% band, or after N trades below expectation.
9. **Kill switches**: daily loss limit, max position, max order rate, stale-data and disconnect handling, manual override.
10. **Expect decay**: re-validate periodically, and retire strategies whose live performance diverges.

### Gaps
- No peer-reviewed study was found that measures the success rate of individuals who follow such a protocol versus those who do not. The protocol's value is argued from first principles and institutional practice, not from controlled retail evidence.
