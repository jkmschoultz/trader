# European practicalities for an independent retail algorithmic trader (as of December 2026)

Scope: EU/EEA, plus brief notes on the UK and Switzerland. Research date: 2026-12-04. Sources were gathered through web search and fetch. Several official pricing pages, including the IBKR pricing pages, returned HTTP 403 and could not be fetched. Figures marked "secondary" come from aggregators or competitors and should be checked against the primary page. Anything marked "[unverified prior knowledge]" was not confirmed in this session. It sits in Inferences or Gaps, never in Cited Findings.

---

## 1. Brokers and venues with programmatic APIs for EU/EEA retail clients: commissions, data fees, minimums, API limits

### Takeaway
For a home algo trader in the EU, the realistic choices are Interactive Brokers (IBKR Ireland/Central Europe; TWS/IB Gateway API, Web API), Saxo (OpenAPI, available to ordinary retail clients, with rate limits returned in response headers), CFD/spread-bet providers with APIs (such as IG), and MiCA-licensed crypto exchanges (Kraken, Coinbase, Bitvavo, Bitstamp and others). Alpaca's European arm, live since April 2026, is a B2B Broker API rather than a direct-to-consumer retail API. Neo-brokers such as Trade Republic offer no official public trading API. That last point was not confirmed by a source.

### Cited Findings
**Interactive Brokers (EU entity: Interactive Brokers Ireland Ltd)**
- IBKR Ireland advertises a fixed rate of €3/£3 per trade for Western European stocks at typical trade sizes. Above €6,000/£6,000 the rate is 0.05% of trade value. This fixed structure is offered alongside tiered pricing. — [IBKR Ireland "Lower Commissions in Europe"](https://interactivebrokers.ie/en/index.php?f=49592) (via search snippet; the page itself returned 403)
- IBKR's tiered European structure: the commission plus pass-through exchange/clearing fees and rebates. A EUR table shows 0.05% of trade value for monthly volume up to €50m, falling to 0.02% for €100m–500m and 0.015% above €500m. Per-order minimums of €1.25 / €3.00 / €4.00 appear in fragments, but the snippet did not show which tier each minimum applies to. In April 2019 IBKR removed the European tiers above 5 bps. — [IBKR Europe stock commissions](https://www.interactivebrokers.ie/en/pricing/commissions-stocks-europe.php) (403 on fetch; search snippet only)
- IBKR market data for non-professionals: the "US Securities Snapshot and Futures Value Bundle" costs USD 10/month and is waived in any month with at least USD 30 of commissions. Snapshot-quote fees are not waived. Free real-time streaming of all US-listed stocks/ETFs from Cboe One + IEX is available but is non-consolidated. Delayed quotes are not provided for US stocks on live accounts. — [IBKR Market Data Pricing](https://investors.interactivebrokers.com/en/pricing/market-data-pricing.php); [IBKR FAQ: US market data (non-professional)](https://www.interactivebrokers.com/support/faq/content/subscription-considerations-u-s-market-1136177958)
- "Non-professional" status for market data means an individual who is not registered with financial regulators, not acting as an investment adviser, and not employed by a financial institution in registration-exempt functions. A professional classification multiplies exchange data fees. — [IBKR FAQ](https://www.interactivebrokers.com/support/faq/content/1136177958)
- IBKR's Web API documents pacing limitations, i.e. request-rate caps. — [IBKR Web API pacing limitations](https://www.interactivebrokers.com/docs/web-api/trading/usage-and-availability/pacing-limitations)

**Saxo Bank (OpenAPI)**
- All OpenAPI calls are rate-limited. The limit state is returned in response headers, and exceeding a limit returns HTTP 429 with error code `RateLimitExceeded`. A batch request counts per sub-request, so a batch of 10 counts as 11 requests. Saxo recommends WebSocket streaming over polling for trading apps. — [Saxo Developer Portal: rate limiting](https://www.developer.saxo/openapi/learn/rate-limiting); [Saxo support: avoiding rate limits](https://saxobank.zendesk.com/hc/en-us/articles/4417694856849-How-do-I-avoid-exceeding-my-rate-limit)
- Saxo markets OpenAPI to its own clients for building custom trading front-ends and tools, so self-directed retail API use is supported. — [Saxo platforms/API](https://home.saxo/en-gb/platforms/api)
- Secondary: Saxo Markets UK's disclosed CFD loss rate is about 59% (table as at April 2026). — [The Investors Centre UK CFD statistics](https://www.theinvestorscentre.co.uk/trading/statistics/cfd-trading/)

**Alpaca (EU)**
- Alpaca completed its acquisition of WealthKernel (UK/EU-licensed) in April 2026. The business now operates as "Alpaca Europe", with European equities trading live on Xetra and Euronext and LSE "expected to follow". — [Alpaca blog](https://alpaca.markets/blog/alpaca-expands-into-europe-and-launches-european-equities-trading/); [Crowdfund Insider, Apr 2026](https://www.crowdfundinsider.com/2026/04/274858-alpaca-expands-into-european-markets-with-wealthkernel-acquisition-and-equities-trading-launch/)
- In July 2026 Alpaca completed EEA passporting to 29 countries from a Spanish (CNMV-supervised) hub. — [Alpaca blog](https://alpaca.markets/blog/alpaca-completes-eea-passporting-to-29-countries-expanding-access-to-regulated-investment-services-across-europe/); [Finance Magnates](https://www.financemagnates.com/forex/alpaca-passports-investment-services-into-29-eea-countries-from-spanish-hub/)
- The EU documentation describes a Broker API for businesses (trading apps, challenger banks), labelled "Alpaca Europe Beta". — [Alpaca EU docs](https://docs.alpaca.markets/eu/docs/about-broker-api)

**Crypto exchanges (MiCA)**
- Kraken's standard (Pro) fees: maker from 0.25% and taker from 0.40%, falling with 30-day volume. A zero-fee tier exists for Kraken+ subscribers (UK page). — [Kraken vs Bitvavo (Kraken)](https://www.kraken.com/learn/kraken-vs-bitvavo)
- Bitvavo's starting fee is 0.15%, with lower tiers at higher volume (secondary: stated on Kraken's competitor-comparison page). — [Kraken vs Bitvavo](https://www.kraken.com/learn/kraken-vs-bitvavo)
- A TUM pricing study of MiCA-licensed platforms found that on Coinbase the posted fee is only about 40% of the actual all-in trading cost, with hidden costs (spread/markup) much higher there than on Bitvavo. — [TUM Pricing Study Research Brief](https://www.fa.mgt.tum.de/fileadmin/w00chf/law/Abschlussarbeiten/Pricing_Study_Research_Brief.pdf)
- Kraken publishes explicit API rate-limit schemes for spot and futures. — [Kraken spot rate limits](https://docs.kraken.com/api/docs/guides/spot-ratelimits/); [Kraken futures rate limits](https://docs.kraken.com/api/docs/guides/futures-rate-limits)
- Exchanges reported as holding MiCA licences include Bitvavo, Bitpanda, Kraken, Coinbase, Crypto.com, OKX, Bitstamp and Revolut. Kraken and Coinbase are licensed via Ireland, Bitstamp via Luxembourg and OKX via Malta. Binance entered 1 July 2026 without MiCA authorisation after withdrawing its Greek application (secondary, The Block). — [The Block, 1 Jul 2026](https://www.theblock.co/news/regulation/2026-07-01-europes-mica-crypto-regime-is-fully-in-force-heres-who-wins-and-loses-406766); [Cointelegraph](https://cointelegraph.com/news/new-licenses-issued-eu-mica-grace-period-ends)

### Inferences
- The user's existing stack already fits this landscape: a Saxo integration that has been SIM-verified, plus Coinbase crypto data. Saxo's per-request rate limits, with batch requests counted per sub-request, favour streaming subscriptions over polling loops for intraday signals.
- [Unverified prior knowledge] IBKR US stock pricing is roughly USD 0.005/share fixed (min USD 1) or about USD 0.0035/share tiered (min USD 0.35) plus pass-through fees. IBKR has had no account minimum since 2021. Its TWS API needs a running TWS or IB Gateway with a daily restart and a weekly re-authentication. IBKR's FX conversion is about 0.2 bps (min USD 2). Check all of these on the live pricing page.
- [Unverified prior knowledge] IG offers REST and streaming (Lightstreamer) APIs on spread-bet/CFD accounts, with per-app and per-account request allowances. Trade Republic, Scalable Capital and Lightyear do not offer official public trading APIs. Unofficial reverse-engineered clients exist, but they likely breach terms of service and could get an account closed.
- For crypto, the gap between Kraken's 0.40% taker fee and its 0.25% maker fee is large relative to intraday edges. The TUM finding means posted fees understate true costs on some venues.

### Gaps
- I could not fetch IBKR's live commission and FX pages (403), so the exact current tiered minimums are unconfirmed.
- Saxo's numeric rate limits (per minute/day per session/app) were not visible in the snippets, and Saxo retail commission levels (Classic/Platinum/VIP) were not retrieved.
- IG API limits, IG commissions/spreads, and confirmation that Trade Republic/Lightyear have no API were not sourced.
- I did not find whether Alpaca Europe offers direct retail Trading API accounts to EU individuals; the sources describe B2B only.
- Coinbase Advanced EU maker/taker schedule and Bitvavo's exact current tiers were not retrieved from primary pages.

---

## 2. Regulation: CFD rules, client classification, the PDT question, PRIIPs, MiCA, and whether a private algo trader needs a licence

### Takeaway
The EU has no pattern-day-trader rule, and the US PDT rule itself was abolished by FINRA (effective 4 June 2026). The binding EU constraints for a small trader are ESMA-derived CFD leverage caps (30:1 down to 2:1), negative balance protection, and mandatory loss-rate disclosures (typically 51–82% of accounts lose money). PRIIPs blocks EU retail clients from US-domiciled ETFs. MiCA has been fully in force since 1 July 2026. A private person trading only their own money through a broker falls under the MiFID II own-account exemption. The investment-firm algo trading rules (Art. 17) do not apply to them, unless they have direct electronic access to a venue.

### Cited Findings
**ESMA CFD measures**
- ESMA's 2018 product intervention set retail CFD leverage caps by underlying: 30:1 for major FX pairs, 20:1 for non-major FX, gold and major indices, 10:1 for commodities other than gold and non-major indices, 5:1 for individual equities, and 2:1 for crypto. It also added a 50% margin close-out rule per account, negative balance protection per account, a ban on incentives, and a standardised risk warning that states the provider's own percentage of losing retail accounts. Binary options were banned for retail clients. — [ESMA press release (2018)](https://www.esma.europa.eu/node/84933); [EUR-Lex Decision (EU) 2018/796](https://eur-lex.europa.eu/eli/dec/2018/796/oj)
- National regulator analyses at the time found that 74–89% of retail CFD accounts typically lose money. — [ESMA press release (2018)](https://www.esma.europa.eu/node/84933)
- Before the measures, the UK FCA found 76% of retail CFD clients lost money, with an average loss of about GBP 9,000 (2016–17). — [ESMA opinion on UK CFD measures](https://www.esma.europa.eu/sites/default/files/library/esma-35-43-1961-esma_opinion_under_article_432_mifir_uk_cfd.pdf)
- Disclosed loss rates in 2025–26 (secondary aggregators; check each broker's risk warning): eToro UK about 51%, Saxo Markets UK about 59%, IG 68–71% (IG Singapore's own page says 70%), Plus500 79–82%. The average across 49 brokers is 71.1%. — [The Investors Centre](https://www.theinvestorscentre.co.uk/trading/statistics/cfd-trading/); [BrokerRank retail loss rates](https://brokerrank.net/research/retail-loss-rates); [IG SG](https://www.ig.com/sg/client-money-protection); [BrokerChooser IG review](https://brokerchooser.com/broker-reviews/ig-review)

**MiFID II client classification**
- To be treated as an elective professional client, a retail client must pass the firm's qualitative assessment and meet at least two of three criteria. (1) On average 10 transactions of significant size per quarter on the relevant market over the previous four quarters. (2) A financial instrument portfolio, including cash, above €500,000. (3) At least one year of work in the financial sector in a professional position that requires knowledge of the transactions envisaged. — [MiFID II Annex II (ESMA single rulebook)](https://www.esma.europa.eu/publications-and-data/interactive-single-rulebook/mifid-ii/annex-ii); [Swissquote elective professional](https://swissquote.com/en-lu/tradable-products/elective-professional-status)
- IBKR Ireland applies the €500k threshold and excludes spot FX trades from the activity count. — [IBKR Ireland MiFID categorisation](https://www.interactivebrokers.com/support/faq/content/1136190387); [IBKR opt-up criteria](https://www.interactivebrokers.com/support/faq/content/1415056637)
- Note on a conflict: one search summary claimed the UK uses a £10m portfolio threshold for elective professional status. The £10m figure in FCA COBS 3.5 relates to local public authorities, not individuals. — [FCA COBS 3.5](https://handbook.fca.org.uk/handbook/cobs3/cobs3s5)

**Pattern day trader rule**
- The SEC approved FINRA's amendments to Rule 4210 (SR-FINRA-2025-017) on 14 April 2026. They remove the USD 25,000 PDT minimum equity requirement, eliminate the PDT designation and stop day-trade counting, replacing all of it with intraday margin standards. Effective date: 4 June 2026, with a phase-in ending 20 October 2027. — [FINRA Regulatory Notice 26-10](https://www.finra.org/rules-guidance/notices/26-10); [WilmerHale](https://www.wilmerhale.com/en/sitecore/content/whlaunch/home/research/news-publications/20260423-sec-approves-amendments-to-finra-rule-4210-replacing-day-trading-margin-requirements-with-a-modernized-intraday-margin-standard)
- Secondary: E*TRADE describes the new minimum as USD 2,000, the same as any margin account. — [E*TRADE](https://us.etrade.com/knowledge/library/margin/pattern-day-trading-rule-change?linkId=943092000)

**PRIIPs and US ETFs**
- Since 2018, ordinary EU retail investors have been unable to buy US-domiciled ETFs because the issuers do not produce a PRIIPs KID. Professional clients are not affected. Implementation varies somewhat by country and broker. — [European Parliament question E-9-2021-004745](https://www.europarl.europa.eu/doceo/document/E-9-2021-004745_EN.html); [IBKR PRIIPs overview](https://www.interactivebrokers.com/support/faq/content/priips-overview-1117389637); [justETF](https://www.justetf.com/news/etf/us-domiciled-etfs.html)
- IBKR's FAQ lists options, futures, CFDs, ETFs and ETNs as typical PRIIPs, so a KID is needed for retail access to them. — [IBKR PRIIPs regulation](https://www.interactivebrokers.com/support/faq/content/priips-regulation-1136192471)
- The EU Retail Investment Strategy includes PRIIPs reform, so the rules may change. — [EP legislative train](https://www.europarl.europa.eu/legislative-train/package-retail-investment-package/file-retail-investment-strategy)

**MiCA**
- ESMA confirmed (17 April 2026) that the MiCA transitional periods end on 1 July 2026 with no extensions. Some states ended earlier: the Netherlands in July 2025 and Italy in December 2025. — [ESMA statement on end of transitional periods](https://www.esma.europa.eu/sites/default/files/2026-04/ESMA75-113276571-1679_Statement_on_the_end_of_transitional_periods_under_MiCA.pdf); [Hogan Lovells](https://www.hoganlovells.com/en/publications/as-micas-transitional-periods-expires-europes-crypto-market-faces-a-reckoning)
- About 216 authorised CASPs across 23 member states as of June 2026 (KPMG). Another source says only 194 of more than 1,200 firms were licensed. — [KPMG Cyprus](https://assets.kpmg.com/content/dam/kpmgsites/cy/pdf/2026/CASPs-Grandfathering-Period-June-2026.pdf.coredownload.inline.pdf); [KuCoin news (secondary)](https://www.kucoin.com/news/flash/eu-mica-transition-period-ends-july-1-75-83-of-crypto-firms-unlicensed)

**Licensing a private algo trader**
- MiFID II Art. 2(1)(d) exempts persons dealing on own account in financial instruments (other than commodity derivatives and emission allowances) who provide no other investment services. The exemption is lost if the person is a market maker, is a member or participant of a regulated market or MTF, has direct electronic access (DEA) to a trading venue, applies a high-frequency algorithmic trading technique, or deals on own account when executing client orders. — [ESMA interactive rulebook, MiFID II Art. 2](https://www.esma.europa.eu/publications-and-data/interactive-single-rulebook/mifid-ii/article-2-exemptions); [UK legislation copy of Art. 2](https://www.legislation.gov.uk/eudr/2014/65/article/2)
- ESMA Q&A (Nov 2017) says that sub-delegated ("Tier 2") DEA clients are not treated as having DEA for Art. 2(1)(d). An FIA survey of the same period took a different view. — [ESMA Q&A 1619](https://www.esma.europa.eu/publications-data/questions-answers/1619); [FIA DEA survey](https://www.fia.org/sites/default/files/2020-03/7762928_4_FIA_%20MiFID%20II%20DEA%20Survey%2014%20December%202017.pdf)
- The FCA's PERG 13.5 gives the UK equivalent: own-account dealing is generally exempt, but not for market makers. — [FCA PERG 13.5](https://handbook.fca.org.uk/handbook/PERG/13/5.html)

### Inferences
- A home trader sending orders through a retail broker API (IBKR, Saxo, IG) is a client of an investment firm, not a DEA user. They are exempt from authorisation, and the MiFID II Art. 17 algo trading obligations fall on the broker. Running HFT through sponsored access, or becoming a venue member, would change that. Managing other people's money, or selling signals or bots, is a separate regulated activity (portfolio management or investment advice).
- Elective professional status unlocks higher leverage and US ETFs but removes negative balance protection, ESMA leverage caps and some ombudsman/compensation protections. For a small account, the 10-significant-trades-per-quarter criterion is easy for an algo to meet, but the €500k portfolio criterion is not. Most home traders would therefore need the financial-sector experience criterion as their second.
- PDT removal matters only to EU residents trading US stocks through a US-regulated entity. EU-entity accounts (IBKR Ireland) were never subject to PDT in the same way. [Unverified prior knowledge: IBKR applied PDT to some non-US accounts trading US securities; check this.]
- Workarounds for EU retail clients who want US index exposure: UCITS ETFs (e.g. Irish-domiciled S&P 500 trackers), index futures/options (if a KID is available), or CFDs.

### Gaps
- I did not confirm whether ESMA's CFD restrictions are still applied through national measures by every NCA in December 2026. ESMA's own measures expired in 2019 and were replaced by national measures; the current state was not verified.
- I found no primary source on the current FCA leverage rules or on Swiss FINMA rules for retail CFDs.
- Primary-source loss rates for each broker's EU entity (as opposed to UK entities) were not collected.

---

## 3. Costs a small account faces when trading intraday

### Takeaway
At small sizes, fixed per-order minimums dominate. A €3 minimum on a €2,000 order costs 15 bps each way, 30 bps round trip, before spread and slippage. That is a large share of a typical intraday move. Crypto taker fees of 0.25–0.40% per side are worse. Costs only become small relative to intraday moves at ticket sizes of roughly €10k+ for stocks, or with maker-only execution for crypto.

### Cited Findings
- IBKR Ireland European stocks (fixed plan): €3 per trade up to €6,000, then 0.05% of value. — [IBKR Ireland](https://interactivebrokers.ie/en/index.php?f=49592)
- IBKR tiered European stocks: 0.05% up to €50m monthly volume, plus exchange/clearing pass-throughs, with per-order minimums (€1.25–€4.00 fragments). — [IBKR Europe commissions](https://www.interactivebrokers.ie/en/pricing/commissions-stocks-europe.php)
- IBKR US market data: USD 10/month bundle, waived at USD 30 of commissions. Cboe One + IEX streaming is free but non-consolidated. — [IBKR market data pricing](https://investors.interactivebrokers.com/en/pricing/market-data-pricing.php)
- Kraken: maker 0.25% / taker 0.40% at the entry tier. — [Kraken](https://www.kraken.com/learn/kraken-vs-bitvavo)
- On some MiCA platforms the posted fee is only about 40% of total execution cost; spreads and markups make up the rest (Coinbase finding). — [TUM study](https://www.fa.mgt.tum.de/fileadmin/w00chf/law/Abschlussarbeiten/Pricing_Study_Research_Brief.pdf)
- CFD/spread-bet loss rates of about 51–82% are partly a cost story: spread plus overnight financing compound with high trade frequency. — [BrokerRank](https://brokerrank.net/research/retail-loss-rates)

### Inferences (worked examples; arithmetic on the cited fee levels)
- **Xetra stock, €2,000 ticket, IBKR fixed:** €3 in and €3 out gives a 30 bps round trip in commission. Add an assumed spread of 3–10 bps on a liquid DAX name and the all-in cost is about 35–40 bps. If the stock's typical intraday high–low range is 1.5–2%, a strategy capturing a fraction of that range (say 0.3–0.5%) loses most of its gross edge to costs.
- **Xetra stock, €10,000 ticket, IBKR fixed:** 0.05% × 2 gives 10 bps round trip, plus spread for about 13–20 bps. That is more workable, but it needs a €10k+ position per trade, implying an account of roughly €20–50k for diversified intraday trading without leverage.
- **US stock via IBKR [unverified per-share rates]:** 100 shares of a USD 50 stock (USD 5,000) at USD 0.0035/share tiered gives USD 0.35 per side, under 2 bps. US large caps are far cheaper to trade intraday from an EU IBKR account than EU stocks on fixed pricing. The extra cost is FX conversion, about 0.2 bps at IBKR [unverified], or a much higher FX markup at neo-brokers.
- **Crypto (Kraken entry tier):** a taker round trip costs 0.80% and a maker round trip 0.50%. A BTC intraday move of about 2% leaves little room for anything but maker-only, lower-frequency strategies. This is consistent with the user's research finding that only daily crypto time-series momentum survived costs.
- **CFDs:** a ~1-point DAX spread at about 24,000 is about 0.4 bps per round trip, cheap per trade. Holding positions overnight incurs financing of roughly the benchmark rate plus 2.5–3% a year [unverified prior knowledge]. The leverage caps (20:1 on major indices) and loss statistics show that cheap execution does not translate into retail profitability.

### Gaps
- Primary sources were not retrieved for Saxo commissions/spreads, IG CFD spreads and financing rates, or exchange fees (Xetra/Euronext transaction fees passed through on tiered plans).
- I could not verify IBKR's FX conversion fee or US tiered rates (403).
- I found no source for empirical slippage figures for retail algo orders in EU markets.

---

## 4. Taxation (high level; the user must check their own country)

### Takeaway
Tax treatment varies widely and has changed recently. Germany abolished the €20,000 derivatives loss-offset cap (JStG 2024, retroactive for open cases). France's flat tax rose from 30% to 31.4% under the 2026 social-security budget. The Netherlands still taxes a notional return in Box 3 but is moving toward taxing actual returns (36%). UK CGT is 18%/24% above a £3,000 allowance, and spread-betting profits are generally tax-free. In most countries, very frequent, systematic, leveraged trading risks reclassification as business or professional income.

### Cited Findings
- **Germany:** The Jahressteuergesetz 2024 (Bundesrat approval 22 Nov 2024, promulgated 5 Dec 2024) abolished the €20,000 annual cap on offsetting losses from derivatives (Termingeschäfte) and the separate loss pot, after the BFH raised constitutional doubts in June 2024. Derivative losses are now fully offsettable against other capital income. The bad-debt loss cap was abolished too. Sources differ on how far back this applies: "all open cases" (§ 52(28) EStG), and KPMG mentions back to 2021. — [CMS](https://cms.law/de/deu/legal-updates/verlustverrechnungsbeschraenkung-bei-termingeschaeften-gesetzgeber-schafft-vorschrift-ab); [KPMG DE](https://kpmg.com/de/de/home/themen/2024/12/steuertipp-termingeschaeftsverluste-der-fiskus-gibt-nach.html); [Forvis Mazars](https://www.forvismazars.com/de/en/who-we-are/news/press-media/newsletters/newsletter-steuern/newsletter-steuern-1-2025/verlustverrechnung-bei-termingeschaeften); [FGS](https://www.fgs.de/news-and-insights/blog/detail/update-zum-jahressteuergesetz-2024-jstg-2024-rueckwirkender-entfall-der-verlustverrechnungsbeschraenkung-fuer-termingeschaefte-und-forderungsausfaelle-im-privatvermoegen)
- **France:** The LFSS 2026 raised CSG on capital income from 9.2% to 10.6%, so total social levies went from 17.2% to 18.6%. The PFU (flat tax) is now 31.4%: 12.8% income tax plus 18.6% social levies. Life insurance stays at 17.2%/30%. For capital gains taxed by assessment, the 10.6% rate applies to 2025 income taxed in 2026. — [Actu-Juridique](https://www.actu-juridique.fr/fiscalite/fiscal-finances/la-csg-en-hausse-sur-les-revenus-du-capital/); [La finance pour tous](https://www.lafinancepourtous.com/2026/01/20/csg-quels-sont-les-placements-concernes-par-la-hausse-de-la-contribution-sociale-generalisee/); [Moneyvox](https://www.moneyvox.fr/impot/actualites/108354/declaration-impots-2026-le-casse-tete-de-la-hausse-de-la-csg-a-10-6-sur-les-placements); [Assemblée nationale question](https://questions.assemblee-nationale.fr/dyn/17/questions/QANR5L17QE17685.pdf)
- **Netherlands:** Box 3 currently taxes a fixed notional return set in advance, whether the portfolio gained or lost; the Tax Foundation 2026 lists the rate as 36%. An October 2026 report says the government dropped wealth-tax plans and is focusing on a 36% tax on capital gains (actual returns). — [Tax Foundation CGT Europe](https://taxfoundation.org/data/all/eu/capital-gains-tax-rates-europe/); [The National, 1 Oct 2026](https://www.thenationalnews.com/news/europe/2026/10/01/netherlands-drops-wealth-tax-plans-amid-exodus-fears/)
- **UK:** CGT is 18% (basic) or 24% (higher rate) on gains above the £3,000 annual exempt amount (2026/27). ISA and pension gains are untaxed. Spread-betting profits are generally tax-free because HMRC treats them as gambling, but losses cannot be offset. Brokers warn that substantial, frequent, systematic activity may be treated as a trade, so advice is needed. CFD gains fall under CGT and CFD losses are offsettable. — [IG: spread betting vs CFDs tax](https://www.ig.com/uk/learn/trading/spread-betting-vs-cfds-tax); [CMC Markets](https://www.cmcmarkets.com/en-gb/spread-betting/spread-betting-tax-uk); [IG: CGT on trading](https://www.ig.com/uk/trading-strategies/capital-gains-tax-on-trading-and-investing--what-you-need-to-kno-240927)
- Cross-country overview tables (PwC, Tax Foundation): — [PwC quick chart: CGT rates](https://taxsummaries.pwc.com/quick%20charts/capital-gains-tax-cgt-rates); [Tax Foundation](https://taxfoundation.org/data/all/eu/capital-gains-tax-rates-europe/)

### Inferences
- **Germany:** Gains on private assets fall under the 25% Abgeltungsteuer plus solidarity surcharge (and church tax), i.e. about 26.375%. The €1,000 Sparer-Pauschbetrag applies [unverified prior knowledge of the current rates]. With the derivatives cap gone, a losing futures/CFD/options algo no longer creates the earlier scenario of tax owed on net losses.
- **Netherlands:** under the notional-return Box 3, frequent trading is tax-neutral. A shift to taxing actual returns would make every intraday gain taxable at 36%, possibly with loss carry-forward rules. Dutch-resident algo traders should watch the legislation timetable.
- **Switzerland** [unverified prior knowledge]: private capital gains are tax-free, but the ESTV/FTA "professional securities dealer" criteria can reclassify an individual as self-employed. Those criteria include a holding period under 6 months, turnover more than 5× the portfolio, leverage, and derivatives used beyond hedging. Gains then become taxable income plus AHV social contributions. A high-turnover intraday algo would very likely fail the safe-harbour tests.
- High-frequency systematic trading is the textbook fact pattern for "trading as a business" reclassification (UK badges of trade, Swiss professional dealer, German gewerblicher Wertpapierhandel), so tax treatment should be settled before going live.

### Gaps
- I found no primary tax-authority sources (BZSt, impots.gouv, Belastingdienst, HMRC, ESTV); the sources are advisers and brokers.
- Italy (26%), Spain (19–30% savings scale), Belgium (new 10% CGT from 2026), Austria (27.5% KESt) and others were not researched in this session.
- The exact retroactivity of the German change and the Dutch Box 3 implementation date were not confirmed.

---

## 5. Infrastructure: data, hosting/latency, frameworks, paper trading

### Takeaway
Historical intraday data is cheap to moderate for US equities (Databento is usage-priced from about USD 0.40/GB on some US equity schemas) and patchier or more expensive for EU equities. Broker data feeds such as IBKR's (USD 10/month, waived at USD 30 commissions) are adequate for live minute-bar strategies. Latency from a home connection or a cheap VPS does not matter at the timescales where retail algos can compete, only for HFT, which is uncompetitive and would also void the MiFID exemption. Mature open-source frameworks exist. Broker paper/SIM accounts exist at Saxo and IBKR.

### Cited Findings
- Databento: historical data is priced per GB of uncompressed binary, with no subscription required for the usage-based plan. US equities are listed "from $0.40/GB", with rates varying by schema. A `metadata.get_cost` API previews the cost before download, and Databento gives at least 30 days' notice of price changes. — [Databento US equities](https://databento.com/catalog/us-equities); [Databento metered pricing](https://databento.com/docs/api-historical/basics/metered-pricing); [Databento pricing FAQ](https://databento.com/docs/faqs/usage-pricing-and-data-credits)
- IBKR: USD 10/month US bundle (waivable), free non-consolidated Cboe One + IEX streaming, and no delayed US quotes on live accounts. — [IBKR market data](https://investors.interactivebrokers.com/en/pricing/market-data-pricing.php)
- Saxo OpenAPI supports WebSocket streaming for prices and order/position events. — [Saxo streaming](https://www.developer.saxo/openapi/learn/streaming)
- Kraken publishes REST/WebSocket rate-limit schemes for spot and futures. — [Kraken docs](https://docs.kraken.com/api/docs/guides/spot-ratelimits/)

### Inferences
- [Unverified prior knowledge; frameworks were not searched in this session]
  - **QuantConnect/LEAN:** open-source C#/Python engine with a paid cloud tier; brokerage plugins exist for IBKR and others.
  - **NautilusTrader:** a Rust core with a Python API, event-driven, with adapters for IBKR, Binance, Bybit, Databento and others. It suits a production-grade single-developer system.
  - **backtrader:** mature but largely unmaintained.
  - **vectorbt:** fast vectorised research; the open-source version is maintained alongside a paid PRO version.
  - **freqtrade:** open-source crypto bot that works with CCXT exchanges (Kraken, Bitvavo etc.) and has dry-run mode.
  - The user's custom Python stack plays the same role as these.
- [Unverified prior knowledge] A small VPS in Frankfurt (near Xetra and Saxo/IBKR EU gateways) costs roughly €5–30/month. For minute-bar strategies its main value is uptime and a stable IP rather than latency. IBKR's TWS/Gateway requires daily restarts and periodic 2FA re-login, which complicates unattended operation. Saxo OAuth tokens need refresh-token handling.
- Paper trading: Saxo SIM and IBKR paper accounts are free. Fills on SIM/paper are optimistic (no queue position, idealised slippage), so paper P&L overstates live P&L for intraday strategies.

### Gaps
- No sourced figures for EU equity intraday historical data costs (e.g. Deutsche Börse/Xetra tick data, Euronext historical data, EODHD, Polygon/"Massive", Tiingo).
- Framework maintenance status, licences and current versions were not verified.
- No sourced VPS pricing or latency measurements.

---

## 6. Scams and red flags: trading bots, "AI trading", copy-trading and signal sellers, prop-firm challenges

### Takeaway
EU supervisors (ESMA, EBA and EIOPA jointly, plus national regulators) explicitly warn about AI-branded trading schemes and crypto scams. The key red flags are guaranteed or "never-lose" returns, unsolicited contact and pressure to act fast. Prop-firm "challenges" are mostly fee businesses: across large samples only about 7–14% of buyers get funded and about 7% ever receive a payout, and no major firm publishes audited statistics.

### Cited Findings
- On 15 Dec 2025 the three ESAs (EBA, EIOPA, ESMA) published two consumer factsheets: one on crypto fraud and scams, one on online financial scams in an AI world. Red flags include unsolicited messages, "guaranteed" or "low-risk" returns, and pressure to act quickly. — [ESMA: ESAs tips on online frauds](https://www.esma.europa.eu/node/224630); [ESMA factsheet: AI-world scams](https://www.esma.europa.eu/node/224629); [EIOPA factsheets page](https://www.eiopa.europa.eu/publications/esas-factsheets-crypto-scams-and-ai-assisted-online-financial-scams_en?prefLang=nl)
- ESMA's Investor Corner warns that scammers exploit AI hype with claims such as an AI trading system that "will never lose". — [ESMA Investor Corner](https://esma.europa.eu/investor-corner)
- ESMA's March 2025 warning on using AI for investing says AI tools giving trading ideas can produce incorrect, outdated or incomplete information, and that nothing, including AI tools, can guarantee success in the stock market. — [ESMA warning on the use of AI (Maltese-language version)](https://www.esma.europa.eu/sites/default/files/2025-03/ESMA_Warning_on_the_use_of_AI_-_Malta_-_EN.pdf)
- ESMA keeps a page of warnings and publications for investors that links to national regulators' warning lists. — [ESMA warnings and publications](https://www.esma.europa.eu/investor-corner/warning-and-publications-investors)
- ESM economists flagged retail investors who use GenAI prompts to generate strategies and execute them without careful evaluation. — [Paperjam](https://en.paperjam.lu/article/how-genai-could-trigger-the-next-financial-crisis-esm-economists)
- **Prop-firm economics:** a dataset of about 300,000 evaluation accounts across 10 firms (FPFX Tech) shows about 14% passed and about 7% ever received a payout. No major prop firm publishes audited pass-rate statistics. — [Fortunly](https://fortunly.com/statistics/prop-firm-challenge-pass-rate-statistics/); [Day Trading Toolkit](https://daytradingtoolkit.com/psychology-and-risk/prop-firm-challenge-pass-rate-statistics); [The Funded Edge](https://thefundededge.substack.com/p/the-funded-edge-issue-002)
- Firm-reported pass rates: Topstep 16.8% of Trading Combines completed in 2025, with about 33% of funded traders receiving a payout. E8 Markets 17.7% (Jan 2023–Mar 2024). Fintokei 23% (2024). HyroTrader 13.49% for one-step and 8.70% for two-step challenges (Sept 2026). PipFarm claimed a 41% payout rate in an internal survey. — [Fortunly](https://fortunly.com/statistics/prop-firm-challenge-pass-rate-statistics/); [HyroTrader](https://www.hyrotrader.com/uk/blog/prop-firm-pass-rates/); [Finance Magnates via TradingView](https://tr.tradingview.com/news/financemagnates%3Ab64d2ea39094b%3A0-80-fail-in-prop-trading-globally-south-american-traders-aim-to-reverse-the-trend)

### Inferences
- With about 7% of challenge buyers ever paid out, most prop-firm revenue must come from evaluation fees rather than trading profits. Many "funded" accounts are simulated, with payouts funded from fee income. That structure misaligns the firm's interests with the trader's.
- Signal sellers and bot vendors that show only backtests or unverified "live" screenshots carry the same overfitting and selection biases the user's own research loop guards against. Anyone who sells signals or manages money for others in the EU needs MiFID authorisation; check the national register and warning list (AMF, AFM, BaFin, CONSOB, FCA).
- Copy-trading on regulated platforms (e.g. eToro) is legal but sits inside CFD loss-rate statistics; eToro UK's disclosed rate is about 51%.

### Gaps
- I did not retrieve the full text of the December 2025 ESA factsheets or specific national-regulator warnings on copy-trading/signal services (e.g. AMF and FCA finfluencer actions, BaFin/CONSOB blacklists).
- There is no regulatory data on prop-firm outcomes; all figures are industry or self-reported, and no EU regulatory action on prop firms was found in this session.
