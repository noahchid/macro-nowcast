# GDP nowcast built from weekly and daily data, next to the forecast — design

Status: owner answers in; ready for owner approval · 2026-11-15 · follows the GDP components email
section (PR #27) · replaces TODO #51's approach

## Why

The GDP card shows one number, a blend of three models: the component bridge
(about 24% of the weight), a factor model (28%) and a Kalman model (48%). The
"Where Q4 growth comes from" rows are the bridge's view, so they add up to +0.99
against a 2.4% headline, and the gap goes unexplained.

The owner wants **two separate numbers**:

- **A nowcast** that uses high-frequency data: what the data so far says about
  this quarter.
- **A forecast**: "a guess at the next released number", meaning what BEA will
  print.

The owner's reasoning is that nailing the component pieces makes the nowcast more
accurate by definition, because the nowcast is the sum of its rows.

The nowcast needs something that sets it apart from the Atlanta Fed's GDPNow. Ours
will "almost surely be simpler", but it should have something unique. The owner
chose **weekly and daily data inside every component** ("definitely fit what im
looking for"). GDPNow updates only on monthly releases and ignores weekly and
market data.

## Owner decisions

1. **Two numbers on the card.**
   - **Forecast** is today's three-model blend, unchanged, with its 80% range and
     P(GDP < 0). It is the estimate of the next BEA print.
   - **Nowcast** is new: a bottom-up sum of the seven components, built from the
     data released so far, including weekly and daily series.
2. **Weekly and daily data is the defining feature.** A first pass covers **all
   rows**, then each row is tightened individually in later work.
3. **The range is part of the nowcast.** The headline nowcast always carries its
   own 80% range. The owner was lukewarm on ranges as a selling point, and on
   per-row ranges.
4. **Layout A** (mockup `.superpowers/brainstorm/17412-1794695769/content/gdp-nowcast-forecast.html`):
   - **Tiles:** two side by side.
     - "Forecast · what BEA will print": value, ▲/▼ today, 80% range, P(<0).
     - "Nowcast · data so far": value, ▲/▼ today, 80% range, light teal tint.
   - **Rows:** labelled "Nowcast by component, pp · today's change". They belong to
     the nowcast and sum to it exactly.
   - **Inputs under each row:** the monthly input line, then the weekly or daily
     inputs in teal.
   - **Today's news:** each row is tinted and credited by release or source, as in
     PR #27. A weekly source is credited the same way, e.g. "● Daily Treasury
     Statement +0.06".
5. **Consensus fill-in is an experiment, not the method.** The owner said it
   "doesn't immediately make sense" but supports cross-use of resources. Filling
   the next unreleased month with economists' consensus (from the release calendar,
   TODO #52) can only be tested going forward, because there is no consensus
   history. So v1 fills gaps with our own estimates. Storing consensus is part of the
   release-calendar build (TODO #52, branch `feat/release-calendar`), not this one.

## How the nowcast works (constraints; details are the builder's)

- **One model per component**, the same seven as the bridge:
  - consumer goods, consumer services, business investment, housing;
  - inventories (a contribution, pp) and net exports (a contribution, pp);
  - government.
  
  Each combines its monthly inputs, aggregated to quarter-to-date, with its weekly
  and daily inputs, aggregated to quarter-to-date.
- **The headline nowcast is the weighted sum of the components.**
  - The five growth rows are weighted by their nominal shares.
  - Inventories and net exports are added as plain pp contributions (weight 1.0),
    as `attribution.py` does today. Their config `weight` values are unused.
  - The share weights sum to 1.03 in the current config. The nowcast's config states
    its own weights, and the doc records the choice.
  - The rows add up to the nowcast exactly.
  - A component that can't be estimated today shows `n/a`, and the nowcast says so.
  - **It never silently rescales.** `GDPAggregator.headline` rescales by
    `total/avail` when a component is missing, so it can't be reused as-is.
- **Row models are linear in their inputs** (coefficient × feature, plus the
  constant and AR terms). That is what lets each day's change split exactly by
  named source. The split needs new crediting code: today `attribution.py` credits
  all HF movement as one "markets" lump, and an advancing `daily_last_obs` only
  lists a series as new. Nonlinear MIDAS-style forms are out.
- **Each row keeps all of the bridge's current monthly inputs**, including real
  monthly PCE (`real_pce_qoq_saar`) and FGEXPND, and adds the new ones on top. The
  table below lists the additions and changes, not the full set.
- **Months not yet reported** are filled with our own estimates (e.g. an AR fill on
  the indicator), not with consensus.
- **Release-causal throughout:**
  - every input as of date *d* uses only values published before *d*;
  - ALFRED vintages where they exist;
  - unrevised sources (DTS, TSA, EIA weekly) as published.
  
  The backtest replays the same grid the existing GDP validation uses.
- **Own config, own data files and own model bundle.**
  - The forecast's training signature must not change. `gdp_components.yaml` is
    hashed into it, and any change forces a full refit of the forecast models.
  - **New series must not enter `gdp_monthly.csv`.** The factor model fits on every
    column of that file (`prepare_gdp_inputs` doesn't filter). New series there would
    silently change the forecast at its next refit, with no signature change.
  - So the nowcast gets its own config (e.g. `src/gdp/config/gdp_nowcast.yaml`),
    its own data files for the new series, and its own fitted state, including its
    own HF/market adjustment. It does not reuse the forecast's `HFAdjuster`, which is
    fit on the bridge's residuals.
- **The range** comes from the nowcast's own release-causal replay errors by
  horizon (days before the advance release), as an 80% band to match the
  forecast's label.

## First-pass inputs per row

These are from the source check on 2026-11-14. Rows marked † have no free weekly or
daily **volume** source, only prices or rates. Every row's teal line lists exactly
the weekly and daily inputs that row's fitted model uses, and nothing else. A row
with none shows no teal line, so no row looks more high-frequency than it is.

| Row | Weekly / daily (new) | Monthly (earliest) |
|---|---|---|
| Consumer services | initial claims, weekly (ICSA, already in today's services nudge) · TSA checkpoint throughput is **archived only** until about 2027Q1 (see open question 2) | payrolls, personal income |
| Consumer goods | EIA weekly gasoline product supplied (WGFUPUS2, free .xls, no key) | retail sales, auto sales, real monthly PCE · Manheim (monthly, plus a mid-month flash) |
| Government | Daily Treasury Statement (api.fiscaldata.treasury.gov, no key, from 2005): federal salaries, military active-duty pay, defense, Medicaid grants · state and local has no daily source | government payrolls |
| Business investment † | financial conditions, credit spread, yield curve (today's nudge inputs, refit for the nowcast) | Philly Fed future capex (CEFDFSA066MSFRBPHI, from 1968) and Empire future capex (CEFDISA066MSFRBNY, from 2001), mid-month · durable goods, core capex orders |
| Housing † | 30-yr mortgage rate, weekly (MORTGAGE30US) | housing starts, permits |
| Inventories † | EIA weekly crude and product stocks (WCESTUS1 etc.) | **advance** retail and wholesale inventories (Census advance indicators), replacing manufacturers' sales |
| Net exports † | dollar index, oil (daily, FRED) | **advance** goods trade balance (Census advance indicators) |

Notes:

- **TSA history is short** (2019 on, with COVID inside it). DTS is cash outlays, not
  BEA purchases. The builder chooses how much weight such inputs can carry: y/y
  growth rates, COVID-period handling, shrinkage. The build must report the
  per-row evidence either way.
- **Census advance indicators:** prefer the public `tab1adv.xlsx` / `tab2adv.xlsx`
  files, which need no key. If the build needs the Census API instead, that means a
  new `CENSUS_API_KEY` secret, which the owner has to add. Flag it rather than
  assume it.
- **Unrevised scraped sources** (TSA, EIA): save a dated snapshot of each fetch
  going forward, so later validation has true as-published data.

## The forecast in this pass

- **Unchanged.** `signals/gdp.json` and the blend's point, range and probabilities
  are identical before and after.
- **No nowcast input yet.** The nowcast becomes an input to the forecast only after
  it passes the existing promotion gate (TODO #17/#26 style: pre-registered,
  release-causal, paired against the current blend). That is a later piece of work.
- **The forecast tile's ▲/▼ today** is the blend's day-over-day change, unattributed.
  Today's footer line 3 ("blends bridge n% · factor n% · Kalman n%") stays as the
  forecast's explanation.
- **TODO #51** (attributing factor/Kalman news to components) is superseded. The
  rows now explain the nowcast exactly, and nobody needs component attribution for
  the blend. Mark #51 closed-by-design.

## Tracking and honesty (Claude's calls)

- **Its own signal file.** The nowcast publishes `signals/gdp_nowcast.json` (value,
  range, components, per-row inputs). `gdp.json` is not touched.
- **Daily history.** It writes a daily history row like the other systems, so its
  live track record against the advance release builds up from day one.
- **Comparator.** The forecast backtest to compare against is
  `results/backtest/gdp_vintages/predictions.csv`, built from as-of snapshots, so
  both sides are release-causal. It is not `gdp_alignment/integrated.csv`, which
  uses revised inputs with a flat 30-day lag. The comparison covers 2016 onward,
  which is where that grid starts.
- **Backtest summary in the footer.** One line gives the release-causal backtest
  error next to the forecast's on the same dates, e.g. "Nowcast backtest MAE 1.6 pp ·
  forecast 1.5 pp (2016–, ex-2020)". The aim is to show how good the nowcast is,
  whichever way the comparison goes.
- **Results doc.** A `docs/GDP_NOWCAST.md` with per-row and headline backtest
  results. Each row is compared with three things:
  - the same row without its weekly/daily inputs, which measures what the weekly
    data adds;
  - the existing bridge component;
  - the blend, at the headline only.

## Email specifics (Claude's calls)

- **Footer line 1:** "Nowcast today: <source> ±x.xx · … → ±x.xx". Line 1's arithmetic
  rules carry over from PR #27: row lines sum to row changes, and row changes sum to
  the line 1 total.
- **Footer line 2:** "Rows sum to the nowcast x.x% · Forecast x.x% blends bridge n% ·
  factor n% · Kalman n%".
- **Footer line 3:** the backtest line above.
- **Fallback:** if the nowcast fails on a given day, the card shows the forecast
  tile alone, and the rows fall back to today's bridge view with its current labels.
  The section never disappears and the run never fails.
- **The attribution machinery** in `gdp/nowcast/attribution.py` (state, diffing,
  per-source crediting, degraded states) is reused for the nowcast rows. A weekly
  source counts as "new" when its last observation advanced, the same rule as
  monthly releases.

## Open owner questions (from the builder check)

1. **Early-quarter horizons. Owner's answer, 2026-11-15: reach back.**
   - **Extend the replay grid to the start of each quarter** for both the forecast
     and the nowcast. Use the same weekly dates, release-causal inputs, and 2016
     onward.
   - **The forecast's reach-back is the main point.** In the owner's words, it
     "would tell us how accurate our read of new information is in influencing the
     forecast number". The results doc reports forecast error by horizon (days before
     the advance release) across the whole quarter, and how much each month's data
     shrinks it.
   - **The nowcast gets looser criteria.** The owner noted it is "going to be hard to
     backtest in this way, since the error criteria will have to be much higher".
     Early-quarter nowcast error is expected to be large. The nowcast is judged on
     three things, by horizon:
     - whether its error shrinks as data arrives;
     - whether it moves in the right direction on news;
     - whether its 80% range covers about 80%.

     It is not judged on beating the forecast early in the quarter. The footer's
     backtest line compares the two at the current horizon only.
   - **Cost:** about twice the replay dates for the forecast. That is accepted.
2. **Short or missing history. Resolved 2026-11-15** against the owner's rule:
   "approximations are ok as long as we have a pretty good idea of what the read
   will actually be. if the errors on that are really high then it wont be useful
   now." The analysis scripts and data were in the session scratchpad
   (`advance_tsa/`); the numbers below are the record.
   - **Census advance indicators: true as-published history exists, so no
     approximation is needed.**
     - **Where it lives.** Census archives every Advance Economic Indicators report
       (census.gov/econ/indicators/historical_data.html): 116 reports, June 2016 to
       Sep 2026. ALFRED release 435 has vintages from 2017-11-28 (AITGCBS/AITGEXS/
       AITGIXS for trade, AMINVTS for wholesale, ARINVTS/ARIEAPS for retail), and
       they need no key.
     - **Which source to use when.** Use the PDFs through Nov 2017, because ALFRED's
       Oct–Nov 2017 trade values don't match the published reports. Use ALFRED or the
       PDFs after that.
     - **Gaps.** Months with no advance report (Nov 2018, Jan–Feb 2019, Sep–Nov 2025,
       Jan–Feb 2026) correctly fall back to the full report. There is no advance
       history before June 2016.
     - **Advance goods trade: use it now.**
       - It arrives about 8 days before the full report.
       - A first-full-report stand-in would be off by noise/signal 0.05, about
         0.02 pp on the net-exports contribution.
       - Leaving month 3 out costs about 0.2 pp MAE on net exports on
         advance-GDP day (max 0.7 pp).
     - **Advance wholesale and retail inventories: use them now, and shrink the row.**
       - They arrive about 18 days earlier.
       - A stand-in would be off by noise/signal 0.15.
       - The weak link is the mapping from book-value inventories to BEA's real
         inventory change (R² 0.27 ex-COVID), not the data. So the inventories row's
         coefficient is shrunk or capped.
     - Archive `tab1adv.xlsx` / `tab2adv.xlsx` going forward as well.
   - **TSA: archive, don't use yet (Claude's call under the owner's rule).**
     - The data is complete daily from 2019, with 19 usable quarters since 2022Q1
       measured against a 2019 baseline. But outside COVID it tracks air
       transportation (correlation 0.52 quarterly), not total consumer services
       (0.18; −0.08 since 2023).
     - Air is 0.67% of GDP, so one standard deviation of TSA is worth about 0.02 pp.
     - **Out-of-sample services bridge, 2023Q1–2026Q3 (15 quarters):**
       - MAE changes from 0.890 to 0.883 with TSA. The 90% CI on the difference is
         [−0.05, +0.04], and TSA wins 8 of 15 quarters.
       - The fitted coefficient flipped sign in 2024Q4.
     - So the read is not reliable enough now. Save dated snapshots daily and revisit
       at about 2027Q1 (16+ clean y/y quarters).
     - The consumer services row's weekly input is initial claims for now. The
       teal-line rule then shows only claims.
   - The **first-pass inputs table above** is amended accordingly:
     - TSA moves to "archived, not used";
     - inventories and net exports use the advance indicators, with true history.

## Anti-goals

- **Rows that don't add up** to the nowcast, or a nowcast that silently rescales
  around a missing row.
- **Any look-ahead in the backtest**: a value used before its publication date, or
  revised data standing in for what was published.
- **Changing the forecast**, or forcing a refit of the forecast models.
- **Implying a row runs on weekly data when it doesn't.**
- **Paid data, or sources that need a login**; scraping behind a robot check.
- **Failing the daily run** because a weekly source is down. A source outage leaves
  that input stale (shown as such) and the run continues.

## Non-goals

- Feeding the nowcast into the forecast (that comes after the promotion gate).
- Consensus fill-in, beyond the calendar storing consensus.
- Per-row ranges.
- Tightening individual rows past the first pass (each is its own later piece of
  work).
- Labor card changes.
- Factor/Kalman component attribution (#51, superseded).

## Left to the builder

- The model form per row (bridge with QTD aggregates, MIDAS-style weights, etc.)
  and the fill rule for missing months, within the release-causal constraint.
- How weekly series are aggregated (QTD average level, y/y growth, etc.).
- Module layout (e.g. `src/gdp/nowcast_hf/`) and config format.
- Exact display formats of the new teal input lines.
