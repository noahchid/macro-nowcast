# GDP nowcast built from weekly and daily data, next to the forecast — design

Status: draft for owner review · 2026-11-14 · follows the GDP components email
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
   history. So v1 fills gaps with our own estimates, and the calendar stores
   consensus for a later comparison.

## How the nowcast works (constraints; details are the builder's)

- **One model per component**, the same seven as the bridge:
  - consumer goods, consumer services, business investment, housing;
  - inventories (a contribution, pp) and net exports (a contribution, pp);
  - government.
  
  Each combines its monthly inputs, aggregated to quarter-to-date, with its weekly
  and daily inputs, aggregated to quarter-to-date.
- **The headline nowcast is the weighted sum of the components.** It uses the same
  share and contribution weights the bridge uses (`component_configs` weights), so
  the rows add up to it exactly. A component that can't be estimated today shows
  `n/a`, and the nowcast says so. It never silently rescales.
- **Months not yet reported** are filled with our own estimates (e.g. an AR fill on
  the indicator), not with consensus.
- **Release-causal throughout:**
  - every input as of date *d* uses only values published before *d*;
  - ALFRED vintages where they exist;
  - unrevised sources (DTS, TSA, EIA weekly) as published.
  
  The backtest replays the same grid the existing GDP validation uses.
- **Own config and own model bundle.** The forecast's training signature must not
  change. `gdp_components.yaml` is hashed into it, and any change forces a full
  refit of the forecast models. So the nowcast gets its own config file (e.g.
  `src/gdp/config/gdp_nowcast.yaml`) and its own fitted state.
- **The range** comes from the nowcast's own release-causal replay errors by
  horizon (days before the advance release), as an 80% band to match the
  forecast's label.

## First-pass inputs per row

These are from the source check on 2026-11-14. Rows marked † have no real free
weekly or daily source. They use their earliest monthly report, and the existing
daily markets and claims nudge (`daily_sources.yaml`) stays as their daily input.
The email shows the weekly/daily teal line only where real weekly or daily data
feeds the row, so no row looks more high-frequency than it is.

| Row | Weekly / daily (new) | Monthly (earliest) |
|---|---|---|
| Consumer services | TSA checkpoint throughput, daily, tsa.gov table scrape, from 2019 · initial claims, weekly (ICSA) | payrolls, personal income |
| Consumer goods | EIA weekly gasoline product supplied (WGFUPUS2, free .xls, no key) · Manheim (already scraped) | retail sales, auto sales |
| Government | Daily Treasury Statement (api.fiscaldata.treasury.gov, no key, from 2005): federal salaries, military active-duty pay, defense, Medicaid grants · state and local has no daily source | government payrolls |
| Business investment † | none (financial conditions nudge only) | Philly Fed future capex (CEFDFSA066MSFRBPHI, from 1968) and Empire future capex (CEFDISA066MSFRBNY, from 2001), mid-month · durable goods, core capex orders |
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
- **Backtest summary in the footer.** One line gives the release-causal backtest
  error next to the forecast's on the same dates, e.g. "Nowcast backtest MAE 1.6 pp ·
  forecast 1.5 pp (2010–, ex-2020)". The aim is to show how good the nowcast is,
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
