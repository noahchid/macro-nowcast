# GDP email card: component contributions and today's news

Status: design, awaiting owner approval (builder check done) · 2026-11-13
Scope: display only. New indicators per component ("the numbers") and the labor
card are later, separate pieces of work.

## Why

The GDP card in the daily email shows the headline nowcast (2.4% for Q4 on
2026-11-12), its interval, P(GDP<0), the bridge/factor/kalman split, threshold
probabilities and a "What changed today" list. It doesn't show *where* the
growth comes from, or which new data moved which part of it. The owner wants to
see at a glance that, say, net exports are pulling Q4 down hard while business
investment and consumers carry it — and, on a release day, what moved which
category and by how much.

This also sets up the next phase: once each component has a visible row, adding
better high-frequency indicators per component (PMIs/regional surveys for
investment, advance trade data for net exports, etc.) has an obvious place to
show up.

## Goals

1. A new "Where Q4 growth comes from" section in the GDP card: one row per
   bridge component with a diverging horizontal bar of its contribution to GDP
   (pp), the number, and a short "main indicator · latest reading" line.
2. "What changed today" folded into those rows: each row that moved today shows
   which release(s) moved it and by how much, so the separate movers list goes
   away.
3. The headline tile shows today's total move.
4. A footer that reconciles: today's bridge-model move by release, the
   headline's move, and how the bridge total relates to the blended headline.

**Owner's decision on units:** the rows show the **bridge model's own view**.
Contributions and today's amounts are in pp of the bridge model's GDP total,
not of the headline. The headline blends bridge, factor and Kalman (effective
weights on 2026-11-12: 24% / 28% / 48%, from `ensemble_audit`). The footer
says so. Scaling to the headline and full headline attribution across all three
models were considered and rejected for now. Full attribution is a candidate
for the numbers phase.

## Non-goals

- No change to any forecast. Headline, components, intervals, probabilities and
  the `signals/gdp.json` contents must be identical before and after.
- No new indicators or data sources (that's the numbers phase).
- Not fixing the gap between the bridge total (+0.99 on 2026-11-12) and the
  headline (2.38). It's shown and labelled; whether to close it is a numbers-phase
  question.
- Not attributing factor or Kalman moves to releases or components.
- No labor card changes.
- The standalone text/HTML reports in `reports/` (`format_daily_report`,
  `format_html_report`) are out of scope.

## Anti-goals (would make this a failure even if it technically works)

- Numbers in the section that don't add up (all within display rounding):
  - a row's lines (releases + markets & claims + revisions + model update)
    must sum to the row's shown change;
  - the rows' changes must sum to footer line 1's bridge total;
  - the rows' contributions must sum to footer line 3's bridge total.

  If the bridge headline the engine reports differs from the plain sum of
  component contributions (aggregation), the difference shows as its own
  `aggregation ±x` term instead of being hidden.
- Implying the row amounts are headline moves. Every label must make clear
  they are bridge-model terms.
- A release credited with a move it didn't cause (e.g. a model refit or a
  quarter rollover shown as "Jobs report +0.4").
- Breaking the email in Gmail or Apple Mail, or failing the daily run because
  attribution state is missing. Missing state degrades the section; it never
  errors the card or the run.

## What it looks like

Mockups the owner reacted to: `.superpowers/brainstorm/.../content/gdp-card-b2.html`
(not committed; the description here is authoritative).

Card order, top to bottom:

1. Headline tiles (unchanged), except that the Real GDP tile gets a small grey
   "▲0.12 today" / "▼0.17 today" next to the number when yesterday's state
   exists.
2. Model components row (Bridge / Factor / Kalman), unchanged.
3. **New section**, label: `Where Q4 growth comes from · bridge model, pp · today's change`
   (quarter from the target period).
4. Growth probability bars, unchanged.
5. Calibration footer, unchanged.

The existing "What changed today" movers table is removed from the GDP card
(the inflation card keeps its own).

### Rows (owner's choice: option B, diverging bars)

- One row per component in `gdp_components.yaml` (currently seven): consumer
  goods, consumer services, business investment, housing, inventories,
  government, net exports. They stay separate. Housing and inventories are not
  folded into investment.
- Sorted by contribution, largest positive at the top, most negative at the
  bottom.
- Contribution = growth × weight for share-weighted components;
  contribution-unit components (inventories, net exports) are used as is. This
  matches how `news_decomposition` already weights them.
- Bar: a two-sided track. Positive bars grow right from the centre in green
  (`#059669`), negative bars grow left in red (`#dc2626`). Bar length is
  proportional to |contribution| / max |contribution| across the rows, so the
  biggest mover fills its half.
- Right-hand number: contribution to 2 dp, coloured by sign. Under it in small
  grey: today's change for the row (coloured by sign), or blank if it didn't
  move.
- Under the name, small grey: the row's main indicator and its latest reading
  with its reference month, e.g. `Core capex orders +0.9% (Sep)`,
  `Trade balance −$59.6B (Sep)`, `Housing starts 1.31M (Sep)`.
- Display names are short, plain labels ("Business investment", not
  "Nonresidential Fixed Investment"), from `gdp_display.yaml`.

### Today's news on the rows (owner's choice)

- A row that got **new data** today gets a very light tint. The owner asked for
  lighter than the first mockup, so use about `#f7f8ff`, not `#eef2ff`.
- Under the indicator line, one small coloured line per release that moved the
  row, with that release's amount: `● Jobs report, Oct +0.04`. Revisions that
  can't be tied to a release show on the same line: `· revisions −0.01`.
- **A release that feeds several rows appears on every row it moved, each with
  its own amount** (e.g. the jobs report: consumer services +0.04, government
  +0.01). The owner asked for this explicitly, to see what moved which category
  and by how much.
- Amounts are the row's change in bridge contribution terms. They add up
  across rows to the bridge model's move, not the headline's.
- **Daily market/claims nudge (owner's choice):** component forecasts already
  include the daily HF adjustment (`gdp/nowcast/daily_engine.py:138-141`). It
  is driven by weekly jobless claims and by markets (yield curve, credit
  spreads, financial conditions, Nasdaq, VIX, broad dollar;
  `config/daily_sources.yaml`), and it moves some rows every weekday. On rows
  it moved, show it as one plain grey line, `markets & claims −0.16`, with no
  bullet. It does **not** tint the row: only real data releases tint, so the
  tint keeps meaning "new data today". It's a single amount, not split by
  input, because the adjustment is capped at ±1.5pp and stops being additive
  once it hits the cap.
- Rows with no movement stay plain.

### Footer (three short grey lines)

1. Today, bridge first and then the headline:
   `Bridge today: jobs report +0.05 (2 rows) · retail sales +0.08 · trade −0.31 · markets & claims −0.05 · revisions −0.01 → −0.24 · Headline −0.17`.
   The headline figure is the actual headline change, printed for reference.
   It isn't derived from the bridge terms.
2. `Also new, not in the bridge rows: …`. Names only, no amounts. These are GDP
   inputs with a new observation today that feed neither a bridge regression
   nor the daily nudge: oil, the 5-year breakeven, and monthly series used only
   by the factor/Kalman models. Omit the line if there are none.
3. Level:
   `Bridge total +0.99 · headline 2.4% blends bridge 24% · factor 28% · Kalman 48%`.
   The factor and Kalman headline values are already on the card's model row.
   Weights come from the run's `ensemble_audit.effective_weights`.

## How the attribution works (decided)

A component forecast in `result.component_forecasts` is the bridge regression
plus, for components on their primary model, the daily HF nudge. Each bridge
regression is linear OLS (`bridge_model.py`): const + Σ βⱼ·xⱼ. So a
component's day-over-day change splits exactly into Σ βⱼ·Δxⱼ + Δnudge when the
model and coefficients are the same on both days. Δnudge is the
"markets & claims" line. Each
feature xⱼ comes from one source series, and each series belongs to one release
(PAYEMS, USGOVT, UNRATE and CES0500000003 all belong to "Jobs report"). Summing
βⱼ·Δxⱼ by release gives the per-release amount for that row. Multiplying by the
component's news weight (share weight, or 1.0 for contribution-unit
components) gives bridge contribution pp.

This needs yesterday's per-component feature values and coefficients, which are
not persisted today. Only component forecasts are, in
`gdp_daily_nowcast_history.csv`. So the daily run must persist a per-component
attribution state: the model in use (main vs `release_fallback`), its
coefficients, and its feature values with their source series and the
observation date each value was taken from, plus the HF nudge applied to it
(0 when on the fallback model). The runner owns history I/O (see the
comment in `gdp/daily_update.py` step 6), so persistence follows the same
`yesterday` / `today_nowcast` pattern.

When the split isn't clean, the row shows its total change with an honest label
instead of crediting a release:

| Situation | Row shows |
|---|---|
| No usable yesterday state (first run, cache eviction, schema change) | Bars only, no today's changes; footer line 1 says `No comparison with yesterday available` |
| Target quarter changed since yesterday | Same as above, footer says `New quarter: Q1 2027` |
| Component switched model (e.g. fallback → main once the first monthly PCE print of the quarter lands) or coefficients changed (refit) | Row change labelled `model update ±x.xx`, no release split |
| Component forecast NaN today | Row shows `n/a`, no bar, excluded from sums, footer notes it |

## Constraints

- **Email-safe HTML.** Build it the way the rest of `email_render.py` does:
  table layout, inline styles, the existing helpers and colour constants
  (`_card`, `ACCENT`, `INK`, `FAINT`, `HAIR`, …). Bars are table cells with
  percentage widths and a background colour. No flexbox, no `<style>` blocks,
  no images.
- Must render with the data available in-process in the runner, i.e. the `res`
  dict returned by `gdp.daily_update`. The `signals/gdp.json` schema stays
  unchanged (the brain/bot consumers read it).
- Daily CI (`daily.yml`) keeps `data/processed` in actions/cache, which can be
  evicted. The section must degrade as in the table above, never fail.
- Tests in the repo's existing pytest style. At minimum:
  - the three "sums add up" invariants on synthetic data;
  - a release feeding two components shows on both rows;
  - each degraded case in the table;
  - the card still renders when `news`/state is absent;
  - a golden/snapshot test of the rendered section.

## Calls I made (owner hasn't weighed in; change freely)

- **Placement:** after the bridge/factor/kalman row, before probabilities.
- **Grouping by release, not by series** ("Jobs report", not four payroll
  series; "Personal income & outlays" covers both PCEC96 and PI). Release names
  live in a new display-only file, `src/gdp/config/gdp_display.yaml`, keyed by
  source series, so new indicators in the numbers phase add their release there.
  **Not in `gdp_components.yaml`:** that file is hashed into the training
  signature (`gdp/training.py:67`), so any new key triggers a full GDP refit
  and changes the forecast, which breaks the no-forecast-change non-goal. The
  daily run also reads component configs from the saved model bundle
  (`gdp/daily_update.py:79-80`), so YAML labels wouldn't show until a refit.
- **Threshold:** hide any release amount or row change that would display as
  ±0.00 (|x| < 0.005). Rows only tint when something is shown.
- **New data vs revision:** if a series' latest observation date advanced today,
  credit its whole Δ (including revisions to earlier months in the same pull) to
  that release. If the date didn't advance but the value changed, it's
  "revisions".
- **Main indicator line:** named explicitly per row in `gdp_display.yaml`
  (series, short label, unit format), not derived from predictor order, since
  the first predictor isn't always the telling one (business investment lists
  durable goods ahead of core capex; government's early-quarter backup model is
  AR-only). Consumer goods may name one indicator per model in use: retail
  sales under the fallback model, real PCE once the first month of the
  quarter's monthly PCE (PCEC96, Personal Income & Outlays) is out. The reading
  shown is the latest monthly print in its natural unit, with its reference
  month.
- **AR terms (`_ar1`):** changes in the AR input are not a data release. Fold
  them into "revisions".
- **Labels:** keep the existing interval label and calibration text exactly as
  the card has them now. The mockup's "80% range" was a placeholder; the card
  says 90%.

## Left to the builder

- Shape and location of the persisted attribution state (one JSON per day in
  `data/processed`, a sidecar to the history CSV, etc.), as long as it's
  idempotent on same-day reruns like `save_nowcast`.
- How `news_decomposition.NewsItem.driver` evolves (replace with a list of
  per-release amounts, or a new structure).
- How to detect "new observation today" for the footer's
  not-tied-to-a-component line.
- Exact pixel sizes, spacing and row height, within the look of the existing
  card.
- Whether to show the `pp` unit on each number or only in the section label.
