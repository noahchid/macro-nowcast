# Release desk: a private site with a preview and a review for every release — design

Status: draft for owner review · 2026-12-09

## Why

The owner wants to write short economics notes (for Twitter or similar) around major
releases and central-bank decisions. They have not written one yet and expect to tune
the content once they have. The working picture, in their words:

- **Preview note:** "we expect CPI increased x% last month because x. High-frequency
  data agrees/disagrees because of component y."
- **Review note:** a comparison to our forecast and to expectations, plus any
  interesting notes and Fed implications.

The site supplies the **numbers** for those notes. The owner writes the words.

Start with CPI and the FOMC (the most built-out parts of this repo). GDP, labor, PCE
and other countries come later, so the structure must take them without rework.

## Goals

1. A **private personal website**, the "release desk": one page per release event
   (e.g. "CPI · November 2026", "FOMC · December 2026"). Each page has a **preview**
   section that is frozen before the release and a **review** section that fills in
   on release day.
2. **CPI preview:** our final nowcast for the reference month next to consensus, the
   categories driving it, and what the high-frequency inputs say.
3. **CPI review:** actual vs ours vs consensus, a fixed set of lines, unusual moves, a
   watchlist and Fed implications.
4. **FOMC preview and review:** our call with its confidence and the market's before;
   the decision and who was right after.
5. **An archive:** every past page stays browsable.
6. The review is on the site **on release day** (any time after the 8:30 ET print is
   fine; minutes-level latency is not needed).

## Non-goals (for now)

- GDP, employment, PCE, PPI, retail sales and non-US releases. The design leaves a slot
  for each; none is built in this phase.
- A real forecast distinct from consensus. The "expectations" number is Nasdaq
  consensus for now; the owner will want their own forecast later, so the page labels
  it "Consensus" and the data keeps a slot for a second expectation.
- Charts beyond simple tables. They can come once the owner knows what they look at.
- Mobile app, notifications, RSS, posting to Twitter.

## Anti-goals

- **No generated prose.** No "CPI came in hot because…" sentences. Tables and numbers
  only; the owner writes the note.
- **No leaking private content.** This repo is public. Consensus figures, generated
  pages and their data must never be committed here, uploaded as Actions artifacts, or
  printed in Actions logs (public repo logs are public).
- **No trading or prediction-market framing** (repo convention).
- **A desk failure never breaks the daily run or the email.**
- **No post-release numbers in a preview.** A preview shows only what was knowable
  before the release, the same snapshot rule as the weekly releases block.

## Constraints and existing pieces

- **Pre-release snapshots already exist.** `weekly_releases_state.json` keeps the last
  pre-release nowcast per system and reference period, plus the FOMC meters, captured
  strictly before the release time. The desk reuses or extends that rule.
- **Consensus:** Nasdaq's calendar API via `src/shared/release_calendar/nasdaq.py`,
  cached under `nasdaq_calendar/` (private data repo). CPI rows are m/m; the y/y twin
  usually has no consensus.
- **Our CPI nowcast is y/y** (17 items, `src/inflation/`). The signal reports the
  *current calendar month* (`target_mode: current_month`): on 2026-12-07 it targeted
  2026-12 while 2026-11 was still unreleased, and the stored daily history's November
  rows stop on 2026-11-27. But the engine already computes a month-by-month
  `forecast_path` (headline, core and every item) from the last published month through
  the target month on every run, so the next-to-be-released month is available daily;
  it just is not stored.
- **"Ours" is measured release to release (owner, 2026-12-09).** From one CPI release
  until the next, "our forecast" is the forecast for the next month to be released, and
  the preview uses its last value before the release. The desk stores
  `forecast_path[next_unpublished_month]` (headline, core, items) on every run in its
  own release-to-release history. No new forecasting; no change to the inflation
  signals, their calibration or `forecast_tracker`'s recap and OOS error stores (those
  stay on the month-end number; moving the accuracy scoring to release-to-release is a
  separate, validated change later). The email's "This week's releases" CPI rows switch
  to the same release-to-release number, so the site and the email agree.
- **Forecast recap:** `inflation/nowcast/forecast_tracker.py` already computes the
  actual vs final forecast and the per-item error attribution after a release.
- **CPI detail:** the owner's earlier `macro/cpi_dashboard.py` (private macro-research
  repo) pulls all ~370 CPI-U lines from the BLS API v2 with relative-importance weights
  and computes m/m, y/y, 3m/6m SAAR and contributions. It still works (verified
  2026-12-09 on October 2026 with Python 3.12). It is ported here, since BLS data is
  public domain. Its weaknesses: mover lists ranked by raw m/m are dominated by tiny
  noisy lines (lettuce, margarine); NSA-only lines (smartphones) show no m/m.
- **Fed monitor:** `fed_decision_history.json` holds the three meters (observed data,
  with nowcasts, market futures) with probabilities and a call, frozen at 2pm ET on
  decision day, plus postmortems. Market quotes are **daily settlements**, so the
  post-CPI market move is known only after the release day's settlement.
- **CI timing:** `daily.yml` (14:45 UTC, often hours late) and `hf-refresh.yml` (14:15
  and 22:30 UTC). A CPI review built on release day lacks the release-day
  settlement and the model's post-print odds; the next morning's run fills them in.
  The evening run exists for the same-day FOMC decision.

## Approaches considered

1. **A card in the daily email.** No new infrastructure, but cramped, long on
   release days and no browsable archive.
2. **Markdown pages in the private data repo.** Free, private and archived, rendered
   by GitHub. Plain.
3. **A private website on Cloudflare Pages behind Cloudflare Access.** Free on
   `*.pages.dev`; needs a Cloudflare account and one-time setup; the best base for a
   personal site the owner wants to grow. **Owner picked 3.**

## Design

### Shape

```
CI run (daily.yml, hf-refresh evening)
  └─ desk/build.py        (after the systems run; contained try/except)
       ├─ collect: for each release event in a window, build or update its record
       │     records → data/processed/desk/{kind}/{event_id}.json   (private data repo)
       └─ render: all records → static HTML in results/desk_site/  (never committed)
  └─ wrangler pages deploy results/desk_site   (Cloudflare direct upload)
```

- **New package `src/desk/`** in this repo: the code is public; its output is private.
- **One module per release kind** (`desk/kinds/cpi.py`, `desk/kinds/fomc.py`) with a
  common interface: `events(window)`, `build_preview(event, as_of)`,
  `build_review(event, as_of)`. GDP, payrolls, PCE and other countries plug in later
  as new kinds.
- **Event records** are JSON, one per event, under `desk/` in the **private data repo**
  (path listed in `scripts/private_data_paths.txt` so the public-repo guard test
  covers it). Each record has `preview` (frozen once the release time passes),
  `review` (filled on or after release day, updated while pieces are pending, e.g.
  the market settlement) and provenance (sources, fetch times).
- **Persistence (Claude's call, after the builder check):** the Actions cache is
  evictable and readable by workflows in this public repo, so desk records are **not**
  kept there. Each desk step checks out the data repo's `desk/` with
  `PRIVATE_DATA_TOKEN` (already write-scoped: `manheim.yml` pushes with it), builds,
  then commits and pushes `desk/` back with pull-rebase-retry. Both writers
  (`daily.yml` and the evening run) put the desk step in one shared concurrency group
  (`desk-records`, `cancel-in-progress: false`), so pushes never race. The data repo
  is the only copy; there is no cache-vs-repo precedence to resolve.
- **The renderer is pure:** records in, HTML out. Plain Python string templates or
  Jinja2 (builder's call; Jinja2 is not a dependency yet). No JavaScript framework.
- **Deploy:** `wrangler pages deploy` (Cloudflare direct upload) from CI with secrets
  `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`. The built site is not uploaded as
  an Actions artifact, and the build step prints only counts, never values.

### Site pages

- **Home:** this week's events (previews and reviews), then the last few reviews.
- **Event page:** preview on top, review below (or "Review after the 8:30 ET release"
  until then).
- **Archive:** events by kind and month.

### CPI preview (frozen at the last run before 8:30 ET on release day)

1. **Headline box:** headline and core, m/m and y/y, ours vs consensus.
   - Ours y/y is our final pre-release nowcast for the reference month.
   - Ours m/m is derived from our y/y and published index levels (see "Left to the
     builder" for the index basis).
2. **What drives it:** per category (our 17 items, grouped: shelter, services ex
   shelter, core goods, food, energy), our m/m-equivalent forecast, last month's
   actual m/m and the contribution to the change in headline (pp).
3. **High-frequency check:** for each daily-updated category (energy: gasoline, oil,
   natural gas, electricity; airfares: jet fuel; used cars: Manheim; rents: ZORI where
   wired), the input's move over the reference month and the category's forecast vs
   its own 3-month average. "Agrees" or "disagrees" is a plain sign comparison: does
   the input point the same way as our category forecast? It is shown as ▲/▼ marks,
   not words.
4. **How the nowcast moved:** first → final release-to-release nowcast for the month,
   from the desk's history (starts at launch; earlier days come from the month-end
   history where it exists, labeled).

### CPI review (release day)

1. **Scoreboard:** headline and core m/m and y/y: actual, ours, consensus, and the
   miss vs each.
2. **Fixed lines** (config `desk/config/cpi_lines.yaml`; starting set from the old
   dashboard's watched list plus core goods, core services, supercore, shelter, rent,
   OER, food, energy): m/m, y/y, 3m annualized, weight, contribution to headline (bp).
3. **Our miss by category:** per-item error × weight (pp of headline), computed by the
   desk from its own pre-release item snapshot (the recap's attribution uses the
   month-end number, so it is not reused).
4. **Unusual moves** (owner, 2026-12-09): drivers we were not already looking at, or
   that are of special note for this release. Small categories must be able to show
   up; noisy ones must not.
   - **Pool:** BLS lines in core (ex food and energy), excluding lines already shown
     in the fixed lines and the watchlist. No weight floor that would hide small
     categories; size is handled by the line's own volatility.
   - **Unusual for that line:** this month's m/m against the line's own history (prior
     5 years, excluding 2020-04 to 2020-12), scored robustly (deviation from its
     median in units of its median absolute deviation). A volatile line needs a much
     bigger move to flag than a steady one.
   - **Big for core:** the largest contributions to core m/m, and to the change in core
     m/m from last month (bp), even if not unusual for the line.
   - **Note for the writer:** each flagged line says how rare the move is, e.g.
     "largest rise since 2023-04" or "first decline in 14 months".
   - **Hierarchy:** when a parent and its child both flag, show the most specific line
     that carries the move, with the parent named beside it.
   - **Outside core:** food and energy lines appear only in a short separate list with
     a high bar (very unusual for the line and a meaningful contribution to headline).
     Noisy food lines like lettuce should essentially never qualify.
5. **Watchlist** (config `desk/config/watchlist.yaml`, owner-edited; starts with
   smartphones): m/m (SA, or NSA labeled), y/y, 3m annualized.
6. **Fed implications:**
   - Market: next-meeting cut/hold/hike from the last settlement before the release
     vs the release-day settlement. The monitor uses only settlements dated before
     its run date, so this arrives with the next morning's run ("pending" until then).
   - Our model: observed-data meter before vs after the print enters, once a run
     after the release has it.

### FOMC preview and review

- **Preview** (frozen at 2pm ET on decision day, using the monitor's existing freeze):
  our observed-data call with its probability, the with-nowcasts call, the market
  call, the current target range.
- **Review:** the decision (bp change and new range) and each meter's postmortem
  (right/wrong, probability on the outcome). The monitor already produces these.
- **Timing (Claude's call, after the builder check):** the 2pm decision misses the
  morning run. The evening run (22:30 UTC) fills the decision and new range from the
  Nasdaq listing ("Fed Interest Rate Decision" actual) the same day. The monitor's
  postmortems need the next day's FRED target observation, so they arrive with the
  next morning's `daily.yml` run, marked pending until then.
- **Evening run:** a desk-only job added to the 22:30 UTC `hf-refresh` schedule (or
  its own workflow at that time, builder's call). It refreshes Nasdaq and market
  settlements and rebuilds pending reviews, but runs neither the inflation pipeline
  nor the Fed monitor.

### Timing

- Previews are built on every run until the release time and frozen by the last run
  before it. A preview with no pre-release run that week says so, never back-fills.
- Reviews are built by the first run after the release whose sources have the data
  (BLS detail, FRED/Nasdaq actual), and updated by later runs while anything is
  pending, for up to 7 days.

### Backfill at launch (Claude's call, after the builder check)

A one-off command rebuilds **reviews** for the last 6 CPI releases and the last 6 FOMC
decisions from BLS, FRED, the stored nowcast history, the cached Nasdaq pages and
`fed_decision_history.json`. These events have no preview ("before launch"). A field
missing from the stored history is shown as missing, never reconstructed. This gives
the owner real pages to react to on day one.

### Failure behavior

- Each kind builds in its own try/except; a failure leaves that event's last good
  record and puts one line in the email notices ("Release desk: CPI review
  unavailable").
- If deploy fails, the site stays at its previous version; one notice line.
- If BLS detail is unavailable, the review shows the scoreboard from FRED/Nasdaq and
  marks the detail sections pending.

### One-time setup (owner)

1. Create a Cloudflare account and a Pages project (direct upload).
2. Enable Cloudflare Access (Zero Trust free plan) on the project's `pages.dev`
   domain with a one-time email PIN policy for the owner only. It may ask for a card
   on file even on the free plan.
3. Add GitHub secrets: `CLOUDFLARE_API_TOKEN` (Pages edit only),
   `CLOUDFLARE_ACCOUNT_ID`, `BLS_API_KEY` (the owner already has one in
   macro-research's `.env`).

### Tests

- The renderer on synthetic records (no real consensus in fixtures; the repo rule).
- The preview freeze: a run after the release time never changes `preview`.
- CPI detail math on a small synthetic BLS payload (m/m, SAAR, contributions,
  unusual-move scoring, NSA handling).
- The privacy guard: `tests/test_private_data_paths.py` covers `data/processed/desk/`.
- A desk failure leaves the daily runner's email intact.

## Left to the builder

- **y/y → m/m conversion:** use the same index basis as the model's targets. If the
  item targets are SA (`CUSR…`), m/m = (1 + y/y) × I(t−12) / I(t−1) − 1 on the SA
  index. If they are NSA, convert using the prior year's seasonal factor for the month
  and label it as approximate.
- Where the release-to-release history is written (desk step reading
  `NowcastResult.forecast_path`, or a small addition in `inflation/daily_update.py`
  that writes it alongside the existing history without changing it).
- Template engine, page styling and the unusual-move threshold.
