# Release calendar coverage and "This week's releases" — design

Status: draft for owner review · 2026-11-14 · TODO #52

## Why

The daily email opened with "PCE calendar coverage expires within 45 days; last
scheduled release 2026-12-23." The warning was accurate: BEA's schedule page lists
dates only through December 23, because BEA has not yet posted its 2027 dates (it
usually does so in December). But the warning fires six weeks before anything is
wrong and says nothing useful. Separately:

- Only CPI (BLS) and PCE (BEA) have an automated official calendar
  (`src/inflation/data/release_calendar.py`, TODO #43). In CI, BLS answers when the
  request carries `BLS_CONTACT_EMAIL` in the User-Agent (the 2026-11-14 receipt shows
  `status: ok`, 14 events). A bare script without the contact gets HTTP 403.
- FOMC decision days are a hard-coded list in `src/fed/monitor.py` (verified
  2026-09-07, runs through 2027-12-08).
- GDP, labor and the other releases the models use have no calendar at all.

The owner also wants a weekly view of what is coming out.

## Goals

1. **One release calendar for every release the email cares about**, refreshed
   automatically from the publishing agency, with receipts. It replaces the CPI/PCE
   calendar without changing how the inflation models use it.
2. **Quieter, more accurate coverage warnings.** Agencies post next year's dates late
   in the year, so running short of dates is normal in November/December. Retry daily;
   warn only when it actually matters.
3. **A "This week's releases" section in the daily email** (owner's name for it).

## The email section (owner decisions)

The owner's description: a small list of the economic data coming out during the
week. On the Monday of a CPI week it reads like "Tuesday – CPI (last x.x, consensus
x.x)", "Wednesday – PPI (last x.x, consensus x.x)", and it updates through the week
with the actual number in another column. It rolls over each week (Monday–Friday).
FOMC decisions are on it, even though that overlaps with the Fed section.

Mockup approved by the owner ("this looks fine"): option B in
`.superpowers/brainstorm/17412-1794695769/content/weekly-releases.html`.

- **Columns:** Day · Release (with time ET) · Last · Cons. · Nowcast · Actual.
- **Nowcast column** (owner: "fine to add", but it won't be as reliable as a true
  forecast). Labelled **Nowcast**, not "Ours". Filled only where our model targets
  that exact print: CPI y/y and core CPI y/y (our inflation signals are y/y), nonfarm
  payrolls, unemployment rate, initial claims, and the GDP advance estimate. Otherwise
  a dot.
- **Week:** Monday to Friday of the email's date, in ET. It resets each Monday.
- **Friday releases:** the email goes out about 9:45 ET, so 8:30 releases show
  their actual the same morning. Only releases after the email (10:00 releases such
  as UMich or ISM) wait for the next email. On Friday that means they never show an
  actual, which the owner accepted.
- **FOMC row:** on decision weeks, "FOMC decision · 2:00", with the current target
  range as Last, market-implied outcome as Cons. (from the Fed monitor's
  market-pricing input), our Fed monitor's call as Nowcast, and the decision as Actual.

### Calls made by Claude (owner can overrule)

- **Placement:** directly after the "Data and model notices" block, before the Fed
  card.
- **Release list:** a curated, config-driven list, not everything on the wire. US
  only, no Fed speakers, auctions, OPEC or inventories sub-lines. Initial list: CPI
  y/y, core CPI y/y (y/y to match our nowcast and the email header), PPI m/m, Employment Situation (payrolls, unemployment rate), JOLTS, initial
  claims, retail sales, GDP (advance, second, third), Personal Income & Outlays (PCE
  price index), ISM manufacturing, ISM services, durable goods, housing starts,
  industrial production, trade balance, UMich sentiment (prelim and final), FOMC.
  Each item in the list sets its display name, units, official source, Nasdaq match
  rule and optional nowcast signal.
- **Actual styling:** neutral ink with a small ▲/▼ against consensus. No red or green,
  since "higher" is good for some releases and bad for others.
- **Today's row:** lightly tinted, as in the mockup. Past rows get a faint grey.
- **Empty week** (e.g. a holiday week with nothing listed): a single "No major US
  releases this week" line. If the whole section fails to build, the email still
  renders without it (same rule as the GDP components block).

## Data sources

### Dates and times: the official agencies

These are authoritative. Every source keeps receipts (attempt time, URL, checksum,
parsed events, changes, sanitized failure) the same way #43 does.

| Release(s) | Source |
|---|---|
| CPI, PPI, Employment Situation, JOLTS | BLS release schedule pages (`bls.gov/schedule/news_release/<code>.htm`), with the `BLS_CONTACT_EMAIL` User-Agent |
| GDP, Personal Income & Outlays, trade balance | BEA release schedule (`bea.gov/news/schedule`) |
| Retail sales, durable goods, housing starts | Census economic indicator calendar |
| Industrial production | Federal Reserve G.17 release dates |
| FOMC decisions | `federalreserve.gov/monetarypolicy/fomccalendars.htm` (needs a new parser: `fed/data.py` parses only the `fomchistorical{year}` pages; its 2021–2025 dates are hard-coded) |
| Initial claims | DOL weekly release (Thursday 8:30, moved for holidays) |
| ISM, UMich | private publishers; see below |

**Rule from #43, kept:** never extrapolate unverified dates. A rule-based date (claims
every Thursday) is allowed only when it can be confirmed: by DOL's published
schedule, or by the same event appearing on the Nasdaq week-ahead feed. Unconfirmed
dates are not shown.

**Private releases (ISM, UMich):** if the publisher's own schedule can be parsed
reliably, use it. Otherwise use the Nasdaq listing as the date source, recorded as
`source: nasdaq` in the receipt. This is the only place Nasdaq supplies a date.

### Last, consensus, actual: Nasdaq's economic calendar

`https://api.nasdaq.com/api/calendar/economicevents?date=YYYY-MM-DD` returns per-event
time, country, name, actual, consensus and previous. It already lists the following
week with consensus (checked 2026-11-14: retail sales on 2026-11-18, consensus 0.2%,
previous 0.8%). It is unofficial and undocumented, so:

- fetch at most once per day per date in the current week, and cache;
- match events to the curated list by explicit name rules, never fuzzy matching;
- if Nasdaq fails or a row is missing, the section still shows the official date and
  time with blank Last, Cons. and Actual.

The **Nowcast** column comes from today's signals (`signals/*.json`). Once a
release's actual is out, the row keeps the last pre-release nowcast. That needs a
small persisted state for the week, kept in `data/processed` like the GDP
attribution state.

The consensus numbers are also the input for a possible GDP-nowcast experiment
(filling the next unreleased month with consensus). That belongs to the GDP design,
not here. This design only has to store consensus per event and date so it can be
reused.

## Coverage warnings (Claude's call)

- **Retry daily.** That is already the behaviour, at most once per source per day.
- **Warn only when the last verified future date is under 14 days away** (today's
  threshold is 45). With 14 days, the PCE warning would stay quiet until about
  2026-12-09, by which time BEA has normally posted 2027.
- **Keep the other #43 warnings:**
  - refresh failed, retaining last verified;
  - not verified for over 7 days;
  - missing the next reference month;
  - a gap in upcoming months.
- **Group them in the notices block** as one line per source, not one line per
  problem.

## Constraints

- **No behaviour change for the inflation models.** CPI report/recap/target logic and
  the PCE release signal must see the same events they see today.
  `inflation/data/release_calendar.py`'s public functions (`refresh_active`,
  `load_state`, `calendar_warnings`) keep working, even if they become thin wrappers.
- **FOMC dates from the official page replace the hard-coded list in
  `fed/monitor.py`,** with the hard-coded list kept as the verified seed (the same
  pattern as the CPI seed).
- **Nothing here touches `gdp_components.yaml`** or any training config. A
  training-signature change forces a refit.
- **Email markup:** table and inline styles only. No flex, `@media` or `<style>` (the
  existing email rule).
- **Persisted state** lives in `data/processed`, which travels through the CI cache.
  Calendar caches and receipts are also force-added in the daily commit step, like
  the inflation calendar today.
- **Network failures never fail the daily run.** The no-fetch path loads retained
  state without network access.

## Resolved after the builder check (Claude's calls)

1. **Warnings by source type.**
   - Agency sources that publish a full-year schedule (BLS, BEA, Census, Fed G.17,
     FOMC) get the 14-day coverage check.
   - Only CPI and PCE keep the reference-month checks, unchanged, through the existing
     `calendar_warnings`.
   - Week-ahead sources (claims confirmations, Nasdaq-dated ISM and UMich) get no
     coverage warning. They warn only when the current week's fetch fails.
2. **Parser failure never makes a row vanish quietly.**
   - If an agency parser fails, the source keeps its last verified schedule (the #43
     rule) and the grouped notice says so.
   - If a curated release has no verified date this week but Nasdaq lists it, the row
     still shows with a small "date unconfirmed" mark (†), and the notice names the
     source. That Nasdaq listing is a published listing, not an extrapolation.
   - Nasdaq is therefore a cross-check for every release. It supplies a date only for
     ISM and UMich, or as this marked fallback.
3. **Units.**
   - Last, Cons. and Actual are Nasdaq's strings as returned ("0.2%", "1.25M",
     "200K"), parsed to numbers only for the ▲/▼ comparison.
   - "Last" is Nasdaq's "previous", which may be revised. It is labelled Last, not
     "first print".
   - Nowcast values are formatted to match each row's units: thousands for payrolls
     and claims, % for rates. Each curated entry sets the formatter.
4. **Nowcast mapping and snapshot.**
   - `inflation_headline` → CPI y/y; `inflation_core` → core CPI y/y.
   - `labor_payrolls` → payrolls, in thousands.
   - `labor_unemployment` → unemployment rate.
   - `labor_claims` → initial claims. Its `target_period` is the week-ending date of
     the print released the following Thursday.
   - `gdp` → advance estimate only. Second and third estimates show a dot.
   - A row shows a nowcast only when the signal's `target_period` matches that
     release's reference period.
   - **Snapshot:** the last value emitted on a run strictly before the release
     timestamp. If no such run exists this week (missed runs), the cell shows a dot,
     never a post-release value.
5. **FOMC row.**
   - Last is the current target range.
   - Cons. is the market-implied favourite with its probability ("hike 100%"), from
     the Fed monitor's market-pricing input.
   - Nowcast is the observed-data monitor's favourite ("hike 77%").
   - Actual is the decision ("+25bp").
   - The date is the decision day, the second day of a two-day meeting.
   - Unscheduled meetings are shown only if they appear on the official page.
   - **Scope:** this design only switches the email section and the monitor's
     decision-day lookup to the new calendar. The `MEETINGS` list becomes the seed.
     `fed/data.py`'s historical calendar is unchanged. (The seed's extra 2028-01-26
     entry is kept.)
6. **Nasdaq matching.**
   - The builder defines the exact name rules from saved live payloads and commits
     them as fixtures. The initial captures were taken 2026-11-14 for 11-10, 11-12,
     11-13, 11-17 and 11-18.
   - Rules match on exact name plus country "United States". Ambiguous names (ADP
     versus nonfarm payrolls, CPI versus core, m/m versus y/y) are resolved by listing
     the exact Nasdaq event name per entry.
   - A Nasdaq 403 or other failure is handled like any other Nasdaq failure: blank
     columns plus one notice line. A request with a plain bot User-Agent returned
     200 on 2026-11-14.
7. **Persisted paths.**
   - Keep `inflation_release_calendar.json` and `inflation_calendar_receipts/` where
     they are and as they are, so the inflation path and its retained state are
     untouched.
   - New sources get their own cache and receipts directory next to them.
   - The weekly section state is its own file.
   - All of them are added to both force-add blocks in `daily.yml` (around lines 75
     and 321).

## Non-goals

- Release-day freshness checks ("a scheduled release that our data fetch didn't pick
  up"). This is listed in #52, but it's a follow-up once the calendar exists.
- Non-US releases. The global brief covers central banks abroad.
- Using consensus inside any model. That's the GDP design's experiment.
- A full-month or "next week" view. The section is this week only.

## Left to the builder

- Module layout. A shared `src/shared/release_calendar/` with per-agency parsers is
  the natural shape, but not required.
- Config file name and format for the curated release list.
- How to parse each agency page. Each parser needs a fixture test from a saved page,
  plus a malformed-page test.
- Exact copy of the grouped warnings.
