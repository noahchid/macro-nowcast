# Source-health audit (2026-09-12)

Read-only review of code and `/Users/noahc/projects/macro-release/data` caches. No new source-data requests or cache writes were performed for this audit.

## ZORI: stale local source, not a failed FRED refresh

Confirmed:

- `inflation.data.external_loaders.load_zori` scans `data/external/zori_*.csv`, sorts filenames lexically, and reads the last file. It does not download data.
- Production external directory contains only `zori_2025_12.csv`. Its country row has dates January 2015–December 2025 and the final finite point is December 31, 2025.
- Monthly refits call `load_all_external` again, but that merely reloads the same file. There is no ZORI downloader or workflow in the inspected source/workflow tree.
- The refreshed macro dataframe drops previously cached ZORI columns and joins the file's ZORI and recomputed YoY values. A newer macro cache cannot repair the underlying stale file; an older selected file could even replace newer cached external values.
- Current local and production shelter model configurations use AR(1)/AR(3) predictors. They do **not** use ZORI. The series is still loaded and mentioned in the monthly report. The report's literal `(lag: 13M)` text is obsolete metadata, not the current model specification.

Consequence: the source is stale, but this does not presently block a configured shelter predictor or justify presenting it as a failed active-model refresh. Preserve the observation in the complete source inventory with an ancillary/unconsumed classification; prioritize model-critical sources in prominent alerts.

Recovery: rerunning FRED or monthly updates cannot resolve it. A deliberate new ZORI source snapshot, or a supported download-and-validate step, is required. Before investing in new ingestion, decide whether ZORI remains a useful monitored external source or should be retired from active reporting. If retained, validate the country row, date coverage, and finite values; save source URL, retrieval date, observation maximum, and immutable checksum; prevent older snapshots from overwriting newer observations. Updating this source is a bounded follow-up, not an automatic recovery already available in the current pipeline.

## Electricity: data provenance lost during daily forward-fill

Confirmed:

- `inflation.data.eia_electricity.fetch_electricity_price` actually fetches BLS electricity price series `APU000072610` through FRED. The EIA module/config naming is historical.
- In `inflation.data.daily_fetcher.fetch_daily_fred`, electricity is fetched inside `if EIA_API_KEY`, even though its actual fetch needs `FRED_API_KEY`. This unnecessarily couples a FRED series to a separate provider's credential. This audit inspected source only, not credential values.
- The fetcher first receives a month-start electricity-level series and creates its YoY transform. It then joins daily series and forward-fills `electricity_price` and `electricity_price_yoy` onto the complete daily index.
- The merged daily cache stores values but no original observation-period column or release/retrieval metadata.
- Production electricity values have finite daily cache rows through September 10, 2026; latest value is 0.197. The last **value change** occurs July 1, 2026. Neither fact proves the last source release: unchanged genuine monthly observations and carried values are indistinguishable. No dedicated electricity raw cache exists in the processed directory.

Consequence: source health must remain `unknown` for this stored representation. Inferring recency from the last filled daily row would incorrectly report freshness. Inferring the release month from the last value change is also unsound.

Straightforward forward-looking fix: preserve the raw monthly levels plus original observation period before daily expansion, save fetched-at/source metadata, and carry a corresponding source-period column with the filled feature. Move electricity fetching outside the EIA-key gate and rely on its actual FRED dependency. Update health checks and the report to use source-period metadata. Preserve compatibility of the existing predictor column. Existing historical daily values cannot be uniquely unfilled; a future normal fetch can initialize trustworthy raw provenance, without pretending to recover historic release dates.

## Dollar index: daily observations, weekly publication

Confirmed official series reference: [FRED Nominal Broad U.S. Dollar Index (DTWEXBGS)](https://fred.stlouisfed.org/series/DTWEXBGS), sourced to the Federal Reserve H.10 release. The reference page inspected during initial source-health implementation showed latest observation September 4, update September 8, and next release September 14, 2026. Thus the production cache's September 4 observation was current as of this audit; a generic three-business-day daily threshold would have produced a false alarm.

The monitor uses a conservative **estimated** seven-business-day tolerance for this series, allowing the weekly publication cycle and ingestion slack. This operational deadline is not a hard-coded official calendar. Ordinary daily series use three business days. Weekends are handled, but a full provider holiday calendar is not implemented.

## Policy distinction

Confirmed facts above concern cache contents, source-code behavior, configured predictor usage, and the specific official dollar-index observation/release reference. Monthly and quarterly expected dates in the monitor are conservative cadence estimates, with configurable lags; they are **not** official release-calendar forecasts. Claims checks reuse the existing weekly publication-lag/grace policy. Caller-supplied official deadlines are labeled separately. No official next-GDP release date is extrapolated from historical quarterly outcomes.
