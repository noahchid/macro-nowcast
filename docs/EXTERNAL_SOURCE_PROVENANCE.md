# External-source freshness and provenance — item 20

Implemented locally September 16, 2026. Electricity no longer requires an EIA
key, and daily forward-fill no longer counts as a new monthly observation.
ZORI is retired from automatic loading and monitoring because no active
configured model consumes it. Historical files and the explicit `load_zori`
research loader remain available; Manheim loading is unchanged.

## Electricity

The existing fetcher retrieves APU000072610 through FRED but was nested inside
an `EIA_API_KEY` check. It now runs independently of that check, using the FRED
credential. Source configuration identifies FRED transport and the BLS series;
the legacy module/config key name remains for compatibility. FRED identifies
this as a monthly BLS average electricity price series in dollars per kWh
([official series metadata](https://fred.stlouisfed.org/series/APU000072610)).

Before daily alignment, finite electricity levels and YoY values receive their
own `*_source_date` columns. Dates carry forward with the values and survive
parquet cache merges. These are **reference-month dates**, not publication,
retrieval or historical-vintage timestamps. Existing value forward-fill remains
in place; this change does not make historical month-start values release-causal.

The email's data-freshness lookup, predictor staleness guard, and operational
source-health check use retained reference dates. Metadata columns are excluded
from the list of monitored predictors. A legacy daily cache without source dates
has unknown electricity freshness; it cannot claim freshness from its padded
daily index. The genuine monthly cache can still provide reference dates to the
predictor guard. A successful subsequent FRED fetch establishes daily-cache
metadata; failed refreshes cannot advance an old reference date.

Electricity YoY calculations also now use a complete monthly calendar. Missing
months remain missing rather than compressing the twelve-row shift into a
comparison with the wrong calendar month.

## ZORI

Automatic external loading removes legacy ZORI columns from the working macro
frame and loads the active Manheim source. ZORI's configuration is marked
`retired_ancillary`, its automatic health dependency is removed, and its obsolete
13-month report label is gone. No historical file was deleted or edited. To test
ZORI in future shelter research, explicitly load the historical source and first
establish a refreshed source contract and model-selection evidence.

## Verification and operating limits

Offline tests cover FRED electricity with no EIA key, retained dates after daily
fill/parquet round-trip/cache updates, failed-refresh freshness, legacy metadata
absence, operational monthly deadlines, calendar-gap YoY behavior, ZORI
retirement and explicit-loader isolation. Full repository tests pass: **813**.

A read-only check of the local cache found monthly electricity through May 2026
and no original reference metadata in the daily cache. The new health check
correctly reports those as overdue and unknown respectively. This describes the
local saved cache, not remote production state. No live refresh, model refit,
email or deployment was performed; the fixes take effect after deployment and
the next successful automatic fetch.

One model-input issue is retained as #30: the source notes recommend CPI indexes
for measuring price changes rather than average-price series. Compare the
appropriate electricity CPI index against this existing YoY predictor on a
shared release-vintage panel before changing the model input. The current source
is preserved in this infrastructure change.
