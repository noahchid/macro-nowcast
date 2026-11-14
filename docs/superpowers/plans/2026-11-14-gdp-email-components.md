# GDP Email Components Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a "Where Q4 growth comes from" section to the GDP email card. It shows diverging contribution bars per bridge component, with today's per-release changes folded into the rows and a reconciling footer. The forecast does not change.

**Architecture:**
- **Display config:** a display-only config (`gdp_display.yaml`) names rows, indicators and releases.
- **Bridge model:** exposes the feature vector and coefficients it predicted with.
- **Engine:** carries those per component on `NowcastResult.bridge_state`.
- **Attribution:** a pure module turns today's and yesterday's attribution state into per-row, per-release amounts and a JSON-able "components view". The runner persists the state day to day, like the nowcast history.
- **Email:** the renderer only formats the view.

**Tech Stack:**
- Python 3.12, pandas, numpy, statsmodels (bridge OLS), PyYAML
- pytest
- table/inline-style HTML email (`src/runner/email_render.py`)

**Spec:** `docs/superpowers/specs/2026-11-13-gdp-email-components-design.md`. Read it first; this plan does not repeat its rationale.

## Global Constraints

- **No forecast changes.**
  - Headline, components, intervals, probabilities and `signals/gdp.json` must be byte-identical to before for the same inputs.
  - `src/gdp/config/gdp_components.yaml` must **not** be edited: it is hashed into the training signature (`src/gdp/training.py:67`).
- **Units:** row amounts are **bridge-model** terms: growth × share weight, or the raw value for `is_contribution` components. Labels must say "bridge model".
- **Exact copy:**
  - section label: `Where {Qn} growth comes from · bridge model, pp · today's change`
  - footer 1: `Bridge today: … → {±x.xx} · Headline {±x.xx}`
  - footer 2: `Also new, not in the bridge rows: …`
  - footer 3: `Bridge total {±x.xx} · headline {x.x}% blends bridge {n}% · factor {n}% · Kalman {n}%`
  - row lines: `● {Release}, {Mon} {±x.xx}` · `revisions ±x.xx` · `markets & claims ±x.xx` · `model update ±x.xx`
  - degraded states: `No comparison with yesterday available` · `New quarter: Q1 2027`
- **Colours:**
  - positive bar `#059669` (`GOOD`)
  - negative bar `#dc2626` (`ERR_BD`)
  - tint for rows with a release `#f7f8ff`
- **Hidden amounts:** hide any amount with `abs(x) < 0.005`. A row is tinted only if at least one release line is shown. "markets & claims" never tints.
- **Email-safe HTML:** tables and inline styles only. No `display:flex`, `@media` or `<style>` (asserted by `tests/shared/test_email_render.py`).
- **Never fails the run:** missing or corrupt attribution state degrades the section; it never raises out of the GDP card or the daily run.
- **Repo conventions:**
  - `PYTHONPATH=src`
  - tests run with `python -m pytest`
  - commit on branch `design/gdp-email-components`
  - end commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Review Focus

1. **First run after deploy and after a cache eviction.** There's no state file, so bars render and footer 1 reads `No comparison with yesterday available`. Covered in Task 6 (`test_runner_first_run_without_state`).
2. **Same-day rerun** (manual `workflow_dispatch` after the 14:45 run). Yesterday must be the last state dated *before* today, not this morning's. Otherwise every change reads 0. Covered in Task 6 (`test_same_day_rerun_compares_to_previous_day`).
3. **Pickled models from before this change.** Old `BridgeModel` pickles have no `last_features` until `forecast_one` runs, and must still forecast identically. Covered in Task 2 (`test_old_pickle_still_forecasts_and_exposes_state`).
4. **Model switch mid-quarter.** When the first monthly PCE print of the quarter lands, consumer goods leaves the fallback model and the HF nudge starts applying. The row must show `model update`, not releases. Covered in Task 4 (`test_fallback_to_main_switch_is_model_update`).
5. **A component NaN today.** The row shows `n/a` and the aggregator rescales the other growth weights. The aggregation term must appear so the footer still adds up. Covered in Task 5 (`test_nan_component_row_and_aggregation_term`).

---

## File Structure

| File | Responsibility |
|---|---|
| Create `src/gdp/config/gdp_display.yaml` | Row labels, the indicator per row, and predictor → (monthly column, release) mapping. Labels for "also new" inputs. |
| Create `src/gdp/nowcast/display_config.py` | Load and validate the display config against the component configs. |
| Modify `src/gdp/models/bridge_model.py` | Record `last_features`, `last_model_kind`; add `coefficients()`. |
| Modify `src/gdp/nowcast/daily_engine.py` | `NowcastResult.bridge_state` populated after the HF nudge. |
| Create `src/gdp/nowcast/attribution.py` | Build state, diff two states, build the components view (pure, JSON-able). |
| Modify `src/gdp/daily_update.py`, `src/gdp/interface.py` | Thread `yesterday_attribution` in, return `attribution_state` and `components_view`. |
| Modify `src/runner/daily.py` | Load/save `data/processed/gdp_attribution_state.json`. |
| Create `src/runner/email_gdp_components.py` | Render the view to email HTML. |
| Modify `src/runner/email_render.py:416-468` | Insert the block, add the today chip, remove the GDP movers table. |
| Tests | `tests/gdp/test_display_config.py`, `tests/gdp/test_bridge_state.py`, `tests/gdp/test_attribution.py`, `tests/gdp/test_components_view.py`, `tests/runner/test_gdp_attribution_persistence.py`, `tests/shared/test_email_gdp_components.py` |

---

### Task 1: Display config

**Files:**
- Create: `src/gdp/config/gdp_display.yaml`
- Create: `src/gdp/nowcast/display_config.py`
- Test: `tests/gdp/test_display_config.py`

**Interfaces:**
- Produces:
  - `load_display_config(path: Path | None = None) -> DisplayConfig`
  - `validate_display_config(display: DisplayConfig, component_configs: dict[str, ComponentConfig]) -> list[str]`, which returns the problems found (empty means OK)
  - Dataclasses, frozen:
    - `RowDisplay(label: str, indicators: dict[str, Indicator])`. Keys are the model kinds `"main"`, `"release_fallback"`, `"ar_fallback"`. A row may define only `"main"`; lookups fall back to `"main"`.
    - `Indicator(label: str, column: str, fmt: str)`
    - `PredictorSource(column: str, release: str)`
    - `DisplayConfig(rows: dict[str, RowDisplay], predictors: dict[str, PredictorSource], other_inputs: dict[str, str])`
- `fmt` values:
  - `pct_mom`: reads `{column}_mom`, renders `+0.4% m/m`
  - `diff_k`: level diff, renders `+119K`
  - `level_m`: thousands to millions, renders `1.31M`
  - `usd_b`: millions to billions, renders `−$59.6B`

**YAML content (exact; canonical column names, after `canonicalize_columns`):**

```yaml
rows:
  pce_goods:      {label: "Consumer goods", indicators: {main: {label: "Real PCE", column: real_pce_monthly, fmt: pct_mom}, release_fallback: {label: "Retail sales", column: retail_sales, fmt: pct_mom}}}
  pce_services:   {label: "Consumer services", indicators: {main: {label: "Payrolls", column: nonfarm_payrolls, fmt: diff_k}}}
  nonres_fixed_investment: {label: "Business investment", indicators: {main: {label: "Core capex orders", column: core_capital_goods_orders, fmt: pct_mom}}}
  residential_investment:  {label: "Housing", indicators: {main: {label: "Housing starts", column: housing_starts, fmt: level_m}}}
  inventories:    {label: "Inventories", indicators: {main: {label: "Mfg sales", column: mfg_sales, fmt: pct_mom}}}
  government:     {label: "Government", indicators: {main: {label: "Gov't payrolls", column: gov_employment, fmt: diff_k}}}
  net_exports:    {label: "Net exports", indicators: {main: {label: "Trade balance", column: trade_balance, fmt: usd_b}}}
predictors:
  real_pce_qoq_saar:         {column: real_pce_monthly, release: "Personal income & outlays"}
  personal_income:           {column: personal_income, release: "Personal income & outlays"}
  retail_sales:              {column: retail_sales, release: "Retail sales"}
  auto_sales:                {column: auto_sales, release: "Auto sales"}
  consumer_confidence:       {column: consumer_confidence, release: "Consumer sentiment"}
  nonfarm_payrolls:          {column: nonfarm_payrolls, release: "Jobs report"}
  unemployment_rate:         {column: unemployment_rate, release: "Jobs report"}
  avg_hourly_earnings:       {column: avg_hourly_earnings, release: "Jobs report"}
  gov_employment:            {column: gov_employment, release: "Jobs report"}
  durable_goods_orders:      {column: durable_goods_orders, release: "Durable goods"}
  core_capital_goods_orders: {column: core_capital_goods_orders, release: "Durable goods"}
  housing_starts:            {column: housing_starts, release: "Housing starts"}
  building_permits:          {column: building_permits, release: "Housing starts"}
  mfg_sales:                 {column: mfg_sales, release: "Factory shipments"}
  federal_expenditures:      {column: federal_expenditures, release: "Federal spending"}
  trade_balance_change:      {column: trade_balance, release: "Trade report"}
  trade_balance:             {column: trade_balance, release: "Trade report"}
  usd_broad:                 {column: usd_broad, release: "Dollar index"}
other_inputs:
  oil: "Oil"
  breakeven_5y: "5-yr breakeven"
```

Before committing, check the daily column names `oil` and `breakeven_5y` against `src/gdp/config/daily_sources.yaml:30-45` and use the names found there. `other_inputs` is labels only; an unlisted column renders as `column.replace("_", " ")`.

- [ ] **Step 1: Write the failing tests** in `tests/gdp/test_display_config.py`:
  - `test_shipped_display_covers_every_bridge_predictor`:
    - load the component configs the way `gdp.daily_update` builds them from `gdp_components.yaml` (`ComponentConfig.from_yaml` per key);
    - `assert validate_display_config(load_display_config(), configs) == []`.
  - `test_validation_reports_missing_predictor_and_row`:
    - drop `predictors["usd_broad"]` and `rows["government"]` from a loaded config (via `dataclasses.replace` on copies);
    - assert both names appear in the returned problem strings.
  - `test_indicator_falls_back_to_main`: `load_display_config().rows["pce_services"].indicator("release_fallback").label == "Payrolls"`. Add `RowDisplay.indicator(kind: str) -> Indicator`.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/gdp/test_display_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the YAML and `display_config.py`.
  - Validation covers every non-`_ar` predictor name in each config's `predictors` and `release_fallback_predictors`, plus every component key needing a row.
  - Also reject an unknown `fmt`.
- [ ] **Step 4: Run** the same command. Expected: 3 passed.
- [ ] **Step 5: Commit**: `git add src/gdp/config/gdp_display.yaml src/gdp/nowcast/display_config.py tests/gdp/test_display_config.py && git commit -m "Add display-only GDP component config"`.

---

### Task 2: Bridge model exposes what it predicted with

**Files:**
- Modify: `src/gdp/models/bridge_model.py:229-296` (`predict_value`, `forecast_one`)
- Test: `tests/gdp/test_bridge_state.py`

**Interfaces:**
- Produces, on `BridgeModel`:
  - `last_features: dict[str, float]`: feature column → value used, e.g. `"nonfarm_payrolls_lag0"`, `"pce_services_ar1"`.
  - `last_feature_predictors: dict[str, str]`: feature column → predictor name (`"nonfarm_payrolls"`, `"_ar1"`).
  - `last_model_kind: str`, one of `"main" | "release_fallback" | "ar_fallback"`.
  - `coefficients() -> dict[str, float]`: `{"const": β0, <feature col>: βj}` of the model that produced the last forecast. Returns `{}` if there's no model.
- On the release-fallback path, copy `last_features`, `last_feature_predictors` and `coefficients()` from the backup model.
- `ar_fallback` means `self._using_fallback` is True.
- Define all three attributes at the top of `forecast_one`, never in `__init__` only, so pre-change pickles work.

- [ ] **Step 1: Write the failing tests**:
  - `test_state_reproduces_forecast`:
    - fit a `BridgeModel` the way `tests/gdp/test_release_fallback.py::fitted` does;
    - call `fc = m.forecast_one(q, date)`;
    - assert `abs(fc - (coef["const"] + sum(coef[c]*v for c, v in m.last_features.items()))) < 1e-12` and `m.last_model_kind == "main"`.
  - `test_release_fallback_state_comes_from_backup`: in the missing-release setup from `test_release_fallback.py`, assert `last_model_kind == "release_fallback"` and that the same reproduction identity holds.
  - `test_old_pickle_still_forecasts_and_exposes_state`:
    - pickle a fitted model;
    - delete `last_features` / `last_model_kind` from its `__dict__` if present;
    - unpickle;
    - assert the forecast is equal to the pre-pickle forecast and `last_model_kind` is set afterwards.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/gdp/test_bridge_state.py -v`. Expected: FAIL (AttributeError).
- [ ] **Step 3: Implement.**
  - Coefficients come from `self.model.params` (a statsmodels Series including `const`).
  - Do not change `predict_value`'s arithmetic.
- [ ] **Step 4: Run** the new tests plus `tests/gdp/test_bridge_model.py tests/gdp/test_release_fallback.py tests/gdp/test_government_release_fallback.py`. Expected: all pass.
- [ ] **Step 5: Commit**: `"Expose bridge features and coefficients behind each forecast"`.

---

### Task 3: Engine carries bridge state

**Files:**
- Modify: `src/gdp/nowcast/daily_engine.py:27-47` (`NowcastResult`) and the bridge loop / HF block at `:104-150`
- Test: `tests/gdp/test_bridge_state.py` (append)

**Interfaces:**
- Consumes: Task 2 attributes.
- Produces `NowcastResult.bridge_state: dict[str, dict]`, defaulting to an empty dict. Per component key:
  `{"model_kind": str, "coefficients": dict[str,float], "features": dict[str,float], "feature_predictors": dict[str,str], "hf_adjustment": float, "forecast": float}`.
  - `hf_adjustment` is `result.hf_adjustments.get(key, 0.0)`, or 0.0 when on a release fallback.
  - `forecast` equals `component_forecasts[key]`.

- [ ] **Step 1: Write the failing test** `test_engine_bridge_state_matches_component_forecasts`:
  - reuse the engine construction in `tests/gdp/test_release_fallback.py::test_hf_adjustment_skips_only_components_using_release_backup`;
  - assert, for every key, that `state["forecast"] == result.component_forecasts[key]`;
  - and that `abs(state["forecast"] - (reconstructed regression + state["hf_adjustment"])) < 1e-9` for finite forecasts.
- [ ] **Step 2: Run** it. Expected: FAIL.
- [ ] **Step 3: Implement.** Capture per-model state in the bridge loop and add `hf_adjustment` after the HF block. No arithmetic changes.
- [ ] **Step 4: Run** `PYTHONPATH=src python -m pytest tests/gdp -q`. Expected: all pass. Compare the pass count with a run on `main`; it should be the same, plus the new tests.
- [ ] **Step 5: Commit**: `"Carry per-component bridge state on NowcastResult"`.

---

### Task 4: Attribution core

**Files:**
- Create: `src/gdp/nowcast/attribution.py`
- Test: `tests/gdp/test_attribution.py`

**Interfaces:**
- Consumes:
  - `NowcastResult.bridge_state` (Task 3)
  - `DisplayConfig` (Task 1)
  - `ComponentConfig.is_contribution` / `.weight`
- Produces:
  - `build_attribution_state(result: NowcastResult, component_configs: dict, display: DisplayConfig, monthly: pd.DataFrame, daily_hf: pd.DataFrame | None, date: str) -> dict`. JSON-able:
    `{"schema": 1, "date": str, "target_quarter": str, "components": result.bridge_state (floats, NaN→None), "series_last_obs": {column: "YYYY-MM-DD"}}`.
    - `series_last_obs` covers every base column of `monthly` (no `_mom/_yoy/_qoq/_saar` suffix) and every `daily_hf` column.
  - `attribute_day(today: dict, yesterday: dict | None, component_configs: dict, display: DisplayConfig) -> DayAttribution`
  - Dataclasses:
    - `RowChange(total: float | None, releases: dict[str, float], release_months: dict[str, str], revisions: float, markets: float, model_update: float)`. `release_months` maps release → `"Oct"`.
    - `DayAttribution(status: str, rows: dict[str, RowChange], new_series: list[str], new_quarter: str | None)`.
      - `status` is `"ok" | "no_yesterday" | "new_quarter"`.
      - `new_series` lists the columns whose last obs advanced.
- **Algorithm** for component k with news weight wₖ (1.0 if `is_contribution` else `weight`):
  - **Missing comparison:** if `today["forecast"]` or `yesterday["forecast"]` is None → `total=None`, no lines.
  - **Model or coefficients changed:** if `model_kind` differs, or the coefficient key sets differ, or any coefficient differs by > 1e-12 → `model_update = wₖ·Δforecast`, no other lines.
  - **Otherwise, per feature col j:**
    - `amt = wₖ·βⱼ·(xⱼ,today − xⱼ,yest)`.
    - If the predictor is `_ar*` → revisions.
    - Else look up `display.predictors[pred].column`. If `series_last_obs[column]` advanced → `releases[release] += amt`, and the month is the new last-obs month (`%b`). Else → revisions.
    - Then `markets = wₖ·Δhf_adjustment`.
    - Any residual `wₖ·Δforecast − Σ` goes to revisions, so the row always sums.
  - `total = wₖ·Δforecast`.
  - If several columns of one release advanced, use the latest month.
- **Status:**
  - `yesterday` None or `schema` mismatch → `"no_yesterday"`, empty rows.
  - `target_quarter` differs → `"new_quarter"`, with `new_quarter` like `"Q1 2027"` and empty rows.

- [ ] **Step 1: Write the failing tests.** Build tiny hand-made state dicts; no models.
  - `test_row_lines_sum_to_row_total`: random small states with fixed seed; for each row, `releases + revisions + markets + model_update == total` within 1e-12.
  - `test_jobs_report_credits_two_rows`:
    - services features `nonfarm_payrolls_lag0` 0.1→0.2 with β 0.4, w 0.45;
    - government `gov_employment_lag0` 0.0→0.1 with β 0.6, w 0.17;
    - both columns advance 2026-09-01→2026-10-01;
    - assert `rows["pce_services"].releases == {"Jobs report": pytest.approx(0.018)}`, `rows["government"].releases == {"Jobs report": pytest.approx(0.0102)}`, and both `release_months` are `{"Jobs report": "Oct"}`.
  - `test_value_change_without_new_obs_is_revision`: the same Δx with an unchanged last-obs date → `releases == {}`, `revisions == approx(0.018)`.
  - `test_fallback_to_main_switch_is_model_update`: `model_kind` "release_fallback"→"main" → only `model_update` is nonzero and equals `w·Δforecast`.
  - `test_refit_coefficients_change_is_model_update`.
  - `test_hf_change_is_markets_only`: features unchanged, `hf_adjustment` −0.10→−0.157 with w 0.45 → `markets == approx(-0.02565)`.
  - `test_contribution_unit_component_uses_weight_one`: net_exports Δforecast −0.31 → `total == approx(-0.31)`.
  - `test_no_yesterday_and_new_quarter_statuses`.
  - `test_state_is_json_roundtrippable`: `json.loads(json.dumps(state)) == state`, with NaN stored as None.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/gdp/test_attribution.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `attribution.py` (state + diff only; the view is Task 5).
- [ ] **Step 4: Run** it. Expected: all pass.
- [ ] **Step 5: Commit**: `"Attribute daily bridge component changes to releases"`.

---

### Task 5: Components view

**Files:**
- Modify: `src/gdp/nowcast/attribution.py` (add the view builder)
- Test: `tests/gdp/test_components_view.py`

**Interfaces:**
- Consumes:
  - `DayAttribution` (Task 4)
  - `NowcastResult` fields: `component_forecasts`, `bridge_headline`, `ensemble_headline`, `ensemble_audit["effective_weights"]`, `target_quarter`
  - the headline change: today's `ensemble_headline` − yesterday's history `headline`, as `daily_update` already computes as `headline_change` (None if no yesterday)
- Produces `build_components_view(result, component_configs, display, monthly, attribution, headline_change: float | None, daily_hf_mapped: set[str]) -> dict`. JSON-able:

```
{"quarter": "Q4", "status": "ok"|"no_yesterday"|"new_quarter", "new_quarter": str|None,
 "rows": [{"key", "label", "contribution": float|None, "indicator_text": str|None,
           "change": float|None, "tinted": bool,
           "releases": [{"name", "month", "amount"}], "revisions": float|None,
           "markets": float|None, "model_update": float|None}],   # sorted desc by contribution, None last
 "bridge_total": float, "components_sum": float, "aggregation": float,
 "today": {"releases": [{"name", "amount", "rows": int}], "revisions", "markets", "model_update",
           "aggregation", "bridge_change", "headline_change"} | None,
 "also_new": [label], "blend": {"bridge": int%, "factor": int%, "kalman": int%}, "headline": float,
 "na_rows": [label]}
```

- **Row values:**
  - `contribution` = `weight·growth`, or raw if `is_contribution`.
  - `aggregation = bridge_headline − components_sum`; it's nonzero only when the aggregator rescales around a NaN row.
- **Hiding:** amounts with `abs < 0.005` become None, or are dropped from lists. `tinted` = at least one release line is kept.
- **Footer totals:** `today.releases` sums each release across rows, with `rows` = the number of rows it touched, ordered by |amount| descending.
- **Today's aggregation:** `today.aggregation` = Δbridge_headline − Σ row totals.
- **Bridge change:** `bridge_change` = Σ row totals + `today.aggregation`.
- **Indicator text:**
  - format: `"{label} {reading} ({Mon})"` from the row's indicator for the component's `model_kind`;
  - reading from the latest non-NaN value per `fmt`, using `−` (U+2212) for negatives;
  - None if the column is missing.
- **`also_new`:** `attribution.new_series` minus every display predictor column, minus `daily_hf_mapped` (the `daily_series` values in `daily_sources.yaml:predictor_component_map`), labelled via `display.other_inputs`.
- **`blend`:** `round(100·w)` of the effective weights. Omit members that are missing.

- [ ] **Step 1: Write the failing tests**:
  - `test_rows_sorted_and_contributions`: with the 2026-11-12 component values
    (`pce_goods 5.3467, pce_services 2.4542, nonres 9.0719, resid −3.3856, inventories −0.2163, government 2.2633, net_exports −2.6460`; weights from `gdp_components.yaml`), the row order is business investment, consumer goods, consumer services, government, housing, inventories, net exports, and `components_sum == approx(0.99, abs=0.01)`.
  - `test_view_sums_add_up`: on a synthetic day, Σ row `contribution` + `aggregation` == `bridge_total`; Σ row `change` (unrounded) + `today.aggregation` == `today.bridge_change`.
  - `test_nan_component_row_and_aggregation_term`: government NaN → its row has `contribution None`, the label is in `na_rows`, and `aggregation == approx(bridge_headline − components_sum)` with `aggregation != 0`.
  - `test_indicator_text_formats`: payrolls levels 158865→158984 gives `"Payrolls +119K (Jun)"`; trade −59600 gives `"Trade balance −$59.6B (Sep)"`; starts 1310 gives `"Housing starts 1.31M (Sep)"`; retail_sales_mom 0.4 gives `"Retail sales +0.4% m/m (Oct)"`.
  - `test_small_amounts_hidden_and_markets_never_tints`: a row with only markets −0.05 → `tinted False`, `markets == -0.05`; a release amount 0.004 is dropped.
  - `test_also_new_excludes_bridge_and_hf_columns`.
  - `test_degraded_statuses_pass_through`: `today is None` for `no_yesterday`; `new_quarter == "Q1 2027"`.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/gdp/test_components_view.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `build_components_view`.
- [ ] **Step 4: Run** it. Expected: all pass.
- [ ] **Step 5: Commit**: `"Build the GDP components view for the email"`.

---

### Task 6: Wire into the daily run and persist state

**Files:**
- Modify: `src/gdp/daily_update.py` (`main` signature and steps 6–7 return dict, around `:55` and `:245-365`)
- Modify: `src/gdp/interface.py:45-56`
- Modify: `src/runner/daily.py:69-91`
- Modify: `src/gdp/nowcast/attribution.py` (persistence helpers)
- Test: `tests/runner/test_gdp_attribution_persistence.py`

**Interfaces:**
- Produces:
  - `save_attribution_state(state: dict, path: Path, keep: int = 10) -> None`. The file holds `{date: state}`, keeps the last `keep` dates, and replaces the same date (idempotent rerun). Write it atomically: temp file + `replace`.
  - `load_previous_attribution_state(path: Path, before_date: str) -> dict | None`. Returns the latest entry dated strictly before `before_date`. Returns None on a missing, empty or unparseable file; never raises.
  - `daily_update.main(..., yesterday_attribution=_LOAD)`. On the CLI path it loads from `DATA_PROC / "gdp_attribution_state.json"`; on the runner path the caller passes it. The return dict gains `"attribution_state"` and `"components_view"`, and `res["headline"]` gains `"change": headline_change` (None when no yesterday).
  - `interface.daily_nowcast(..., yesterday_attribution: dict | None = None)` passes it through.
- **Runner:** load with `load_previous_attribution_state(DATA_PROC / "gdp_attribution_state.json", today)`, pass it in, then save `results["gdp"]["attribution_state"]` after `save_nowcast`.
- **Containment:**
  - The whole attribution/view build in `daily_update` sits in `try/except Exception`. On failure, set `components_view=None`, append a warning `"GDP components view unavailable: …"`, and keep the state as None.
  - The runner's save is in its own `try/except`, so a state write failure doesn't fail GDP.
- **No signal change:** `MacroSignal` construction is untouched.

- [ ] **Step 1: Write the failing tests**:
  - `test_save_is_idempotent_per_date_and_bounded`: 12 dates plus a rerun of the last one → 10 entries, and the last one is replaced.
  - `test_same_day_rerun_compares_to_previous_day`: entries for 11-12 and 11-13 → `load_previous_attribution_state(p, "2026-11-13")["date"] == "2026-11-12"`.
  - `test_corrupt_or_missing_state_returns_none`.
  - `test_runner_first_run_without_state`:
    - monkeypatch `gdp.interface.daily_nowcast` in `runner.daily` with a stub that records `yesterday_attribution` and returns a minimal result dict with `attribution_state`;
    - run the GDP block with `DATA_PROC` pointed at `tmp_path`;
    - assert the stub received None and that the state file now exists.
    - The stub approach matches `tests/runner/test_monitor_isolation.py`; reuse its pattern for isolating the runner.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/runner/test_gdp_attribution_persistence.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the helpers, the `daily_update` plumbing and the runner wiring.
- [ ] **Step 4: Run** the new tests, then `PYTHONPATH=src python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Check the forecast didn't move.**
  - Run `PYTHONPATH=src python -c "from gdp.interface import daily_nowcast; r=daily_nowcast(fetch=False, persist_history=False); print(r['signals'][0].point_estimate, r['components_view'] and r['components_view']['status'])"` on this branch and on `main`, both against the same local `data/processed`.
  - This writes tracked files (`signals/gdp.json`, a new record under `forecast_archive/records/gdp/`, files in `reports/`). Afterwards, restore with `git checkout -- signals forecast_archive reports` and delete the new untracked archive/report files. `git status` must show only your intended changes.
  - Expected: identical point estimates.
  - If local data is too stale to run (local `gdp_monthly.csv` currently ends 2026-06), note that and rely on the Task 3 identity test.
- [ ] **Step 6: Commit**: `"Persist GDP attribution state and expose the components view"`.

---

### Task 7: Email rendering

**Files:**
- Create: `src/runner/email_gdp_components.py`
- Modify: `src/runner/email_render.py:416-468` (`_gdp_card`)
- Test: `tests/shared/test_email_gdp_components.py`; extend `tests/shared/test_email_render.py`

**Interfaces:**
- Consumes: the `components_view` dict (Task 5 shape) and `res["headline"]["change"]` (Task 6).
- Produces `render_components_block(view: dict | None) -> str`. It returns `""` for None. It's imported lazily inside `_gdp_card` to avoid a circular import; the new module may import constants and helpers from `runner.email_render` at module top.
- **Layout per row:**
  - a 4-cell table row: name cell (~42%, with indicator text and release/markets lines under it), negative-bar cell (~26%, bar right-aligned), positive-bar cell (~26%), and the number cell (right-aligned, change under it);
  - bar width % = `round(100·|c| / max|c|)`, minimum 2% for nonzero values;
  - all styles inline.
- **`_gdp_card` changes:**
  - append `<span>{▲|▼}{abs:.2f} today</span>` (`FAINT`, 11px) to the Real GDP tile sub when `change` is finite;
  - insert `render_components_block(res.get("components_view"))` between `models_row` and `bars`;
  - delete the `movers` block (`:459-465`) and its use in the `_card` call.

- [ ] **Step 1: Write the failing tests** (build views by hand; reuse a fixture dict in the test module):
  - `test_block_is_client_safe`: no `display:flex`, `@media` or `<style`.
  - `test_block_copy_and_order`:
    - the section label exact string with `Q4`;
    - `"● Jobs report, Oct +0.04"` and `"● Jobs report, Oct +0.01"` both present;
    - `"markets &amp; claims −0.05"` present;
    - footer 1 contains `"Bridge today:"`, `"jobs report +0.05 (2 rows)"` and `"· Headline −0.17"`;
    - footer 3 is `"Bridge total +0.99 · headline 2.4% blends bridge 24% · factor 28% · Kalman 48%"`;
    - row names appear in contribution order.
  - `test_tint_only_on_release_rows`: the row with only markets has no `#f7f8ff`; release rows do.
  - `test_degraded_footers`: `"No comparison with yesterday available"`; `"New quarter: Q1 2027"`; `n/a` row text.
  - `test_none_view_renders_nothing`.
  - In `tests/shared/test_email_render.py`, add `test_gdp_card_drops_movers_and_shows_today_chip`. Give the fixture's gdp `headline` `"change": -0.17` and a `components_view`; assert `"What changed today"` does not appear in the GDP card section and `"▼0.17 today"` does. The inflation card's own "What changed today" must remain, so slice the HTML at the GDP card boundary.
- [ ] **Step 2: Run** `PYTHONPATH=src python -m pytest tests/shared -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `PYTHONPATH=src python -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Visual check.**
  - Write a scratch script (outside the repo, in the session scratchpad) that renders `render_dashboard` with the test fixture plus a full view, and open the HTML.
  - Compare it against the approved mockup, `.superpowers/brainstorm/18487-1794588923/content/gdp-card-b2.html`: bars, tint, line order, footers.
- [ ] **Step 6: Commit**: `"Render GDP component contributions and today's news in the email"`.

---

### Task 8: Docs and end-to-end check

**Files:**
- Modify: `docs/NOWCASTER_TODO.md`. Add one item: "GDP email: full headline attribution (factor/Kalman news by series → component); numbers phase". Use the next free number after the current highest.
- Modify: `CLAUDE.md`, only if it lists `data/processed` state files or email sections. If it does, add `gdp_attribution_state.json` / the components section in the same style.

- [ ] **Step 1:** Make the doc edits.
- [ ] **Step 2:** Run `PYTHONPATH=src python -m pytest -q`. Expected: all pass, with no new warnings beyond main's.
- [ ] **Step 3:** Commit `"Document GDP email components"`, then push the branch and open a PR against `main`.
  - Body: the summary, a list of the spec's "calls I made", and a test plan noting that the first CI run will show `No comparison with yesterday available`.
  - End with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
