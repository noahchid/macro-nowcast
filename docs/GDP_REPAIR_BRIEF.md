# GDP Repair Brief — component-identity failure in CI

**Status: RESOLVED 2026-08-06.** Root cause was the FRED-fallback net_exports /
inventories series family: `A019RE1Q156NBEA` / `A014RE1Q156NBEA` are *Shares of
GDP* (levels, ~-3pp for net exports), not contributions to % change. Swapped to
the contribution family `A019RY2Q224SBEA` / `A014RY2Q224SBEA` (verified against
the live FRED API). FRED-fallback identity is now **0.21pp ex-COVID** (was
2.83pp); `tests/gdp` green (111), gdp calibration gate PASS. GDP has been
**de-quarantined** (`OPTIONAL_SYSTEMS = frozenset()` in `src/runner/refit.py`).
The same fix was applied in the standalone `~/projects/gdp` repo.

The original diagnosis follows for reference.

---

_Original status:_ GDP is *quarantined* (non-fatal) in the unified runner. Labor +
inflation run strict; GDP failures only emit a `::warning::` and never turn the
daily/monthly workflows red. Fix GDP, verify, then de-quarantine (last section).

Owner note: written from the 2026-08-03 quiet-deploy session. BEA key is set as
a repo secret and is **valid** (verified against the BEA API); the failure is a
FRED-fallback decomposition bug, not a bad key.

---

## 1. Symptom

The monthly `Monthly Refit` and the daily cold-cache seed both logged:

```
[gdp] refit (cadence: quarterly)
 [2/6] Fetching quarterly GDP data...
   Falling back to FRED for quarterly GDP data...
   OK: gdp_growth (GDPC1)  ...
 [gdp] REFIT ERROR:
 ValueError: GDP component identity check failed: ex-COVID MAE 2.83pp
   exceeds 1.00pp — component line mapping is likely wrong.
```

## 2. Root cause (two layers)

1. **BEA is unreachable from GitHub Actions runners.** Locally the BEA NIPA
   path succeeds and the identity check passes; in CI the BEA request throws,
   so `_fetch_quarterly_gdp` silently falls back to FRED. (BEA is known to be
   IP/UA sensitive.) The key itself is valid.
2. **The FRED fallback decomposition violates the GDP accounting identity.**
   The FRED-sourced components do not reconstruct headline `gdp_growth` within
   the 1.0pp tolerance, so `validate_component_identity` raises.

Because BEA works locally, the bug is invisible unless you force the fallback.

## 3. Reproduce locally (fast loop — no CI needed)

```bash
cd ~/projects/macro-nowcast
# Force the FRED fallback by hiding the BEA key, exactly like CI:
PYTHONPATH=src BEA_API_KEY="" python3 -c "
import warnings; warnings.filterwarnings('ignore')
import gdp.quarterly_update as q
cfg = q.load_config()
q._fetch_quarterly_gdp(cfg)"      # -> raises the ValueError above
```

Per-component diagnostic (prints where the identity breaks):

```bash
PYTHONPATH=src BEA_API_KEY="" python3 - <<'PY'
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, gdp.quarterly_update as q, gdp.data.bea_fetcher as bf
cfg = q.load_config()
# Bypass the raising check so we can inspect the components that fail it:
bf.validate_component_identity = lambda df, c, max_mae=99: 0.0
df = q._fetch_quarterly_gdp(cfg)
comps = cfg["components"]; excl=[pd.Timestamp(x) for x in cfg["meta"].get("exclude_quarters",[])]
recon = pd.Series(0.0, index=df.index)
for k,c in comps.items():
    col=f"{k}_growth"; contrib = df[col] if c.get("units")=="contribution" else c.get("weight",0)*df[col]
    recon += contrib
    print(f"{k:<28}{c.get('units','growth'):<13}mean_contrib={contrib.dropna().mean():+.3f}")
err=(recon-df['gdp_growth']).abs().dropna(); err=err[~err.index.isin(excl)]
print("ex-COVID MAE =", round(err.mean(),2), "pp")
PY
```

**Latest diagnostic output (2026-08-03) — start here:**

| component | units | mean contrib (pp) |
|---|---|---|
| pce_goods | growth | +0.69 |
| pce_services | growth | +0.94 |
| nonres_fixed_investment | growth | +0.56 |
| residential_investment | growth | +0.01 |
| inventories | contribution | +0.23 |
| government | growth | +0.18 |
| **net_exports** | **contribution** | **−3.48**  ← implausible (should be ≈0, ±~1pp) |

Reconstruction sits ~2–4.5pp *below* headline every recent quarter, and
`net_exports` is the dominant offender. **Prime suspect:** the FRED series /
units / resampling for net exports (and possibly inventories).

## 4. Files to touch

- `src/gdp/quarterly_update.py`
  - `_fetch_quarterly_gdp()` (~L70–145): BEA-first try/except → FRED fallback.
  - FRED `LEVEL_SERIES` (QoQ SAAR via `compute_qoq_saar`) and
    `CONTRIBUTION_SERIES` (`net_exports` = `A019RE1Q156NBEA`,
    `inventories` = `A014RE1Q156NBEA`, used raw, in pp).
- `src/gdp/config/gdp_components.yaml` — component `weight` / `units` and
  `meta.exclude_quarters`.
- `src/gdp/data/bea_fetcher.py`
  - `validate_component_identity()` (~L164): the `max_mae=1.0` check.
  - `fetch_gdp_components()` (~L202): the BEA (primary) path.

## 5. Fix tracks (do B; A is optional hardening)

**B. Make the FRED fallback satisfy the identity (required).** Correct the
net_exports (and re-check inventories) FRED mapping/units/resampling so the
weighted+contribution reconstruction is within 1.0pp ex-COVID. Verify with the
diagnostic above, then the full local refit:

```bash
PYTHONPATH=src BEA_API_KEY="" python3 -c "import warnings;warnings.filterwarnings('ignore');import gdp.interface as g;g.refit(refresh=True)"
PYTHONPATH=src python3 src/gdp/backtest/calibration_validation.py   # gate
PYTHONPATH=src python3 -m pytest tests/gdp -q
```

**A. (Optional) Make BEA reachable in CI**, so the reliable primary path is
used: add a retry/User-Agent, or confirm whether GitHub runners are IP-blocked
by BEA. If BEA can't be made reliable in CI, track B is the real fix and BEA
remains a local/opportunistic upgrade.

If you fix this in the standalone `~/projects/gdp` repo first, re-port the
changed modules into `src/gdp/` (module layout matches) and re-run the checks
above here.

## 6. Re-integration checklist (de-quarantine)

1. Local: FRED-fallback refit passes the identity check; `tests/gdp` green;
   `gdp` calibration_validation gate passes.
2. Remove `"gdp"` from `OPTIONAL_SYSTEMS` in `src/runner/refit.py` (make GDP a
   required system again).
3. Restore/confirm strict CI: `refit.yml` + `daily.yml` already run strict; with
   GDP required, a GDP regression will now (correctly) fail the run.
4. Push, then dispatch and confirm green:
   ```bash
   gh workflow run refit.yml -R noahchid/macro-nowcast --ref main
   gh workflow run daily.yml  -R noahchid/macro-nowcast --ref main
   ```
   Confirm the `[gdp]` refit reports fitted models and no `::warning::optional`.
5. Confirm `signals/gdp.json` updates and the combined report includes GDP
   without the degraded-run banner.

## 7. Guardrails already in place

- `src/runner/refit.py` → `OPTIONAL_SYSTEMS = frozenset({"gdp"})` (the quarantine).
- Labor + inflation remain strict; their calibration seeds are committed under
  `results/backtest/` and `data/processed/oos_errors*.csv`.
- BEA secret is set in the repo (valid); SMTP/EMAIL secrets are still absent, so
  the email step is gated off (separate full-deploy item).
